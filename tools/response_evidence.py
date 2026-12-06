"""Every number the revision needs that can be computed from finished runs.

The revision has to answer questions about overfitting, run-to-run variability,
the handling of serial dependence and multiple comparisons, and the size of the
networks. None of those need new training: the quantities are all recoverable
from the component files and prediction files already on disk.

What this produces, and which question it answers:

  parameter counts per head                     architecture detail
  train and test error per protocol and head    early stopping on training loss
  mean and spread of every error measure
      across the available seeds                single-seed evaluation
  forecast comparison tests recomputed with
      a heteroskedasticity and autocorrelation
      consistent variance, and with a
      family-wise correction                    serial dependence, multiplicity

Writes paper/response_evidence.json and prints a readable summary. Nothing is
trained and nothing already on disk is modified.

    python tools/response_evidence.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "shared"))

from evaluate import all_baselines, metrics, dm_test        # noqa: E402

SERIES = ("SPX_High", "SPX_Low", "SSEC_High", "SSEC_Low")
PROTOCOLS = ("onetime", "walkforward")
HEADS = ("tcn", "trm")
PLAIN = {"SPX_High": "S&P 500 high", "SPX_Low": "S&P 500 low",
         "SSEC_High": "SSEC high", "SSEC_Low": "SSEC low"}
ALPHA = 0.05
DATA = os.path.join(ROOT, "data")


# --------------------------------------------------------------- seed folders
def seed_dirs():
    """Result folders that hold a complete set of prediction files, by seed."""
    out = {}
    for name in sorted(os.listdir(ROOT)):
        if name != "results" and not name.startswith("results_seed"):
            continue
        d = os.path.join(ROOT, name)
        if not os.path.isdir(d):
            continue
        want = [f"pred_{p}_{s}_{h}.npz"
                for p in PROTOCOLS for s in SERIES for h in HEADS]
        if not all(os.path.exists(os.path.join(d, f)) for f in want):
            continue
        meta = os.path.join(d, "pred_onetime_SPX_High_tcn_meta.json")
        with open(meta, encoding="utf-8") as fh:
            m = json.load(fh)
        out[int(m["seed"])] = dict(path=d, name=name, epochs=int(m["epochs"]),
                                   scaling=m["scaling"],
                                   bias=bool(m["bias_corrected"]))
    return out


def load_pred(res, tag, head):
    z = np.load(os.path.join(res, f"pred_{tag}_{head}.npz"))
    return (z["test_index"].astype(int), z["y_true"].astype(float),
            z["y_pred"].astype(float))


def aligned(res, s):
    """Forecasts for one series on the dates every protocol and head covers."""
    got = {(p, h): load_pred(res, f"{p}_{s}", h)
           for p in PROTOCOLS for h in HEADS}
    common = None
    for idx, _, _ in got.values():
        common = idx if common is None else np.intersect1d(common, idx)
    x = np.load(os.path.join(DATA, f"series_{s}.npy")).astype(float)
    y = x[common]
    fc = {}
    for key, (idx, _, yp) in got.items():
        k = np.searchsorted(idx, common)
        fc[key] = yp[k]
    return common, y, fc, all_baselines(x, int(common[0]), len(common))


# ------------------------------------------------------------ network sizes
def parameter_counts():
    try:
        import torch                                        # noqa: F401
        from models import Forecaster
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    out = {}
    for head in HEADS:
        m = Forecaster(head=head)
        tot = sum(p.numel() for p in m.parameters())
        enc = sum(p.numel() for p in m.enc.parameters())
        out[head] = {"total": int(tot), "encoder": int(enc),
                     "head_only": int(tot - enc),
                     "trainable": int(sum(p.numel() for p in m.parameters()
                                          if p.requires_grad))}
    out["encoder_is_shared"] = (out["tcn"]["encoder"] == out["trm"]["encoder"])
    return out


# --------------------------------------------- how far training error sits
def train_vs_test(res):
    """Error on the training rows against error on the test rows.

    The component files store each component's fitted values on its own
    training rows, so the assembled training forecast is recoverable without
    retraining. A ratio near one says the fit did not chase the training rows.
    """
    sys.path.insert(0, os.path.join(ROOT, "prayag"))
    out = {}
    for p in PROTOCOLS:
        for s in SERIES:
            tag = f"{p}_{s}"
            z = np.load(os.path.join(DATA, tag + ".npz"))
            C = int(z["n_components"][0])
            tgt_tr = np.asarray(z["target_train"], dtype=float)
            n_tr = z["Xtr_0"].shape[0]
            for h in HEADS:
                paths = [os.path.join(res, "parts", f"{tag}__{h}__c{c:02d}.npz")
                         for c in range(C)]
                if not all(os.path.exists(q) for q in paths):
                    continue
                acc = np.zeros(n_tr, dtype=float)
                for q in paths:
                    with np.load(q) as zz:
                        v = np.asarray(zz["p_tr"], dtype=float)
                    acc[:len(v)] += v[:n_tr]
                k = min(len(tgt_tr), n_tr)
                mtr = metrics(tgt_tr[:k], acc[:k])
                _, yt, yp = load_pred(res, tag, h)
                mte = metrics(yt, yp)
                out[f"{p}_{s}_{h}"] = {
                    "train_RMSE": mtr["RMSE"], "test_RMSE": mte["RMSE"],
                    "train_MAPE": mtr["MAPE"], "test_MAPE": mte["MAPE"],
                    "test_over_train_RMSE": mte["RMSE"] / mtr["RMSE"]
                    if mtr["RMSE"] > 0 else float("nan"),
                    "train_rows": int(k), "test_rows": int(len(yt))}
    return out


# -------------------------------------------------------- variance estimators
def nw_lag(T):
    """Newey and West's plug-in truncation."""
    return int(np.floor(4.0 * (T / 100.0) ** (2.0 / 9.0)))


def dm_hac(y_true, pred_a, pred_b, lag=None, power=2):
    """The same test statistic over a Bartlett-weighted long-run variance.

    The published analysis truncates the long-run variance at h - 1
    autocovariances, which is zero terms at a one-day horizon. That is correct
    only if the loss differential is serially uncorrelated, which holds under
    the null when the forecasts are optimal. This drops that assumption and
    estimates the variance consistently instead, keeping the small-sample
    correction and the reference distribution unchanged.
    """
    y_true = np.asarray(y_true, dtype=float)
    e1 = y_true - np.asarray(pred_a, dtype=float)
    e2 = y_true - np.asarray(pred_b, dtype=float)
    d = np.abs(e1) ** power - np.abs(e2) ** power
    T = len(d)
    L = nw_lag(T) if lag is None else int(lag)
    dc = d - d.mean()
    g0 = float(np.mean(dc * dc))
    S = g0
    for k in range(1, L + 1):
        gk = float(np.mean(dc[k:] * dc[:T - k]))
        S += 2.0 * (1.0 - k / (L + 1.0)) * gk
    if S <= 0:
        return float("nan"), float("nan"), L
    V = S / T
    corr = np.sqrt((T - 1.0) / T)             # Harvey et al., h = 1
    stat = float(d.mean() / np.sqrt(V) * corr)
    p = float(2 * (1 - stats.t.cdf(abs(stat), df=T - 1)))
    return stat, p, L


def holm(pvals):
    """Step-down adjusted p-values, order preserved."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def statistics_section(res):
    """Every comparison under both variance estimators, then corrected."""
    out = {}
    for s in SERIES:
        common, y, fc, base = aligned(res, s)
        tests = []
        # family one: each forecast against the persistence benchmark
        for p in PROTOCOLS:
            for h in HEADS:
                t0, p0 = dm_test(y, fc[(p, h)], base["Persistence"])
                t1, p1, L = dm_hac(y, fc[(p, h)], base["Persistence"])
                tests.append(dict(family="vs_persistence",
                                  comparison=f"{p}_{h}_vs_persistence",
                                  stat_published=t0, p_published=p0,
                                  stat_hac=t1, p_hac=p1, hac_lag=L,
                                  model_worse=bool(t0 > 0)))
        # family two: walk forward against full series, per head
        for h in HEADS:
            t0, p0 = dm_test(y, fc[("walkforward", h)], fc[("onetime", h)])
            t1, p1, L = dm_hac(y, fc[("walkforward", h)], fc[("onetime", h)])
            tests.append(dict(family="protocol",
                              comparison=f"walkforward_vs_onetime_{h}",
                              stat_published=t0, p_published=p0,
                              stat_hac=t1, p_hac=p1, hac_lag=L,
                              model_worse=bool(t0 > 0)))
        for fam in ("vs_persistence", "protocol"):
            sel = [t for t in tests if t["family"] == fam]
            for t, a0, a1 in zip(sel,
                                 holm([t["p_published"] for t in sel]),
                                 holm([t["p_hac"] for t in sel])):
                t["p_published_holm"] = a0
                t["p_hac_holm"] = a1
        flips = [t["comparison"] for t in tests
                 if (t["p_published_holm"] < ALPHA) !=
                    (t["p_hac_holm"] < ALPHA)]
        out[s] = {"dates": int(len(common)), "tests": tests,
                  "conclusion_changes_under_hac": flips}
    return out


# --------------------------------------------------------- across-seed spread
def across_seeds(dirs):
    keys = ("RMSE", "MAE", "MAPE", "R2")
    per = {}
    for seed, info in sorted(dirs.items()):
        for s in SERIES:
            common, y, fc, base = aligned(info["path"], s)
            for p in PROTOCOLS:
                for h in HEADS:
                    m = metrics(y, fc[(p, h)])
                    stat, pv = dm_test(y, fc[(p, h)], base["Persistence"])
                    m["DM_vs_persistence"] = stat
                    m["p_vs_persistence"] = pv
                    per.setdefault(f"{p}_{s}_{h}", {})[seed] = m
            for h in HEADS:
                stat, pv = dm_test(y, fc[("walkforward", h)], fc[("onetime", h)])
                rho = (metrics(y, fc[("walkforward", h)])["RMSE"] /
                       metrics(y, fc[("onetime", h)])["RMSE"])
                per.setdefault(f"rho_{s}_{h}", {})[seed] = {
                    "rho": rho, "DM": stat, "p": pv}

    summary = {}
    for case, by_seed in per.items():
        seeds = sorted(by_seed)
        if case.startswith("rho_"):
            v = np.array([by_seed[s]["rho"] for s in seeds], dtype=float)
            sig = [bool(by_seed[s]["p"] < ALPHA and by_seed[s]["DM"] > 0)
                   for s in seeds]
            summary[case] = {"seeds": seeds, "values": v.round(4).tolist(),
                             "mean": float(v.mean()),
                             "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                             "min": float(v.min()), "max": float(v.max()),
                             "walkforward_worse_and_significant": sig,
                             "sign_stable": len(set(sig)) == 1}
            continue
        row = {"seeds": seeds}
        for k in keys:
            v = np.array([by_seed[s][k] for s in seeds], dtype=float)
            row[k] = {"values": v.round(5).tolist(), "mean": float(v.mean()),
                      "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
        sig = [bool(by_seed[s]["p_vs_persistence"] < ALPHA) for s in seeds]
        worse = [bool(by_seed[s]["DM_vs_persistence"] > 0) for s in seeds]
        row["significant_vs_persistence"] = sig
        row["worse_than_persistence"] = worse
        row["verdict_stable"] = (len(set(zip(sig, worse))) == 1)
        summary[case] = row

    cv = [summary[c]["RMSE"]["sd"] / summary[c]["RMSE"]["mean"]
          for c in summary if not c.startswith("rho_")
          and summary[c]["RMSE"]["mean"] > 0]
    unstable = [c for c in summary if not c.startswith("rho_")
                and not summary[c]["verdict_stable"]]
    rho_unstable = [c for c in summary if c.startswith("rho_")
                    and not summary[c]["sign_stable"]]
    return {"n_seeds": len(dirs), "seeds": sorted(dirs),
            "rmse_cv_max": float(max(cv)) if cv else None,
            "rmse_cv_median": float(np.median(cv)) if cv else None,
            "cases_where_verdict_differs_between_seeds": unstable,
            "series_head_where_protocol_sign_differs": rho_unstable,
            "cases": summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "paper",
                                                  "response_evidence.json"))
    args = ap.parse_args()

    dirs = seed_dirs()
    if not dirs:
        sys.exit("no result folder holds a complete set of prediction files")
    print("complete seeds found:")
    for seed, info in sorted(dirs.items()):
        print(f"  seed {seed}: {info['name']}  epochs={info['epochs']} "
              f"scaling={info['scaling']} bias={info['bias']}")
    settings = {(i["epochs"], i["scaling"], i["bias"]) for i in dirs.values()}
    if len(settings) > 1:
        print("  WARNING: the seeds were not run under identical settings")
    base = dirs[min(dirs)]["path"]
    print()

    rec = {
        "seed_folders": {str(k): v["name"] for k, v in sorted(dirs.items())},
        "identical_settings_across_seeds": len(settings) == 1,
        "parameter_counts": parameter_counts(),
        "train_vs_test": train_vs_test(base),
        "statistics": statistics_section(base),
        "across_seeds": across_seeds(dirs),
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)

    pc = rec["parameter_counts"]
    if "error" not in pc:
        print("parameter counts")
        for h in HEADS:
            print(f"  {h}: {pc[h]['total']:,} total "
                  f"({pc[h]['encoder']:,} shared encoder + "
                  f"{pc[h]['head_only']:,} head)")
        print(f"  encoder shared between heads: {pc['encoder_is_shared']}")

    tv = rec["train_vs_test"]
    if tv:
        print("\ntest RMSE divided by train RMSE")
        for p in PROTOCOLS:
            vals = [v["test_over_train_RMSE"] for k, v in tv.items()
                    if k.startswith(p + "_")]
            if vals:
                print(f"  {p:12s} {min(vals):.2f} to {max(vals):.2f} "
                      f"(median {np.median(vals):.2f}, {len(vals)} cases)")

    st = rec["statistics"]
    flips = sorted({c for s in st for c in st[s]["conclusion_changes_under_hac"]})
    print("\nforecast comparison tests")
    print(f"  Newey-West truncation at lag "
          f"{st[SERIES[0]]['tests'][0]['hac_lag']} "
          f"({st[SERIES[0]]['dates']} test days)")
    print("  conclusions that change under the consistent variance: "
          + (", ".join(flips) if flips else "none"))

    sd = rec["across_seeds"]
    print(f"\nacross {sd['n_seeds']} seed(s) {sd['seeds']}")
    if sd["rmse_cv_max"] is not None:
        print(f"  RMSE coefficient of variation: median "
              f"{sd['rmse_cv_median'] * 100:.2f}%, worst "
              f"{sd['rmse_cv_max'] * 100:.2f}%")
    print("  cases where the persistence verdict differs between seeds: "
          + (", ".join(sd["cases_where_verdict_differs_between_seeds"])
             or "none"))
    print("  series and head where the protocol comparison changes sign: "
          + (", ".join(sd["series_head_where_protocol_sign_differs"]) or "none"))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
