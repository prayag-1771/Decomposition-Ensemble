"""What boundary-matched training changes, and how the degradation divides.

Three protocols differ in two respects, which is what lets the degradation be
split:

  A  full series   decomposition saw the future; train and test both interior
  B  walk forward  causal; training interior, every test window at a boundary
  C  boundary      causal; training windows built the same way as the test ones

A against B is the whole degradation. B against C removes the train-test
mismatch while leaving the test inputs untouched, so it isolates the mismatch.
C against A is then what remains: the look-ahead the full-series protocol
enjoyed, together with whatever end instability matching cannot train away.

Taking logarithms makes the two parts add:

    ln(RMSE_B / RMSE_A) = ln(RMSE_B / RMSE_C) + ln(RMSE_C / RMSE_A)

so each is reported as a share of the total. Every comparison is on the dates
all three protocols test, and each is also tested with the modified
Diebold-Mariano statistic.

    python tools/boundary_result.py
    python tools/boundary_result.py --all-seeds

With --all-seeds the same quantities are recomputed in every result folder
that holds a complete set of predictions, and their mean, spread and verdict
stability across those seeds are added to the record.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "shared"))

from evaluate import all_baselines, dm_test, metrics            # noqa: E402

SERIES = ("SPX_High", "SPX_Low", "SSEC_High", "SSEC_Low")
HEADS = ("tcn", "trm")
PROTOCOLS = ("onetime", "walkforward", "boundary")
DATA = os.path.join(ROOT, "data")
ALPHA = 0.05

# the quantities whose spread across seeds is worth recording
SPREAD = ("rmse_boundary", "boundary_vs_walkforward",
          "boundary_vs_persistence", "share_mismatch")


def load(res, tag, head):
    p = os.path.join(res, f"pred_{tag}_{head}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return (z["test_index"].astype(int), z["y_pred"].astype(float))


def compute(res):
    """Every three-way comparison obtainable from one result folder."""
    rec = {"results_dir": os.path.basename(res), "series": {}}
    missing = []

    for s in SERIES:
        got = {}
        for p in PROTOCOLS:
            for h in HEADS:
                v = load(res, f"{p}_{s}", h)
                if v is None:
                    missing.append(f"{p}_{s}_{h}")
                else:
                    got[(p, h)] = v
        if len(got) != len(PROTOCOLS) * len(HEADS):
            continue

        common = None
        for idx, _ in got.values():
            common = idx if common is None else np.intersect1d(common, idx)
        x = np.load(os.path.join(DATA, f"series_{s}.npy")).astype(float)
        y = x[common]
        fc = {}
        for k, (idx, yp) in got.items():
            fc[k] = yp[np.searchsorted(idx, common)]
        base = all_baselines(x, int(common[0]), len(common))
        pers = base["Persistence"]

        entry = {"dates": int(len(common)), "heads": {}}
        for h in HEADS:
            A = metrics(y, fc[("onetime", h)])["RMSE"]
            B = metrics(y, fc[("walkforward", h)])["RMSE"]
            C = metrics(y, fc[("boundary", h)])["RMSE"]
            P = metrics(y, pers)["RMSE"]

            total = math.log(B / A)
            mismatch = math.log(B / C)
            residual = math.log(C / A)
            d_bc, p_bc = dm_test(y, fc[("boundary", h)], fc[("walkforward", h)])
            d_cp, p_cp = dm_test(y, fc[("boundary", h)], pers)

            entry["heads"][h] = {
                "rmse_onetime": A, "rmse_walkforward": B,
                "rmse_boundary": C, "rmse_persistence": P,
                "rho_walkforward": B / A, "rho_boundary": C / A,
                "boundary_vs_walkforward": C / B,
                "boundary_vs_persistence": C / P,
                "share_mismatch": mismatch / total if total else float("nan"),
                "share_remaining": residual / total if total else float("nan"),
                "DM_boundary_vs_walkforward": d_bc, "p_bc": p_bc,
                "boundary_better_than_walkforward": bool(d_bc < 0),
                "bc_significant": bool(p_bc < ALPHA),
                "DM_boundary_vs_persistence": d_cp, "p_cp": p_cp,
                "boundary_beats_persistence": bool(d_cp < 0 and p_cp < ALPHA),
            }
        rec["series"][s] = entry

    if not rec["series"]:
        rec["missing"] = sorted(set(missing))
        return rec

    cases = [(s, h) for s in rec["series"] for h in HEADS]
    sh = [rec["series"][s]["heads"][h]["share_mismatch"] for s, h in cases]
    bw = [rec["series"][s]["heads"][h]["boundary_vs_walkforward"]
          for s, h in cases]
    bp = [rec["series"][s]["heads"][h]["boundary_vs_persistence"]
          for s, h in cases]
    better = sum(rec["series"][s]["heads"][h]["boundary_better_than_walkforward"]
                 and rec["series"][s]["heads"][h]["bc_significant"]
                 for s, h in cases)
    beats = sum(rec["series"][s]["heads"][h]["boundary_beats_persistence"]
                for s, h in cases)
    rec["summary"] = {
        "cases": len(cases),
        "share_mismatch_range": [min(sh), max(sh)],
        "share_mismatch_mean": float(np.mean(sh)),
        "boundary_over_walkforward_range": [min(bw), max(bw)],
        "boundary_over_persistence_range": [min(bp), max(bp)],
        "boundary_significantly_better_than_walkforward": better,
        "boundary_beats_persistence": beats,
    }
    return rec


# ---------------------------------------------------------------- seed folders
def seed_dirs():
    """Result folders with a complete set of predictions, keyed by seed."""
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
        meta = os.path.join(d, "pred_boundary_SPX_High_tcn_meta.json")
        if not os.path.exists(meta):
            continue
        with open(meta, encoding="utf-8") as fh:
            out[int(json.load(fh)["seed"])] = d
    return out


def across_seeds(dirs):
    """Mean, spread and verdict stability of protocol C over the seeds."""
    per, used = {}, {}
    for seed, d in sorted(dirs.items()):
        r = compute(d)
        if not r.get("series"):
            continue
        used[seed] = r["results_dir"]
        for s in r["series"]:
            for h in HEADS:
                per.setdefault(f"{s}_{h}", {})[seed] = r["series"][s]["heads"][h]
    if len(used) < 2:
        return None

    summary = {}
    for case, by_seed in per.items():
        seeds = sorted(by_seed)
        row = {"seeds": seeds}
        for k in SPREAD:
            v = np.array([by_seed[x][k] for x in seeds], dtype=float)
            row[k] = {"values": v.round(5).tolist(), "mean": float(v.mean()),
                      "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                      "min": float(v.min()), "max": float(v.max())}
        worse = [bool(by_seed[x]["DM_boundary_vs_walkforward"] > 0
                      and by_seed[x]["bc_significant"]) for x in seeds]
        beats = [bool(by_seed[x]["boundary_beats_persistence"]) for x in seeds]
        row["worse_than_walkforward_and_significant"] = worse
        row["beats_persistence"] = beats
        row["verdict_stable"] = len(set(zip(worse, beats))) == 1
        summary[case] = row

    cb = [summary[c]["boundary_vs_walkforward"] for c in summary]
    cp = [summary[c]["boundary_vs_persistence"] for c in summary]
    return {
        "n_seeds": len(used), "seeds": sorted(used),
        "folders": [used[s] for s in sorted(used)],
        "cases": summary,
        "cb_mean_range": [min(c["mean"] for c in cb),
                          max(c["mean"] for c in cb)],
        "cb_sd_range": [min(c["sd"] for c in cb), max(c["sd"] for c in cb)],
        "cb_sd_max": max(c["sd"] for c in cb),
        "cb_min": min(c["min"] for c in cb), "cb_max": max(c["max"] for c in cb),
        "cp_mean_range": [min(c["mean"] for c in cp),
                          max(c["mean"] for c in cp)],
        "worse_than_walkforward_in_every_seed":
            all(all(summary[c]["worse_than_walkforward_and_significant"])
                for c in summary),
        "beats_persistence_in_any_seed":
            any(any(summary[c]["beats_persistence"]) for c in summary),
        "cases_where_verdict_differs_between_seeds":
            [c for c in summary if not summary[c]["verdict_stable"]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "paper",
                                                  "boundary_result.json"))
    ap.add_argument("--all-seeds", action="store_true",
                    help="also aggregate every complete result folder")
    args = ap.parse_args()

    rec = compute(args.results)
    if not rec.get("series"):
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=1)
        print("no series has all three protocols yet; missing, for example:")
        for m in rec.get("missing", [])[:6]:
            print("   " + m)
        return 1

    if args.all_seeds:
        a = across_seeds(seed_dirs())
        if a is None:
            print("only one complete result folder; no seed spread to report\n")
        else:
            rec["across_seeds"] = a

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)

    print(f"{'series':<11}{'head':>5}{'A':>9}{'B':>9}{'C':>9}{'pers':>9}"
          f"{'C/B':>7}{'C/P':>7}{'mismatch':>10}")
    for s in rec["series"]:
        for h in HEADS:
            e = rec["series"][s]["heads"][h]
            print(f"{s:<11}{h:>5}{e['rmse_onetime']:>9.2f}"
                  f"{e['rmse_walkforward']:>9.2f}{e['rmse_boundary']:>9.2f}"
                  f"{e['rmse_persistence']:>9.2f}"
                  f"{e['boundary_vs_walkforward']:>7.3f}"
                  f"{e['boundary_vs_persistence']:>7.3f}"
                  f"{e['share_mismatch'] * 100:>9.1f}%")
    su = rec["summary"]
    lo, hi = su["boundary_over_walkforward_range"]
    pl, ph = su["boundary_over_persistence_range"]
    print(f"\nboundary-matched training is {lo:.3f} to {hi:.3f} times "
          f"the walk-forward error")
    print(f"significantly better in "
          f"{su['boundary_significantly_better_than_walkforward']} of "
          f"{su['cases']} cases")
    print(f"the train-test mismatch accounts for "
          f"{su['share_mismatch_range'][0] * 100:.0f} to "
          f"{su['share_mismatch_range'][1] * 100:.0f} per cent of the "
          f"degradation (mean {su['share_mismatch_mean'] * 100:.0f} per cent)")
    print(f"beats persistence in {su['boundary_beats_persistence']} of "
          f"{su['cases']} cases (error {pl:.2f} to {ph:.2f} times persistence)")

    a = rec.get("across_seeds")
    if a:
        print(f"\nacross {a['n_seeds']} seeds {a['seeds']}:")
        print(f"  C/B mean {a['cb_mean_range'][0]:.3f} to "
              f"{a['cb_mean_range'][1]:.3f}, standard deviation at most "
              f"{a['cb_sd_max']:.3f}, spanning {a['cb_min']:.3f} to "
              f"{a['cb_max']:.3f}")
        print("  worse than protocol B, significantly, under every seed: "
              f"{a['worse_than_walkforward_in_every_seed']}")
        print("  beats persistence under any seed: "
              f"{a['beats_persistence_in_any_seed']}")
        n = len(a["cases_where_verdict_differs_between_seeds"])
        print(f"  cases whose verdict changes with the seed: {n}")

    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
