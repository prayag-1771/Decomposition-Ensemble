"""Does the protocol gap survive a longer forecast horizon?

The reviewer asked whether the conclusion holds beyond one day. A longer
horizon changes what is predicted, not what the model may see: for a window
ending on day d the one-step target is day d+1, and the five-step target is
day d+5, which is the one-step target of the window five days later. The
inputs are therefore untouched and protocol B stays causal, which is what
tools/make_horizon_dataset.py builds and proves.

Scoring needs the same shift, in two places that are easy to get wrong.

First, the prediction files carry each window's own index, as every other
protocol's do, so that the long and short horizon runs can be aligned window
by window. The day actually predicted is h-1 later than that index. The
alignment is therefore not assumed here: the stored true values are checked
against the series itself before anything is scored.

Second, a forecast of day t is made at the origin t-h, so every baseline must
be computed there. An h-step random walk forecasts x[t-h], not x[t-1].
Scoring an h-step forecast against a one-step persistence baseline would
flatter the model by exactly the h-1 days of information persistence would
then be denied.

    python tools/horizon_result.py --selfcheck-only
    python tools/horizon_result.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "shared"))

from evaluate import (all_baselines, baselines_at_origin,   # noqa: E402
                      dm_test, metrics)

SERIES = ("SPX_High", "SPX_Low", "SSEC_High", "SSEC_Low")
HEADS = ("tcn", "trm")
DATA = os.path.join(ROOT, "data")
ALPHA = 0.05
H = 5


def series_array(s):
    return np.load(os.path.join(DATA, f"series_{s}.npy")).astype(float)


def load(res, tag, head):
    p = os.path.join(res, f"pred_{tag}_{head}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return {"idx": z["test_index"].astype(int),
            "true": z["y_true"].astype(float),
            "pred": z["y_pred"].astype(float)}


def check_alignment(x, rec, h, what):
    """The stored true values must be the series h-1 days past the index."""
    want = x[rec["idx"] + (h - 1)]
    gap = float(np.max(np.abs(rec["true"] - want)))
    if gap > 1e-6:
        raise SystemExit(
            f"{what}: the stored target is not day index+{h - 1} "
            f"(largest difference {gap:.6g}). Scoring stopped rather than "
            f"reporting a number from a misaligned horizon.")
    return gap


# ------------------------------------------------------------------ self-check
def selfcheck(verbose=True):
    """The h-step baselines must equal the one-step ones when h=1."""
    worst = 0.0
    for s in SERIES:
        x = series_array(s)
        start, n = len(x) - 500, 400
        idx = np.arange(start, start + n)
        a = all_baselines(x, start, n)
        b = baselines_at_origin(x, idx, 1)
        assert set(a) == set(b), sorted(set(a) ^ set(b))
        for k in a:
            gap = float(np.max(np.abs(np.asarray(a[k]) - np.asarray(b[k]))))
            worst = max(worst, gap)
            assert gap < 1e-9, f"{s} {k}: {gap}"
    if verbose:
        print(f"h=1 reproduces every one-step baseline exactly "
              f"(largest difference {worst:.2e})")

    # and the shift itself: an h-step random walk must quote the value h days
    # before the target, for every h
    for s in SERIES[:1]:
        x = series_array(s)
        idx = np.arange(len(x) - 300, len(x))
        for h in (1, 2, 5, 10):
            got = baselines_at_origin(x, idx, h)["Persistence"]
            assert np.array_equal(got, x[idx - h]), h
    if verbose:
        print("the h-step random walk quotes the value h days before its "
              "target, for h in 1, 2, 5 and 10")
    return True


def compute(res, h):
    """Every horizon comparison obtainable from one result folder."""
    LONG = (f"h{h}onetime", f"h{h}walkforward")
    SHORT = ("onetime", "walkforward")

    rec = {"horizon": h, "results_dir": os.path.basename(res), "series": {}}
    missing = []
    align = 0.0

    for s in SERIES:
        got = {}
        for p in LONG + SHORT:
            for head in HEADS:
                v = load(res, f"{p}_{s}", head)
                if v is None:
                    missing.append(f"{p}_{s}_{head}")
                else:
                    got[(p, head)] = v
        if len(got) != len(LONG + SHORT) * len(HEADS):
            continue

        x = series_array(s)
        for (p, head), v in got.items():
            align = max(align, check_alignment(
                x, v, h if p in LONG else 1, f"{p}_{s}_{head}"))

        entry = {"heads": {}}

        # the long horizon, on the windows both long-horizon protocols test
        common = None
        for p in LONG:
            for head in HEADS:
                i = got[(p, head)]["idx"]
                common = i if common is None else np.intersect1d(common, i)
        tgt = common + (h - 1)             # the day each forecast is about
        y = x[tgt]
        pers = baselines_at_origin(x, tgt, h)["Persistence"]
        entry["dates_h"] = int(len(common))
        entry["first_target_h"] = int(tgt[0])
        entry["last_target_h"] = int(tgt[-1])

        # the one-step comparison, on its own windows, for the ratio alongside
        common1 = None
        for p in SHORT:
            for head in HEADS:
                i = got[(p, head)]["idx"]
                common1 = i if common1 is None else np.intersect1d(common1, i)
        y1 = x[common1]
        pers1 = baselines_at_origin(x, common1, 1)["Persistence"]
        entry["dates_1"] = int(len(common1))

        for head in HEADS:
            def at(p, idx):
                v = got[(p, head)]
                return v["pred"][np.searchsorted(v["idx"], idx)]

            A = metrics(y, at(LONG[0], common))["RMSE"]
            B = metrics(y, at(LONG[1], common))["RMSE"]
            P = metrics(y, pers)["RMSE"]
            A1 = metrics(y1, at("onetime", common1))["RMSE"]
            B1 = metrics(y1, at("walkforward", common1))["RMSE"]
            P1 = metrics(y1, pers1)["RMSE"]

            d_ba, p_ba = dm_test(y, at(LONG[1], common), at(LONG[0], common),
                                 h=h)
            d_bp, p_bp = dm_test(y, at(LONG[1], common), pers, h=h)
            d_ap, p_ap = dm_test(y, at(LONG[0], common), pers, h=h)

            entry["heads"][head] = {
                "rmse_onetime": A, "rmse_walkforward": B,
                "rmse_persistence": P,
                "rho": B / A,
                "walkforward_over_persistence": B / P,
                "onetime_over_persistence": A / P,
                "DM_walkforward_vs_onetime": d_ba, "p_wf_vs_ot": p_ba,
                "walkforward_worse_and_significant": bool(d_ba > 0
                                                          and p_ba < ALPHA),
                "DM_walkforward_vs_persistence": d_bp, "p_wf_vs_pers": p_bp,
                "walkforward_beats_persistence": bool(d_bp < 0
                                                      and p_bp < ALPHA),
                "DM_onetime_vs_persistence": d_ap, "p_ot_vs_pers": p_ap,
                "onetime_beats_persistence": bool(d_ap < 0 and p_ap < ALPHA),
                "one_step": {"rmse_onetime": A1, "rmse_walkforward": B1,
                             "rmse_persistence": P1, "rho": B1 / A1,
                             "walkforward_over_persistence": B1 / P1},
            }
        rec["series"][s] = entry

    if not rec["series"]:
        rec["missing"] = sorted(set(missing))
        return rec

    rec["alignment_check_max"] = align
    cases = [(s, head) for s in rec["series"] for head in HEADS]

    def g(s, head, k):
        return rec["series"][s]["heads"][head][k]

    rho = [g(s, hd, "rho") for s, hd in cases]
    rho1 = [g(s, hd, "one_step")["rho"] for s, hd in cases]
    wp = [g(s, hd, "walkforward_over_persistence") for s, hd in cases]
    op = [g(s, hd, "onetime_over_persistence") for s, hd in cases]
    rec["summary"] = {
        "cases": len(cases),
        "rho_range": [min(rho), max(rho)],
        "rho_range_one_step": [min(rho1), max(rho1)],
        "walkforward_over_persistence_range": [min(wp), max(wp)],
        "onetime_over_persistence_range": [min(op), max(op)],
        "walkforward_worse_than_onetime_significantly":
            sum(g(s, hd, "walkforward_worse_and_significant")
                for s, hd in cases),
        "walkforward_beats_persistence":
            sum(g(s, hd, "walkforward_beats_persistence") for s, hd in cases),
        "onetime_beats_persistence":
            sum(g(s, hd, "onetime_beats_persistence") for s, hd in cases),
        "rho_above_one_in_every_case": all(v > 1 for v in rho),
    }
    return rec


# ---------------------------------------------------------------- seed folders
def seed_dirs(h):
    out = {}
    for name in sorted(os.listdir(ROOT)):
        if name != "results" and not name.startswith("results_seed"):
            continue
        d = os.path.join(ROOT, name)
        if not os.path.isdir(d):
            continue
        want = [f"pred_{p}_{s}_{head}.npz"
                for p in (f"h{h}onetime", f"h{h}walkforward",
                          "onetime", "walkforward")
                for s in SERIES for head in HEADS]
        if not all(os.path.exists(os.path.join(d, f)) for f in want):
            continue
        meta = os.path.join(d, f"pred_h{h}onetime_SPX_High_tcn_meta.json")
        if not os.path.exists(meta):
            continue
        with open(meta, encoding="utf-8") as fh:
            out[int(json.load(fh)["seed"])] = d
    return out


def across_seeds(dirs, h):
    """Spread and verdict stability of the long-horizon comparison."""
    spread = ("rho", "walkforward_over_persistence",
              "onetime_over_persistence")
    per, used = {}, {}
    for seed, d in sorted(dirs.items()):
        r = compute(d, h)
        if not r.get("series"):
            continue
        used[seed] = r["results_dir"]
        for s in r["series"]:
            for head in HEADS:
                per.setdefault(f"{s}_{head}", {})[seed] = \
                    r["series"][s]["heads"][head]
    if len(used) < 2:
        return None

    summary = {}
    for case, by_seed in per.items():
        seeds = sorted(by_seed)
        row = {"seeds": seeds}
        for k in spread:
            v = np.array([by_seed[x][k] for x in seeds], dtype=float)
            row[k] = {"values": v.round(5).tolist(), "mean": float(v.mean()),
                      "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                      "min": float(v.min()), "max": float(v.max())}
        worse = [bool(by_seed[x]["walkforward_worse_and_significant"])
                 for x in seeds]
        beats = [bool(by_seed[x]["walkforward_beats_persistence"])
                 for x in seeds]
        row["walkforward_worse_and_significant"] = worse
        row["walkforward_beats_persistence"] = beats
        row["verdict_stable"] = len(set(zip(worse, beats))) == 1
        summary[case] = row

    rho = [summary[c]["rho"] for c in summary]
    return {
        "n_seeds": len(used), "seeds": sorted(used),
        "folders": [used[s] for s in sorted(used)],
        "cases": summary,
        "rho_mean_range": [min(c["mean"] for c in rho),
                           max(c["mean"] for c in rho)],
        "rho_sd_max": max(c["sd"] for c in rho),
        "rho_min": min(c["min"] for c in rho),
        "rho_max": max(c["max"] for c in rho),
        "walkforward_worse_in_every_seed":
            all(all(summary[c]["walkforward_worse_and_significant"])
                for c in summary),
        "walkforward_beats_persistence_in_any_seed":
            any(any(summary[c]["walkforward_beats_persistence"])
                for c in summary),
        "cases_where_verdict_differs_between_seeds":
            [c for c in summary if not summary[c]["verdict_stable"]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "paper",
                                                  "horizon_result.json"))
    ap.add_argument("--horizon", type=int, default=H)
    ap.add_argument("--selfcheck-only", action="store_true")
    ap.add_argument("--all-seeds", action="store_true",
                    help="also aggregate every complete result folder")
    args = ap.parse_args()

    selfcheck()
    if args.selfcheck_only:
        return 0
    h = args.horizon

    rec = compute(args.results, h)
    if not rec.get("series"):
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=1)
        print(f"\nno series has both horizon {h} protocols yet; missing, "
              f"for example:")
        for m in rec.get("missing", [])[:6]:
            print("   " + m)
        return 1

    if args.all_seeds:
        a = across_seeds(seed_dirs(h), h)
        if a is None:
            print("only one complete result folder; no seed spread to report")
        else:
            rec["across_seeds"] = a

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)

    align = rec["alignment_check_max"]
    print(f"every stored target matches the series at index+{h - 1} "
          f"(largest difference {align:.2e})")
    print(f"\nhorizon {h} days, {rec['series'][SERIES[0]]['dates_h']} test "
          f"windows\n")
    print(f"{'series':<11}{'head':>5}{'A':>9}{'B':>9}{'pers':>9}{'rho':>8}"
          f"{'rho(h=1)':>10}{'B/pers':>9}{'MDM':>8}")
    for s in rec["series"]:
        for head in HEADS:
            e = rec["series"][s]["heads"][head]
            print(f"{s:<11}{head:>5}{e['rmse_onetime']:>9.2f}"
                  f"{e['rmse_walkforward']:>9.2f}{e['rmse_persistence']:>9.2f}"
                  f"{e['rho']:>8.2f}{e['one_step']['rho']:>10.2f}"
                  f"{e['walkforward_over_persistence']:>9.2f}"
                  f"{e['DM_walkforward_vs_onetime']:>+8.2f}")
    su = rec["summary"]
    print(f"\nthe leakage ratio at {h} days is {su['rho_range'][0]:.2f} to "
          f"{su['rho_range'][1]:.2f}, against "
          f"{su['rho_range_one_step'][0]:.2f} to "
          f"{su['rho_range_one_step'][1]:.2f} at one day")
    print(f"walk-forward worse than full-series, significantly, in "
          f"{su['walkforward_worse_than_onetime_significantly']} of "
          f"{su['cases']} cases")
    print(f"walk-forward beats the {h}-step random walk in "
          f"{su['walkforward_beats_persistence']} of {su['cases']} cases "
          f"(error {su['walkforward_over_persistence_range'][0]:.2f} to "
          f"{su['walkforward_over_persistence_range'][1]:.2f} times it)")
    print(f"full-series beats the {h}-step random walk in "
          f"{su['onetime_beats_persistence']} of {su['cases']} cases "
          f"(error {su['onetime_over_persistence_range'][0]:.2f} to "
          f"{su['onetime_over_persistence_range'][1]:.2f} times it)")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
