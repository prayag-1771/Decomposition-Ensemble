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


def load(res, tag, head):
    p = os.path.join(res, f"pred_{tag}_{head}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return (z["test_index"].astype(int), z["y_pred"].astype(float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "paper",
                                                  "boundary_result.json"))
    args = ap.parse_args()

    rec = {"results_dir": os.path.basename(args.results), "series": {}}
    missing = []

    for s in SERIES:
        got = {}
        for p in PROTOCOLS:
            for h in HEADS:
                v = load(args.results, f"{p}_{s}", h)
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
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=1)
        print("no series has all three protocols yet; missing, for example:")
        for m in sorted(set(missing))[:6]:
            print("   " + m)
        return 1

    cases = [(s, h) for s in rec["series"] for h in HEADS]
    sh = [rec["series"][s]["heads"][h]["share_mismatch"] for s, h in cases]
    bw = [rec["series"][s]["heads"][h]["boundary_vs_walkforward"] for s, h in cases]
    bp = [rec["series"][s]["heads"][h]["boundary_vs_persistence"] for s, h in cases]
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
    print(f"\nboundary-matched training is {min(bw):.3f} to {max(bw):.3f} times "
          f"the walk-forward error")
    print(f"significantly better in {better} of {su['cases']} cases")
    print(f"the train-test mismatch accounts for "
          f"{su['share_mismatch_range'][0] * 100:.0f} to "
          f"{su['share_mismatch_range'][1] * 100:.0f} per cent of the "
          f"degradation (mean {su['share_mismatch_mean'] * 100:.0f} per cent)")
    print(f"beats persistence in {beats} of {su['cases']} cases "
          f"(error {min(bp):.2f} to {max(bp):.2f} times persistence)")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
