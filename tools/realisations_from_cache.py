"""Does the number of noise realisations explain the protocol difference?

The two protocols were run with different noise-realisation counts, fifty for
the full-series protocol and twenty for the walk-forward protocol, because the
walk-forward protocol decomposes the history once per test day and the cost
multiplies accordingly. A reviewer asked, reasonably, whether the comparison
between the protocols is therefore confounded by the realisation count rather
than by what the decomposition was allowed to see.

The question can be settled cheaply, because the expensive object is the
walk-forward pass, not a single decomposition. Decomposing one training
portion twice, at twenty and at fifty realisations, with the second-stage
parameters held fixed, measures how much the realisation count moves the
decomposition at all. That is then compared against the size of the protocol
effect already measured, which is the amplitude of the highest-frequency
component at the decomposition boundary relative to its interior.

    python tools/realisations_from_cache.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "shared"))

from decomp import decompose                                # noqa: E402

SERIES = ("SPX_High", "SPX_Low", "SSEC_High", "SSEC_Low")
DATA = os.path.join(ROOT, "data")
WINDOW = 30


def agreement(a, b):
    """How close two versions of the same quantity are."""
    L = min(len(a), len(b))
    a, b = np.asarray(a[:L], float), np.asarray(b[:L], float)
    denom = float(np.sqrt(np.mean(a ** 2)))
    return {"correlation": float(np.corrcoef(a, b)[0, 1]),
            "rms_difference": float(np.sqrt(np.mean((a - b) ** 2))),
            "rms_difference_pct_of_signal":
                float(np.sqrt(np.mean((a - b) ** 2)) / denom * 100)
                if denom > 0 else float("nan"),
            "std_a": float(a.std()), "std_b": float(b.std()),
            "std_ratio": float(b.std() / a.std()) if a.std() > 0 else float("nan")}


def skill_vs_persistence(hf, series_seg):
    """Out-of-sample skill of a one-step regression on the component.

    The same diagnostic the paper reports: regress tomorrow's price change on
    today's highest-frequency component value, fit on the first eighty per cent
    of the span and score on the rest, against the persistence benchmark of
    predicting no change.
    """
    n = min(len(hf), len(series_seg) - 1)
    x = np.asarray(hf[:n], float)
    dy = np.diff(np.asarray(series_seg, float))[:n]
    cut = int(0.8 * n)
    X = np.column_stack([np.ones(cut), x[:cut]])
    beta, *_ = np.linalg.lstsq(X, dy[:cut], rcond=None)
    pred = beta[0] + beta[1] * x[cut:]
    sse = float(np.sum((dy[cut:] - pred) ** 2))
    sst = float(np.sum(dy[cut:] ** 2))
    r = np.corrcoef(x, dy)[0, 1]
    return {"oos_skill_vs_persistence": 1 - sse / sst if sst > 0 else float("nan"),
            "corr_hf_nextchange": float(r)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", nargs="+", default=list(SERIES))
    ap.add_argument("--counts", type=int, nargs=2, default=[20, 50])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "paper",
                                                  "realisations_evidence.json"))
    args = ap.parse_args()

    lo, hi = args.counts
    rec = {"counts": [lo, hi], "seed": args.seed,
           "second_stage_held_fixed": {"K": 10, "alpha": 100.0},
           "note": ("one decomposition of the same training portion at each "
                    "realisation count, second-stage parameters fixed at the "
                    "values every saved search returned"),
           "series": {}}

    for s in args.series:
        x = np.load(os.path.join(DATA, f"series_{s}.npy")).astype(float).ravel()
        with open(os.path.join(DATA, f"onetime_{s}_meta.json"),
                  encoding="utf-8") as fh:
            train_end = int(json.load(fh)["train_end"])
        seg = x[:train_end]

        out = {"train_end": train_end, "days": int(len(seg))}
        hf = {}
        for nreal in (lo, hi):
            t0 = time.time()
            sub, K, alpha, diag = decompose(seg, num_realizations=nreal,
                                            K=10, alpha=100.0, seed=args.seed)
            hf[nreal] = sub[:, :K].sum(axis=1)
            out[f"n{nreal}"] = {
                "components": int(sub.shape[1]), "K": int(K),
                "alpha": float(alpha), "seconds": round(time.time() - t0, 1),
                "recon_max_err": diag.get("recon_max_err"),
                "hf_std": float(hf[nreal].std())}
            out[f"n{nreal}"].update(skill_vs_persistence(hf[nreal], seg))
            print(f"{s}: {nreal:>2d} realisations -> "
                  f"{sub.shape[1]} components, "
                  f"{out[f'n{nreal}']['seconds']:.0f} s, "
                  f"hf sd {hf[nreal].std():.3f}", flush=True)

        out["agreement_between_counts"] = agreement(hf[lo], hf[hi])
        a = out["agreement_between_counts"]
        print(f"   {lo} against {hi}: correlation {a['correlation']:.5f}, "
              f"difference {a['rms_difference_pct_of_signal']:.2f}% of the "
              f"component, amplitude ratio {a['std_ratio']:.3f}", flush=True)
        rec["series"][s] = out

    bpath = os.path.join(ROOT, "paper", "boundary_amplitude.json")
    if os.path.exists(bpath):
        with open(bpath, encoding="utf-8") as fh:
            b = json.load(fh)
        rec["protocol_effect_for_comparison"] = {
            k: v["ratio"] for k, v in b.items()}
        ratios = [v["ratio"] for v in b.values()]
        diffs = [rec["series"][s]["agreement_between_counts"]
                 ["rms_difference_pct_of_signal"] for s in rec["series"]]
        amps = [abs(rec["series"][s]["agreement_between_counts"]["std_ratio"] - 1)
                * 100 for s in rec["series"]]
        rec["verdict"] = {
            "realisation_count_amplitude_change_pct": [min(amps), max(amps)],
            "realisation_count_waveform_difference_pct": [min(diffs), max(diffs)],
            "protocol_boundary_amplitude_ratio": [min(ratios), max(ratios)],
        }
        print(f"\nrealisation count changes the component amplitude by "
              f"{min(amps):.2f} to {max(amps):.2f} per cent")
        print(f"the protocol changes it by a factor of {min(ratios):.2f} "
              f"to {max(ratios):.2f}")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
