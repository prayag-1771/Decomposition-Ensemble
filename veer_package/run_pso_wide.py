"""Job 2: does the hyperparameter search actually choose anything?

Background. Before forecasting, the highest-frequency component of the series
is decomposed a second time by a method with two settings: K, the number of
pieces to split it into, and alpha, a smoothness penalty. A particle-swarm
search picks them. In every run reported so far the search returned K = 10 and
alpha = 100, which are exactly the edges of the range it was allowed to search.
A search that always returns the edge of its own range has not chosen anything.

Both reviewers asked about this, so it needs an answer with numbers rather than
an explanation.

The suspicion, from the code's own notes, is that the quantity being minimised
falls steadily as K rises and alpha falls, with no minimum inside the range. If
so, the search must return a corner, and widening the range will simply move the
answer to the new corner. This script tests that directly: it evaluates the
objective on a grid over a much wider range, and it also re-runs the search
itself with the wider bounds.

Two possible outcomes, both useful:

  the grid has no interior minimum and the search lands on the new corner
      -> the search is confirmed to be doing nothing, the paper reports that,
         and the setting is reported as fixed rather than learned

  the grid has an interior minimum
      -> the original range was simply too narrow, and the paper reports the
         corrected values

Cheap: about ten minutes per series, no GPU.

    python run_pso_wide.py --series SPX_High
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "shared"))

from decomp import iceemdan, pso_vmd, vmd        # noqa: E402

SERIES = ("SPX_High", "SPX_Low", "SSEC_High", "SSEC_Low")
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "out")

# the published search was allowed alpha in [100, 5000] and K in [3, 10]
WIDE_ALPHA = (10.0, 50000.0)
WIDE_K = (2, 30)
GRID_ALPHA = [10, 50, 100, 300, 1000, 3000, 10000, 30000, 50000]
GRID_K = [2, 3, 5, 8, 10, 14, 18, 24, 30]


def objective(hf, alpha, K):
    """The published objective: reconstruction error of the second decomposition."""
    try:
        recon = np.sum(vmd(hf, float(alpha), int(K)), axis=0)
        L = min(len(hf), len(recon))
        return float(np.mean((hf[:L] - recon[:L]) ** 2))
    except Exception as exc:                     # a setting the method rejects
        return float("inf"), str(exc)[:80]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True, choices=list(SERIES))
    ap.add_argument("--realizations", type=int, default=20)
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    tag = args.series
    series = np.load(os.path.join(DATA, f"series_{tag}.npy"))

    # the search runs on the training portion only, as in the paper
    window = 30
    n = len(series)
    train_end = window + int(args.train_frac * (n - window))
    train = np.asarray(series[:train_end], dtype=float).ravel()

    print(f"{tag}: {len(train)} training days, extracting the "
          f"highest-frequency component ...", flush=True)
    t0 = time.time()
    imfs = iceemdan(train, num_realizations=args.realizations, seed=args.seed)
    hf = imfs[:, 0]
    print(f"  done in {time.time() - t0:.0f} s\n", flush=True)

    print("objective over a wide grid (lower is better)")
    print("    alpha " + "".join(f"{k:>12d}" for k in GRID_K))
    rows = {}
    for a in GRID_ALPHA:
        vals = []
        for K in GRID_K:
            r = objective(hf, a, K)
            vals.append(r if isinstance(r, float) else float("inf"))
        rows[a] = vals
        cells = "".join("         inf" if not np.isfinite(v) else f"{v:12.4g}"
                        for v in vals)
        print(f"{a:>9g} {cells}", flush=True)

    mat = np.array([rows[a] for a in GRID_ALPHA], dtype=float)
    finite = np.isfinite(mat)
    if finite.any():
        i, j = np.unravel_index(np.nanargmin(np.where(finite, mat, np.inf)),
                                mat.shape)
        best_alpha, best_K = GRID_ALPHA[i], GRID_K[j]
        on_edge = (i in (0, len(GRID_ALPHA) - 1)) or (j in (0, len(GRID_K) - 1))
        print(f"\ngrid minimum at alpha={best_alpha}, K={best_K} "
              f"({'ON the edge of the grid' if on_edge else 'INSIDE the grid'})")
    else:
        best_alpha = best_K = None
        on_edge = None
        print("\nno finite objective value on the grid")

    print(f"\nre-running the search itself with wide bounds "
          f"alpha in {WIDE_ALPHA}, K in {WIDE_K} ...", flush=True)
    t1 = time.time()
    K_sel, alpha_sel = pso_vmd(hf, bounds_alpha=WIDE_ALPHA, bounds_K=WIDE_K,
                               seed=args.seed)
    print(f"  search returned K={K_sel}, alpha={alpha_sel} "
          f"in {time.time() - t1:.0f} s")
    at_corner = (int(K_sel) in (WIDE_K[0], WIDE_K[1])
                 or float(alpha_sel) in (WIDE_ALPHA[0], WIDE_ALPHA[1]))
    print(f"  that is {'AT a corner of the new bounds' if at_corner else 'inside the new bounds'}")

    rec = {
        "tag": tag,
        "published_bounds": {"alpha": [100, 5000], "K": [3, 10]},
        "published_selection": {"K": 10, "alpha": 100},
        "wide_bounds": {"alpha": list(WIDE_ALPHA), "K": list(WIDE_K)},
        "wide_selection": {"K": int(K_sel), "alpha": float(alpha_sel)},
        "selection_at_corner": bool(at_corner),
        "grid_alpha": GRID_ALPHA,
        "grid_K": GRID_K,
        "grid_objective": [[None if not np.isfinite(v) else v for v in rows[a]]
                           for a in GRID_ALPHA],
        "grid_minimum": {"alpha": best_alpha, "K": best_K,
                         "on_grid_edge": on_edge},
        "realizations": args.realizations,
        "seed": args.seed,
        "train_days": int(len(train)),
    }
    path = os.path.join(OUT, f"pso_wide_{tag}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=2)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
