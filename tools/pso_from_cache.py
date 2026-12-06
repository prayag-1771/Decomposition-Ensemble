"""Is the second-stage parameter search choosing anything?

Both reviewers observed that the particle swarm returns K = 10 and alpha = 100
in every decomposition, which are the upper and lower edges of the ranges it
was given. A search that always returns the edge of its own range has not
selected anything, and the question is whether that is a property of the
objective or an artefact of the inherited bounds.

This answers it without re-running any decomposition. The saved datasets store
every component's input windows, and the first K components are precisely the
modes the second stage produced from the highest-frequency intrinsic mode
function. Summing those K modes recovers that function exactly, so the input to
the search is already on disk. Only the objective itself has to be evaluated,
which is cheap.

Two things are measured per series:

  the objective over a grid far wider than the published bounds, to see
  whether it has an interior optimum at all

  the search itself, re-run over the widened bounds, to see where it lands

    python tools/pso_from_cache.py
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

from decomp import pso_vmd, vmd                             # noqa: E402

SERIES = ("SPX_High", "SPX_Low", "SSEC_High", "SSEC_Low")
DATA = os.path.join(ROOT, "data")

PUBLISHED_ALPHA = (100.0, 5000.0)
PUBLISHED_K = (3, 10)
WIDE_ALPHA = (10.0, 50000.0)
WIDE_K = (2, 30)
GRID_ALPHA = (10, 50, 100, 300, 1000, 3000, 10000, 50000)
GRID_K = (2, 3, 5, 8, 10, 14, 18, 24, 30)


def recover_hf(tag):
    """The highest-frequency intrinsic mode function, from the saved windows.

    Component c's window array holds, at its last position, that component's
    value on the window's final day. The first K components are the modes of
    the highest-frequency function, so summing their final positions recovers
    that function over every day a training window ends on.
    """
    with np.load(os.path.join(DATA, tag + ".npz")) as z:
        C = int(z["n_components"][0])
        with open(os.path.join(DATA, tag + "_meta.json"), encoding="utf-8") as fh:
            K = int(json.load(fh)["K"])
        hf = np.zeros(z["Xtr_0"].shape[0], dtype=float)
        for c in range(K):
            hf += np.asarray(z["Xtr_%d" % c][:, -1, 0], dtype=float)
    return hf, K, C


def objective(hf, alpha, K):
    """The published objective: reconstruction error of the second stage."""
    try:
        recon = np.sum(vmd(hf, float(alpha), int(K)), axis=0)
        L = min(len(hf), len(recon))
        return float(np.mean((hf[:L] - recon[:L]) ** 2))
    except Exception:
        return float("nan")


def monotone_report(mat):
    """Whether the objective falls with K at fixed alpha, and rises with alpha."""
    ok_K = ok_a = 0
    tot_K = tot_a = 0
    for i in range(mat.shape[0]):
        row = mat[i]
        good = np.isfinite(row)
        if good.sum() > 1:
            v = row[good]
            tot_K += 1
            ok_K += int(np.all(np.diff(v) <= 1e-12))
    for j in range(mat.shape[1]):
        col = mat[:, j]
        good = np.isfinite(col)
        if good.sum() > 1:
            v = col[good]
            tot_a += 1
            ok_a += int(np.all(np.diff(v) >= -1e-12))
    return {"rows_falling_with_K": [ok_K, tot_K],
            "columns_rising_with_alpha": [ok_a, tot_a]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", nargs="+", default=list(SERIES))
    ap.add_argument("--protocol", default="onetime",
                    choices=("onetime", "walkforward"))
    ap.add_argument("--search", action="store_true",
                    help="also re-run the swarm over the widened bounds")
    ap.add_argument("--out", default=os.path.join(ROOT, "paper",
                                                  "pso_evidence.json"))
    args = ap.parse_args()

    rec = {"published_bounds": {"alpha": list(PUBLISHED_ALPHA),
                                "K": list(PUBLISHED_K)},
           "wide_bounds": {"alpha": list(WIDE_ALPHA), "K": list(WIDE_K)},
           "grid_alpha": list(GRID_ALPHA), "grid_K": list(GRID_K),
           "selected_in_every_saved_decomposition": {},
           "series": {}}

    for p in ("onetime", "walkforward"):
        for s in SERIES:
            with open(os.path.join(DATA, f"{p}_{s}_meta.json"),
                      encoding="utf-8") as fh:
                m = json.load(fh)
            rec["selected_in_every_saved_decomposition"][f"{p}_{s}"] = {
                "K": m["K"], "alpha": m["alpha"]}
    sel = rec["selected_in_every_saved_decomposition"]
    same = len({(v["K"], v["alpha"]) for v in sel.values()}) == 1
    rec["all_saved_decompositions_agree"] = same
    print(f"saved decompositions: {len(sel)} searches, "
          f"{'all returned the same pair' if same else 'results differ'} "
          f"({sel['onetime_SPX_High']})\n")

    for s in args.series:
        tag = f"{args.protocol}_{s}"
        hf, K, C = recover_hf(tag)
        print(f"{s}: recovered the highest-frequency function over "
              f"{len(hf)} days from {K} saved modes ({C} components total)",
              flush=True)

        t0 = time.time()
        mat = np.full((len(GRID_ALPHA), len(GRID_K)), np.nan)
        print("      " + "".join(f"{k:>11d}" for k in GRID_K))
        for i, a in enumerate(GRID_ALPHA):
            for j, k in enumerate(GRID_K):
                mat[i, j] = objective(hf, a, k)
            print(f"{a:>6g}" + "".join(
                "        nan" if not np.isfinite(v) else f"{v:11.4g}"
                for v in mat[i]), flush=True)

        fin = np.isfinite(mat)
        i, j = np.unravel_index(np.argmin(np.where(fin, mat, np.inf)), mat.shape)
        on_edge = bool(i in (0, len(GRID_ALPHA) - 1)
                       or j in (0, len(GRID_K) - 1))
        mono = monotone_report(mat)
        print(f"  grid minimum at alpha={GRID_ALPHA[i]}, K={GRID_K[j]}  "
              f"({'on the edge' if on_edge else 'interior'})   "
              f"{time.time() - t0:.0f} s")
        print(f"  objective falls with K on "
              f"{mono['rows_falling_with_K'][0]}/{mono['rows_falling_with_K'][1]}"
              f" rows, rises with alpha on "
              f"{mono['columns_rising_with_alpha'][0]}/"
              f"{mono['columns_rising_with_alpha'][1]} columns")

        entry = {"days": int(len(hf)), "K_saved": K, "components": C,
                 "grid_objective": [[None if not np.isfinite(v) else v
                                     for v in row] for row in mat],
                 "grid_minimum": {"alpha": GRID_ALPHA[i], "K": GRID_K[j],
                                  "on_grid_edge": on_edge},
                 "monotonicity": mono,
                 "objective_at_published_corner": objective(hf, 100.0, 10),
                 "objective_at_wide_corner": objective(hf, 10.0, 30)}

        if args.search:
            t1 = time.time()
            K_sel, a_sel = pso_vmd(hf, bounds_alpha=WIDE_ALPHA,
                                   bounds_K=WIDE_K, seed=0)
            at_corner = bool(int(K_sel) in WIDE_K
                             or float(a_sel) in WIDE_ALPHA)
            print(f"  widened search returned K={K_sel}, alpha={a_sel:g} "
                  f"in {time.time() - t1:.0f} s "
                  f"({'at a corner of the new bounds' if at_corner else 'interior'})")
            entry["wide_search"] = {"K": int(K_sel), "alpha": float(a_sel),
                                    "at_corner": at_corner,
                                    "seconds": round(time.time() - t1, 1)}
        rec["series"][s] = entry
        print(flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
