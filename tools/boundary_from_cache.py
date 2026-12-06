"""How unstable is a component near the end of the series it came from?

Reviewer 2 asks for the discrepancy between boundary and interior component
values as a function of distance from the boundary. That can be measured from
the saved walk-forward datasets alone, and measured cleanly, because
consecutive test points give two causal decompositions of the same history
differing only in where it was cut.

For test point j the decomposition was cut after day t - 1 and the saved window
holds that decomposition's values for the thirty days ending there, so the last
position sits at the boundary and earlier positions sit progressively further
inside. Test point j + 1 cut the history one day later, and its window covers
twenty-nine of the same days, each now one day further from the cut. Comparing
the two therefore shows how much the estimate of a given day is revised when
one more observation arrives, as a function of how far that day is from the
end.

Both decompositions are causal, both used the same realisation count and the
same second-stage parameters, so nothing but the cut point differs. Comparing
a day's value at the boundary with its value twenty-nine days later gives the
total revision an interior estimate represents.

The sum of all components reconstructs the series exactly whatever the cut, so
that sum is also computed and should show no revision at all. It is a check on
the measurement rather than a result.

    python tools/boundary_from_cache.py
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
SERIES = ("SPX_High", "SPX_Low", "SSEC_High", "SSEC_Low")
WINDOW = 30


def load_windows(tag):
    with np.load(os.path.join(DATA, tag + ".npz")) as z:
        C = int(z["n_components"][0])
        idx = z["test_index"].astype(int) if "test_index" in z.files else None
        X = np.stack([np.asarray(z["Xte_%d" % c][:, :, 0], dtype=float)
                      for c in range(C)], axis=-1)       # (n_test, window, C)
    with open(os.path.join(DATA, tag + "_meta.json"), encoding="utf-8") as fh:
        K = int(json.load(fh)["K"])
    return X, C, K, idx


def revision_profile(sig, idx):
    """Root mean squared revision of a day's value, by distance from the cut.

    sig is (n_test, window). Position w of row j and position w - 1 of row
    j + 1 refer to the same calendar day, which sits WINDOW - 1 - w days inside
    the cut of row j. Only consecutive pairs of test points are used, so a gap
    in the test index is skipped rather than compared across it.
    """
    n = sig.shape[0]
    ok = np.ones(n - 1, dtype=bool) if idx is None else (np.diff(idx) == 1)
    out = {}
    for w in range(1, WINDOW):
        a = sig[:-1, w][ok]
        b = sig[1:, w - 1][ok]
        out[WINDOW - 1 - w] = float(np.sqrt(np.mean((a - b) ** 2)))
    return out


def total_revision(sig, idx):
    """A day at the boundary against the same day WINDOW - 1 steps later."""
    lag = WINDOW - 1
    n = sig.shape[0]
    if n <= lag:
        return float("nan")
    if idx is None:
        ok = np.ones(n - lag, dtype=bool)
    else:
        ok = (idx[lag:] - idx[:-lag]) == lag
    a = sig[:-lag, WINDOW - 1][ok]
    b = sig[lag:, 0][ok]
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", nargs="+", default=list(SERIES))
    ap.add_argument("--out", default=os.path.join(ROOT, "paper",
                                                  "boundary_profile.json"))
    args = ap.parse_args()

    rec = {"window": WINDOW,
           "note": ("revision of a component value when one further day is "
                    "observed, by distance from the decomposition cut; both "
                    "decompositions causal and identically configured"),
           "series": {}}

    for s in args.series:
        X, C, K, idx = load_windows(f"walkforward_{s}")
        hf = X[:, :, :K].sum(axis=2)            # highest-frequency function
        tot = X.sum(axis=2)                     # must reconstruct the series
        scale = float(hf.std())

        prof = revision_profile(hf, idx)
        chk = revision_profile(tot, idx)
        tr = total_revision(hf, idx)

        at0 = prof[0]
        far = prof[max(prof)]
        rec["series"][s] = {
            "test_points": int(X.shape[0]), "components": C, "K": K,
            "hf_std": scale,
            "revision_by_distance": {str(k): v for k, v in sorted(prof.items())},
            "revision_by_distance_pct_of_hf_std":
                {str(k): v / scale * 100 for k, v in sorted(prof.items())},
            "revision_at_boundary": at0,
            "revision_at_boundary_pct": at0 / scale * 100,
            "revision_at_max_distance": far,
            "revision_at_max_distance_pct": far / scale * 100,
            "decay_factor": at0 / far if far > 0 else float("nan"),
            "total_revision_boundary_to_interior": tr,
            "total_revision_pct": tr / scale * 100,
            "reconstruction_check_max_revision": max(chk.values()),
        }
        r = rec["series"][s]
        print(f"{s}: {X.shape[0]} test points, K={K}, component sd {scale:.3f}")
        print(f"  one further day revises the value at the boundary by "
              f"{at0:.3f} ({r['revision_at_boundary_pct']:.1f}% of its sd)")
        print(f"  the same revision {max(prof)} days inside is {far:.4f} "
              f"({r['revision_at_max_distance_pct']:.2f}%), a factor of "
              f"{r['decay_factor']:.0f} smaller")
        print(f"  boundary value against the same day {WINDOW - 1} steps "
              f"later: {tr:.3f} ({r['total_revision_pct']:.1f}% of sd)")
        print(f"  reconstruction check, all components summed: "
              f"{r['reconstruction_check_max_revision']:.2e}\n", flush=True)

    pcts = [rec["series"][s]["revision_at_boundary_pct"] for s in rec["series"]]
    decay = [rec["series"][s]["decay_factor"] for s in rec["series"]]
    tots = [rec["series"][s]["total_revision_pct"] for s in rec["series"]]
    rec["summary"] = {
        "boundary_revision_pct_range": [min(pcts), max(pcts)],
        "decay_factor_range": [min(decay), max(decay)],
        "total_revision_pct_range": [min(tots), max(tots)],
        "reconstruction_check_max":
            max(rec["series"][s]["reconstruction_check_max_revision"]
                for s in rec["series"]),
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)
    print(f"boundary revision {min(pcts):.1f} to {max(pcts):.1f} per cent of "
          f"the component's own spread, falling by a factor of "
          f"{min(decay):.0f} to {max(decay):.0f} across the window")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
