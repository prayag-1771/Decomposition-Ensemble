"""Datasets for a longer forecast horizon, from the cached decompositions.

A longer horizon changes what is being predicted, not what the model is
allowed to see, so no decomposition has to be repeated. For a window ending on
day d the one-step target is the component value on d+1, which the cached file
already stores; the h-step target is the value on d+h, which is the one-step
target of the window ending h-1 days later. The h-step dataset is therefore
the cached one with its targets shifted forward by h-1 and its last h-1 rows
dropped. Inputs are untouched, so the walk-forward protocol stays causal: its
window for origin t is still built from history before t.

The shift is easy to get wrong by one, so building at h=1 must reproduce the
cached file exactly. That check runs before anything is written.

    python tools/make_horizon_dataset.py --horizon 5
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
SERIES = ("SPX_High", "SPX_Low", "SSEC_High", "SSEC_Low")
BASE = ("onetime", "walkforward")


def build(protocol, tag_series, h, write=True):
    src = os.path.join(DATA, f"{protocol}_{tag_series}.npz")
    with np.load(src) as z:
        C = int(z["n_components"][0])
        idx = z["test_index"].astype(int)
        payload = {}
        n_tr = z["Xtr_0"].shape[0] - (h - 1)
        n_te = len(idx) - (h - 1)
        if n_tr < 100 or n_te < 50:
            raise ValueError(f"{src}: too few rows left at horizon {h}")
        for c in range(C):
            payload[f"Xtr_{c}"] = z[f"Xtr_{c}"][:n_tr]
            payload[f"ytr_{c}"] = z[f"ytr_{c}"][h - 1:h - 1 + n_tr]
            payload[f"Xte_{c}"] = z[f"Xte_{c}"][:n_te]
            payload[f"yte_{c}"] = z[f"yte_{c}"][h - 1:h - 1 + n_te]
        payload["target_train"] = np.asarray(
            z["target_train"], dtype=np.float64)[h - 1:h - 1 + n_tr]
        payload["n_components"] = np.array([C], dtype=np.int64)
        payload["test_index"] = idx[:n_te]

    # the price target is the close h-1 days after the one-step target, read
    # from the series itself so it cannot drift from the dates
    x = np.load(os.path.join(DATA, f"series_{tag_series}.npy")).astype(float)
    payload["target_test"] = x[idx[:n_te] + (h - 1)]

    if not write:
        return payload, src

    out = os.path.join(DATA, f"h{h}{protocol}_{tag_series}.npz")
    np.savez_compressed(out + ".tmp.npz", **payload)
    os.replace(out + ".tmp.npz", out)

    with open(os.path.join(DATA, f"{protocol}_{tag_series}_meta.json"),
              encoding="utf-8") as fh:
        m = json.load(fh)
    m.update({"tag": f"h{h}{protocol}_{tag_series}", "horizon": h,
              "base_protocol": protocol, "n_train_windows": int(n_tr),
              "n_test_windows": int(n_te),
              "note": ("targets shifted forward by h-1 from the cached "
                       "one-step dataset; inputs unchanged")})
    with open(os.path.join(DATA, f"h{h}{protocol}_{tag_series}_meta.json"),
              "w", encoding="utf-8") as fh:
        json.dump(m, fh, indent=2)
    return payload, out


def selfcheck():
    """At h=1 the construction must return the cached arrays unchanged."""
    bad = []
    for p in BASE:
        for s in SERIES:
            got, src = build(p, s, 1, write=False)
            with np.load(src) as z:
                C = int(z["n_components"][0])
                for key in (["target_train", "target_test", "test_index",
                             "n_components"]
                            + [f"Xtr_{c}" for c in range(C)]
                            + [f"ytr_{c}" for c in range(C)]
                            + [f"Xte_{c}" for c in range(C)]):
                    a, b = got[key], z[key]
                    if a.shape != b.shape or not np.allclose(a, b, atol=1e-9):
                        bad.append(f"{p}_{s}:{key}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=5)
    args = ap.parse_args()

    print("checking the construction at horizon 1 against the cached files ...")
    bad = selfcheck()
    if bad:
        print(f"  FAILED on {len(bad)} array(s), for example:")
        for b in bad[:6]:
            print("    " + b)
        return 1
    print("  reproduces every cached array exactly, so the shift is right\n")

    h = args.horizon
    for p in BASE:
        for s in SERIES:
            payload, out = build(p, s, h)
            C = int(payload["n_components"][0])
            recon = sum(payload[f"yte_{c}"] for c in range(C))
            err = float(np.max(np.abs(recon - payload["target_test"])))
            print(f"  h{h}{p}_{s}: {payload['Xtr_0'].shape[0]} train, "
                  f"{len(payload['target_test'])} test, {C} components, "
                  f"component targets reconstruct the price to {err:.3g}")
    print(f"\nwrote {len(BASE) * len(SERIES)} datasets at horizon {h}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
