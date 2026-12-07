"""Turn the boundary-matched training features into a trainable dataset.

The third protocol differs from the walk-forward protocol in its training
inputs only. Its test inputs must be identical, because the question is what
boundary-matched training does to a causal forecaster, not what a different
test set does. So the training half comes from the boundary run and the test
half is taken unchanged from the cached walk-forward dataset.

The two halves can disagree on the number of components, because the training
decompositions cover shorter histories than the test decompositions. The
walk-forward protocol already handles that by folding surplus low frequency
columns into the residual and padding a shortfall with a zero column before
it, which leaves the sum of the components equal to the series; the same rule
is applied here so that both halves have the same width.

    python tools/make_boundary_dataset.py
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

from boundary import reconcile                              # noqa: E402

SERIES = ("SPX_High", "SPX_Low", "SSEC_High", "SSEC_Low")
DATA = os.path.join(ROOT, "data")
SRC = os.path.join(ROOT, "veer_package", "out")


def build(tag, src, out_dir, report):
    bpath = os.path.join(src, f"boundary_{tag}.npz")
    wpath = os.path.join(DATA, f"walkforward_{tag}.npz")
    if not os.path.exists(bpath):
        report.append((tag, "MISSING", "boundary features absent"))
        return
    with np.load(bpath) as zb, np.load(wpath) as zw:
        Cb = int(zb["n_components"][0])
        Ct = int(zw["n_components"][0])
        idx = zb["train_index"].astype(int)
        n = len(idx)

        # (rows, window, Cb) and (rows, Cb), so one rule covers both
        Xb = np.stack([np.asarray(zb[f"X_train_{c}"][:, :, 0], dtype=np.float32)
                       for c in range(Cb)], axis=-1)
        yb = np.stack([np.asarray(zb[f"y_train_{c}"], dtype=np.float32)
                       for c in range(Cb)], axis=-1)

        fixed = 0
        if Cb != Ct:
            Xr = np.empty((n, Xb.shape[1], Ct), dtype=np.float32)
            for i in range(n):
                Xr[i], _ = reconcile(Xb[i], Ct)
            yb, _ = reconcile(yb, Ct)
            Xb = Xr
            fixed = n

        payload = {
            "n_components": np.array([Ct], dtype=np.int64),
            "target_train": np.asarray(zb["target_train"], dtype=np.float64),
            "target_test": np.asarray(zw["target_test"], dtype=np.float64),
            "test_index": np.asarray(zw["test_index"], dtype=np.int64),
            "train_index": idx,
        }
        for c in range(Ct):
            payload[f"Xtr_{c}"] = Xb[:, :, c:c + 1]
            payload[f"ytr_{c}"] = yb[:, c]
            payload[f"Xte_{c}"] = np.asarray(zw[f"Xte_{c}"], dtype=np.float32)

        with open(os.path.join(DATA, f"walkforward_{tag}_meta.json"),
                  encoding="utf-8") as fh:
            wmeta = json.load(fh)
        with open(os.path.join(SRC, f"boundary_{tag}_meta.json"),
                  encoding="utf-8") as fh:
            bmeta = json.load(fh)

    out = os.path.join(out_dir, f"boundary_{tag}.npz")
    np.savez_compressed(out + ".tmp.npz", **payload)
    os.replace(out + ".tmp.npz", out)

    meta = {
        "tag": f"boundary_{tag}", "protocol": "boundary_matched",
        "n_components": Ct, "K": bmeta["K"], "alpha": bmeta["alpha"],
        "n_train_windows": int(n),
        "n_train_windows_walkforward": int(wmeta["n_train_windows"]),
        "train_windows_vs_walkforward_pct":
            round(n / wmeta["n_train_windows"] * 100, 1),
        "n_test_windows": int(len(payload["target_test"])),
        "components_from_boundary_run": Cb,
        "components_in_test_half": Ct,
        "rows_reconciled": int(fixed),
        "train_end": bmeta["train_end"], "n": bmeta["n"],
        "window": bmeta["window"], "seed": bmeta["seed"],
        "num_realizations": bmeta["num_realizations"],
        "boundary_days_skipped": bmeta.get("n_skipped"),
        "boundary_days_reconciled": bmeta.get("n_reconciled"),
        "test_half_taken_from": f"walkforward_{tag}.npz",
    }
    with open(os.path.join(DATA, f"boundary_{tag}_meta.json"), "w",
              encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    report.append((tag, "ok",
                   f"{n} train windows ({meta['train_windows_vs_walkforward_pct']}% "
                   f"of walk forward), {Ct} components"
                   + (f", {Cb}->{Ct} reconciled" if Cb != Ct else "")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", nargs="+", default=list(SERIES))
    ap.add_argument("--src", default=SRC)
    args = ap.parse_args()

    report = []
    for tag in args.series:
        build(tag, args.src, DATA, report)

    width = max(len(r[0]) for r in report)
    for tag, status, detail in report:
        print(f"{status:>8}  {tag:<{width}}  {detail}")
    bad = [r for r in report if r[1] != "ok"]
    print(f"\n{len(bad)} problem(s)" if bad else "\nall four datasets written")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
