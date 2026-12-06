"""Measure what one component model actually costs on this card.

Nothing is written to results/, so this is safe to run against a finished
grid. It reports, per head, the peak device memory a single worker reaches and
the wall time of one epoch, which together decide how many workers the card can
carry without the driver starting to page. On a 4 GB Windows card paging is the
failure mode that matters: it does not raise, it just makes training roughly
twenty-five times slower, which is what consumed half the time of the original
run.

    python tools/calibrate_gpu.py --epochs 6
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "prayag"))

from shared import parts                      # noqa: E402
from shared.models import Forecaster, train_component  # noqa: E402

DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")


def load_component(tag, c):
    """The same scaling the trainer applies, without touching results/."""
    import run_training as rt
    Xtr, ytr, Xte = rt.load(tag)[:3]
    return rt.scale_component(Xtr[c], ytr[c], Xte[c])[:3]


def device_free_mb():
    free, total = torch.cuda.mem_get_info()
    return free / 2 ** 20, total / 2 ** 20


def measure(tag, head, c, epochs):
    sXtr, sytr, sXte = load_component(tag, c)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    _, _, info = train_component(sXtr, sytr, sXte, head=head, device="cuda",
                                 epochs=epochs, seed=c, fused=True, amp=False)
    secs = time.time() - t0
    peak = torch.cuda.max_memory_reserved() / 2 ** 20
    n_params = sum(p.numel() for p in Forecaster(head).parameters())
    torch.cuda.empty_cache()
    return dict(head=head, tag=tag, c=c, train_rows=sXtr.shape[0],
                window=sXtr.shape[1], epochs_run=info["epochs_run"],
                secs=secs, per_epoch=secs / max(info["epochs_run"], 1),
                peak_mb=peak, params=n_params)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--full-epochs", type=int, default=150,
                    help="the epoch budget the real run uses, for extrapolation")
    ap.add_argument("--reserve-mb", type=float, default=600.0,
                    help="device memory left for the display and the driver")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("no CUDA device visible")
    name = torch.cuda.get_device_name(0)
    free, total = device_free_mb()
    print(f"device         {name}")
    print(f"memory         {total:.0f} MB total, {free:.0f} MB free right now")
    print(f"torch          {torch.__version__}\n")

    units = parts.units(DATA, RES, include_done=True)
    if not units:
        sys.exit("no work units found; is data/ populated?")

    rows = []
    for head in parts.HEADS:
        pick = next((u for u in units if u[1] == head and
                     u[0].startswith("walkforward")), None)
        if pick is None:
            pick = next(u for u in units if u[1] == head)
        tag, _, c = pick
        print(f"timing {head} on {tag} component {c} for {args.epochs} epochs ...",
              flush=True)
        rows.append(measure(tag, head, c, args.epochs))

    print()
    hdr = ("head", "rows", "win", "params", "s/epoch", "peak MB",
           f"est. {args.full_epochs} ep")
    print("%-5s %6s %5s %8s %9s %9s %12s" % hdr)
    print("-" * 62)
    for r in rows:
        print("%-5s %6d %5d %8d %9.3f %9.0f %10.0f s"
              % (r["head"], r["train_rows"], r["window"], r["params"],
                 r["per_epoch"], r["peak_mb"], r["per_epoch"] * args.full_epochs))

    usable = total - args.reserve_mb
    print(f"\nusable for workers: {usable:.0f} MB "
          f"({total:.0f} total less {args.reserve_mb:.0f} reserved)")
    print("\n%-5s %9s %9s %s" % ("head", "peak MB", "workers", "basis"))
    print("-" * 62)
    plan = {}
    for r in rows:
        n = max(1, int(usable // r["peak_mb"]))
        plan[r["head"]] = n
        print("%-5s %9.0f %9d %s" % (r["head"], r["peak_mb"], n,
                                     f"floor({usable:.0f} / {r['peak_mb']:.0f})"))

    print("\nSuggested plan")
    for r in rows:
        head = r["head"]
        n_units = sum(1 for u in units if u[1] == head)
        serial = r["per_epoch"] * args.full_epochs * n_units
        wall = serial / plan[head]
        print(f"  {head}: {n_units} components, {plan[head]} workers "
              f"-> {serial / 3600:.1f} GPU-hours, about {wall / 3600:.1f} h wall")
    total_wall = sum(
        r["per_epoch"] * args.full_epochs * sum(1 for u in units if u[1] == r["head"])
        / plan[r["head"]] for r in rows)
    print(f"  one full grid: about {total_wall / 3600:.1f} h wall clock")
    print("\nRun the heads in separate passes with these worker counts rather "
          "than one mixed pass: the counts differ, and a mixed pass has to be "
          "sized for the hungrier head.")


if __name__ == "__main__":
    main()
