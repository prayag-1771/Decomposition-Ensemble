"""Job 1: build boundary-matched training features for one price series.

Run one process per series so four cores do four series at once. The
decomposition is single-core by design, so four processes finish in about a
quarter of the time one process would take.

    python run_boundary.py --series SPX_High
    python run_boundary.py --series SPX_Low
    python run_boundary.py --series SSEC_High
    python run_boundary.py --series SSEC_Low

Each writes out/boundary_<series>.npz and out/boundary_<series>_meta.json, and
appends a transcript to out/log_boundary_<series>.txt.

Add --quick to do a short rehearsal on the first few hundred days. Use it once
to confirm the setup works before committing hours to the real sweep.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "shared"))

from boundary import protocol_boundary_matched, save_boundary   # noqa: E402

SERIES = ("SPX_High", "SPX_Low", "SSEC_High", "SSEC_Low")
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "out")


class Tee:
    """Write to the console and to a log file at the same time."""

    def __init__(self, path):
        self.fh = open(path, "a", encoding="utf-8")

    def write(self, s):
        sys.__stdout__.write(s)
        self.fh.write(s)

    def flush(self):
        sys.__stdout__.flush()
        self.fh.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True, choices=list(SERIES))
    ap.add_argument("--realizations", type=int, default=20,
                    help="leave at 20; this matches the walk-forward run")
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", type=int, default=0,
                    help="rehearsal: truncate the series to this many days")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    tag = args.series
    suffix = "_quick" if args.quick else ""
    sys.stdout = Tee(os.path.join(OUT, f"log_boundary_{tag}{suffix}.txt"))

    path = os.path.join(DATA, f"series_{tag}.npy")
    if not os.path.exists(path):
        sys.exit(f"missing {path}")
    series = np.load(path)
    if args.quick:
        series = series[: args.quick]

    print("=" * 66)
    print(f"boundary-matched training features | {tag}")
    print(f"started {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"series length {len(series)}  realizations {args.realizations}  "
          f"seed {args.seed}" + ("   REHEARSAL" if args.quick else ""))
    print("=" * 66, flush=True)

    t0 = time.time()
    d = protocol_boundary_matched(series, train_frac=args.train_frac,
                                 num_realizations=args.realizations,
                                 seed=args.seed)
    if args.quick:
        print(f"\nrehearsal finished in {(time.time() - t0) / 60:.1f} min; "
              f"nothing was saved. Run again without --quick for the real sweep.")
        return

    npz, meta = save_boundary(OUT, tag, d)
    print(f"\nwrote {npz}")
    for k, v in meta.items():
        print(f"  {k}: {v}")
    print(f"\ntotal {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
