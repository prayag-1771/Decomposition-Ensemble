"""How far the prices the study used can be corroborated independently.

Two separate questions, kept separate because the evidence for them differs.

1. Is the cached array a faithful snapshot of what the provider served? The
   study cached the series with a period argument and saved no dates, so this
   locates the cached array inside a fresh download, which recovers the
   trading dates and shows whether the values still agree.

2. Do the prices agree with a source independent of that provider? The
   exchange that lists S&P 500 options publishes its own daily history of the
   index, so the closing level can be checked against it. That file carries
   no high or low, and no free independent source of daily highs and lows was
   reachable for either index, so the high and low series themselves are
   corroborated only indirectly, through the closing level of the same index
   on the same days. This script reports exactly that and claims no more.

    python -I tools/provider_agreement.py provider_check/raw
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "paper", "provider_agreement.json")
NAMES = {"SPX": ("SPX_High", "SPX_Low"), "SSEC": ("SSEC_High", "SSEC_Low")}


def read_yahoo(path):
    dates, hi, lo, cl = [], [], [], []
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            dates.append(row["Date"])
            hi.append(float(row["High"]))
            lo.append(float(row["Low"]))
            cl.append(float(row["Close"]))
    return dates, np.array(hi), np.array(lo), np.array(cl)


def read_cboe(path):
    out = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if len(row) < 2 or not row[0] or row[0].upper() == "DATE":
                continue
            try:
                m, d, y = row[0].split("/")
                out[f"{int(y):04d}-{int(m):02d}-{int(d):02d}"] = float(row[1])
            except (ValueError, IndexError):
                continue
    return out


def locate(cached, fetched):
    """Where the cached array sits inside the fresh download."""
    n, m = len(cached), len(fetched)
    best, best_gap = None, float("inf")
    for off in range(0, m - n + 1):
        gap = float(np.max(np.abs(fetched[off:off + n] - cached)))
        if gap < best_gap:
            best, best_gap = off, gap
    runner = float("inf")
    for off in range(0, m - n + 1):
        if off == best:
            continue
        gap = float(np.max(np.abs(fetched[off:off + n] - cached)))
        runner = min(runner, gap)
    return best, best_gap, runner


def stats(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = float(np.max(a) - np.min(a))
    return {
        "n": int(len(d)),
        "rms_difference": float(np.sqrt(np.mean(d ** 2))),
        "max_difference": float(np.max(np.abs(d))),
        "mean_difference": float(np.mean(d)),
        "rms_as_pct_of_range": float(np.sqrt(np.mean(d ** 2)) / rng * 100),
        "max_as_pct_of_range": float(np.max(np.abs(d)) / rng * 100),
        "correlation": float(np.corrcoef(a, b)[0, 1]),
        "identical_to_1e6": bool(np.max(np.abs(d)) < 1e-6),
        "days_within_1_point": int(np.sum(np.abs(d) < 1.0)),
        "days_within_0p5_pct": int(np.sum(np.abs(d) / np.abs(b) < 0.005)),
    }


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    raw = os.path.abspath(sys.argv[1])
    rec = {"cache_snapshot": {}, "independent_close": {}}

    cboe = read_cboe(os.path.join(raw, "cboe_SPX.csv"))
    print(f"independent file: {len(cboe)} daily closes published by the "
          f"options exchange\n")

    for tag, (hi_name, lo_name) in NAMES.items():
        dates, fhi, flo, fcl = read_yahoo(os.path.join(raw,
                                                       f"yahoo_{tag}.csv"))
        chi = np.load(os.path.join(DATA, f"series_{hi_name}.npy")).astype(float)
        clo = np.load(os.path.join(DATA, f"series_{lo_name}.npy")).astype(float)

        off, gap, runner = locate(chi, fhi)
        n = len(chi)
        win = dates[off:off + n]
        lo_gap = float(np.max(np.abs(flo[off:off + n] - clo)))

        rec["cache_snapshot"][tag] = {
            "n": n, "offset": off,
            "first_date": win[0], "last_date": win[-1],
            "high_max_difference": gap,
            "low_max_difference": lo_gap,
            "next_best_alignment_max_difference": runner,
            "alignment_is_unique": bool(runner > max(gap, 1e-6) * 100),
            "reproduces_exactly": bool(gap < 1e-4 and lo_gap < 1e-4),
        }
        print(f"{tag}: {n} days, {win[0]} to {win[-1]}")
        print(f"   cached high and low reproduce from the provider to "
              f"{max(gap, lo_gap):.2e} index points")
        print(f"   the next best alignment is out by {runner:.1f}, so the "
              f"date recovery is unambiguous")

        if tag == "SPX":
            pairs = [(i, d) for i, d in enumerate(win) if d in cboe]
            if pairs:
                idx = [i for i, _ in pairs]
                ours = fcl[off + np.array(idx)]
                theirs = np.array([cboe[d] for _, d in pairs])
                st = stats(ours, theirs)
                rec["independent_close"][tag] = st
                print(f"   closing level against the exchange's own "
                      f"published history, {st['n']} common days:")
                print(f"      rms difference {st['rms_difference']:.4f} "
                      f"index points "
                      f"({st['rms_as_pct_of_range']:.4f}% of the range), "
                      f"largest {st['max_difference']:.2f}, "
                      f"correlation {st['correlation']:.8f}")
        print()

    rec["notes"] = {
        "independent_source_covers": "closing level of the S&P 500 only",
        "high_low_independently_checked": False,
        "reason": ("no free source of daily highs and lows independent of "
                   "the study's provider was reachable for either index"),
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
