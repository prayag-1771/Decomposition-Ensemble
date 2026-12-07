"""Run several seeds one after another, unattended.

Seeds are run in sequence, not in parallel: a single seed already saturates the
card, so overlapping two would only trade wall time for contention and raise the
risk of the paging stall that cost the original run half its time.

Waits for any fast_train.py already in flight to finish before starting, so this
can be launched while a seed is still running.

    python tools/run_seeds.py --seeds 2 3 4
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FAST = os.path.join(HERE, "fast_train.py")


def fast_train_running():
    """Whether another copy of the trainer is already working."""
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
             "Select-Object -ExpandProperty CommandLine"],
            capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return False
    mine = f"run_seeds.py"
    return any("fast_train.py" in ln and mine not in ln
               for ln in out.splitlines())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--wait-poll", type=int, default=60)
    args = ap.parse_args()

    waited = 0
    while fast_train_running():
        if waited == 0:
            print("another training run is in flight; waiting for it to finish",
                  flush=True)
        time.sleep(args.wait_poll)
        waited += args.wait_poll
    if waited:
        print(f"waited {waited / 60:.0f} min; the card is free", flush=True)

    summary = {}
    for seed in args.seeds:
        res = os.path.join(ROOT, f"results_seed{seed}")
        print("\n" + "=" * 66)
        print(f"seed {seed}  ->  {res}")
        print("=" * 66, flush=True)
        t0 = time.time()
        log = os.path.join(ROOT, f"results_seed{seed}_run.log")
        with open(log, "a", encoding="utf-8") as fh:
            rc = subprocess.run(
                [sys.executable, "-u", FAST, "--seed", str(seed),
                 "--results", res, "--epochs", str(args.epochs)],
                cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
        mins = (time.time() - t0) / 60
        n = len([f for f in os.listdir(os.path.join(res, "parts"))
                 if f.endswith(".npz")]) if os.path.isdir(os.path.join(res, "parts")) else 0
        summary[seed] = dict(returncode=rc, minutes=round(mins, 1), parts=n)
        print(f"seed {seed}: rc={rc}  {mins:.0f} min  {n} parts  (log {log})",
              flush=True)

    path = os.path.join(ROOT, "seeds_summary.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print("\n" + json.dumps(summary, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
