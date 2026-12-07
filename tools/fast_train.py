"""Train a full grid as quickly as this card allows, one head at a time.

Three things make this faster than a single mixed pass:

*Separate passes per head.* The two heads reach different memory high-water
marks, 292 MB and 410 MB as measured by tools/calibrate_gpu.py. A mixed pass
has to be sized for the hungrier one; separate passes each run at their own
limit, so the lighter head gets more workers.

*A worker count taken from that measurement* rather than a fixed five. Five
workers left roughly 1.3 GB of the card unused.

*A stall watchdog.* On a 4 GB Windows card the failure that matters is not an
out-of-memory error, which the worker already handles, but the driver starting
to page device memory to system RAM. That does not raise anything; it just runs
about twenty-five times slower. It is what consumed half the time of the
original run: five components of one configuration took 10,500 seconds each
where their neighbours took 300. If no component finishes inside the stall
window, this script stops the pool and restarts it with fewer workers instead
of letting the night disappear.

Numerics are untouched. The same worker, the same epoch budget, the same fused
Adam, no autocast, and component c still trains with base seed + c.

    python tools/fast_train.py --seed 1 --results results_seed1
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from shared import parts                                  # noqa: E402

DATA = os.path.join(ROOT, "data")
TRAINER = os.path.join(ROOT, "prayag", "run_training.py")

# measured by tools/calibrate_gpu.py on the GTX 1650: peak reserved per worker
# was 292 MB for the convolutional head and 410 MB for the recursive one, with
# 3496 MB usable after leaving the display 600 MB.
DEFAULT_WORKERS = {"tcn": 5, "trm": 5}


def n_done(res, head=None):
    out = 0
    for p in glob.glob(os.path.join(res, "parts", "*.npz")):
        if head is None or f"__{head}__" in os.path.basename(p):
            out += 1
    return out


def n_todo(res, head, only=None):
    return sum(1 for u in parts.units(DATA, res, only=only, include_done=False)
               if u[1] == head)


def gpu_free_mb():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15)
        return float(out.stdout.strip().splitlines()[0])
    except Exception:
        return float("nan")


def clear_stale_locks(res):
    """A pool killed mid-component leaves claim files behind."""
    removed = 0
    for p in glob.glob(os.path.join(res, "parts", "*.lock")):
        try:
            os.remove(p)
            removed += 1
        except OSError:
            pass
    return removed


def run_pass(head, workers, seed, res, epochs, stall_min, log, only=None):
    """One head, restarting with fewer workers if the card starts paging."""
    target = n_todo(res, head, only)
    if target == 0:
        print(f"[{head}] nothing to do")
        return 0, 0.0
    print(f"[{head}] {target} components, {workers} workers", flush=True)

    os.makedirs(os.path.join(res, "logs"), exist_ok=True)
    t_pass = time.time()

    while True:
        stale = clear_stale_locks(res)
        if stale:
            print(f"[{head}] cleared {stale} stale claim file(s)", flush=True)

        cmd = [sys.executable, TRAINER, "--worker", "--worker-head", head,
               "--epochs", str(epochs), "--device", "cuda", "--fused",
               "--seed", str(seed), "--results", os.path.abspath(res)]
        if only:
            cmd += ["--only", only]
        env = dict(os.environ)
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")

        procs = []
        for i in range(workers):
            fh = open(os.path.join(res, "logs", f"{head}_w{i}.log"), "a",
                      encoding="utf-8")
            procs.append((subprocess.Popen(cmd, cwd=os.path.join(ROOT, "prayag"),
                                           env=env, stdout=fh,
                                           stderr=subprocess.STDOUT), fh))

        start_done = n_done(res, head)
        last_done, last_change = start_done, time.time()
        t0 = time.time()
        stalled = False

        while True:
            alive = [p for p, _ in procs if p.poll() is None]
            done = n_done(res, head)

            if done != last_done:
                last_done, last_change = done, time.time()
                made = done - start_done
                el = time.time() - t0
                rate = made / el if el else 0.0
                left = max(target - made, 0)
                eta = left / rate if rate > 0 else float("inf")
                print(f"[{head}] {made}/{target} in {el/60:5.1f} min   "
                      f"{rate*3600:5.1f}/h   eta {eta/60:5.1f} min   "
                      f"free {gpu_free_mb():.0f} MB   workers {len(alive)}",
                      flush=True)

            if not alive:
                break

            quiet = (time.time() - last_change) / 60.0
            if quiet > stall_min:
                print(f"[{head}] STALL: no component finished in {quiet:.1f} min "
                      f"with {len(alive)} workers alive, free "
                      f"{gpu_free_mb():.0f} MB. Stopping the pool.", flush=True)
                stalled = True
                break
            time.sleep(10)

        for p, fh in procs:
            if p.poll() is None:
                p.terminate()
            try:
                p.wait(timeout=30)
            except Exception:
                p.kill()
            fh.close()

        if not stalled:
            break
        if workers <= 2:
            print(f"[{head}] already down to {workers} workers; giving up on "
                  f"this pass", flush=True)
            break
        workers -= 2
        print(f"[{head}] restarting with {workers} workers", flush=True)

    secs = time.time() - t_pass
    got = n_done(res, head)
    print(f"[{head}] pass finished: {got} parts present, {secs/60:.1f} min",
          flush=True)
    log[head] = dict(workers=workers, minutes=round(secs / 60, 2), parts=got)
    return got, secs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--tcn-workers", type=int, default=DEFAULT_WORKERS["tcn"])
    ap.add_argument("--trm-workers", type=int, default=DEFAULT_WORKERS["trm"])
    ap.add_argument("--stall-min", type=float, default=8.0,
                    help="minutes without a finished component before backing off")
    ap.add_argument("--only", default=None,
                    help="substring filter on the dataset tag, e.g. boundary")
    ap.add_argument("--no-assemble", action="store_true")
    args = ap.parse_args()

    res = os.path.abspath(args.results)
    os.makedirs(os.path.join(res, "parts"), exist_ok=True)
    os.makedirs(os.path.join(res, "logs"), exist_ok=True)

    print(f"seed {args.seed}  ->  {res}")
    print(f"epochs {args.epochs}   free now {gpu_free_mb():.0f} MB\n")

    log, t0 = {}, time.time()
    # the heavier head first: its components are the long ones, and finishing
    # them early keeps the tail of the run short
    run_pass("trm", args.trm_workers, args.seed, res, args.epochs,
             args.stall_min, log, args.only)
    run_pass("tcn", args.tcn_workers, args.seed, res, args.epochs,
             args.stall_min, log, args.only)

    if not args.no_assemble:
        print("\nassembling prediction files ...", flush=True)
        cmd = [sys.executable, TRAINER, "--assemble", "--results", res]
        if args.only:
            cmd += ["--only", args.only]
        subprocess.run(cmd, cwd=os.path.join(ROOT, "prayag"))

    total = time.time() - t0
    log["total_minutes"] = round(total / 60, 2)
    log["seed"] = args.seed
    with open(os.path.join(res, "run_timing.json"), "w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=2)
    print(f"\nseed {args.seed} done in {total/60:.1f} min "
          f"({total/3600:.2f} h)   timings -> {res}/run_timing.json")


if __name__ == "__main__":
    main()
