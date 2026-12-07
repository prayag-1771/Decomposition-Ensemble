"""Boundary-matched training features.

Why this file exists
--------------------
The study compares two ways of decomposing a price series before forecasting
it:

  Protocol A, one-time   decompose the whole series once, then split into
                         train and test. Component values at a test date were
                         computed using later dates, so future information is
                         present in the inputs.

  Protocol B, walk-forward   training inputs come from decomposing the training
                         portion once; for every test date the history up to
                         the previous day is decomposed afresh, so no input
                         ever contains a value at or after the forecast date.

Protocol B is far less accurate than Protocol A, and the paper attributes the
gap to the removal of that future information.

A reviewer pointed out that two things differ between the protocols, not one.
Under Protocol B the *test* inputs end at the edge of a freshly decomposed
history, where the decomposition is least reliable, while the *training* inputs
were taken from the middle of a single decomposition, where it is well behaved.
So the gap could be caused by the removal of look-ahead, or by training and
test inputs simply being different in character, or by both in some unknown
proportion.

The measured amplitude of that edge effect is large: the highest-frequency
component is between 2.48 and 3.30 times more variable at the edge than in the
middle, depending on the series. So the concern is real and has to be answered
with an experiment rather than an argument.

This file builds the missing third case. Every training input is constructed
exactly the way a test input is: decompose the history up to the day before,
and take the final window. Training and test inputs then have the same
character, and the only remaining difference between this protocol and
Protocol A is whether the decomposition saw the future. Comparing the three
runs separates the two causes.

What it computes
----------------
For each training date t:

  input   the last WINDOW rows of a decomposition of series[:t], which covers
          days t-WINDOW .. t-1 and contains nothing from day t onward
  target  the component values at day t, read from the final row of the
          decomposition of series[:t+1]

One decomposition per day serves as the input window for day t and the target
for day t-1, so the sweep costs one decomposition per training date rather than
two.

K and alpha are searched once on the training portion and then held fixed, which
is what Protocol B does, so no hyperparameter is influenced by a later date.

Only the training side is produced here. The test side already exists in the
cached walk-forward files and is reused unchanged, which keeps the comparison
clean and halves the work.
"""
from __future__ import annotations

import time

import numpy as np

from decomp import decompose
from walkforward import WINDOW, _one_step


def reconcile(block, C):
    """Force a day's decomposition to C columns without changing its sum.

    A shorter history can yield a different number of intrinsic mode
    functions. The walk-forward protocol handles that by folding surplus low
    frequency columns into the residual and padding a shortfall with a zero
    column immediately before it, which leaves the sum of the components
    equal to the series. Dropping the day instead is the fault recorded in the
    implementation audit, so the same rule is applied here.
    """
    n = block.shape[1]
    if n == C:
        return block, False
    if n > C:
        head = block[:, :C - 1]
        residual = block[:, C - 1:].sum(axis=1, keepdims=True)
        return np.concatenate([head, residual], axis=1), True
    pad = np.zeros((block.shape[0], C - n), dtype=block.dtype)
    return np.concatenate([block[:, :n - 1], pad, block[:, n - 1:]],
                          axis=1), True


def protocol_boundary_matched(series, train_frac=0.8, num_realizations=20,
                              seed=0, progress_every=50, verbose=True):
    """Training features whose inputs end at a decomposition boundary.

    Returns a dict with the per-component training windows and targets, the
    fixed hyperparameters, and enough bookkeeping to line the result up against
    the cached walk-forward file for the same series.
    """
    series = np.asarray(series, dtype=float).ravel()
    n_full = len(series)
    train_end = WINDOW + int(train_frac * (n_full - WINDOW))

    # Same hyperparameter choice as Protocol B: searched on the training
    # portion alone, then frozen.
    sub_tr, K, alpha, diag = decompose(series[:train_end],
                                       num_realizations=num_realizations,
                                       seed=seed)
    C = int(sub_tr.shape[1])
    if verbose:
        print(f"    train_end={train_end}  components={C}  K={K}  alpha={alpha}",
              flush=True)

    # A decomposition of series[:t] must have at least WINDOW rows to yield a
    # window, so the first usable training date is 2*WINDOW. The sweep runs one
    # day past train_end so the last training date has a target.
    first = 2 * WINDOW
    days = list(range(first, train_end + 1))
    if not days:
        raise ValueError("series too short for a boundary-matched training set")

    blocks = {}
    skipped = []
    reconciled = []
    t0 = time.time()
    for i, t in enumerate(days):
        b = _one_step(series, t, WINDOW, num_realizations, K, alpha, seed)
        if b is None:
            # too short to yield a window at all; nothing to reconcile
            skipped.append(int(t))
        else:
            b, fixed = reconcile(b, C)
            if fixed:
                reconciled.append(int(t))
            blocks[t] = b
        if verbose and progress_every and (i + 1) % progress_every == 0:
            el = time.time() - t0
            per = el / (i + 1)
            left = (len(days) - i - 1) * per
            print(f"    {i + 1}/{len(days)} decompositions | {el:.0f} s elapsed "
                  f"| {per:.2f} s each | eta {left / 60:.1f} min", flush=True)
    elapsed = time.time() - t0

    X = [[] for _ in range(C)]
    y = [[] for _ in range(C)]
    kept = []
    for t in range(first, train_end):
        if t not in blocks or (t + 1) not in blocks:
            continue
        window = blocks[t]                  # days t-WINDOW .. t-1
        target = blocks[t + 1][-1, :]       # day t
        for c in range(C):
            X[c].append(window[:, c:c + 1])
            y[c].append(float(target[c]))
        kept.append(int(t))

    if not kept:
        raise ValueError("no training date produced a usable window")

    Xtr = [np.asarray(x, dtype=np.float32) for x in X]
    ytr = [np.asarray(v, dtype=np.float32) for v in y]

    if verbose:
        print(f"    kept {len(kept)} training dates, dropped {len(skipped)}, "
              f"{elapsed / 60:.1f} min", flush=True)

    return {
        "X_train": Xtr,
        "y_train": ytr,
        "target_train": series[np.asarray(kept, dtype=int)].astype(np.float64),
        "train_index": np.asarray(kept, dtype=np.int64),
        "skipped_index": np.asarray(skipped, dtype=np.int64),
        "reconciled_index": np.asarray(reconciled, dtype=np.int64),
        "n_components": np.asarray([C], dtype=np.int64),
        "K": K,
        "alpha": alpha,
        "diag": diag,
        "train_end": train_end,
        "n": n_full,
        "window": WINDOW,
        "num_realizations": num_realizations,
        "seed": seed,
        "n_decompositions": len(days),
        "seconds": elapsed,
    }


def save_boundary(out_dir, tag, d):
    """Write one series' training features, mirroring the cached file layout."""
    import json
    import os

    os.makedirs(out_dir, exist_ok=True)
    payload = {
        "target_train": d["target_train"],
        "train_index": d["train_index"],
        "skipped_index": d["skipped_index"],
        "reconciled_index": d["reconciled_index"],
        "n_components": d["n_components"],
    }
    for c, (x, v) in enumerate(zip(d["X_train"], d["y_train"])):
        payload[f"X_train_{c}"] = x
        payload[f"y_train_{c}"] = v

    npz = os.path.join(out_dir, f"boundary_{tag}.npz")
    # savez_compressed appends .npz unless the name already ends in it, so the
    # temporary name has to end in .npz or the rename below looks for a file
    # that was never written.
    tmp = npz + ".part.npz"
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, npz)

    meta = {
        "tag": tag,
        "protocol": "boundary_matched_training",
        "K": int(d["K"]),
        "alpha": float(d["alpha"]),
        "n_components": int(d["n_components"][0]),
        "train_end": int(d["train_end"]),
        "n": int(d["n"]),
        "window": int(d["window"]),
        "num_realizations": int(d["num_realizations"]),
        "seed": int(d["seed"]),
        "n_decompositions": int(d["n_decompositions"]),
        "n_train_dates": int(len(d["train_index"])),
        "n_skipped": int(len(d["skipped_index"])),
        "n_reconciled": int(len(d["reconciled_index"])),
        "seconds": round(float(d["seconds"]), 1),
    }
    with open(os.path.join(out_dir, f"boundary_{tag}_meta.json"), "w",
              encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return npz, meta
