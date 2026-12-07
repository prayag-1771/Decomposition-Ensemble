"""Check the outputs before sending them back, then zip them.

Confirms each expected file exists, opens it, and checks the arrays are the
shape and type the training code downstream will expect. Catches a truncated or
half-written file now rather than after it has been posted.

    python verify_outputs.py
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
SERIES = ("SPX_High", "SPX_Low", "SSEC_High", "SSEC_Low")
WINDOW = 30


def check_boundary(tag, report):
    npz = os.path.join(OUT, f"boundary_{tag}.npz")
    meta = os.path.join(OUT, f"boundary_{tag}_meta.json")
    if not os.path.exists(npz):
        report.append(("MISSING", f"boundary_{tag}.npz", "job 1 not done for this series"))
        return
    if not os.path.exists(meta):
        report.append(("MISSING", f"boundary_{tag}_meta.json", "metadata absent"))
        return
    try:
        with open(meta, encoding="utf-8") as fh:
            m = json.load(fh)
        with np.load(npz) as z:
            C = int(z["n_components"][0])
            idx = z["train_index"]
            tgt = z["target_train"]
            xs = [z[f"X_train_{c}"] for c in range(C)]
            ys = [z[f"y_train_{c}"] for c in range(C)]
    except Exception as exc:
        report.append(("CORRUPT", f"boundary_{tag}.npz",
                       f"{type(exc).__name__}: {exc}"))
        return

    problems = []
    n = len(idx)
    if n < 100:
        problems.append(f"only {n} training dates")
    if len(tgt) != n:
        problems.append(f"target_train has {len(tgt)} rows, train_index has {n}")
    for c, (x, y) in enumerate(zip(xs, ys)):
        if x.shape != (n, WINDOW, 1):
            problems.append(f"X_train_{c} is {x.shape}, expected ({n}, {WINDOW}, 1)")
            break
        if y.shape != (n,):
            problems.append(f"y_train_{c} is {y.shape}, expected ({n},)")
            break
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            problems.append(f"component {c} contains non-finite values")
            break
    if m.get("n_components") != C:
        problems.append("component count disagrees between npz and metadata")

    if problems:
        report.append(("BAD", f"boundary_{tag}", "; ".join(problems)))
    else:
        report.append(("ok", f"boundary_{tag}",
                       f"{n} dates, {C} components, K={m.get('K')}, "
                       f"alpha={m.get('alpha')}, {m.get('seconds')} s"))


def check_pso(tag, report):
    path = os.path.join(OUT, f"pso_wide_{tag}.json")
    if not os.path.exists(path):
        report.append(("absent", f"pso_wide_{tag}.json", "job 2 not done (optional)"))
        return
    try:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        sel = d["wide_selection"]
        corner = d["selection_at_corner"]
        report.append(("ok", f"pso_wide_{tag}.json",
                       f"K={sel['K']}, alpha={sel['alpha']}, "
                       f"{'at a corner' if corner else 'interior'}"))
    except Exception as exc:
        report.append(("CORRUPT", f"pso_wide_{tag}.json", str(exc)[:100]))


def main():
    if not os.path.isdir(OUT):
        sys.exit("no out/ folder; nothing has been produced yet")

    report = []
    for tag in SERIES:
        check_boundary(tag, report)
    for tag in SERIES:
        check_pso(tag, report)

    for name in ("notes.txt", "environment.txt"):
        p = os.path.join(OUT, name)
        report.append(("ok", name, f"{os.path.getsize(p)} bytes")
                      if os.path.exists(p)
                      else ("absent", name, "please add it"))

    width = max(len(r[1]) for r in report)
    lines = ["Verification report", "=" * 66]
    for status, name, detail in report:
        lines.append(f"{status:>8}  {name:<{width}}  {detail}")

    hard = [r for r in report if r[0] in ("MISSING", "CORRUPT", "BAD")]
    lines.append("")
    lines.append(f"{len(hard)} problem(s)" if hard else "No problems found.")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "VERIFICATION.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")

    if hard:
        print("\nNot zipping while the items above are unresolved. Re-run the "
              "job for any series marked MISSING, BAD or CORRUPT.")
        return 1

    stamp = dt.date.today().isoformat()
    name = f"veer_results_{stamp}.zip"
    with zipfile.ZipFile(os.path.join(HERE, name), "w",
                         zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(OUT):
            for fn in files:
                full = os.path.join(root, fn)
                zf.write(full, os.path.relpath(full, HERE))
    mb = os.path.getsize(os.path.join(HERE, name)) / 1e6
    print(f"\nwrote {name} ({mb:.1f} MB) -- send this file")
    return 0


if __name__ == "__main__":
    sys.exit(main())
