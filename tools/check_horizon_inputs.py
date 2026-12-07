"""The horizon dataset must differ from the one-day dataset only in targets.

The paper states that the five-day experiment moves the target and leaves the
inputs untouched, which is what keeps the walk-forward protocol causal at the
longer horizon. That is a checkable claim, so it is checked here rather than
asserted: every input array must be byte-identical to the one-day array it
was built from, and every target must be that array shifted forward by h-1
days.

    python tools/check_horizon_inputs.py .
"""
import os, sys
import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))
H = 5
SER = ("SPX_High", "SPX_Low", "SSEC_High", "SSEC_Low")
bad = []
for proto in ("onetime", "walkforward"):
    for s in SER:
        a = np.load(os.path.join(ROOT, "data", f"{proto}_{s}.npz"))
        b = np.load(os.path.join(ROOT, "data", f"h{H}{proto}_{s}.npz"))
        C = sum(1 for k in a.files if k.startswith("Xte_"))
        n_te = len(b["test_index"])
        n_tr = len(b["ytr_0"])
        for c in range(C):
            for part, n in (("Xtr", n_tr), ("Xte", n_te)):
                x1, x2 = a[f"{part}_{c}"][:n], b[f"{part}_{c}"]
                if x1.shape != x2.shape or not np.array_equal(x1, x2):
                    bad.append(f"{proto}_{s} {part}_{c}")
        # targets must be the one-day targets shifted by h-1
        for part in ("ytr", "yte"):
            n = n_tr if part == "ytr" else n_te
            for c in range(C):
                want = a[f"{part}_{c}"][H - 1: H - 1 + n]
                if not np.array_equal(b[f"{part}_{c}"], want):
                    bad.append(f"{proto}_{s} {part}_{c} target shift")
        print(f"  {proto}_{s}: {C} components, {n_tr} train, {n_te} test  "
              f"inputs identical, targets shifted by {H - 1}")
print()
if bad:
    print(f"MISMATCH in {len(bad)} arrays, e.g. {bad[:4]}")
    sys.exit(1)
print(f"every input array of the {H}-day datasets is byte-identical to the "
      f"one-day array it was built from, truncated to the shorter length, and "
      f"every target is that array shifted forward by {H - 1} days")
