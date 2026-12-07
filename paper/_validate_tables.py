"""Structural check on the generated tables: column counts and balance.

Ampersands are split on only where they are not escaped, because a series
label contains an escaped ampersand and would otherwise look like a column.
"""
import glob
import re

BS = chr(92)
CELL = re.compile("(?<!" + BS + BS + ")&")
TERM = BS + BS

bad = 0
for f in sorted(glob.glob("tab_*.tex")):
    txt = open(f, encoding="utf-8").read()
    head = [l for l in txt.split("\n") if l.startswith(BS + "begin{tabular}")]
    if not head:
        print("BAD  " + f + ": no tabular line")
        bad += 1
        continue
    spec = head[0].split("{", 2)[2].rstrip("}").replace("@{}", "")
    spec = re.sub("[{][^{}]*[}]", "", spec)
    ncol = sum(1 for ch in spec if ch in "lcrpLRC")
    rows = [l for l in txt.split("\n")
            if l.rstrip().endswith(TERM) and "rule" not in l]
    widths = sorted({len(CELL.split(r.rstrip()[:-2])) for r in rows})
    ok = widths == [ncol]
    print(("ok   " if ok else "BAD  ")
          + f"{f:<24} spec={ncol} rows={widths} n={len(rows)}")
    if not ok:
        bad += 1
    for env in ("table*", "table", "tabular"):
        o = txt.count(BS + "begin{" + env + "}")
        c = txt.count(BS + "end{" + env + "}")
        if o != c:
            print(f"     unbalanced {env}: {o} begin, {c} end")
            bad += 1
print(f"\n{bad} problem(s)" if bad else "\nall tables structurally consistent")
