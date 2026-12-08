"""Audit the highlighting against the as-submitted version, both ways.

Stripping the markers from the highlighted file reproduces the manuscript
word for word, so every word of the manuscript can be tagged with whether it
sits inside a marker. Diffing the manuscript against the as-submitted version
then says which words are new. The two must agree:

  COVERAGE  every word that differs from the as-submitted version is marked
  PRECISION every marker contains at least one word that differs, so no
            untouched passage is marked

Usage: python audit_hl.py OLD.tex NEW.tex HIGHLIGHTED.tex
"""
import difflib
import re
import sys

B = chr(92)
# every line the generator injects carries this marker
ADDED = ("% highlighting setup", "usepackage{soul}",
         "usepackage{xcolor}", "sethlcolor{yellow}", "soulregister{")


def keep(text):
    """Drop the injected preamble and undo the bib file rename."""
    lines = [l for l in text.split("\n") if not any(a in l for a in ADDED)]
    out = "\n".join(lines)
    return out.replace(B + "bibliography{refs_hl}", B + "bibliography{refs}")


def words(text):
    return re.sub(r"\s+", " ", keep(text)).strip().split(" ")


def tagged_words(text):
    """Each word of the highlighted file with a flag: inside a marker or not.

    Removes the \\hl{} and \\mbox{} wrappers the marking introduced, keeping
    every other brace, so the word stream matches the manuscript exactly.
    """
    s = keep(text).replace(B + "protect" + B + "hl{", B + "hl{")
    out, stack, hl = [], [], 0
    i = 0
    while i < len(s):
        if s.startswith(B + "hl{", i):
            stack.append("hl")
            hl += 1
            i += 4
            continue
        if s.startswith(B + "mbox{", i):
            stack.append("box")
            i += 6
            continue
        if s[i] == B and i + 1 < len(s):
            out.append((s[i:i + 2], hl > 0))
            i += 2
            continue
        if s[i] == "{":
            stack.append("plain")
            out.append(("{", hl > 0))
            i += 1
            continue
        if s[i] == "}":
            kind = stack.pop() if stack else "plain"
            if kind == "hl":
                hl -= 1
            elif kind == "plain":
                out.append(("}", hl > 0))
            i += 1
            continue
        out.append((s[i], hl > 0))
        i += 1

    # regroup the tagged characters into words
    res, cur, flag = [], "", False
    for ch, f in out:
        if ch.strip() == "" and len(ch) == 1:
            if cur:
                res.append((cur, flag))
                cur, flag = "", False
            continue
        cur += ch
        flag = flag or f
    if cur:
        res.append((cur, flag))
    return res


def main():
    old = words(open(sys.argv[1], encoding="utf-8").read())
    new = words(open(sys.argv[2], encoding="utf-8").read())
    tag = tagged_words(open(sys.argv[3], encoding="utf-8").read())

    stream = [w for w, _ in tag]
    if stream != new:
        print("ALIGNMENT FAILED: cannot map the marking onto the manuscript")
        for line in list(difflib.unified_diff(new, stream, lineterm="",
                                              n=0))[:20]:
            print("   " + line[:140])
        return 2
    print("aligned: %d words, %d of them inside a marker"
          % (len(new), sum(1 for _, f in tag if f)))

    marked = [f for _, f in tag]
    changed = [False] * len(new)
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(
            None, old, new, autojunk=False).get_opcodes():
        if op in ("insert", "replace"):
            for j in range(j1, j2):
                changed[j] = True
    print("words that differ from the as-submitted version: %d"
          % sum(changed))

    # COVERAGE: a changed word that carries no marker
    miss = [j for j in range(len(new)) if changed[j] and not marked[j]]
    runs = []
    for j in miss:
        if runs and j == runs[-1][1] + 1:
            runs[-1][1] = j
        else:
            runs.append([j, j])
    print()
    print("CHANGED BUT NOT MARKED: %d runs, %d words" % (len(runs), len(miss)))
    for a, b in runs:
        print("   [%d] %s" % (a, " ".join(new[a:b + 1])[:150]))

    # PRECISION: a marker holding nothing that differs
    spans, inside = [], None
    for j, f in enumerate(marked):
        if f and inside is None:
            inside = j
        elif not f and inside is not None:
            spans.append((inside, j - 1))
            inside = None
    if inside is not None:
        spans.append((inside, len(marked) - 1))
    stale = [(a, b) for a, b in spans if not any(changed[a:b + 1])]
    print()
    print("MARKED SPANS: %d" % len(spans))
    print("MARKED BUT UNCHANGED: %d" % len(stale))
    for a, b in stale:
        print("   [%d] %s" % (a, " ".join(new[a:b + 1])[:150]))

    return 1 if (runs or stale) else 0


if __name__ == "__main__":
    sys.exit(main())
