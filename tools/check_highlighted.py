"""Prove the highlighted file says exactly what the manuscript says.

Strips the marker markup and the added preamble, then compares the word
streams. Any difference means the highlighting changed the paper, which it
must never do.
"""
import re
import sys

B = chr(92)
RB = B + B

# every line the generator injects carries this marker
ADDED = ("% highlighting setup", "usepackage{soul}",
         "usepackage{xcolor}", "sethlcolor{yellow}", "soulregister{")


def strip_markers(text):
    """Remove \\hl{...} wrappers and the \\mbox{} put around formulas."""
    out = text.replace(B + "protect" + B + "hl{", B + "hl{")
    # unwrap \hl{...} by scanning for the matching brace
    while True:
        i = out.find(B + "hl{")
        if i < 0:
            break
        j = i + len(B + "hl{")
        depth = 1
        while j < len(out) and depth:
            if out[j] == B:
                j += 2
                continue
            if out[j] == "{":
                depth += 1
            elif out[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        out = out[:i] + out[i + len(B + "hl{"):j] + out[j + 1:]
    # unwrap every \mbox the marking introduced, by brace matching, since it
    # may hold a formula, a citation, a cross-reference or an escaped sign
    while True:
        i = out.find(B + "mbox{")
        if i < 0:
            break
        j = i + len(B + "mbox{")
        depth = 1
        while j < len(out) and depth:
            if out[j] == B:
                j += 2
                continue
            if out[j] == "{":
                depth += 1
            elif out[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        out = out[:i] + out[i + len(B + "mbox{"):j] + out[j + 1:]
    return out


def words(text):
    lines = [l for l in text.split("\n")
             if not any(a in l for a in ADDED)]
    out = re.sub(r"\s+", " ", "\n".join(lines)).strip()
    # The highlighted file reads the bib whose new entries carry the marker.
    # It holds the same references; check_hl_bib.py proves that separately.
    out = out.replace(B + "bibliography{refs_hl}", B + "bibliography{refs}")
    return out.split(" ")


def main():
    plain = open(sys.argv[1], encoding="utf-8").read()
    hl = open(sys.argv[2], encoding="utf-8").read()

    a = words(plain)
    b = words(strip_markers(hl))

    print("manuscript words:  %d" % len(a))
    print("highlighted words: %d (after stripping the markup)" % len(b))

    if a == b:
        print("IDENTICAL: the highlighted file changes nothing but the marking")
        return 0

    print("DIFFERENCES FOUND:")
    import difflib
    n = 0
    for line in difflib.unified_diff(a, b, lineterm="", n=1):
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
            print("   " + line[:150])
            n += 1
            if n > 40:
                print("   ... more")
                break
    return 1


if __name__ == "__main__":
    sys.exit(main())
