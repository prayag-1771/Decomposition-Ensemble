"""Build refs_hl.bib: refs.bib with the newly added entries marked.

The highlighted manuscript needs the nine references added during revision to
stand out in the reference list as well as at the point of citation. The list
is built by BibTeX, so the marking has to go into the fields themselves. Only
title, journal and year are touched: the author field is parsed by BibTeX into
individual names, and wrapping it would change how the names are formatted.

Any escaped character inside a marked field is boxed, because soul reads the
contents of a marker one token at a time and cannot process commands.

Usage: python make_hl_bib.py <refs.bib> <refs_hl.bib>
"""
import re
import sys

B = chr(92)
NEW = ["tfb2024", "naiveforecast2025", "cerqueira2022", "endeffect2023",
       "rollingdecomp2025", "slidingdecomp2024", "uncertsurvey2023",
       "reprodml2025", "uqbench2024",
       # the four studies suggested by the second reviewer
       "uadaan2025", "mmllm2026", "r2g3net2026", "wearableeeg2027"]
FIELDS = ("title", "journal", "booktitle", "year")


def balanced(s):
    depth = 0
    i = 0
    while i < len(s):
        if s[i] == B:
            i += 2
            continue
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    return depth == 0


def mark(value):
    """Put a marker around a field value, innermost of any braces.

    The braces that protect a title from case changing stay outside the
    marker, so that soul is handed plain text and nothing else.
    """
    inner, depth = value, 0
    while (inner.startswith("{") and inner.endswith("}")
           and balanced(inner[1:-1])):
        inner = inner[1:-1]
        depth += 1
    # An inline formula goes in a box as well: soul reads a marker token by
    # token and cannot enter maths, so a superscript in a title must be boxed
    # exactly as an escaped character is.
    boxed = re.sub(r"\$[^$]*\$|" + B + B + r"[^A-Za-z]",
                   lambda m: B + "mbox{" + m.group(0) + "}", inner)
    return "{" * depth + B + "hl{" + boxed + "}" + "}" * depth


def main():
    text = open(sys.argv[1], encoding="utf-8").read()
    out, done = [], {}
    key = None
    for line in text.split("\n"):
        mo = re.match(r"\s*@[A-Za-z]+\{([^,]+),", line)
        if mo:
            key = mo.group(1).strip()
        if key in NEW:
            mo = re.match(r"(\s*(%s)\s*=\s*)(.+?)(,?)\s*$"
                          % "|".join(FIELDS), line)
            if mo:
                line = mo.group(1) + mark(mo.group(3)) + mo.group(4)
                done.setdefault(key, []).append(mo.group(2))
        out.append(line)

    open(sys.argv[2], "w", encoding="utf-8", newline="\n").write("\n".join(out))

    for k in NEW:
        print("  %-20s %s" % (k, ", ".join(done.get(k, ["NOTHING MARKED"]))))
    missing = [k for k in NEW if k not in done]
    print("\nentries marked: %d of %d" % (len(done), len(NEW)))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
