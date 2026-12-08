"""Prove refs_hl.bib carries the same bibliography data as refs.bib.

Removes the markers and the boxes they introduced and compares the two files
character for character. Any difference would mean the marking altered a
reference, which it must never do.

Usage: python check_hl_bib.py <refs.bib> <refs_hl.bib>
"""
import re
import sys

B = chr(92)


def unwrap(text, tag):
    """Remove every \\tag{...} wrapper, keeping its contents, by brace match."""
    out = text
    while True:
        i = out.find(tag)
        if i < 0:
            return out
        j = i + len(tag)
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
        out = out[:i] + out[i + len(tag):j] + out[j + 1:]


def main():
    plain = open(sys.argv[1], encoding="utf-8").read()
    hl = open(sys.argv[2], encoding="utf-8").read()

    n_hl = hl.count(B + "hl{")
    stripped = unwrap(unwrap(hl, B + "hl{"), B + "mbox{")
    # the case-protecting braces the marker was placed inside are restored by
    # the unwrap, so what remains must match the original exactly
    print("markers in refs_hl.bib: %d" % n_hl)
    print("entries: %d vs %d" % (plain.count("\n@"), hl.count("\n@")))

    if stripped.replace("\r\n", "\n") == plain.replace("\r\n", "\n"):
        print("IDENTICAL: the marking changes no reference data")
        return 0

    print("DIFFERENCES FOUND:")
    import difflib
    a = plain.replace("\r\n", "\n").split("\n")
    b = stripped.split("\n")
    for line in list(difflib.unified_diff(a, b, lineterm="", n=0))[:40]:
        print("   " + line[:160])
    return 1


if __name__ == "__main__":
    sys.exit(main())
