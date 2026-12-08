"""Compare every concern quoted in the response against the decision letter.

The response must quote each comment as the reviewer wrote it. Typesetting
differences are not differences of wording, so the quotation marks, dashes,
maths and escapes are put back to plain characters on both sides before the
two are compared word by word.

Usage: python check_comments.py RESPONSE.tex
"""
import difflib
import re
import sys

sys.path.insert(0, __file__.rsplit("\\", 1)[0])
from letter_comments import LETTER       # noqa: E402

B = chr(92)


def plain(text):
    """Strip typesetting so only the wording is left."""
    t = text
    t = t.replace(B + "(", "").replace(B + ")", "")
    t = t.replace("R$^{2}$", "R²").replace("R$^2$", "R²")
    t = re.sub(re.escape(B + "alpha") + r"\b", "α", t)
    t = re.sub(re.escape(B + "rho") + r"\b", "ρ", t)
    t = t.replace("``", '"').replace("''", '"')
    t = t.replace("“", '"').replace("”", '"')
    t = t.replace("‘", "'").replace("’", "'")
    t = t.replace("---", "—").replace("--", "–")
    t = t.replace("$", "")
    for c in "#%&_":
        t = t.replace(B + c, c)
    t = t.replace(B + ",", " ").replace("~", " ")
    t = re.sub(r"\s+", " ", t).strip()
    return t


def quoted(path):
    """Each concern the response quotes, by reviewer and number."""
    text = open(path, encoding="utf-8").read()
    out = {}
    pat = (re.escape(B + "noindent" + B + "textbf{Reviewer" + B + "#")
           + r"(\d+), Concern " + re.escape(B) + r"# (\d+):"
           + re.escape("}"))
    hits = list(re.finditer(pat, text))
    for n, mo in enumerate(hits):
        end = hits[n + 1].start() if n + 1 < len(hits) else len(text)
        block = text[mo.end():end]
        em = re.search(re.escape(B + "emph{"), block)
        if not em:
            continue
        i = em.end()
        depth, j = 1, i
        while j < len(block) and depth:
            if block[j] == B:
                j += 2
                continue
            if block[j] == "{":
                depth += 1
            elif block[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        out[(int(mo.group(1)), int(mo.group(2)))] = block[i:j]
    return out


def main():
    got = quoted(sys.argv[1])
    bad = 0
    print("letter comments: %d   quoted in the response: %d\n"
          % (len(LETTER), len(got)))

    for rev, num, want in LETTER:
        key = (rev, num)
        if key not in got:
            print("R%d-%d  MISSING from the response" % (rev, num))
            bad += 1
            continue
        a, b = plain(want), plain(got[key])
        if a == b:
            print("R%d-%d  exact  (%d words)" % (rev, num, len(a.split())))
            continue
        bad += 1
        print("R%d-%d  DIFFERS" % (rev, num))
        for line in difflib.unified_diff(a.split(), b.split(),
                                         lineterm="", n=2):
            if line.startswith(("+", "-")) and not line.startswith(("+++",
                                                                    "---")):
                print("        " + line)

    extra = [k for k in got if k not in [(r, n) for r, n, _ in LETTER]]
    if extra:
        print("\nquoted but not in the letter: %s" % sorted(extra))
        bad += 1
    print("\n%s" % ("ALL SEVENTEEN MATCH THE LETTER EXACTLY" if not bad
                    else "%d problem(s)" % bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
