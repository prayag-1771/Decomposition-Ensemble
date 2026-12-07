"""The response to reviewers as LaTeX, from the same data as the Word file.

make_response.py holds the text and reads every quantity from the result
files. This module imports it and typesets the same content, so the two
documents cannot drift apart. Run make_response.py for the .docx and this for
the .tex; neither reads the other's output.

    python make_response_tex.py
"""
from __future__ import annotations

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BS = chr(92)
NL = chr(10)
OUT = os.path.join(HERE, "Response_to_Reviewers_Access-2026-53924.tex")


def _load():
    """make_response.py builds its data at import; build() stays unrun."""
    spec = importlib.util.spec_from_file_location(
        "response_data", os.path.join(HERE, "make_response.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D = _load()

# LaTeX's own special characters, escaped before anything introduces a
# backslash of its own
SPECIAL = [(BS, BS + "textbackslash{}"),
           ("&", BS + "&"), ("%", BS + "%"), ("$", BS + "$"),
           ("#", BS + "#"), ("_", BS + "_"),
           ("{", BS + "{"), ("}", BS + "}"),
           ("~", BS + "textasciitilde{}"),
           ("^", BS + "textasciicircum{}")]

# then the characters the prose actually uses
UNICODE = [(chr(0x201c), "``"), (chr(0x201d), "''"),
           (chr(0x2018), "`"), (chr(0x2019), "'"),
           (chr(0x2014), "---"), (chr(0x2013), "--"),
           (chr(0x00d7), "$" + BS + "times$"),
           (chr(0x2212), "$-$"),
           (chr(0x03b1), "$" + BS + "alpha$"),
           (chr(0x03b2), "$" + BS + "beta$"),
           (chr(0x03c1), "$" + BS + "rho$"),
           (chr(0x00a0), " ")]

SUP = {chr(0x2070): "0", chr(0x00b9): "1", chr(0x00b2): "2", chr(0x00b3): "3",
       chr(0x2074): "4", chr(0x2075): "5", chr(0x2076): "6", chr(0x2077): "7",
       chr(0x2078): "8", chr(0x2079): "9", chr(0x207b): "-"}


def escape(text):
    """One paragraph of prose, safe to typeset."""
    for a, b in SPECIAL:
        text = text.replace(a, b)
    for a, b in UNICODE:
        text = text.replace(a, b)
    # superscript runs become one math group, so 10 to the minus 36 reads right
    out, i = [], 0
    while i < len(text):
        if text[i] in SUP:
            j = i
            while j < len(text) and text[j] in SUP:
                j += 1
            out.append("$^{" + "".join(SUP[c] for c in text[i:j]) + "}$")
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def unhandled(text):
    """Characters still outside ASCII after escaping, which need a mapping."""
    return {c for c in escape(text) if ord(c) > 126}


def main():
    L = []
    A = L.append
    A(BS + "documentclass[11pt,a4paper]{article}")
    A(BS + "usepackage[T1]{fontenc}")
    A(BS + "usepackage[utf8]{inputenc}")
    A(BS + "usepackage[margin=1in]{geometry}")
    A(BS + "usepackage{parskip}")
    A(BS + "usepackage{hyperref}")
    A(BS + "hypersetup{hidelinks}")
    A(BS + "begin{document}")
    A("")
    A(BS + "textbf{Original Manuscript ID: " + escape(D.MS_ID) + "}" + BS + BS)
    A(BS + "textbf{Original Article Title: ``" + escape(D.TITLE) + "''}")
    A("")
    A("To: IEEE Access Editor" + BS + BS)
    A("Re: Response to reviewers")
    A("")
    A("Dear Editor,")
    A("")
    for para in D.COVER:
        A(escape(para))
        A("")
    A("Best regards," + BS + BS)
    A(escape(D.SIGNATURE))
    A("")

    leftover = set()
    for rev, items in ((1, D.R1), (2, D.R2)):
        for num, text, resp, act in items:
            A(BS + "bigskip")
            A(BS + "noindent" + BS + "textbf{Reviewer" + BS + "#" + str(rev)
              + ", Concern " + BS + "# " + str(num) + ":}")
            A("")
            A(BS + "emph{" + escape(text) + "}")
            A("")
            A(BS + "noindent" + BS + "textbf{Author response:}")
            A("")
            for para in resp:
                if para:
                    A(escape(para))
                    A("")
                    leftover |= unhandled(para)
            A(BS + "noindent" + BS + "textbf{Author action:}")
            A("")
            for para in act:
                if para:
                    A(escape(para))
                    A("")
                    leftover |= unhandled(para)

    A(BS + "bigskip")
    A(BS + "noindent" + BS + "footnotesize" + BS + "emph{Note: References "
      "suggested by reviewers should only be added if it is relevant to the "
      "article and makes it more complete. Excessive cases of recommending "
      "non-relevant articles should be reported to ieeeaccesseic@ieee.org}")
    A("")
    A(BS + "end{document}")

    body = NL.join(L) + NL
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(body)

    print("wrote " + os.path.basename(OUT))
    print("concerns: %d from reviewer 1, %d from reviewer 2"
          % (len(D.R1), len(D.R2)))
    print("lines: %d   words: %d" % (len(L), len(body.split())))
    if leftover:
        print("characters with no mapping: "
              + " ".join("U+%04X" % ord(c) for c in sorted(leftover)))
    else:
        print("every character in the prose has a LaTeX mapping")
    if "[[" in body:
        print("WARNING: a placeholder marker survives")
    return 0


if __name__ == "__main__":
    sys.exit(main())
