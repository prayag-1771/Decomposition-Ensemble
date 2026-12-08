"""Build a highlighted copy of the manuscript.

Every sentence of prose that is not present in the as-submitted version is
wrapped in a yellow marker. Nothing else is added: no change bars, no
coloured text, no margin notes, no struck-out deletions.

Highlighting is applied only where it is safe to compile:

  * prose paragraphs in the body, sentence by sentence
  * the text inside a caption, when that caption is new or reworded

and never inside the preamble, a tabular body, a section heading, an
equation, or the author block, where a marker either cannot break across
lines or would damage the structure it sits in.

    python highlight.py OLD.tex NEW.tex OUT.tex
"""
import re
import sys

B = chr(92)

# Commands that must survive inside a marker. soul treats a registered
# command as one unbreakable box, which is what we want for a citation or a
# cross-reference.
# Everything soul cannot read is put in an \mbox, which is the protection
# soul documents for exactly this: "an \mbox also lets soul see the contents
# as one" unit, and "\mbox and \hbox protect material". It needs no
# registration, and registering it would instead class it with the font
# commands. Nothing is registered: \ref and \cite are robust and reach soul
# as \protect\ref, which registration cannot rescue, so they are boxed too.
# Marking 26,000 characters with soul is slow, because soul reads them one
# token at a time in TeX macros, and a free compile service can time out on
# it. Under LuaLaTeX the same marking is done by lua-ul at the node level,
# which costs almost nothing. The file therefore sets itself up for whichever
# engine compiles it: nothing else in the document changes, and the marked
# text is identical either way.
TAG = "  % highlighting setup"
PREAMBLE_ADD = [l + TAG for l in [
    B + "usepackage{xcolor}",
    B + "usepackage{iftex}",
    B + "ifLuaTeX",
    "  " + B + "usepackage{luacolor}",
    "  " + B + "usepackage{lua-ul}",
    "  " + B + "newcommand{" + B + "hl}[1]{" + B + "highLight[yellow]{#1}}",
    B + "else",
    "  " + B + "usepackage{soul}",
    "  " + B + "sethlcolor{yellow}",
    B + "fi",
]]

# What has to go in a box: inline formulas, commands with or without
# arguments, brace groups and escaped characters. A tie immediately before
# one joins it in the box, since a tie binds to what follows it anyway.
TOKEN = re.compile(
    r"(~?(?:\$[^$]*\$"
    r"|" + B + B + r"[A-Za-z@]+(?:\s*\{(?:[^{}]|\{[^{}]*\})*\})*"
    r"|" + B + B + r"[^A-Za-z]"
    r"|\{(?:[^{}]|\{[^{}]*\})*\})"
    r"|~)")

# A line that opens or closes material we must not touch.
OPEN_SKIP = re.compile(
    B + B + r"begin\{(tabular|tabularx|array|equation|align|eqnarray|"
    r"keywords|IEEEkeywords|IEEEbiography|IEEEbiographynophoto|"
    r"thebibliography)")
CLOSE_SKIP = re.compile(
    B + B + r"end\{(tabular|tabularx|array|equation|align|eqnarray|"
    r"keywords|IEEEkeywords|IEEEbiography|IEEEbiographynophoto|"
    r"thebibliography)")

# A line that is structure rather than prose.
STRUCTURE = re.compile(
    B + B + r"(documentclass|usepackage|begin|end|section|subsection|"
    r"subsubsection|title|author|address|markboth|maketitle|label|"
    r"bibliography|bibliographystyle|Figure|includegraphics|hline|"
    r"toprule|midrule|bottomrule|centering|caption|multicolumn|"
    r"IEEEpeerreviewmaketitle|EOD|History|doi|corresp|tfootnote|"
    r"received|item|footnotesize|small|normalsize|clearpage|newpage|"
    r"setcounter|renewcommand|newcommand|def|sethlcolor|soulregister|"
    r"titlepgskip|newcolumntype|headeretal|vspace|hspace|noindent)")

ABBREV = ("Fig", "Eq", "Tab", "Sec", "No", "vs", "cf", "e.g", "i.e", "et al",
          "Dr", "Prof", "Mr", "Ms", "approx", "Ref", "App")


def normalise(text):
    """Comparable form of a sentence: whitespace and case folded away."""
    t = re.sub(r"\s+", " ", text).strip().lower()
    t = re.sub(r"[{}$~]", "", t)
    return t


def split_sentences(text):
    """Prose into sentences, without breaking a decimal or an abbreviation."""
    out, start = [], 0
    for mo in re.finditer(r"[.!?](?:\))?\s+", text):
        head = text[:mo.start()]
        # a decimal point, or a known abbreviation, is not a sentence end
        if re.search(r"\d$", head):
            continue
        if any(head.endswith(a) for a in ABBREV):
            continue
        # a single capital before the stop is an initial
        if re.search(r"(?:^|[\s(])[A-Z]$", head):
            continue
        out.append(text[start:mo.end()])
        start = mo.end()
    if text[start:].strip():
        out.append(text[start:])
    return out


def balanced(s):
    """True when braces and inline math pair up inside the span."""
    depth = 0
    i = 0
    while i < len(s):
        c = s[i]
        if c == B and i + 1 < len(s):
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    if depth != 0:
        return False
    # display math cannot sit inside a marker at all
    if s.count("$$"):
        return False
    # inline math must be paired, ignoring an escaped dollar sign
    dollars = len(re.findall(r"(?<!" + B + B + r")" + re.escape("$"), s))
    return dollars % 2 == 0


def mark(span, protect=False):
    """Mark the plain text of a span, leaving every command outside.

    soul reads what is inside a marker token by token, and a robust command
    such as \\ref or \\cite arrives as \\protect\\ref, which it cannot
    resolve. So the span is cut at every command, formula, brace group and
    escaped character, and only the runs of ordinary text are marked. A
    citation or a cross-reference then sits in a one-character gap in the
    marking, which is what a pen does when it skips a word.

    A caption is written to an auxiliary file as well as typeset, and the
    marker is not robust under that write, so there it carries \\protect.
    """
    body = span.rstrip()
    tail = span[len(body):]
    if not body or not balanced(body):
        return span
    if re.search(B + B + r"(\\|par|newline|footnotemark)", body):
        return span

    lead = (B + "protect") if protect else ""
    inner = []
    for piece in TOKEN.split(body):
        if not piece:
            continue
        if TOKEN.fullmatch(piece):
            inner.append(B + "mbox{" + piece + "}")
        else:
            inner.append(piece)

    return lead + B + "hl{" + "".join(inner) + "}" + tail


class Doc:
    """The body prose of a manuscript, as a set of sentences."""

    def __init__(self, text):
        self.sentences = set()
        self.captions = set()
        self.headings = set()
        for para in self.paragraphs(text):
            para, _ = split_labels(para)
            for s in split_sentences(para):
                n = normalise(s)
                if n:
                    self.sentences.add(n)

        # A caption and a heading are held apart from the body prose, because
        # each is compared against its own kind. Collecting them matters as
        # much as collecting the prose: anything missing from these sets
        # would look new and be marked although it never changed.
        body = text.split(B + "begin{document}", 1)[-1]
        for line in body.split("\n"):
            span = caption_text(line)
            if span:
                a, b = span
                inner, _ = split_labels(line[a:b])
                for s in split_sentences(inner):
                    n = normalise(s)
                    if n:
                        self.captions.add(n)
            title = heading_text(line)
            if title is not None:
                a, b = title
                inner, _ = split_labels(line[a:b])
                n = normalise(inner)
                if n:
                    self.headings.add(n)

    @staticmethod
    def paragraphs(text):
        body = text.split(B + "begin{document}", 1)[-1]
        skip = 0
        buf = []
        for line in body.split("\n"):
            if OPEN_SKIP.search(line):
                skip += 1
            # The text of a list item is prose; only the \item token itself is
            # structure. Taking it off here keeps the item's own words in the
            # comparison, so an unchanged item is not later mistaken for new.
            line = re.sub(r"^\s*" + B + B + r"item\b", "", line)
            if skip == 0 and not STRUCTURE.match(line.strip()) and line.strip():
                buf.append(line)
            else:
                if buf:
                    yield " ".join(buf)
                    buf = []
            if CLOSE_SKIP.search(line):
                skip = max(0, skip - 1)
        if buf:
            yield " ".join(buf)


def add_preamble(lines):
    """Load the marker just before the document begins."""
    for i, line in enumerate(lines):
        if line.strip().startswith(B + "begin{document}"):
            return lines[:i] + PREAMBLE_ADD + [""] + lines[i:]
    raise SystemExit("no " + B + "begin{document} found")


def brace_delta(line):
    """Net change in brace depth, ignoring escaped braces."""
    d, i = 0, 0
    while i < len(line):
        if line[i] == B:
            i += 2
            continue
        if line[i] == "{":
            d += 1
        elif line[i] == "}":
            d -= 1
        i += 1
    return d


def split_labels(text):
    """Separate any \\label{...} so it is never placed inside a marker."""
    labels = []

    def take(mo):
        labels.append(mo.group(0))
        return ""

    body = re.sub(B + B + r"label\{[^}]*\}", take, text)
    return body, "".join(labels)


def brace_span(line, mo):
    """Where the braced argument that starts at mo ends, if it ends here."""
    depth, i = 1, mo.end()
    while i < len(line) and depth:
        if line[i] == B:
            i += 2
            continue
        if line[i] == "{":
            depth += 1
        elif line[i] == "}":
            depth -= 1
        i += 1
    if depth:
        return None
    return mo.end(), i - 1


def heading_text(line):
    """The title inside a section heading on one line, if complete there."""
    mo = re.match(r"\s*" + B + B + r"(?:sub)*section\*?\{", line)
    if not mo:
        return None
    return brace_span(line, mo)


def caption_text(line):
    """The prose inside a caption on one line, if it is complete there."""
    mo = re.search(B + B + r"caption\{", line)
    if not mo:
        return None
    depth, i = 1, mo.end()
    while i < len(line) and depth:
        if line[i] == B:
            i += 2
            continue
        if line[i] == "{":
            depth += 1
        elif line[i] == "}":
            depth -= 1
        i += 1
    if depth:
        return None
    return mo.end(), i - 1


def main():
    old_path, new_path, out_path = sys.argv[1:4]
    old = Doc(open(old_path, encoding="utf-8").read())
    new_raw = open(new_path, encoding="utf-8").read()
    lines = new_raw.split("\n")

    marked_sentences = 0
    marked_captions = 0
    marked_headings = 0
    out = []
    skip = 0
    carry = 0
    in_bio = False
    buf = []

    def flush():
        """Emit the held prose paragraph, highlighting what is new."""
        nonlocal marked_sentences
        if not buf:
            return
        para = "\n".join(buf)
        joined = " ".join(l.strip() for l in buf)
        # A \label belongs to the structure, not the sentence, so it is held
        # out of the marking and put back at the end where it already sat.
        joined, held_labels = split_labels(joined)

        # A paragraph that is itself one brace group is the argument of a
        # macro, such as the caption of an IEEE Access \Figure. The braces
        # belong to the macro, so the marker has to go inside them: wrapping
        # the group would leave the macro with \hl in place of its argument.
        wrapper = False
        if (joined.startswith("{") and joined.endswith("}")
                and balanced(joined) and balanced(joined[1:-1])):
            wrapper = True
            joined = joined[1:-1]

        # Consecutive new sentences become one marker, so the result reads as
        # a single sweep of the pen rather than a row of separate bands. If a
        # whole run cannot be marked safely, each sentence is tried alone.
        sents = split_sentences(joined)
        pieces = []
        i = 0
        while i < len(sents):
            if normalise(sents[i]) in old.sentences:
                pieces.append(sents[i])
                i += 1
                continue
            j = i
            while j < len(sents) and normalise(sents[j]) not in old.sentences:
                j += 1
            run = "".join(sents[i:j])
            marked = mark(run, protect=wrapper)
            if marked != run:
                marked_sentences += j - i
                pieces.append(marked)
            else:
                for s in sents[i:j]:
                    one = mark(s, protect=wrapper)
                    if one != s:
                        marked_sentences += 1
                    pieces.append(one)
            i = j
        rebuilt = "".join(pieces)

        if wrapper:
            # back inside the macro's braces, with the label where it was
            rebuilt = "{" + rebuilt + held_labels + "}"
        elif held_labels:
            # before any closing brace that ends the paragraph, not after it
            tail = re.search(r"\}*\s*$", rebuilt)
            cut = tail.start() if tail else len(rebuilt)
            rebuilt = rebuilt[:cut] + held_labels + rebuilt[cut:]
        # keep the paragraph readable in the source: wrap near 78 columns
        line, width = [], 0
        wrapped = []
        for word in rebuilt.split(" "):
            if width + len(word) + 1 > 78 and line:
                wrapped.append(" ".join(line))
                line, width = [word], len(word)
            else:
                line.append(word)
                width += len(word) + 1
        if line:
            wrapped.append(" ".join(line))
        out.extend(wrapped if wrapped else [para])
        buf.clear()

    started = False
    for line in lines:
        stripped = line.strip()

        # The preamble and the title block are copied through untouched: the
        # marker is not defined in the preamble, and the title block holds the
        # running header and author apparatus, whose arguments sit on their
        # own lines and are not prose. Marking begins at the abstract.
        if not started:
            out.append(line)
            if stripped.startswith(B + "begin{abstract}"):
                started = True
            continue

        if re.search(B + B + r"begin\{IEEEbiography", line):
            in_bio = True
        if OPEN_SKIP.search(line):
            skip += 1

        # A structural command whose braces run on to the following lines
        # keeps those lines structural too, so a running header or a title
        # argument is never mistaken for prose.
        if carry:
            flush()
            out.append(line)
            carry += brace_delta(line)
            carry = max(0, carry)
            continue

        if skip or in_bio:
            flush()
            out.append(line)
        elif re.search(B + B + r"caption\{", line):
            flush()
            span = caption_text(line)
            if span:
                a, b = span
                inner, labels = split_labels(line[a:b])
                if normalise(inner) not in old.captions:
                    new_inner = []
                    hit = False
                    for s in split_sentences(inner):
                        if normalise(s) in old.captions:
                            new_inner.append(s)
                        else:
                            m = mark(s, protect=True)
                            hit = hit or m != s
                            new_inner.append(m)
                    if hit:
                        marked_captions += 1
                        # the label is put back outside the marker
                        line = (line[:a] + "".join(new_inner) + labels
                                + line[b:])
            out.append(line)
        elif heading_text(line) is not None:
            # A heading of a section added in revision is marked too, inside
            # its braces. The marker is protected because a heading is a
            # moving argument, written out and read back before it is set.
            flush()
            a, b = heading_text(line)
            inner, labels = split_labels(line[a:b])
            if normalise(inner) not in old.headings:
                m = mark(inner, protect=True)
                if m != inner:
                    marked_headings += 1
                    line = line[:a] + m + labels + line[b:]
            out.append(line)
            carry = max(0, brace_delta(line))
        elif re.match(r"\s*" + B + B + r"item\b", line):
            # The \item token stays where it is and the item's text is held
            # for the prose pass, so a marker never swallows the token and
            # never begins in the middle of the item's first sentence.
            flush()
            mo = re.match(r"(\s*" + B + B + r"item\b)(.*)$", line)
            out.append(mo.group(1))
            if mo.group(2).strip():
                buf.append(mo.group(2))
        elif not stripped or STRUCTURE.match(stripped):
            flush()
            out.append(line)
            if stripped:
                carry = max(0, brace_delta(line))
        else:
            buf.append(line)

        if CLOSE_SKIP.search(line):
            skip = max(0, skip - 1)
    flush()

    out = add_preamble(out)
    body = "\n".join(out)

    # The reference list is built by BibTeX, so the entries added during the
    # revision are marked in a separate bib file whose title, journal and year
    # fields carry the marker. Only the highlighted manuscript reads it; the
    # manuscript itself keeps the plain refs.bib, which has no \hl in it.
    body = body.replace(B + "bibliography{refs}", B + "bibliography{refs_hl}")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(body)

    print("wrote %s" % out_path)
    print("highlighted %d sentences of prose, %d captions and %d headings"
          % (marked_sentences, marked_captions, marked_headings))
    opened = body.count(B + "hl{")
    print("markers opened: %d" % opened)

    # A marker may span source lines, but never a blank line, because soul
    # cannot carry a marker across a paragraph break. So the unit to check is
    # the paragraph, not the line.
    problems = 0
    para, start = [], 1
    blocks = []
    for i, line in enumerate(body.split("\n"), 1):
        if line.strip():
            if not para:
                start = i
            para.append(line)
        else:
            if para:
                blocks.append((start, "\n".join(para)))
            para = []
    if para:
        blocks.append((start, "\n".join(para)))

    for start, block in blocks:
        if B + "hl{" not in block:
            continue
        if not balanced(block):
            print("  UNBALANCED paragraph at line %d" % start)
            problems += 1

    # and the whole file must balance
    if not balanced(body):
        print("  the file as a whole does not balance")
        problems += 1

    print("paragraphs carrying a marker: %d"
          % sum(1 for _, b in blocks if B + "hl{" in b))

    # The marking is only safe while a marker holds ordinary text. Anything
    # else in there is a command soul will try to resolve, so it is an error.
    plain = set(
        "abcdefghijklmnopqrstuvwxyz"
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "0123456789 ,.;:()[]'\"-/%?!\n")
    stray = {}
    i = 0
    tag = B + "hl{"
    while True:
        i = body.find(tag, i)
        if i < 0:
            break
        j = i + len(tag)
        depth = 1
        while j < len(body) and depth:
            if body[j] == B:
                j += 2
                continue
            if body[j] == "{":
                depth += 1
            elif body[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        # whatever sits in an \mbox is never read by soul, so remove those
        # first and inspect only what soul will actually see
        seen = body[i + len(tag):j]
        while True:
            k = seen.find(B + "mbox{")
            if k < 0:
                break
            m = k + len(B + "mbox{")
            d = 1
            while m < len(seen) and d:
                if seen[m] == B:
                    m += 2
                    continue
                if seen[m] == "{":
                    d += 1
                elif seen[m] == "}":
                    d -= 1
                    if d == 0:
                        break
                m += 1
            seen = seen[:k] + seen[m + 1:]
        for c in seen:
            if c not in plain:
                stray[c] = stray.get(c, 0) + 1
        i = j

    if stray:
        print("  markers contain characters that are not plain text:")
        for c, n in sorted(stray.items(), key=lambda kv: -kv[1]):
            print("    %r U+%04X x%d" % (c, ord(c), n))
        problems += 1
    else:
        print("markers hold ordinary text only")

    print("unbalanced: %d" % problems)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
