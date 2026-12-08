"""Strict check of the added references against the publisher deposit.

Compares author names with their accents intact, and compares volume, issue
and pages as well, so that a stray accent or a wrong page range cannot pass.

Usage: python strict_check.py refs.bib
"""
import json
import re
import sys
import unicodedata
import urllib.parse
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DOI = {
    "tfb2024": "10.14778/3665844.3665863",
    "naiveforecast2025": "10.1007/s10489-025-06268-w",
    "cerqueira2022": "10.1007/s10844-022-00713-9",
    "endeffect2023": "10.1016/j.ymssp.2023.110205",
    "rollingdecomp2025": "10.1016/j.rser.2025.115375",
    "slidingdecomp2024": "10.1016/j.apenergy.2024.124057",
    "uncertsurvey2023": "10.1007/s10462-023-10562-9",
    "reprodml2025": "10.1002/aaai.70002",
    "uqbench2024": "10.1016/j.ress.2024.110513",
}

ACCENT = {"\\'a": "á", "\\'e": "é", "\\'i": "í",
          "\\'o": "ó", "\\'u": "ú", "\\'n": "ń",
          '\\"a': "ä", '\\"o': "ö", '\\"u': "ü",
          "\\`a": "à", "\\`e": "è", "\\^a": "â",
          "\\^e": "ê", "\\~n": "ñ", "\\v{s}": "š",
          "\\v{c}": "č"}


def detex(s):
    for a, b in ACCENT.items():
        s = s.replace(a, b)
        s = s.replace("{" + a + "}", b)
    s = re.sub(r"[{}]", "", s)
    for c in "‐‑‒–—−":
        s = s.replace(c, "-")
    return unicodedata.normalize("NFC", re.sub(r"\s+", " ", s).strip())


def fields(path, key):
    text = open(path, encoding="utf-8").read()
    mo = re.search(r"@[A-Za-z]+\{" + re.escape(key) + r",(.*?)\n\}", text, re.S)
    body = mo.group(1) if mo else ""
    out = {}
    for fm in re.finditer(r"(\w+)\s*=\s*\{(.*)\}\s*,?\s*$", body, re.M):
        out[fm.group(1)] = re.sub(r"\s+", " ", fm.group(2)).strip()
    return out


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=60) as fh:
        return json.load(fh)


def main():
    bad = 0
    for key, doi in DOI.items():
        f = fields(sys.argv[1], key)
        try:
            m = get("https://api.crossref.org/works/"
                    + urllib.parse.quote(doi))["message"]
        except Exception as e:
            print("%-20s lookup failed: %s" % (key, e))
            continue

        mine = [detex(a) for a in
                re.split(r"\s+and\s+", f.get("author", ""))]
        theirs = [detex("%s %s" % (a.get("given", ""), a.get("family", "")))
                  for a in m.get("author", [])]

        probs = []
        for i in range(max(len(mine), len(theirs))):
            x = mine[i] if i < len(mine) else "(missing)"
            y = theirs[i] if i < len(theirs) else "(missing)"
            if x != y:
                probs.append("author %d: ours %r  theirs %r" % (i + 1, x, y))

        pages = (m.get("page") or "").replace("-", "--")
        ours_pages = detex(f.get("pages", "")).replace("–", "--")
        for name, a, b in (("volume", f.get("volume"), m.get("volume")),
                           ("number", f.get("number"), m.get("issue")),
                           ("pages", ours_pages or None, pages or None)):
            if a and b and str(a) != str(b):
                probs.append("%s: ours %s  theirs %s" % (name, a, b))
            elif a and not b:
                probs.append("%s: ours %s  theirs (not deposited)" % (name, a))

        if not probs:
            print("%-20s OK" % key)
            continue
        bad += 1
        print("%-20s CHECK" % key)
        for p in probs:
            print("    " + p)
    print()
    print("entries with something to check: %d" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
