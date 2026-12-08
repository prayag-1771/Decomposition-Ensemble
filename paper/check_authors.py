"""Compare the author list of each added reference with the publisher record.

OpenAlex sometimes carries an initial where the publisher prints the full
given name, so each entry is checked against Crossref, whose author records
come from the publisher's own deposit.

Usage: python check_authors.py refs.bib
"""
import json
import re
import sys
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


def ours(path, key):
    text = open(path, encoding="utf-8").read()
    mo = re.search(r"@[A-Za-z]+\{" + re.escape(key) + r",(.*?)\n\}", text, re.S)
    if not mo:
        return []
    am = re.search(r"author\s*=\s*\{(.*?)\}\s*,\s*\n", mo.group(1), re.S)
    if not am:
        return []
    raw = re.sub(r"\s+", " ", am.group(1))
    return [a.strip() for a in raw.split(" and ")]


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=60) as fh:
        return json.load(fh)


def strip_tex(s):
    s = re.sub(r"\\[`'\"^~=.]", "", s)
    s = re.sub(r"[{}\\]", "", s)
    return hyphens(re.sub(r"\s+", " ", s).strip())


def hyphens(s):
    """Publishers deposit several kinds of hyphen; they are all one hyphen."""
    for c in "\u2010\u2011\u2012\u2013\u2014\u2212":
        s = s.replace(c, "-")
    return s


def main():
    bad = 0
    for key, doi in DOI.items():
        mine = ours(sys.argv[1], key)
        try:
            msg = get("https://api.crossref.org/works/"
                      + urllib.parse.quote(doi))["message"]
        except Exception as e:
            print("%-20s lookup failed: %s" % (key, e))
            continue
        theirs = [("%s %s" % (a.get("given", ""), a.get("family", ""))).strip()
                  for a in msg.get("author", [])]
        a = [strip_tex(x).lower() for x in mine]
        b = [hyphens(re.sub(r"\s+", " ", x).strip()).lower() for x in theirs]
        if a == b:
            print("%-20s OK   %d authors" % (key, len(a)))
            continue
        bad += 1
        print("%-20s DIFFERS" % key)
        for i in range(max(len(a), len(b))):
            x = mine[i] if i < len(mine) else "(missing)"
            y = theirs[i] if i < len(theirs) else "(missing)"
            flag = "   " if (i < len(a) and i < len(b) and a[i] == b[i]) \
                else ">> "
            print("   %s ours: %-34s publisher: %s" % (flag, x, y))
    print()
    print("entries whose authors differ: %d" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
