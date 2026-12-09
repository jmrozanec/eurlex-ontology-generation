"""Acronym table from the official act texts (gold/source/*.txt): 'Long Form (ACR)' pairs, Schwartz-Hearst style.

The acronym must be 2-8 capitals, and its letters must occur in order in the preceding words, with the first
letter starting a word (e.g. 'central counterparty (CCP)', 'European Securities and Markets Authority (ESMA)').
"""
import glob
import re
from functools import lru_cache

from paths import SOURCE as SRC

SKIP = {"EU", "EC", "EEC", "EAEC", "CN", "HS"}   # legal-act series and nomenclature codes, not actors
SMALL = {"and", "of", "for", "on", "the", "in", "to", "at", "de", "des", "du"}


def _long_form(words, acr):
    """Shortest tail of `words` whose letters contain `acr` in order, starting at a word start."""
    letters = acr.lower()
    n_max = min(len(letters) + 5, 2 * len(letters) + 2, len(words))
    for n in range(1, n_max + 1):
        cand = words[-n:]
        if cand[0].lower() in SMALL or not cand[0][0].isalpha() or cand[0][0].lower() != letters[0]:
            continue
        s = " ".join(cand).lower()
        i = 0
        for ch in letters:
            i = s.find(ch, i)
            if i < 0:
                break
            i += 1
        else:
            content = [w for w in cand if w.lower() not in SMALL]
            if len(content) <= len(letters) + 1:
                return " ".join(cand)
    return None


@lru_cache(maxsize=1)
def table() -> dict:
    out = {}
    for f in sorted(glob.glob(SRC + "/*.txt")):
        txt = open(f, encoding="utf-8").read()
        for m in re.finditer(r"([A-Za-z][\w\- ,]{2,120}?)\s*\((?:hereinafter[^)]{0,30}?)?[‘'\"“]?([A-Z]{2,8})s?[’'\"”]?\)", txt):
            acr = m.group(2)
            if acr in SKIP:
                continue
            words = re.findall(r"[A-Za-z][A-Za-z\-]*", m.group(1))
            lf = _long_form(words, acr)
            if lf:
                out.setdefault(acr, lf)
    # used in 32017R0582 but defined in Regulation (EU) No 648/2012 (EMIR) Art. 2(1), not in the act itself
    out.setdefault("CCP", "central counterparty")
    return out


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    for k, v in sorted(table().items()):
        print(f"{k}\t{v}")
