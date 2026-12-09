"""T21: a case quote shown where it sits in the official act text (its article, the quote highlighted), so a
reviewer can judge it without opening EUR-Lex.

The official texts are evaluation/gold/source/<CELEX>.txt (one line per paragraph, "Article N" / "ANNEX" on a
line of their own). Every T16 case comes from an act with such a text (P2 drops the others).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

_HEADING = re.compile(r"^(Article\s+\d+[a-z]?|ANNEX(?:\s+[IVXLC]+)?|HAS ADOPTED[^\n]*)\s*$", re.M)
_WORD = re.compile(r"\w+", re.U)


@dataclass
class Context:
    heading: str            # "Article 2", "ANNEX I", "Preamble"
    before: str             # text of the block before the quote
    match: str              # the quote as it stands in the act text
    after: str
    found: bool             # False: the quote was not located (block shown without highlight)


@lru_cache(maxsize=64)
def _text(path: str) -> tuple[str, tuple[tuple[str, int, int, int], ...]]:
    """The raw text and its blocks as (heading, heading start, body start, end) offsets."""
    raw = Path(path).read_text(encoding="utf-8")
    heads = list(_HEADING.finditer(raw))
    blocks = [("Preamble", 0, 0, heads[0].start() if heads else len(raw))]
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(raw)
        blocks.append((h.group(1).strip(), h.start(), h.end(), end))
    return raw, tuple(blocks)


def _pattern(quote: str) -> re.Pattern | None:
    """The quote's words in order, anything non-word between them (spacing, quotes, dashes differ)."""
    words = _WORD.findall(quote or "")
    if len(words) < 3:
        return None
    return re.compile(r"\W+".join(re.escape(w) for w in words), re.I | re.U)


def article_context(source_dir: str | Path, celex: str, quote: str, window: int = 250) -> Context | None:
    """The block (article, annex, preamble) holding the quote, cut to ``window`` characters on each side.

    None when the act has no official text here or the quote is found nowhere in it."""
    p = Path(source_dir) / f"{celex}.txt"
    if not p.exists():
        return None
    pat = _pattern(quote)
    if pat is None:
        return None
    raw, blocks = _text(str(p))
    m = pat.search(raw)                       # the whole text: some quotes start with the article heading
    if m is None:
        return None
    heading, _, body, end = next(b for b in reversed(blocks) if b[1] <= m.start())
    before = raw[body: m.start()] if m.start() > body else ""
    after = raw[m.end(): max(end, m.end())]
    if len(before) > window:
        before = "… " + before[-window:].split(" ", 1)[-1]
    if len(after) > window:
        after = after[:window].rsplit(" ", 1)[0] + " …"
    return Context(heading, before.strip("\n"), m.group(0), after.strip("\n"), True)
