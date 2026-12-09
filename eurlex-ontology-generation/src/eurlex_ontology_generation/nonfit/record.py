"""The non-fit record: one case, anchored to a verbatim quote of the chunk text."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

# Closed gap categories (decided 2026-11-28) plus a bucket for the rest.
CATEGORIES = ("exception", "nested_condition", "sanction", "amendment", "validity", "other")

# Sentence ends in EU act text: full stop, semicolon or colon before a new
# sentence, point or paragraph ("(a)", "2.", capital letter).
_SENT_SPLIT = re.compile(r"(?<=[.;:])\s+(?=[(\dA-Z‘'\"“])")
# An article heading in the flattened chunk text: "Article 3" right after a
# sentence end or at the start, not a mention such as "referred to in Article 3".
_POINT_LABEL = re.compile(r"(?:\d{1,3}[a-z]?\.|\([a-z0-9ivx]{1,5}\))")
_ARTICLE = re.compile(r"(?:^|[.;:]\s+|\s{2,})Article\s+(\d+[a-z]?)\b")


@dataclass
class NonFitRecord:
    run: str
    CELEX: str
    chunk_id: str
    category: str
    detector: str
    quote: str = ""                  # verbatim sentence from the chunk ("" when none could be found)
    anchored: bool = False           # quote is a substring of the chunk text (normalised)
    article: str = ""                # best-effort article heading before the quote
    why: str = ""                    # one sentence: what did not fit
    text: str = ""                   # the model's own wording that triggered the detector, if any
    linked_rule_ids: list[str] = field(default_factory=list)
    suggested_term: str = ""         # existing ODRL / LegalRuleML / CDM / eo: term, or "new"; empty = none yet
    id: str = ""

    def __post_init__(self) -> None:
        if self.category not in CATEGORIES:
            raise ValueError(f"category {self.category!r} not in {CATEGORIES}")
        if not self.id:
            key = "|".join([self.run, self.chunk_id, self.detector, self.category, norm(self.quote), self.text])
            self.id = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def norm(s: str) -> str:
    """Normalisation used for anchoring and matching (same rules as the scorer's locate.norm)."""
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"[‘’'`´]", "'", s)
    s = re.sub(r"[“”\"]", '"', s)
    s = re.sub(r"[^a-z0-9%]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def sentences(text: str) -> list[tuple[int, str]]:
    """Split chunk text into (start offset, sentence) pairs."""
    out, pos, carry = [], 0, None
    for part in _SENT_SPLIT.split(text or ""):
        start = max(text.find(part, pos), 0)
        pos = start + len(part)
        s = part.strip()
        if not s:
            continue
        if _POINT_LABEL.fullmatch(s):          # "2." or "(a)" alone: keep it with the sentence it numbers
            carry = carry if carry is not None else start
            continue
        if carry is not None:
            s, start, carry = text[carry:pos].strip(), carry, None
        out.append((start, s))
    return out


def sentence_containing(text: str, needle: str, min_chars: int = 8) -> tuple[str, int]:
    """The sentence of ``text`` that contains ``needle`` (normalised); ("", -1) if none."""
    n = norm(needle)
    if len(n) < min_chars:
        return "", -1
    for start, s in sentences(text):
        if n in norm(s):
            return s, start
    # needle spans a sentence boundary: fall back to its first half
    half = " ".join(n.split()[: max(4, len(n.split()) // 2)])
    if len(half) >= min_chars:
        for start, s in sentences(text):
            if half in norm(s):
                return s, start
    return "", -1


def is_anchored(quote: str, chunk_text: str) -> bool:
    q = norm(quote)
    return bool(q) and q in norm(chunk_text)


def article_at(text: str, pos: int) -> str:
    """Last article heading before offset ``pos`` in the chunk ("" if none in this chunk)."""
    if pos < 0:
        return ""
    last = ""
    for m in _ARTICLE.finditer(text[: pos + 1]):
        last = m.group(1)
    return f"Art. {last}" if last else ""


def write_jsonl(records: Iterable[NonFitRecord], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in records:
            fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[NonFitRecord]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(NonFitRecord(**json.loads(line)))
    return out
