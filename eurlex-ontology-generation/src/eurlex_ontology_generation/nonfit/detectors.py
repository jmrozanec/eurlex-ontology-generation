"""Deterministic non-fit detectors. No LLM calls, so they cost nothing, run on
any past or future output, and work the same for the pipeline and the agent.

Two families:
- **output detectors** read a chunk's final ontology and flag what the model
  squeezed into a catch-all: ``action = other``, a free-text ``condition``
  constraint carrying a gap cue, a ``legal_patterns`` entry, an ``amends``
  relation;
- **text detector** reads the chunk's source text and flags enacting-terms
  sentences with a gap cue (derogation, entry into force, "is replaced by",
  penalties ...), whether or not the model extracted anything for them.

Cue lists are generic EU drafting formulas (Joint Practical Guide style), not
tuned to the gold acts.
"""
from __future__ import annotations

import re
from typing import Iterable, Iterator

from .record import NonFitRecord, article_at, is_anchored, sentence_containing, sentences

# Order matters: the first category whose cue matches wins (amendment and
# validity formulas are the most specific, nested_condition the least).
CUES: dict[str, list[str]] = {
    "amendment": [
        r"\b(?:is|are) (?:hereby )?amended as follows\b", r"\bshall be amended as follows\b",
        r"\b(?:is|are|shall be) replaced by the following\b", r"\b(?:is|are) replaced by\b",
        r"\bthe following (?:point|points|paragraph|paragraphs|article|articles|subparagraph|sentence|annex|row|rows|entry|entries) (?:is|are) (?:inserted|added)\b",
        r"\b(?:is|are) (?:inserted|added|deleted)\b", r"\b(?:is|are|shall be) (?:hereby )?repealed\b",
        r"\b(?:is|are|shall be) amended\b",
        r"\bshall be read as references to\b",
    ],
    "validity": [
        r"\bshall enter into force\b", r"\bshall (?:apply|be applicable) (?:from|until|as from|with effect from)\b",
        r"\bshall apply\b[^.;]{0,60}\b(?:from|until)\b[^.;]{0,40}\b(?:19|20)\d\d\b",
        r"\bshall (?:expire|cease to (?:apply|have effect|be valid))\b", r"\bwith effect from\b",
        r"\b(?:valid|applicable) (?:until|from|for a period of)\b", r"\bshall remain (?:valid|in force|applicable)\b",
        r"\bshall take effect\b", r"\bdate of (?:its )?(?:entry into force|application)\b",
        r"\bby \d{1,2} [A-Z][a-z]+ (?:(?:19|20)\d\d|of each year)\b",
        r"\bno later than\b", r"\bat the latest\b", r"\btransitional period\b", r"\bshall continue to apply\b",
        r"\b(?:\d+|one|two|three|six|twelve|eighteen) (?:days?|weeks?|months?|years?) (?:after|from|following)\b",
        r"\buntil \d{1,2} [A-Z][a-z]+ (?:19|20)\d\d\b", r"\bduring the first (?:year|years|months?)\b",
    ],
    "sanction": [
        r"\bpenalt(?:y|ies)\b", r"\bsanctions? (?:applicable|for infringements?)\b",
        r"\beffective, proportionate and dissuasive\b", r"\b(?:administrative|criminal) (?:fines?|sanctions?)\b",
        r"\binfringements? of\b",
    ],
    "exception": [
        r"\bby way of derogation\b", r"\bderogat(?:e|es|ing|ion|ions)\b", r"\bnotwithstanding\b",
        r"\bwithout prejudice to\b", r"\bshall not apply\b", r"\bexempt(?:ed|ion|ions)?\b",
        r"\bexcept(?: for| where| in| that)?\b", r"\bunless\b", r"\bmay, however,\b", r"\bin exceptional cases\b",
        r"\bwith the exception of\b", r"\bwith the exception noted\b",
    ],
    "nested_condition": [],   # decided by _nested() below
}
_CUE_RX = {k: [re.compile(p, re.IGNORECASE) for p in v] for k, v in CUES.items()}
_CONDITION_MARKERS = re.compile(
    r"\b(?:where|if|provided that|on condition that|subject to|in so far as|insofar as|in the case of|"
    r"in the event of|when|as long as|only if|under the conditions|conditional on|"
    r"in accordance with the (?:conditions|requirements))\b", re.IGNORECASE)
_DEONTIC = re.compile(r"\b(?:shall|may|must)\b", re.IGNORECASE)
# How many condition markers make a sentence a nested-condition case. 2 = a
# condition inside a condition (strict reading); 1 = any conditional rule
# (gold's broader reading). Set by NESTED_MIN; measured both ways in P0.
NESTED_MIN = 2

# Words in a model-made action label or pattern name that point to a category.
_LABEL_CUES = [
    ("amendment", re.compile(r"amend|replac|insert|delet|repeal|substitut", re.I)),
    ("validity", re.compile(r"valid|in_?force|apply_from|applies_from|applicab|expir|effect_from|deadline|transpos", re.I)),
    ("sanction", re.compile(r"penalt|sanction|fine\b|infring", re.I)),
    ("exception", re.compile(r"exempt|derogat|exclud|not_apply|except|waiv|notwithstanding", re.I)),
]

PREAMBLE_END = re.compile(r"\bHA(?:S|VE) (?:ADOPTED|DECIDED)\b")


def classify_sentence(s: str) -> str | None:
    """Gap category of an enacting-terms sentence, or None if no cue fires."""
    for cat, rxs in _CUE_RX.items():
        if any(rx.search(s) for rx in rxs):
            return cat
    if _nested(s):
        return "nested_condition"
    return None


def _nested(s: str) -> bool:
    n = len(_CONDITION_MARKERS.findall(s))
    return n >= NESTED_MIN and (NESTED_MIN >= 2 or bool(_DEONTIC.search(s)))


def classify_label(text: str) -> str:
    for cat, rx in _LABEL_CUES:
        if rx.search(text or ""):
            return cat
    return classify_sentence((text or "").replace("_", " ")) or "other"


def _rules(onto: dict) -> Iterator[tuple[str, int, dict]]:
    rm = (onto or {}).get("rights_model") or {}
    for kind in ("permissions", "prohibitions", "duties", "obligations"):
        for i, r in enumerate(rm.get(kind) or []):
            if isinstance(r, dict):
                yield kind, i, r


def _anchor(chunk_text: str, *needles: str) -> tuple[str, int]:
    for n in needles:
        if n:
            q, pos = sentence_containing(chunk_text, n)
            if q:
                return q, pos
    return "", -1


def detect_output(onto: dict | None, chunk_text: str, *, run: str, celex: str, chunk_id: str) -> list[NonFitRecord]:
    """Flag catch-all use in one chunk's final ontology."""
    if not isinstance(onto, dict):
        return []
    out: list[NonFitRecord] = []

    def add(category, detector, why, text, needles, rule_ids=()):
        q, pos = _anchor(chunk_text, *needles)
        out.append(NonFitRecord(run=run, CELEX=celex, chunk_id=chunk_id, category=category, detector=detector,
                                quote=q, anchored=is_anchored(q, chunk_text), article=article_at(chunk_text, pos),
                                why=why, text=text, linked_rule_ids=list(rule_ids)))

    for kind, i, r in _rules(onto):
        if str(r.get("provision", "")) == "recital":
            continue
        rid = f"{chunk_id}#{kind}#{i}"
        obj, label = str(r.get("action_object", "") or ""), str(r.get("action_label", "") or "")
        if r.get("action") == "other":
            add(classify_label(label), "action_other",
                f"no canonical action fits '{label}'", label, [obj, label.replace("_", " ")], [rid])
        for c in r.get("constraints") or []:
            if not isinstance(c, dict) or c.get("left_operand") != "condition":
                continue
            val = str(c.get("right_operand", "") or "")
            q, _ = _anchor(chunk_text, val)
            cat = classify_sentence(val) or (classify_sentence(q) if q else None)
            if cat:
                add(cat, "condition_cue", f"{cat} written as a free-text condition", val, [val, obj], [rid])

    for p in onto.get("legal_patterns") or []:
        if not isinstance(p, dict):
            continue
        name, desc = str(p.get("pattern_name", "")), str(p.get("description", ""))
        cat = classify_label(f"{name} {desc}")
        add(cat, "legal_pattern", f"model named a pattern '{name}'", f"{name}: {desc}"[:400], [])

    for rel in onto.get("relationships") or []:
        if isinstance(rel, dict) and rel.get("relation") == "amends":
            txt = f"{rel.get('source', '')} amends {rel.get('target', '')}"
            add("amendment", "amends_relation", "amendment held only as an entity relation", txt,
                [str(rel.get("description", ""))])
    return out


def detect_text(chunk_text: str, *, run: str, celex: str, chunk_id: str, body_from: int = 0) -> list[NonFitRecord]:
    """Flag enacting-terms sentences (offset >= body_from) that carry a gap cue."""
    out = []
    for start, s in sentences(chunk_text):
        if start < body_from or len(s) < 25:
            continue
        cat = classify_sentence(s)
        if cat:
            out.append(NonFitRecord(run=run, CELEX=celex, chunk_id=chunk_id, category=cat, detector="text_cue",
                                    quote=s, anchored=True, article=article_at(chunk_text, start),
                                    why=f"{cat} formula in the act text", text=""))
    return out


def body_offsets(chunks: Iterable[tuple[str, str]]) -> dict[str, int]:
    """For an act's chunks in reading order, the offset where the enacting terms start
    (0 = whole chunk is body, len(text) = whole chunk is preamble)."""
    offsets, in_preamble = {}, True
    for cid, text in chunks:
        if not in_preamble:
            offsets[cid] = 0
            continue
        m = PREAMBLE_END.search(text)
        if m:
            offsets[cid], in_preamble = m.end(), False
        else:
            offsets[cid] = len(text)
    if in_preamble:                      # no adoption formula found: do not hide the whole act
        offsets = {cid: 0 for cid in offsets}
    return offsets
