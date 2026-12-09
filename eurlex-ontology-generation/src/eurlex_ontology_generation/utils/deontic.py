"""Deontic sentences: where an article states a permission, prohibition or duty.

`modal_sentences(text)` returns the sentences of a chunk that contain a deontic
cue, with the rule kind the cue points to:

  prohibitions  shall not, may not, must not, is/are prohibited, is not permitted
  permissions   may, is/are entitled to, is/are allowed/authorised to, can
  duties        shall, must, is/are required/obliged to, has/have to

Cues are checked in that order (`shall not` is a prohibition, not a duty), after the
exceptions for a sentence that lifts an obligation or prohibition, which is a permission
(PR #5 fix 2; gold convention "lifted duty"): "shall not apply", "the prohibition ...
shall be suspended", "shall be carried out without any prior authorisation".
Sentences that only state formal provisions (entry into force, application
date, addressees, "shall be binding in its entirety", definitions "shall mean")
are skipped: they bind nobody to an action.

Used by the review check `modal_without_rule` (a rule the generator missed),
by the optional rules-only generation pass (ontology_generation) and by the
checks of a rule against its own sentence (utils/rule_checks.py, `modal_cues`).
A rule covers a sentence only if it is of a kind the sentence states: a duty
does not cover a "may" sentence.
"""
from __future__ import annotations

import re

from .provenance import full_sentence_spans, sentence_spans

class _LiftingShall:
    """The 'shall' of a sentence that lifts a prohibition or a requirement: a permission
    (gold convention "lifted duty", GOLD_GUIDE.md; the PR #5 guidance on rule-lifting
    provisions), not a duty:
      "The prohibition set out in Article 3a(1) shall be suspended until 7 July 2015"
      "any other transfer below EUR 400 000 shall be carried out without any prior authorisation"
    'shall be suspended / lifted / waived' counts only when the clause's subject names what
    is lifted (a prohibition, restriction, ban, obligation, requirement or restrictive
    measure): "the licence shall be suspended" stays a duty. Same interface as a compiled
    pattern (search, finditer), so every user of KIND_OF_CUE reads it unchanged."""

    _SUSPENDED = re.compile(r"\bshall(?=\s+be\s+(?:temporarily\s+)?(?:suspended|lifted|waived)\b)", re.I)
    _LIFTED = re.compile(r"\b(?:prohibitions?|restrictions?|bans?|obligations?|requirements?"
                         r"|restrictive\s+measures?)\b", re.I)
    _NO_AUTHORISATION = re.compile(
        r"\bshall(?=\s+be\s+(?:\w+\s+){1,2}?without\s+(?:any\s+)?(?:prior\s+|previous\s+)?"
        r"(?:authori[sz]ation|approval|permission)\b)", re.I)

    def finditer(self, s: str):
        hits = list(self._NO_AUTHORISATION.finditer(s))
        for m in self._SUSPENDED.finditer(s):
            clause = max(s.rfind(p, 0, m.start()) for p in ".;:") + 1
            if self._LIFTED.search(s, clause, m.start()):
                hits.append(m)
        return iter(sorted(hits, key=lambda m: m.start()))

    def search(self, s: str):
        return next(self.finditer(s), None)


KIND_OF_CUE = (
    # "X shall not apply (to Y)" lifts an obligation: a permission, the convention of the
    # PR #5 prompts (fix 2). Only "shall not" is the cue, so "apply" stays the verb.
    ("permissions", re.compile(r"\bshall\s+not(?=\s+apply\b)", re.I)),
    # "The prohibition ... shall be suspended", "... shall be carried out without any prior
    # authorisation": the same lifting, worded with a bare 'shall'.
    ("permissions", _LiftingShall()),
    ("prohibitions", re.compile(
        r"\b(?:shall|may|must|should)\s+not\b|\b(?:is|are)\s+(?:hereby\s+)?prohibited\b"
        r"|\bshall(?=\s+be\s+prohibited\b)"           # "It shall be prohibited to sell ..."
        r"|\b(?:is|are)\s+not\s+(?:permitted|allowed|authori[sz]ed)\b|\bno\s+\w+\s+shall\b", re.I)),
    ("permissions", re.compile(
        r"\bmay\b(?!\s+not)|\b(?:is|are)\s+(?:entitled|allowed|permitted|authori[sz]ed)\s+to\b"
        # "The Commission shall be empowered to amend ...", "... shall have the right to request",
        # "the applicant shall have access to": the holder is granted something (gold: permission)
        r"|\bshall(?=\s+be\s+(?:empowered|entitled|allowed|permitted|authori[sz]ed)\s+to\b)"
        r"|\bshall(?=\s+have\s+(?:the\s+)?(?:right|access)\s+to\b)", re.I)),
    ("duties", re.compile(
        r"\bshall\b|\bmust\b|\b(?:is|are)\s+(?:required|obliged|bound)\s+to\b|\b(?:has|have)\s+to\b",
        re.I)),
)

# Formal provisions: binding, but not an action of a party.
FORMAL = re.compile(
    r"shall\s+(?:enter\s+into\s+force|apply\b|"
    r"be\s+binding|expire|cease\s+to\s+apply|be\s+addressed\s+to|mean\b|be\s+repealed)"
    r"|\bis\s+addressed\s+to\b|\bare\s+addressed\s+to\b"
    r"|\bshall\s+be\s+deemed\b"
    r"|\bshall\s+be\s+applied\s+in\s+accordance\s+with\b"
    r"|\bmay\s+be\s+cited\s+as\b",
    re.I)
# Definitions: the whole sentence says what something is, not what a party does.
DEFINITIONAL = re.compile(r"\bwithin\s+the\s+meaning\s+of\b|\bshall\s+mean\b|\bmeans\b", re.I)
MAX_SENTENCE_CHARS = 600
# "The report shall:" only introduces a list of points; the points carry the content.
MIN_LEAD_IN_CHARS = 80


def classify(sentence: str) -> tuple[str, str] | None:
    """(rule kind, cue) of a sentence, or None if it states no rule."""
    if DEFINITIONAL.search(sentence):
        return None
    if FORMAL.search(sentence):
        # a formal clause can share the sentence with a real rule: look past it
        rest = FORMAL.sub(" ", sentence)
        if not any(p.search(rest) for _, p in KIND_OF_CUE):
            return None
        sentence = rest
    for kind, pattern in KIND_OF_CUE:
        # the month of May is not a modal ("By 27 May 2017, the Commission shall adopt ...")
        m = next((m for m in pattern.finditer(sentence) if not _is_month(m, sentence)), None)
        if m:
            return kind, m.group(0).lower()
    return None


def _is_month(m: re.Match, s: str) -> bool:
    """'May' in a date: '27 May', 'May 2017'."""
    return m.group(0) == "May" and bool(re.search(r"\d\s$", s[:m.start()]) or re.match(r"\s\d{4}", s[m.end():]))


def modal_cues(sentence: str) -> list[tuple[int, str, str]]:
    """(position, rule kind, cue) of every modal of the sentence. Formal clauses
    ("shall enter into force") and the month of May are not modals."""
    s = FORMAL.sub(lambda m: " " * len(m.group(0)), sentence)
    cues: list[tuple[int, str, str]] = []
    taken: list[tuple[int, int]] = []
    for kind, pattern in KIND_OF_CUE:
        for m in pattern.finditer(s):
            month = _is_month(m, s)
            if month or any(m.start() < e and m.end() > b for b, e in taken):
                continue
            taken.append((m.start(), m.end()))
            cues.append((m.start(), kind, m.group(0).lower()))
    return sorted(cues)


def _verb_stem(rule: dict) -> str | None:
    words = [w for w in re.split(r"[_\W]+", str(rule.get("action_label") or rule.get("action") or "").lower())
             if w]
    return words[0][: max(4, len(words[0]) - 2)] if words and len(words[0]) >= 3 else None  # noqa: PLR2004


def covered(sentence: dict, rules: list) -> bool:
    """A rule rests on this sentence: its located source overlaps it, or (rules without
    a source) its verb occurs in it. `rules` are rule dicts or (kind, rule) pairs; with
    the kind, the rule must be of a kind the sentence states (`kinds`, else `kind`)."""
    kinds = set(sentence.get("kinds") or [sentence.get("kind")])
    for item in rules:
        kind, r = item if isinstance(item, tuple) else (None, item)
        if kind is not None and None not in kinds and kind not in kinds:
            continue
        src = r.get("source") if isinstance(r.get("source"), dict) else {}
        a, b = src.get("chunk_start"), src.get("chunk_end")
        if isinstance(a, int) and isinstance(b, int):
            if a < sentence["end"] and b > sentence["start"]:
                return True
            continue
        stem = _verb_stem(r)
        if stem and stem in sentence["sentence"].lower():
            return True
    return False


def modal_sentences(text: str) -> list[dict]:
    """Deontic sentences of `text`: {start, end, sentence, kind, cue, kinds}. `kinds`: the
    rule kinds of every modal of the full sentence, so that a list point ("(e) ensuring
    that the Union is entitled to ...") is covered by the duty of the sentence that
    introduces it ("The Loan Agreement shall contain provisions: ...")."""
    out = []
    full = full_sentence_spans(text or "")
    for a, b in sentence_spans(text or ""):
        sentence = text[a:b]
        if sentence.rstrip().endswith(":") and len(sentence) < MIN_LEAD_IN_CHARS:
            continue
        hit = classify(sentence)
        if hit:
            whole = next((text[s:e] for s, e in full if s <= a and b <= e), sentence)
            kinds = sorted({k for _, k, _ in modal_cues(whole)} | {hit[0]})
            out.append({"start": a, "end": b, "sentence": sentence[:MAX_SENTENCE_CHARS],
                        "kind": hit[0], "cue": hit[1], "kinds": kinds})
    return out
