"""Repair rules and classes that contradict the sentence they rest on.

Runs right after the provenance step (utils/provenance.py: every element has a
`source` with the full sentence it rests on), in generation and revision. It only
fixes what the sentence states; whatever it cannot fix is left as it is and
reported by the review (ontology_checks.py, codes of utils/rule_checks.py).

  evidence_relocated            the quoted sentence lacks the action's verb or
                                the asset (a class: its name), and another sentence
                                of the chunk has the verb and every name: the source
                                moves there (match `relocated`). A sentence that has
                                verb and asset but no agent ("shall not take place")
                                is kept: the missing party is reported, not guessed
  rule_kind_corrected           the modal of the sentence states another rule kind
                                (shall -> duty, may -> permission, shall not ->
                                prohibition): the rule moves to that list
  rule_duplicate_removed        ... and that list already had the same rule
  constraint_operator_corrected the operator of a time constraint contradicts the
                                wording ("not later than" -> lteq)
  rule_slots_swapped            "shall be V-ed by X" and X is the asset: party and
                                asset are swapped
  rule_party_corrected          ... X is another Party of the chunk, or a gazetteer
                                entity: it becomes the party

Kinds are not changed in recitals and the preamble: a duty there is removed by the
cleanup (rule_from_recital), not created here. Every change is a change event
(actor normalizer) with before and after.
"""
from __future__ import annotations

from typing import Any

from .changelog import change, class_target, rule_target
from .entity_linking import load_gazetteer
from .eurlex_structure import section_of
from .provenance import _stems, full_sentence_spans, make_source
from .rule_checks import (
    _verb_pattern,
    expected_kind,
    name_in_quote,
    operator_fix,
    party_by_pronoun,
    passive_agent,
)

RULE_KINDS = ("permissions", "prohibitions", "duties")
NON_BINDING = {"recital", "preamble"}


def _dicts(value: Any) -> list[dict]:
    return [i for i in value if isinstance(i, dict)] if isinstance(value, list) else []


def _key(rule: dict) -> tuple:
    return (str(rule.get("action_label") or rule.get("action") or "").lower(), rule.get("party"),
            rule.get("asset") or "")


def _sentence(rule_or_class: dict, text: str) -> tuple[int, int] | None:
    src = rule_or_class.get("source")
    if not isinstance(src, dict) or src.get("match") in (None, "none"):
        return None
    a, b = src.get("chunk_start"), src.get("chunk_end")
    return (a, b) if isinstance(a, int) and isinstance(b, int) else None


def _named(rule: dict, span: tuple[int, int], text: str) -> list[str]:
    """Slots (party, asset) of the rule that the sentence does not name."""
    sentence = text[span[0]:span[1]]
    return [slot for slot in ("party", "asset")
            if rule.get(slot) and not name_in_quote(rule[slot], sentence)
            and not (slot == "party" and party_by_pronoun(rule[slot], sentence, text))]


def _relocate_rule(rule: dict, span: tuple[int, int], text: str) -> tuple[int, int] | None:
    """The one other sentence with the action's verb that names every slot. With several,
    the one with most words of the action label and asset; a tie moves nothing."""
    verb = _verb_pattern(rule)
    found = [s for s in full_sentence_spans(text) if s != span and verb and verb.search(text[s[0]:s[1]])
             and not _named(rule, s, text)]
    if len(found) <= 1:
        return found[0] if found else None
    words = _stems(f"{rule.get('action_label') or ''} {rule.get('asset') or ''}".replace("_", " "))
    score = {s: sum(1 for w in words if w in text[s[0]:s[1]].lower()) for s in found}
    best = max(score.values())
    top = [s for s in found if score[s] == best]
    return top[0] if len(top) == 1 else None


def repair_rules(onto: dict, text: str, *, celex: str | None = None, chunk_id: str | None = None,  # noqa: PLR0912, PLR0915
                 segments: list | None = None) -> list[dict]:
    """Repair the rules and classes of a chunk ontology in place (see module docstring).
    Returns change events."""
    events: list[dict] = []
    if not isinstance(onto, dict) or not isinstance(text, str) or not text:
        return events
    kw = {"celex": celex, "chunk_id": chunk_id, "segments": segments}
    binding = section_of(text) not in NON_BINDING

    def relocate(element: dict, span: tuple[int, int], target: str) -> tuple[int, int]:
        before = element["source"].get("quote")
        element["source"] = make_source(text, span, "relocated", **kw)
        element["evidence"] = element["source"]["quote"]
        events.append(change("evidence_relocated", "the quoted sentence does not name it; this one does",
                             target=target + ".source", before=before, after=element["source"]["quote"]))
        return element["source"]["chunk_start"], element["source"]["chunk_end"]

    # classes: the quote must name the class
    for cls in _dicts(onto.get("classes")):
        span = _sentence(cls, text)
        if not span or name_in_quote(cls.get("name"), text[span[0]:span[1]]):
            continue
        hits = [s for s in full_sentence_spans(text) if name_in_quote(cls.get("name"), text[s[0]:s[1]])]
        if hits:
            relocate(cls, hits[0], class_target(cls.get("name")))

    rm = onto.get("rights_model") if isinstance(onto.get("rights_model"), dict) else {}
    parties = {c["name"] for c in _dicts(onto.get("classes")) if c.get("type") == "Party" and c.get("name")}
    moves: list[tuple[str, dict, str]] = []
    for kind in RULE_KINDS:
        for rule in _dicts(rm.get(kind)):
            span = _sentence(rule, text)
            if not span:
                continue
            target = rule_target(kind, rule)
            # 1. the sentence must have the action and name party and asset; it moves only
            #    when it lacks the verb or the asset (an agentless passive keeps its sentence)
            missing = _named(rule, span, text)
            verb = _verb_pattern(rule)
            no_verb = not (verb and verb.search(text[span[0]:span[1]]))
            if missing and (no_verb or "asset" in missing):
                better = _relocate_rule(rule, span, text)
                if better:
                    span = relocate(rule, better, target)
            sentence = text[span[0]:span[1]]
            # 2. who acts in a passive sentence: "shall be borne by Jordan"
            agent = passive_agent(rule, sentence)
            if agent and rule.get("party") and not name_in_quote(rule["party"], agent):
                before = {"party": rule.get("party"), "asset": rule.get("asset")}
                if rule.get("asset") and name_in_quote(rule["asset"], agent):
                    rule["party"], rule["asset"] = rule["asset"], rule["party"]
                    events.append(change("rule_slots_swapped", f"'... by {agent[:60]}'", target=target,
                                         before=before, after={"party": rule["party"], "asset": rule["asset"]}))
                else:
                    named = [p for p in parties if p != rule.get("asset") and name_in_quote(p, agent)]
                    hit = load_gazetteer().lookup(agent.removeprefix("the ").strip())
                    if not named and hit and hit.core_type == "Party":
                        named = [hit.name]
                    if len(named) == 1:
                        rule["party"] = named[0]
                        events.append(change("rule_party_corrected", f"'... by {agent[:60]}'", target=target,
                                             before=before["party"], after=named[0]))
            # 3. the rule kind the modal states
            new_kind = kind
            expected, cue = expected_kind(rule, sentence)
            if binding and expected and expected != kind:
                new_kind = expected
                moves.append((kind, rule, expected))
                events.append(change("rule_kind_corrected", f"'{cue}' states {expected}", target=target,
                                     before=kind, after=expected))
            # 4. operators of time constraints
            for c in _dicts(rule.get("constraints")):
                fix = operator_fix(new_kind, c, sentence)
                if fix:
                    events.append(change("constraint_operator_corrected", f"'{fix[1]} {c.get('right_operand')}'",
                                         target=target + ".constraints", before=c.get("operator"), after=fix[0]))
                    c["operator"] = fix[0]

    for kind, rule, new_kind in moves:
        rm[kind] = [r for r in rm.get(kind) or [] if r is not rule]
        dest = rm.setdefault(new_kind, [])
        if any(_key(r) == _key(rule) for r in _dicts(dest)):
            events.append(change("rule_duplicate_removed", f"already in {new_kind}",
                                 target=rule_target(new_kind, rule), before=rule))
        else:
            dest.append(rule)
    return events
