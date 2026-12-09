"""Change-log events for the rule filters of utils/ontology_normalize.py.

`drop_recital_rules` (rules whose provision is "recital") and `clean_action_objects`
(an action_object that copies a provision, "X shall ...") return only counts. Here they
are called unchanged and the rules before and after are compared, so that every rule
removed becomes a `rule_from_recital_dropped` event, the code the cleanup uses for its
own recital drops (it is in the removed-items review queue, utils/changelog.py), and
every action_object cleared becomes an `action_object_sentence_dropped` event, the code
normalize_chunk_ontology uses for the same check.
"""
from __future__ import annotations

from typing import Any

from .changelog import RULE_KINDS, change, rule_target
from .ontology_normalize import clean_action_objects, drop_recital_rules


def _rules(onto: Any) -> dict[str, list]:
    rm = onto.get("rights_model") if isinstance(onto, dict) else None
    if not isinstance(rm, dict):
        return {}
    return {k: list(rm.get(k) or []) for k in RULE_KINDS if isinstance(rm.get(k), list)}


def filter_rules(onto: Any, drop_recitals: bool, clean_objects: bool = True) -> tuple[Any, list[dict], int, int]:
    """Apply drop_recital_rules (when `drop_recitals`) then clean_action_objects (when
    `clean_objects`), as the generation step does; the revision drops recital rules only.
    Returns (ontology, events, recital rules dropped, action_objects cleared)."""
    events: list[dict] = []
    dropped = 0
    if drop_recitals:
        before = _rules(onto)
        onto, dropped = drop_recital_rules(onto)
        if dropped:
            after = _rules(onto)
            for kind, rules in before.items():
                kept = {id(r) for r in after.get(kind, [])}
                for r in rules:
                    if isinstance(r, dict) and id(r) not in kept:
                        events.append(change("rule_from_recital_dropped", f"{kind}: provision recital",
                                             target=rule_target(kind, r), before=r))
    if not clean_objects:
        return onto, events, dropped, 0
    before = _rules(onto)
    onto, cleared = clean_action_objects(onto)
    if cleared:
        after = _rules(onto)
        for kind, rules in before.items():
            for old, new in zip(rules, after.get(kind, [])):
                if isinstance(old, dict) and isinstance(new, dict) and "action_object" in old \
                        and "action_object" not in new:
                    value = str(old["action_object"])
                    events.append(change("action_object_sentence_dropped", value[:80],
                                         target=rule_target(kind, old) + ".action_object", before=value))
    return onto, events, dropped, cleared
