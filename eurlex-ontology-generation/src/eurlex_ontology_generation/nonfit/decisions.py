"""P3: the append-only decision log behind the review dashboard (plan §2.4).

Every click is one JSON line in ``decisions.jsonl``: when, who, which card at which version and content
hash, the action, the reason and which cases are in or out. Lines are only ever appended; the current
state of a card is replayed from the log (``card_states``), so each term that enters the ontology traces
back to the decision and the source sentences.

Actions:
- ``approve``: the card is accepted for all its cases;
- ``approve_partial``: accepted, but the ticked cases (``cases_out``) are excluded;
- ``reject``: a reason is required;
- ``edit``: a new name and/or definition (raises the card version);
- ``merge``: the card's cases go to another card (``merge_into``);
- ``one_off``: no construct; the cases stay free-text ``eo:condition`` (the meeting expects such cases);
- ``reopen``: back to proposed (to undo a click; the earlier line stays in the log);
- ``case`` (T21): a verdict on one case of the card (``case_id``, ``verdict`` accept | reject | clear, optional
  ``reason``). It does not change the card's status; the card's own approve / approve_partial line still says
  which of the card's own cases count. Cases of a card merged into this one (``merged_cases``) count in the
  catalog only with an ``accept`` here (Jernej 2026-12-07, T21 plan §2.4).
"""
from __future__ import annotations

import datetime as dt
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from .cards import Card

ACTIONS = ("approve", "approve_partial", "reject", "edit", "merge", "one_off", "reopen", "case")
CASE_VERDICTS = ("accept", "reject", "clear")
# fixed reasons for rejecting a case (T21 rung 1): rejections become error categories per detector and card
REJECT_REASONS = {
    "fits_schema": "Not a gap: a plain duty / permission / prohibition holds it",
    "wrong_card": "A real gap, but not what this card defines",
    "not_normative": "Not a legal provision (recital, list, boilerplate)",
    "quote_wrong": "Quote wrong or cut off",
    "other": "Other",
}
# click = a case judged on its own card; sample = judged as one of a random sample of an agent group (T21 rung 2);
# group = one click applied the agent's verdict to many cases (not a verdict of the reviewer's own)
VIA = ("click", "sample", "group")
STATUS_OF = {"approve": "approved", "approve_partial": "approved", "reject": "rejected", "merge": "merged",
             "one_off": "one-off", "reopen": "proposed"}


class DecisionError(ValueError):
    pass


def make_decision(card: Card, action: str, *, who: str, reason: str = "", cases_out: list[str] | None = None,
                  name: str | None = None, definition: str | None = None, merge_into: str = "",
                  known_cards: set[str] | None = None, version: int = 1, now: dt.datetime | None = None,
                  case_id: str = "", verdict: str = "", extra_cases: list[str] | None = None,
                  current_name: str | None = None, current_definition: str | None = None,
                  reason_code: str = "", via: str = "click") -> dict:
    """Build and validate one decision line (does not write it).

    ``extra_cases``: cases merged into this card from other cards (a ``case`` verdict may name them).
    ``reason_code`` (case lines): one of REJECT_REASONS for a rejection (default "other").
    ``via`` (case lines): "click" for a case judged on its own, "group" for one click on a group of cases
    the agent was sure about; only "click" lines count when the agent's agreement with the reviewer is measured.
    ``current_name`` / ``current_definition``: the card's text after earlier edits; an edit is compared with
    it (default: the card as drafted), so an edit back to the drafted text is possible.
    """
    if action not in ACTIONS:
        raise DecisionError(f"unknown action {action!r}")
    if not (who or "").strip():
        raise DecisionError("who is required")
    if action == "case":
        if case_id not in card.case_ids and case_id not in (extra_cases or []):
            raise DecisionError(f"case {case_id!r} is not on this card")
        if verdict not in CASE_VERDICTS:
            raise DecisionError(f"verdict must be one of {CASE_VERDICTS}")
        if via not in VIA:
            raise DecisionError(f"via must be one of {VIA}")
        code = (reason_code or "other") if verdict == "reject" else ""
        if code and code not in REJECT_REASONS:
            raise DecisionError(f"reason_code must be one of {list(REJECT_REASONS)}")
        return {
            "at": (now or dt.datetime.now(dt.timezone.utc)).isoformat(timespec="seconds"),
            "who": who.strip(), "card_id": card.card_id, "card_version": version, "card_hash": card.content_hash(),
            "action": "case", "case_id": case_id, "verdict": verdict, "reason": reason.strip(),
            "reason_code": code, "via": via,
            "cases_in": [], "cases_out": [], "merge_into": "", "edits": {},
        }
    cases_out = sorted(set(cases_out or []))
    unknown = [c for c in cases_out if c not in card.case_ids]
    if unknown:
        raise DecisionError(f"cases not on this card: {unknown}")
    if action == "reject" and not reason.strip():
        raise DecisionError("a rejection needs a reason")
    if action == "approve_partial" and not cases_out:
        raise DecisionError("tick at least one case to exclude, or use approve")
    if action == "approve_partial" and len(cases_out) >= len(card.case_ids):
        raise DecisionError("all cases excluded: use reject or one_off instead")
    if action == "approve" and cases_out:
        raise DecisionError("approve takes no excluded cases: use approve_partial")
    if action == "merge":
        if not merge_into or merge_into == card.card_id:
            raise DecisionError("merge needs another card to merge into")
        if known_cards is not None and merge_into not in known_cards:
            raise DecisionError(f"no card {merge_into!r}")
    edits = {}
    if action == "edit":
        cur_name = card.name if current_name is None else current_name
        cur_def = card.definition if current_definition is None else current_definition
        if name is not None and name.strip() and name.strip() != cur_name:
            edits["name"] = name.strip()
        if definition is not None and definition.strip() and definition.strip() != cur_def:
            edits["definition"] = definition.strip()
        if not edits:
            raise DecisionError("edit changes nothing")
    cases_in = [c for c in card.case_ids if c not in cases_out] if action in ("approve", "approve_partial") else []
    return {
        "at": (now or dt.datetime.now(dt.timezone.utc)).isoformat(timespec="seconds"),
        "who": who.strip(), "card_id": card.card_id, "card_version": version, "card_hash": card.content_hash(),
        "action": action, "reason": reason.strip(), "cases_in": cases_in, "cases_out": cases_out,
        "merge_into": merge_into, "edits": edits,
    }


def append(path: str | Path, decision: dict) -> None:
    """Append one line and flush it to disk. The file is never rewritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(decision, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def read(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


@dataclass
class CardState:
    status: str = "proposed"
    version: int = 1
    name: str = ""
    definition: str = ""
    cases_out: list[str] = field(default_factory=list)
    merge_into: str = ""
    reason: str = ""
    history: list[dict] = field(default_factory=list)
    case_verdicts: dict[str, dict] = field(default_factory=dict)   # case_id -> last `case` line (accept / reject)


def card_states(cards: list[Card], decisions: list[dict]) -> dict[str, CardState]:
    """Replay the log: the last status decision wins, edits accumulate and raise the version,
    `case` lines keep the last verdict per case (``clear`` removes it)."""
    states = {c.card_id: CardState(name=c.name, definition=c.definition) for c in cards}
    for d in decisions:
        s = states.get(d["card_id"])
        if s is None:                       # a card that no longer exists (re-clustered): keep it visible
            s = states[d["card_id"]] = CardState(status="orphaned")
        s.history.append(d)
        if d["action"] == "case":
            if d.get("verdict") == "clear":
                s.case_verdicts.pop(d.get("case_id", ""), None)
            else:
                s.case_verdicts[d.get("case_id", "")] = d
            continue
        if d["action"] == "edit":
            s.name = d["edits"].get("name", s.name)
            s.definition = d["edits"].get("definition", s.definition)
            s.version += 1
            continue
        s.status = STATUS_OF[d["action"]]
        s.cases_out = list(d.get("cases_out", [])) if d["action"] == "approve_partial" else []
        s.merge_into = d.get("merge_into", "") if d["action"] == "merge" else ""
        s.reason = d.get("reason", "")
    return states


def merge_target(card_id: str, states: dict[str, CardState]) -> str:
    """The card a merged card's cases end up on, following merge chains (A → B → C gives C); '' on a cycle."""
    seen = {card_id}
    cur = card_id
    while states.get(cur) is not None and states[cur].status == "merged" and states[cur].merge_into:
        cur = states[cur].merge_into
        if cur in seen:
            return ""
        seen.add(cur)
    return cur if cur != card_id else ""


def merged_cases(cards: list[Card], states: dict[str, CardState]) -> dict[str, list[tuple[str, str]]]:
    """target card id -> [(case_id, source card id)] for every card whose last status decision is a merge.

    The cases join the target as cases to review there (T21 plan §2.4); a case the target already has is not
    added twice. Reopening the source takes its cases back off the target (the log is replayed).
    """
    by_id = {c.card_id: c for c in cards}
    out: dict[str, list[tuple[str, str]]] = {}
    for c in cards:
        s = states.get(c.card_id)
        if s is None or s.status != "merged":
            continue
        tgt = merge_target(c.card_id, states)
        if not tgt or tgt not in by_id:
            continue
        own = set(by_id[tgt].case_ids)
        lst = out.setdefault(tgt, [])
        have = {cid for cid, _ in lst}
        for cid in c.case_ids:
            if cid not in own and cid not in have:
                lst.append((cid, c.card_id))
                have.add(cid)
    return out
