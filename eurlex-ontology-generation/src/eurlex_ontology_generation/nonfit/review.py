"""P3: what the review dashboard shows, without Streamlit (so it can be tested offline).

The dashboard (dashboard/app.py) reads one P2 output folder: cards.json, cases.jsonl, rules.json (optional)
and writes decisions.jsonl next to them.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .cards import Card, read_cards
from .cases import Case, read_cases
from .decisions import CardState, card_states, merged_cases, read

EURLEX = "https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:{celex}"
_QUOTE = re.compile(r'eo:quote\s+"((?:[^"\\]|\\.)*)"')


def eurlex_link(celex: str) -> str:
    return EURLEX.format(celex=celex)


@dataclass
class Bundle:
    folder: Path
    cards: list[Card]
    cases: dict[str, Case]
    rules: dict[str, dict] = field(default_factory=dict)
    triage: dict[str, dict] = field(default_factory=dict)    # card_id -> agent verdict (triage.jsonl, T21)
    impact: dict | None = None                               # impact.json (T21 rung 1)

    def agent(self, card: Card) -> dict:
        """The agent's verdict on the card as it is now ({} when none, or the card or its cases changed since)."""
        d = self.triage.get(card.card_id)
        if not d:
            return {}
        from .triage import card_key
        return d["verdict"] if d.get("key") == card_key(card, card.case_ids) else {}

    @property
    def decisions_path(self) -> Path:
        return self.folder / "decisions.jsonl"

    def decisions(self) -> list[dict]:
        return read(self.decisions_path)

    def states(self) -> dict[str, CardState]:
        return card_states(self.cards, self.decisions())

    def card(self, card_id: str) -> Card | None:
        return next((c for c in self.cards if c.card_id == card_id), None)

    def merged(self, states: dict[str, CardState] | None = None) -> dict[str, list[tuple[str, str]]]:
        """target card id -> [(case_id, source card id)] for the cases merged into it."""
        return merged_cases(self.cards, states if states is not None else self.states())


def load_bundle(folder: str | Path) -> Bundle:
    folder = Path(folder)
    rules_path = folder / "rules.json"
    rules = json.loads(rules_path.read_text(encoding="utf-8")) if rules_path.exists() else {}
    triage: dict[str, dict] = {}
    tp = folder / "triage.jsonl"
    if tp.exists():
        for line in tp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                if d.get("verdict") and not d.get("error"):
                    triage[d["card_id"]] = d                   # the last good verdict per card wins
    ip = folder / "impact.json"
    return Bundle(folder=folder, cards=read_cards(folder / "cards.json"),
                  cases={c.case_id: c for c in read_cases(folder / "cases.jsonl")}, rules=rules, triage=triage,
                  impact=json.loads(ip.read_text(encoding="utf-8")) if ip.exists() else None)


MAPPING_LABEL = {"reuse": "uses existing terms", "align": "aligns to a standard term", "new": "new term"}


def badges(card: Card) -> list[str]:
    """Short labels for the queue and the card caption (T21: plain words; the merge hint is a link instead)."""
    out = [card.category, MAPPING_LABEL.get(card.mapping.get("decision", ""), card.mapping.get("decision", "?"))]
    out.append("✅ gate passed" if card.gate.get("passed") else "❌ needs rework")
    if card.origin == "seed":
        out.append("from the LegalRuleML / CDM studies")
    if "nested-pending" in card.tags:
        out.append("nested: decision pending")
    return out


def queue(bundle: Bundle, view: str = "queue", categories: list[str] | None = None) -> list[tuple[Card, CardState]]:
    """Cards for a view, ranked by acts then cases.

    queue = gate passed and not decided; rework = gate failed (any status); decided = has a decision; all.
    Seed cards stay at the top of the queue (they hold terms the T17 build already uses).
    """
    states = bundle.states()
    rows = []
    for c in bundle.cards:
        s = states[c.card_id]
        passed = bool(c.gate.get("passed"))
        to_merge = c.gate.get("rework", {}).get("action") == "merge"     # rework found it belongs to an approved card
        keep = {"queue": (passed or to_merge) and s.status == "proposed", "rework": not passed,
                "decided": s.status != "proposed", "all": True}[view]
        if keep and (not categories or c.category in categories):
            rows.append((c, s))
    rows.sort(key=lambda cs: (cs[0].origin != "seed", -cs[0].support_acts, -cs[0].support_cases, cs[0].card_id))
    return rows


# ------------------------------------------------------------------ readable lines (T21 plan §1)
RUN_NAMES = {"agentA2": "agent A2", "pipe15": "pipeline fix 1–5", "agentP1": "agent P1"}
KIND_WORDS = {"duties": ("Duty", "must"), "permissions": ("Permission", "may"), "prohibitions": ("Prohibition", "must not")}
OPERATOR_WORDS = {"eq": "", "neq": "≠", "lt": "<", "lteq": "≤", "gt": ">", "gteq": "≥", "isA": "is a",
                  "isAnyOf": "any of", "isNoneOf": "none of", "isAllOf": "all of", "isPartOf": "part of"}
TEXT_OPERANDS = {"condition", "purpose", "procedure", "event", "legalBasis", "recipient"}
WEAK_OVERLAP = 0.70          # word-overlap matches below this go behind "weak matches" [threshold is a guess]
_OVERLAP = re.compile(r"word overlap (\d+)%")


def constraint_text(c: dict) -> str:
    """'by 31 December 2014' style: a text condition is its own words; a measured one is 'operand op value unit'."""
    left, op, right = c.get("left_operand", ""), c.get("operator", ""), str(c.get("right_operand", "")).strip()
    unit = f" {c['unit']}" if c.get("unit") else ""
    if left in TEXT_OPERANDS and op in ("eq", ""):
        return right if left == "condition" else f"{left}: {right}"
    word = OPERATOR_WORDS.get(op, op)
    return f"{left} {word} {right}{unit}".replace("  ", " ").strip()


def rule_line(rule: dict, kind: str) -> str:
    """One readable line for an extracted rule (all rows carry the same 7 fields; constraints may be absent)."""
    head, verb = KIND_WORDS.get(kind, (kind.rstrip("s").capitalize() or "Rule", ""))
    label = (rule.get("action_label") or "").replace("_", " ").strip()
    action = rule.get("action") or ""
    act = f'"{label}"' + (f" (odrl:{action})" if action else "") if label else (f"odrl:{action}" if action else "?")
    parts = [head, rule.get("party") or "(no party)", f"{verb} {act}".strip()]
    if rule.get("action_object"):
        parts.append(f"object: {rule['action_object']}")
    cons = [constraint_text(c) for c in (rule.get("constraints") or [])]
    if cons:
        parts.append("if: " + "; ".join(x for x in cons if x))
    line = " · ".join(parts)
    return line + (" (annex)" if rule.get("provision") == "annex" else "")


def _overlap(how: str) -> float | None:
    m = _OVERLAP.search(how or "")
    return int(m.group(1)) / 100 if m else None


def extracted_lines(extracted: list[dict]) -> list[dict]:
    """Group the extracted rows by their readable line: the same rule from several runs is shown once.

    Each item: line, runs (display names), how ('linked by detector' or 'matched by word overlap 93%'),
    weak (only word-overlap matches, all below WEAK_OVERLAP)."""
    groups: dict[str, dict] = {}
    for e in extracted:
        line = rule_line(e.get("rule", {}), e.get("kind", ""))
        g = groups.setdefault(line, {"line": line, "runs": [], "linked": False, "best": 0.0})
        run = RUN_NAMES.get(e.get("run", ""), e.get("run", ""))
        if run not in g["runs"]:
            g["runs"].append(run)
        if e.get("how") == "linked":
            g["linked"] = True
        else:
            g["best"] = max(g["best"], _overlap(e.get("how", "")) or 0.0)
    out = []
    for g in groups.values():
        how = "linked by detector" if g["linked"] else f"matched by word overlap {round(g['best'] * 100)}%"
        out.append({"line": g["line"], "runs": g["runs"], "how": how,
                    "weak": not g["linked"] and g["best"] < WEAK_OVERLAP})
    return out


def gold_line(g: dict) -> str:
    parts = [g.get("rule_type", "?"), g.get("assignee") or "-", g.get("action") or "-", g.get("target") or "-"]
    if g.get("constraints"):
        parts.append(f"if: {g['constraints']}")
    if g.get("exception_of"):
        parts.append(f"exception of {g['exception_of']}")
    line = f"Gold {g.get('gold_id', '?')}" + (f" ({g['article']})" if g.get("article") else "") + ": " + " · ".join(parts)
    flags = [f.strip() for f in (g.get("flags") or "").split(";") if f.strip()]
    return line + (f" · flags: {', '.join(flags)}" if flags else "")


VERDICT_ICON = {"accept": "✅", "reject": "❌", None: "⚪"}


def _case_verdict(cid: str, state: CardState | None) -> tuple[str | None, str, str]:
    """(verdict, reason, source): the last `case` line wins; else a case excluded by an old approve_partial
    shows as rejected; else unreviewed."""
    if state is None:
        return None, "", ""
    v = state.case_verdicts.get(cid)
    if v:
        return v.get("verdict"), v.get("reason", ""), "case"
    if cid in state.cases_out:
        return "reject", state.reason, "approve_partial"
    return None, "", ""


# ------------------------------------------------------------------ the agent's pre-judgement (T21 / T25)
TIER_LABEL = {"unsure": "The agent is unsure: your judgement", "sure_misfit": "The agent is sure these do NOT fit",
              "sure_fit": "The agent is sure these fit", "": "Not pre-judged by the agent"}


def case_tier(v: dict | None) -> str:
    """sure_fit / sure_misfit when the agent said "high", unsure otherwise, "" without a verdict."""
    if not v:
        return ""
    if v.get("sure") != "high":
        return "unsure"
    return "sure_fit" if v.get("fits") else "sure_misfit"


def agent_cases(agent: dict | None) -> dict[str, dict]:
    return {c["case_id"]: c for c in (agent or {}).get("cases", [])}


def card_tier(card: Card, agent: dict | None) -> str:
    """needs_you unless the agent is sure about the card and about every one of its cases."""
    if not agent:
        return "needs_you"
    tiers = [case_tier(agent_cases(agent).get(cid)) for cid in card.case_ids]
    if agent.get("sure") != "high" or any(t in ("unsure", "") for t in tiers):
        return "needs_you"
    if not agent.get("approve"):
        return "agent_reject"
    return "agent_approve" if card.gate.get("passed") else "needs_you"


def case_rows(bundle: Bundle, card: Card, state: CardState | None = None,
              merged: list[tuple[str, str]] | None = None, agent: dict | None = None) -> list[dict]:
    """One row per case of the card (own cases, then cases merged in from other cards), for the case cards."""
    out = []
    by_case = agent_cases(agent)
    pairs = [(cid, "") for cid in card.case_ids] + list(merged or [])
    for cid, src_id in pairs:
        src = bundle.card(src_id) if src_id else card
        src = src or card
        c = bundle.cases.get(cid)
        r = bundle.rules.get(cid, {})
        if c is None:                      # seed cards cite gold rows, not P2 cases: quote from the example
            ex = next((e.get("turtle", "") for e in src.examples if e.get("case_id") == cid), "")
            m = _QUOTE.search(ex)
            row = {"case_id": cid, "act": cid.split("-")[0], "article": "", "why": "gold row (T17 L1 graph)",
                   "quote": m.group(1).replace('\\"', '"') if m else "", "detectors": "",
                   "link": eurlex_link(cid.split("-")[0]), "extracted": [], "gold": []}
        else:
            row = {"case_id": cid, "act": c.CELEX, "article": c.article, "quote": c.quote,
                   "why": " / ".join(c.whys[:2]), "detectors": ", ".join(c.detectors),
                   "link": eurlex_link(c.CELEX), "extracted": r.get("extracted", []), "gold": r.get("gold", [])}
        verdict, vreason, vsource = _case_verdict(cid, state)
        lines = extracted_lines(row["extracted"])
        snippet = row["quote"][:80] + ("…" if len(row["quote"]) > 80 else "")
        row.update({
            "from_card": src_id, "verdict": verdict, "verdict_reason": vreason, "verdict_source": vsource,
            "flagged_by": ", ".join(d.replace("_", " ") for d in row["detectors"].split(", ") if d),
            "lines": [x for x in lines if not x["weak"]], "weak_lines": [x for x in lines if x["weak"]],
            "gold_lines": [gold_line(g) for g in row["gold"]],
            "examples": [e for e in src.examples if e.get("case_id") == cid],
            "header": f"{VERDICT_ICON[verdict]} {row['act']} {row['article']} — {snippet}".replace("  ", " "),
            "agent": by_case.get(cid, {}), "tier": case_tier(by_case.get(cid)),
        })
        out.append(row)
    return out


def decision_summary(card: Card, state: CardState, merged: list[tuple[str, str]] | None = None,
                     agent: dict | None = None, trusted: set[str] | frozenset = frozenset()) -> dict:
    """What the card's Approve button writes, from the per-case verdicts (T21 plan §2.2).

    Own cases: rejected ones go to ``cases_out`` (approve_partial), unreviewed ones count as accepted, as before.
    A case without a verdict of the reviewer that the agent is sure does not fit counts as rejected only when
    the tier "sure_misfit" has earned trust (``trusted``, from ``trusted_tiers``); the reviewer overrides it with
    one click. Merged-in cases are not in the approve line; they count only with an accept on this card.
    ``stale``: the card is approved but its approval excludes other cases than are now rejected."""
    by_case = agent_cases(agent)
    own_v, agent_out = {}, []
    for cid in card.case_ids:
        v = _case_verdict(cid, state)[0]
        if v is None and "sure_misfit" in trusted and case_tier(by_case.get(cid)) == "sure_misfit":
            v = "reject"
            agent_out.append(cid)
        own_v[cid] = v
    rejected = sorted(c for c, v in own_v.items() if v == "reject")
    accepted = [c for c, v in own_v.items() if v == "accept"]
    unreviewed = [c for c, v in own_v.items() if v is None]
    m_ids = [cid for cid, _ in (merged or [])]
    m_acc = [c for c in m_ids if state.case_verdicts.get(c, {}).get("verdict") == "accept"]
    m_rej = [c for c in m_ids if state.case_verdicts.get(c, {}).get("verdict") == "reject"]
    m_open = [c for c in m_ids if c not in m_acc and c not in m_rej]
    possible = len(rejected) < len(card.case_ids)
    action = "approve_partial" if rejected else "approve"
    label = "Approve" if not rejected else f"Approve without the {len(rejected)} rejected case(s)"
    if agent_out:
        label += f" ({len(agent_out)} rejected by the agent)"
    if unreviewed:
        label += f" ({len(unreviewed)} unreviewed count as accepted)"
    stale = state.status == "approved" and sorted(state.cases_out) != rejected
    stale_by_agent = stale and sorted(state.cases_out) == sorted(set(rejected) - set(agent_out))
    return {"accepted": len(accepted), "rejected": len(rejected), "unreviewed": len(unreviewed),
            "agent_rejected": len(agent_out),
            "merged_accepted": len(m_acc), "merged_rejected": len(m_rej), "merged_open": len(m_open),
            "action": action, "cases_out": rejected, "possible": possible, "label": label, "stale": stale,
            "stale_by_agent": stale_by_agent}


# ------------------------------------------------------------------ in-place edits and merging (T21 plan §2.3, §2.4)
def _text_of(card: Card, states: dict[str, CardState]) -> str:
    s = states.get(card.card_id)
    return f"{(s.name if s else '') or card.name} {(s.definition if s else '') or card.definition}"


def duplicate_check(bundle: Bundle, states: dict[str, CardState], card_id: str, name: str, definition: str,
                    threshold: float | None = None) -> list[tuple[str, str, float]]:
    """The gate's near-duplicate test (gate.py check 6: TF-IDF of name + definition, similarity ≥ 0.5) rerun for
    an edited name / definition against every other card that is not merged away. Only a warning in the UI."""
    from .cluster import similarity_matrix, tokens
    from .gate import DUPLICATE_SIM
    thr = DUPLICATE_SIM if threshold is None else threshold
    others = [c for c in bundle.cards if c.card_id != card_id and states.get(c.card_id, CardState()).status != "merged"]
    if not others:
        return []
    docs = [tokens(f"{name} {definition}")] + [tokens(_text_of(o, states)) for o in others]
    sims = similarity_matrix(docs)[0, 1:]
    hits = [(o.card_id, (states[o.card_id].name if o.card_id in states else "") or o.name, float(s))
            for o, s in zip(others, sims) if s >= thr]
    return sorted(hits, key=lambda h: (-h[2], h[0]))


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


ACT_WEIGHT = 0.5


def merge_candidates(bundle: Bundle, states: dict[str, CardState], card_id: str) -> list[dict]:
    """Other cards ranked as merge targets for ``card_id``: score = text similarity of name + definition
    (TF-IDF, cluster.py) + shared mapping terms (Jaccard) + 0.5 × shared acts (Jaccard); each criterion is
    returned so the screen can show it. Cards merged away are not offered."""
    from .cluster import similarity_matrix, tokens
    from .gate import expand
    cards = [c for c in bundle.cards if c.card_id == card_id or states.get(c.card_id, CardState()).status != "merged"]
    idx = next((i for i, c in enumerate(cards) if c.card_id == card_id), None)
    if idx is None:
        return []
    sim = similarity_matrix([tokens(_text_of(c, states)) for c in cards])[idx]
    me = cards[idx]
    my_terms = {expand(t) for t in me.mapping.get("terms", [])}
    out = []
    for i, c in enumerate(cards):
        if i == idx:
            continue
        terms = _jaccard(my_terms, {expand(t) for t in c.mapping.get("terms", [])})
        acts = _jaccard(set(me.acts), set(c.acts))
        s = states.get(c.card_id, CardState())
        out.append({"card_id": c.card_id, "name": s.name or c.name, "text": round(float(sim[i]), 3),
                    "terms": round(terms, 3), "acts": round(acts, 3),
                    "score": round(float(sim[i]) + terms + ACT_WEIGHT * acts, 3),
                    "status": s.status, "gate_passed": bool(c.gate.get("passed")),
                    "suggested": me.gate.get("merge_suggestion") == c.card_id})
    out.sort(key=lambda r: (-r["score"], r["card_id"]))
    return out


def merge_effect(bundle: Bundle, states: dict[str, CardState], source_id: str, target_id: str) -> dict:
    """What a merge of ``source_id`` into ``target_id`` touches: the source's cases (with their lines) that join
    the target as cases to review, the ones the target already has, and the target's status."""
    src, tgt = bundle.card(source_id), bundle.card(target_id)
    if src is None or tgt is None:
        return {"moving": [], "already_on_target": [], "target_status": "", "source_status": ""}
    already = [c for c in src.case_ids if c in tgt.case_ids]
    rows = [r for r in case_rows(bundle, src) if r["case_id"] not in already]
    return {"moving": rows, "already_on_target": already,
            "target_status": states.get(target_id, CardState()).status,
            "source_status": states.get(source_id, CardState()).status}


def counts(bundle: Bundle) -> dict:
    states = bundle.states()
    out = {"cards": len(bundle.cards), "gate passed": sum(1 for c in bundle.cards if c.gate.get("passed"))}
    for s in states.values():
        out[s.status] = out.get(s.status, 0) + 1
    return out


# ------------------------------------------------------------------ measuring the review and the agent (T21 rung 1)
def human_labels(bundle: Bundle, states: dict[str, CardState] | None = None) -> list[dict]:
    """The reviewer's own verdicts per case, strongest source first:
    - ``click``: a `case` line clicked on that case alone;
    - ``excluded``: a case left out by an approve_partial;
    - ``approved card``: a case of an approved card with neither (an implicit accept: weaker evidence).
    Cases decided by one click on an agent-sure group are not labels (they would only repeat the agent)."""
    states = states or bundle.states()
    out = []
    for c in bundle.cards:
        s = states.get(c.card_id)
        if s is None:
            continue
        for cid in c.case_ids:
            v = s.case_verdicts.get(cid)
            if v and v.get("via", "click") in ("click", "sample"):
                out.append({"card_id": c.card_id, "case_id": cid, "label": v["verdict"],
                            "source": v.get("via", "click"), "reason_code": v.get("reason_code", "")})
            elif v:
                continue
            elif cid in s.cases_out:
                out.append({"card_id": c.card_id, "case_id": cid, "label": "reject", "source": "excluded",
                            "reason_code": ""})
            elif s.status == "approved":
                out.append({"card_id": c.card_id, "case_id": cid, "label": "accept", "source": "approved card",
                            "reason_code": ""})
    return out


def agreement(bundle: Bundle, states: dict[str, CardState] | None = None) -> dict:
    """The agent's verdicts against the reviewer's labels: counts per agent tier, and per card decision.

    This is the outside judge of the tiers: a "sure" tier earns trust only by agreeing with the reviewer."""
    states = states or bundle.states()
    by_card = {c.card_id: c for c in bundle.cards}
    cells: dict[tuple[str, str], int] = {}
    sources: dict[str, dict[str, int]] = {}
    for lab in human_labels(bundle, states):
        v = agent_cases(bundle.agent(by_card[lab["card_id"]])).get(lab["case_id"])
        if not v:
            continue
        tier = case_tier(v)
        agent_says = "accept" if v.get("fits") else "reject"
        cells[(tier, "agree" if agent_says == lab["label"] else "disagree")] = \
            cells.get((tier, "agree" if agent_says == lab["label"] else "disagree"), 0) + 1
        src = sources.setdefault(lab["source"], {"agree": 0, "disagree": 0})
        src["agree" if agent_says == lab["label"] else "disagree"] += 1
    cards = {"agree": 0, "disagree": 0, "pairs": []}
    for c in bundle.cards:
        s, a = states.get(c.card_id), bundle.agent(c)
        if not a or s is None or s.status not in ("approved", "rejected"):
            continue
        same = (s.status == "approved") == bool(a.get("approve"))
        cards["agree" if same else "disagree"] += 1
        cards["pairs"].append((c.card_id, s.status, "approve" if a.get("approve") else "reject", a.get("sure")))
    tiers = {t: {"agree": cells.get((t, "agree"), 0), "disagree": cells.get((t, "disagree"), 0)}
             for t in ("sure_fit", "sure_misfit", "unsure")}
    return {"tiers": tiers, "by_source": sources, "cards": cards}


TRUST_MIN_LABELS = 10       # a tier is trusted with at least this many of the reviewer's verdicts ...
TRUST_MIN_RATE = 0.90       # ... of which the agent agreed with at least this share [both thresholds a guess]


def trusted_tiers(agr: dict, min_n: int = TRUST_MIN_LABELS, min_rate: float = TRUST_MIN_RATE) -> set[str]:
    """Tiers whose agent verdicts the reviewer has confirmed often enough to be collapsed (sure_fit) or
    applied by default (sure_misfit). "cards" is trusted on the same rule for card-level approve / reject."""
    out = set()
    for t, v in list(agr["tiers"].items()) + [("cards", agr["cards"])]:
        n = v["agree"] + v["disagree"]
        if t != "unsure" and n >= min_n and v["agree"] / n >= min_rate:
            out.add(t)
    return out


def rejections(bundle: Bundle, states: dict[str, CardState] | None = None) -> dict:
    """Rejected cases counted by reason, by detector and by category: where the flagging goes wrong."""
    by_card = {c.card_id: c for c in bundle.cards}
    out = {"reason": {}, "detector": {}, "category": {}, "detector_precision": {}}
    seen: dict[str, dict[str, int]] = {}
    for lab in human_labels(bundle, states):
        case = bundle.cases.get(lab["case_id"])
        dets = case.detectors if case else ["gold row"]
        for d in dets:
            seen.setdefault(d, {"accept": 0, "reject": 0})[lab["label"]] += 1
        if lab["label"] != "reject":
            continue
        code = lab["reason_code"] or "unstated"
        out["reason"][code] = out["reason"].get(code, 0) + 1
        for d in dets:
            out["detector"][d] = out["detector"].get(d, 0) + 1
        cat = by_card[lab["card_id"]].category
        out["category"][cat] = out["category"].get(cat, 0) + 1
    out["detector_precision"] = {d: {**v, "precision": round(v["accept"] / (v["accept"] + v["reject"]), 2)}
                                 for d, v in sorted(seen.items())}
    return out


# ------------------------------------------------------------------ rung 2: check a random sample of an agent group
def sample_pool(bundle: Bundle, tier: str, states: dict[str, CardState] | None = None,
                open_only: bool = False) -> list[tuple[str, str]]:
    """(card_id, case_id) of every own case the agent put in ``tier`` that has no verdict of the reviewer yet.
    ``open_only``: only cards still proposed (where applying a verdict changes something)."""
    states = states or bundle.states()
    out = []
    for c in bundle.cards:
        s = states.get(c.card_id)
        if s is None or s.status == "merged" or (open_only and s.status != "proposed"):
            continue
        by_case = agent_cases(bundle.agent(c))
        for cid in c.case_ids:
            if case_tier(by_case.get(cid)) == tier and cid not in s.case_verdicts and cid not in s.cases_out:
                out.append((c.card_id, cid))
    return out


def draw_sample(pool: list[tuple[str, str]], n: int, seed: int) -> list[tuple[str, str]]:
    import random
    return random.Random(seed).sample(pool, min(n, len(pool)))


def error_bound(n: int, wrong: int, confidence: float = 0.95) -> float:
    """One-sided Clopper-Pearson upper bound on the agent's error rate after ``wrong`` errors in ``n`` checks
    (with 0 errors: 1 - (1 - confidence)^(1/n), e.g. n = 20 → 13.9%)."""
    import math
    if n <= 0:
        return 1.0
    if wrong >= n:
        return 1.0
    alpha = 1 - confidence

    def cdf(p: float) -> float:
        return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(wrong + 1))

    lo, hi = wrong / n, 1.0
    for _ in range(60):                          # cdf falls as p rises: find p with cdf(p) = alpha
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) > alpha else (lo, mid)
    return hi


def sample_result(bundle: Bundle, sample: list[tuple[str, str]], states: dict[str, CardState] | None = None) -> dict:
    """How the agent did on a sample: checked so far, wrong, and the error bound."""
    states = states or bundle.states()
    by_card = {c.card_id: c for c in bundle.cards}
    checked = wrong = 0
    for card_id, cid in sample:
        v = states[card_id].case_verdicts.get(cid)
        if not v or v.get("via") != "sample":
            continue
        a = agent_cases(bundle.agent(by_card[card_id])).get(cid, {})
        checked += 1
        wrong += (v["verdict"] == "accept") != bool(a.get("fits"))
    return {"size": len(sample), "checked": checked, "wrong": wrong,
            "bound": error_bound(checked, wrong) if checked else None}


def review_speed(decisions: list[dict], max_gap_s: int = 600) -> dict:
    """Median seconds between consecutive decision lines of one sitting (gaps over ``max_gap_s`` = a break)."""
    import datetime as dt
    import statistics
    ts = sorted(dt.datetime.fromisoformat(d["at"]) for d in decisions)
    gaps = [(b - a).total_seconds() for a, b in zip(ts, ts[1:]) if 0 < (b - a).total_seconds() <= max_gap_s]
    return {"lines": len(decisions), "median_s": statistics.median(gaps) if gaps else None, "gaps": len(gaps)}
