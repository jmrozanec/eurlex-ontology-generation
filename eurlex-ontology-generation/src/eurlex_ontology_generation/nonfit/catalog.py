"""P4: the approved catalog, and what the extraction agent is told about it.

The catalog is replayed from the dashboard's decisions.jsonl: a card counts when its last status decision is
approve / approve_partial (minus the excluded cases; plus cases merged in from other cards that were accepted
on it with a ``case`` line, T21). Each approved card switches on one *construct* the agent
may emit (``CONSTRUCTS``): most are an entry in a new top-level list ``eo_statements``; two are rule fields
(``constraint_logic`` for combined conditions, ``parties`` for a duty held jointly). A construct with no
approved card stays off, so the agent cannot use a term Jernej has not approved.

The guidance text for the agent's system prompt is built from the approved cards: per construct, what it is
for, the JSON to write and one worked example quoted from a case Jernej approved. The catalog version is a
hash of the approved card ids, versions and content hashes, recorded with each run.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .cards import Card, read_cards
from .cases import Case, read_cases
from .decisions import card_states, merged_cases, read

# construct key -> (cards that switch it on, where it lives, the allowed `kind` values, how to fill it)
CONSTRUCTS: dict[str, dict] = {
    "validity": {
        "cards": ["S-validity", "C-validity-01", "C-validity-03", "C-validity-11"], "where": "eo_statements",
        "kinds": ["entry_into_force", "application", "end_of_validity"],
        "fill": "applies_to = 'act' for the whole act, else the action_label of the rule it limits; "
                "date = YYYY-MM-DD when the text gives a calendar date, else ''; "
                "date_expression = the words that fix the date when there is no calendar date.",
        "terms": "eo:ValidityStatement, eo:validityKind (eo:entryIntoForce / eo:application / eo:endOfValidity), "
                 "eo:validityOf, eo:onDate, eo:dateExpression"},
    "amendment": {
        "cards": ["S-amendment"], "where": "eo_statements",
        "kinds": ["addition", "replacement", "repeal", "deletion", "amendment"],
        "fill": "applies_to = the amended act as named in the text; location = the amended article, paragraph, "
                "point or annex ('Art. 5(h)'); one statement per amending instruction.",
        "terms": "eo:Amendment, eo:amendedAct, eo:amendedLocation, eo:amendmentOperation (fd_375 J/R/A/DEL/M)"},
    "exception": {
        "cards": ["S-exception-override", "S-derogation", "C-exception-05"], "where": "eo_statements",
        "kinds": ["overrides", "defeater", "derogates_from", "without_prejudice_to"],
        "fill": "overrides = this provision's rule takes precedence over another rule (an exception that grants or "
                "imposes something); defeater = it only switches another rule off ('shall not apply where', "
                "'unless'); derogates_from = it derogates from a provision of ANOTHER act; without_prejudice_to = "
                "it leaves another provision untouched. applies_to = action_label of the excepting rule in this "
                "chunk, or '' if it has none; location = the provision it acts on, as cited ('Art. 3(1)', "
                "'Article 16(3) of Regulation (EC) No 2535/2001').",
        "terms": "eo:overrides with eo:strength (eo:defeasible / eo:defeater), eo:derogatesFrom, eo:withoutPrejudiceTo"},
    "scope": {
        "cards": ["C-other-02"], "where": "eo_statements",
        "kinds": ["territorial", "personal", "material", "temporal"],
        "fill": "applies_to = 'act' or the provision whose scope is delimited.",
        "terms": "eo:ScopeOfApplication, eo:scopeOf"},
    "circumvention": {
        "cards": ["C-other-06"], "where": "eo_statements", "kinds": ["circumvention"],
        "fill": "still extract the prohibition as a rule; location = the provisions whose circumvention is prohibited.",
        "terms": "eo:ProhibitionOfCircumvention"},
    "constraint_logic": {
        "cards": ["S-logical-constraint"], "where": "rule", "kinds": ["and", "or", "xone"],
        "fill": "on a rule with two or more constraints: 'or' when any one of them is enough, 'xone' when exactly "
                "one must hold, 'and' (the default) when all must hold.",
        "terms": "odrl:LogicalConstraint with odrl:and / odrl:or / odrl:xone"},
    "parties": {
        "cards": ["C-other-08"], "where": "rule", "kinds": [],
        "fill": "when one duty is held jointly by several named parties ('The Member States and the Commission "
                "shall ...'), list them all in parties and keep the first one in party.",
        "terms": "odrl:PartyCollection as odrl:assignee"},
}
STATEMENT_CONSTRUCTS = [k for k, v in CONSTRUCTS.items() if v["where"] == "eo_statements"]
# gold flag -> construct whose statements should find those rows
FLAG_CONSTRUCT = {"validity": "validity", "amendment": "amendment", "exception": "exception"}


@dataclass
class ApprovedCard:
    card_id: str
    version: int
    content_hash: str
    name: str
    definition: str
    cases_in: list[str]
    quotes: list[dict] = field(default_factory=list)      # case_id, CELEX, quote


@dataclass
class Catalog:
    approved: list[ApprovedCard]
    constructs: list[str]                                  # construct keys switched on
    version: str

    def enabled(self, key: str) -> bool:
        return key in self.constructs

    def to_json(self) -> str:
        return json.dumps({"version": self.version, "constructs": self.constructs,
                           "approved": [asdict(a) for a in self.approved]}, ensure_ascii=False, indent=1)


def _quotes(card: Card, cases: dict[str, Case], cases_in: list[str],
            source_of: dict[str, Card] | None = None) -> list[dict]:
    """``source_of``: case id -> the card it was merged from (its examples hold the quote of a gold-row case)."""
    from .review import _QUOTE
    out = []
    for cid in cases_in:
        if cid in cases:
            out.append({"case_id": cid, "CELEX": cases[cid].CELEX, "quote": cases[cid].quote})
        else:                                              # seed cards cite gold rows; quote from the example
            src = (source_of or {}).get(cid, card)
            ex = next((e.get("turtle", "") for e in src.examples if e.get("case_id") == cid), "")
            m = _QUOTE.search(ex)
            if m:
                out.append({"case_id": cid, "CELEX": cid.split("-")[0], "quote": m.group(1).replace('\\"', '"')})
    return out


def build_catalog(cards: list[Card], decisions: list[dict], cases: dict[str, Case]) -> Catalog:
    states = card_states(cards, decisions)
    by_id = {c.card_id: c for c in cards}
    merged = merged_cases(cards, states)
    approved = []
    for cid, s in states.items():
        card = by_id.get(cid)
        if card is None or s.status != "approved":
            continue
        cases_in = [x for x in card.case_ids if x not in s.cases_out]
        # cases merged in from other cards count only once accepted on this card (T21 plan §2.4)
        extra = [(x, src) for x, src in merged.get(cid, [])
                 if s.case_verdicts.get(x, {}).get("verdict") == "accept"]
        cases_in += [x for x, _ in extra]
        source_of = {x: by_id[src] for x, src in extra}
        approved.append(ApprovedCard(card_id=cid, version=s.version, content_hash=card.content_hash(),
                                     name=s.name or card.name, definition=s.definition or card.definition,
                                     cases_in=cases_in, quotes=_quotes(card, cases, cases_in, source_of)))
    approved.sort(key=lambda a: a.card_id)
    ids = {a.card_id for a in approved}
    constructs = [k for k, v in CONSTRUCTS.items() if ids & set(v["cards"])]
    key = "|".join(f"{a.card_id}:{a.version}:{a.content_hash}" for a in approved)
    return Catalog(approved=approved, constructs=constructs, version=hashlib.sha1(key.encode()).hexdigest()[:12])


def load_catalog(source: str | Path) -> Catalog:
    """From a dashboard folder (cards.json, cases.jsonl, decisions.jsonl) or a snapshot written by to_json.

    A relative snapshot name that does not exist from the working directory is looked up in the package's
    resources folder (the default is resources/eo_catalog.json)."""
    p = Path(source)
    if p.suffix == ".json":
        if not p.exists():
            from ..utils.vocabulary import RESOURCES_DIR
            p = RESOURCES_DIR / p.name
        d = json.loads(p.read_text(encoding="utf-8"))
        return Catalog(approved=[ApprovedCard(**a) for a in d["approved"]], constructs=list(d["constructs"]),
                       version=d["version"])
    cases = {c.case_id: c for c in read_cases(p / "cases.jsonl")}
    return build_catalog(read_cards(p / "cards.json"), read(p / "decisions.jsonl"), cases)


def main(argv: list[str] | None = None) -> int:
    """Print the approved catalog of a dashboard folder as a JSON snapshot (to store as resources/eo_catalog.json)."""
    import argparse
    import sys
    ap = argparse.ArgumentParser()
    ap.add_argument("cards_dir")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    print(load_catalog(a.cards_dir).to_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def guidance(catalog: Catalog, max_example_chars: int = 220) -> str:
    """System-prompt section: the approved constructs, how to write each, one approved example each."""
    if not catalog.constructs:
        return ""
    by_card = {a.card_id: a for a in catalog.approved}
    lines = [
        "",
        f"APPROVED EXTENSION CONSTRUCTS (catalog {catalog.version})",
        "Some provisions are not a must / may / must-not on a party, or carry a link the rule fields cannot hold. "
        "For these, add an entry to the top-level list `eo_statements` (and use the rule fields below), IN ADDITION "
        "to the rules you extract, never instead of them: a provision that is also a duty, permission or "
        "prohibition is still extracted as that rule. Each statement needs `quote`: the provision's words copied "
        "exactly from the current chunk (at least 6 words). Use only the constructs listed here.",
        "Keep a rule's dates and conditions on the rule as constraints ('until <date>', 'from <date>', "
        "'provided that ...', 'where ...'): a statement about the same provision repeats them, it never takes "
        "them over, and a rule never loses a constraint because a statement holds it.",
        "A provision that grants or keeps a right for a party ('may', 'without prejudice to the right of ... to "
        "...') is still extracted as a permission for that party, even when a statement also records it.",
        "So is a provision that lifts or relaxes another rule ('... shall be suspended until <date>', '... shall "
        "not apply to ...', 'by way of derogation from ...'): extract the permission for the party it relieves, "
        "with its dates and conditions; an exception or validity statement records the link, it never replaces "
        "the permission.",
    ]
    for key in catalog.constructs:
        spec = CONSTRUCTS[key]
        names = [by_card[c].name for c in spec["cards"] if c in by_card]
        pool = [q for c in spec["cards"] if c in by_card for q in by_card[c].quotes]
        ex = next((q for q in pool if q["quote"][:1].isupper()), pool[0] if pool else None)   # a whole sentence first
        if spec["where"] == "eo_statements":
            head = (f"- construct \"{key}\" ({'; '.join(names)}): kind one of {', '.join(spec['kinds'])}. "
                    f"{spec['fill']}")
        else:
            head = f"- rule field `{key}` ({'; '.join(names)}): {spec['fill']}"
        lines.append(head)
        if ex:
            q = ex["quote"] if len(ex["quote"]) <= max_example_chars else ex["quote"][:max_example_chars] + " ..."
            lines.append(f"  approved example ({ex['CELEX']}): \"{q}\"")
    return "\n".join(lines)


def affected_chunks(catalog: Catalog, chunk_texts: dict[str, tuple[str, str]]) -> dict[str, list[str]]:
    """chunk_id -> approved case ids whose quote lies in that chunk (chunk_texts: chunk_id -> (CELEX, text))."""
    from .record import norm
    out: dict[str, list[str]] = {}
    normed = {cid: (celex, norm(t)) for cid, (celex, t) in chunk_texts.items()}
    for a in catalog.approved:
        for q in a.quotes:
            nq = norm(q["quote"])
            for cid, (celex, t) in normed.items():
                if celex == q["CELEX"] and nq and nq in t:
                    out.setdefault(cid, []).append(q["case_id"])
    return {k: sorted(set(v)) for k, v in sorted(out.items())}
