"""Which concepts of the merged ontology can be the same entity (second supervisor
feedback, d).

The merge joins names by key and by embedding similarity; what it misses are the
spellings of one entity that share no key: `EU_Commission` / `European_Commission`,
`EUParliament` / `European_Parliament`, `ECourtOfAuditors` / `Court_of_Auditors`,
`EC`. This module compares the concepts two by two with independent signals and
decides, per pair, between "same entity, merge now" and "maybe, ask a person".

Signals of a pair (a, b):

  strong_id          same Wikidata QID or EuroVoc / EU authority IRI, relation exact,
                     and both links are trusted: gazetteer, applied by the policy
                     (exact name match) or confirmed by a person
                     (utils/concept_linking.py). Same core type.          -> merge
  gazetteer_variant  a is a gazetteer entity and b is a spelling of it with an
                     institutional prefix: 'EU_Commission', 'EUParliament',
                     'ECourtOfAuditors' (prefix dropped -> 'Commission', or expanded
                     -> 'European Commission', both resolve to the gazetteer entity).
                     When the two readings point to different entities
                     ('ECouncil': Council or European Council) it is only a
                     candidate. Same core type. Also when the gazetteer entity
                     is not in the ontology yet ('ECentralBank' ->
                     European_Central_Bank).                            -> merge
  same_id            same identifier, relation exact, but a link is pending (an LLM
                     chose it)                                          -> candidate
  prefix_variant     same name once the prefixes are removed on both sides
                     ('Union's_macro-financial_assistance' / 'MacroFinancialAssistance')
                                                                        -> candidate
  acronym            an all-caps name is the initials of the other ('EC' / 'European
                     Commission'); never merged automatically, and marked
                     `ambiguous` when it fits several concepts           -> candidate
  shared_quote       both rest on the same sentence of the same chunk     (score only)

Blockers: different core type (Party / Asset / Legal_extension), different numbers
in the names (`EGF` / `EGF2016`), a `keep_distinct` decision of a person.

Pairs that merge are applied by the refinement (renames with an
`entities_merged_by_id` / `entities_merged_by_variant` event, actor `merger`); the
canonical name is the gazetteer one, else the one with more support. Candidates are
grouped into clusters (connected pairs) and written to
data/08_reporting/entity_candidates.json with what a person needs to decide: type,
kind, links, quotes, rules that use each member; they are resolved with the curation
decisions `merge_entities` and `keep_distinct`.
"""
from __future__ import annotations

import re
from collections import defaultdict
from itertools import combinations
from typing import Any

from .concept_linking import LINK_TARGETS, effective_link
from .entity_linking import Gazetteer
from .ontology_merge_common.entity_resolution import group_key, norm_tokens

AUTO_SIGNALS = ("strong_id", "gazetteer_variant")
SCORES = {"strong_id": 1.0, "gazetteer_variant": 0.9, "same_id": 0.6, "prefix_variant": 0.6, "acronym": 0.4}
SHARED_QUOTE_BONUS = 0.2
AMBIGUOUS_ACRONYM_FACTOR = 0.5
TRUSTED = ("gazetteer", "applied", "confirmed", "manual")
# institutional prefixes of a spelling: 'EU_', 'European_', 'Union's', 'E' + Name
PREFIX_TOKENS = {"eu", "european", "union", "e", "the"}
ACRONYM = re.compile(r"[A-Z]{2,6}")
_STOP = {"of", "the", "and", "for", "on", "in"}
MAX_QUOTES = 2
MAX_PREFIXES = 2       # 'EU_European_...'


# ------------------------------------------------------------------ names
def _tokens(name: str) -> list[str]:
    return norm_tokens(str(name).replace("’", "'"))


def strip_prefix(name: str) -> list[str]:
    """Tokens of the name without leading institutional prefixes ('Union's' too)."""
    toks = _tokens(name)
    i = 0
    while i < len(toks) - 1 and toks[i] in PREFIX_TOKENS:
        i += 1
        if i < len(toks) - 1 and toks[i] == "s" and toks[i - 1] == "union":    # Union's
            i += 1
    return toks[i:]


def _digits(name: str) -> set[str]:
    return set(re.findall(r"\d+", str(name)))


# 'EU_' / 'European_' / 'Union's_' / 'E' + capitalised word, on the original spelling
_PREFIX_RE = re.compile(r"^(?:EU|European|european|Union(?:['’]s)?|union|E(?=[A-Z][a-z]))(?=[_\s]|[A-Z])[_\s]*")


def _rest_text(name: str) -> str | None:
    """'EU_Commission' -> 'Commission', 'ECourtOfAuditors' -> 'CourtOfAuditors' (None when
    there is no prefix to drop). The spelling is kept: the gazetteer matches it."""
    rest, n = str(name).strip(), 0
    while n < MAX_PREFIXES:
        new = _PREFIX_RE.sub("", rest, count=1)
        if new == rest or not new:
            break
        rest, n = new, n + 1
    return rest.replace("_", " ") if n else None


def gazetteer_readings(name: str, gazetteer: Gazetteer) -> set[str]:
    """Gazetteer entities a prefixed spelling can stand for: the prefix dropped
    ('Commission') or read as 'European' ('European Commission')."""
    rest = _rest_text(name)
    if not rest:
        return set()
    hits = set()
    for reading in (rest, f"European {rest}", f"European Union {rest}"):
        e = gazetteer.lookup(reading)
        if e:
            hits.add(e.name)
    return hits


def initials(name: str) -> str:
    return "".join(t[0] for t in _tokens(name) if t not in _STOP and t)


# ------------------------------------------------------------------ concepts
def concept_info(name: str, cls: dict, gazetteer: Gazetteer, links: dict,
                 decisions: dict | None = None) -> dict:
    """What identity needs to know about a concept of the merged ontology."""
    entry = gazetteer.lookup(name)
    ids = {}
    for target in LINK_TARGETS:
        link = effective_link([name], target, links, decisions)
        if link and link.get("relation", "exact") == "exact":
            ids[target] = {"id": link["id"], "status": link["status"], "method": link.get("method")}
    if entry:      # the gazetteer's own identifiers are trusted
        if entry.wikidata:
            ids["wikidata"] = {"id": entry.wikidata, "status": "gazetteer", "method": "gazetteer"}
        if entry.iri:
            ids.setdefault("eurovoc", {"id": entry.iri, "status": "gazetteer", "method": "gazetteer"})
    quotes = [(p.get("chunk_id"), p.get("quote")) for p in cls.get("provenance") or [cls.get("source") or {}]
              if isinstance(p, dict) and p.get("quote")]
    return {"name": name, "type": cls.get("type"), "kind": cls.get("kind"),
            "gazetteer": entry.name if entry and entry.name == name else None,
            "ids": ids, "quotes": quotes[:MAX_QUOTES * 3],
            "support": int((cls.get("support") or {}).get("chunks", 1) or 1)}


def pair_signals(a: dict, b: dict, gazetteer: Gazetteer) -> list[str]:
    signals = []
    for target in LINK_TARGETS:
        ia, ib = a["ids"].get(target), b["ids"].get(target)
        if ia and ib and ia["id"] == ib["id"]:
            trusted = ia["status"] in TRUSTED and ib["status"] in TRUSTED
            signals.append("strong_id" if trusted else "same_id")
    for x, y in ((a, b), (b, a)):
        if y["gazetteer"] and not x["gazetteer"]:
            readings = gazetteer_readings(x["name"], gazetteer)
            if readings == {y["gazetteer"]}:
                signals.append("gazetteer_variant")
            elif y["gazetteer"] in readings:
                signals.append("prefix_variant")         # 'ECouncil': Council or European Council
    sa, sb = strip_prefix(a["name"]), strip_prefix(b["name"])
    if sa and sa == sb and group_key("class", a["name"]) != group_key("class", b["name"]):
        signals.append("prefix_variant")
    for x, y in ((a, b), (b, a)):
        if ACRONYM.fullmatch(x["name"]) and len(_tokens(y["name"])) > 1 and initials(y["name"]) == x["name"].lower():
            signals.append("acronym")
    return list(dict.fromkeys(signals))


def _blocked(a: dict, b: dict) -> str | None:
    if a["gazetteer"] and b["gazetteer"]:
        return "two gazetteer entities"       # Council / European_Council
    if a["type"] and b["type"] and a["type"] != b["type"]:
        return "different core type"
    if _digits(a["name"]) != _digits(b["name"]):
        return "different numbers"
    return None


def _shared_quote(a: dict, b: dict) -> bool:
    return bool(set(a["quotes"]) & set(b["quotes"]))


def _canonical(members: list[dict]) -> str:
    gaz = [m["name"] for m in members if m["gazetteer"]]
    if gaz:
        return gaz[0]
    return sorted(members, key=lambda m: (-m["support"], len(m["name"]), m["name"]))[0]["name"]


# ------------------------------------------------------------------ main
def find_identities(concepts: list[dict], gazetteer: Gazetteer,
                    keep_distinct: list[list[str]] | None = None) -> tuple[list[dict], list[dict]]:
    """(merges, candidate pairs) over `concepts` (concept_info records).

    merges: [{members, into, signals}] for pairs with an automatic signal; a concept
    joins at most one merge (the strongest). candidate pairs: [{a, b, signals, score,
    ambiguous}] for the rest, with the blocked and `keep_distinct` pairs left out."""
    distinct = {frozenset(p) for group in keep_distinct or [] for p in combinations(group, 2)}
    acronym_hits: dict[str, int] = defaultdict(int)
    pairs = []
    for a, b in combinations(concepts, 2):
        if frozenset((a["name"], b["name"])) in distinct or _blocked(a, b):
            continue
        signals = pair_signals(a, b, gazetteer)
        if not signals:
            continue
        if "acronym" in signals:
            acronym_hits[a["name"] if ACRONYM.fullmatch(a["name"]) else b["name"]] += 1
        pairs.append((a, b, signals))

    merges: dict[str, dict] = {}       # member name -> merge
    candidates = []
    for a, b, found in sorted(pairs, key=lambda p: -max(SCORES.get(s, 0) for s in p[2])):
        signals = list(found)
        auto = [s for s in signals if s in AUTO_SIGNALS]
        same_kind = not a["kind"] or not b["kind"] or a["kind"] == b["kind"]
        if auto and (same_kind or "gazetteer_variant" in auto) and not (a["name"] in merges or b["name"] in merges):
            into = _canonical([a, b])
            m = {"members": sorted([a["name"], b["name"]]), "into": into, "signals": signals}
            merges[a["name"]] = merges[b["name"]] = m
            continue
        acr = next((n for n in (a["name"], b["name"]) if ACRONYM.fullmatch(n)), None)
        ambiguous = "acronym" in signals and acronym_hits.get(acr, 0) > 1
        score = max(SCORES.get(s, 0) for s in signals) * (AMBIGUOUS_ACRONYM_FACTOR if ambiguous else 1.0)
        if _shared_quote(a, b):
            signals = [*signals, "shared_quote"]
            score += SHARED_QUOTE_BONUS
        candidates.append({"a": a["name"], "b": b["name"], "signals": signals,
                           "score": round(min(score, 1.0), 2), "ambiguous": ambiguous})
    # a prefixed spelling of a gazetteer entity that is not in the ontology yet
    present = {c["name"] for c in concepts}
    distinct_names = {n for group in keep_distinct or [] for n in group}
    for c in concepts:
        if c["gazetteer"] or c["name"] in merges or c["name"] in distinct_names:
            continue
        readings = gazetteer_readings(c["name"], gazetteer)
        if len(readings) == 1:
            entity = gazetteer.entries[next(iter(readings))]
            if entity.name not in present and (not c["type"] or c["type"] == entity.core_type):
                merges[c["name"]] = {"members": sorted([c["name"], entity.name]), "into": entity.name,
                                     "signals": ["gazetteer_variant"]}
    unique = list({id(m): m for m in merges.values()}.values())
    return unique, candidates


def candidate_clusters(pairs: list[dict], info: dict[str, dict], rename: dict[str, Any] | None = None,
                       rules_of: dict[str, int] | None = None) -> list[dict]:
    """Group candidate pairs into clusters (connected names, after the merges and renames
    of the refinement) with what a person needs to decide."""
    rename = rename or {}

    def final(n: str) -> str:
        seen = set()
        while n in rename and rename[n] and n not in seen:
            seen.add(n)
            n = rename[n]
        return n

    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    kept = []
    for p in pairs:
        a, b = final(p["a"]), final(p["b"])
        if a == b:
            continue
        parent[find(a)] = find(b)
        kept.append({**p, "a": a, "b": b})
    groups: dict[str, list[dict]] = defaultdict(list)
    for p in kept:
        groups[find(p["a"])].append(p)
    clusters = []
    for pairs_ in groups.values():
        names = sorted({n for p in pairs_ for n in (p["a"], p["b"])})
        members = []
        for n in names:
            i = info.get(n) or {"name": n}
            members.append({"name": n, "type": i.get("type"), "kind": i.get("kind"),
                            "gazetteer": bool(i.get("gazetteer")), "ids": i.get("ids") or {},
                            "quotes": [{"chunk_id": c, "quote": q} for c, q in (i.get("quotes") or [])[:MAX_QUOTES]],
                            "rules": (rules_of or {}).get(n, 0), "support": i.get("support")})
        # two gazetteer entities in one cluster ('EC': Commission or Council): no single answer
        gazetteer_members = [m for m in members if m["gazetteer"]]
        proposed = None if len(gazetteer_members) > 1 else _canonical(
            [{"name": m["name"], "gazetteer": m["gazetteer"], "support": m["support"] or 0} for m in members])
        clusters.append({"id": "cand_" + "_".join(group_key("class", n) for n in names)[:80],
                         "members": members, "pairs": pairs_, "proposed_canonical": proposed,
                         "score": max(p["score"] for p in pairs_),
                         "ambiguous": any(p["ambiguous"] for p in pairs_)})
    return sorted(clusters, key=lambda c: -c["score"])
