"""Deterministic refinement of the merged ontology.

Input: the global merged ontology (data/06_models/eurlex_odrl_ontology_merged.json).
Output: a refined ontology with a TBox/ABox split, plus a report.

Steps (no LLM involved; Wikidata is optional and off by default):
  1. remove ODRL meta-model leakage (AuditDuty, ...PermissionTarget)
  2. split composite parties (EuropeanParliamentAndCouncil)
  3. rename known entities to their gazetteer name and merge duplicates
     (SolidarityFund / EU Solidarity Fund -> European_Union_Solidarity_Fund);
     merge the spellings of one entity found by utils/entity_identity.py (same
     trusted identifier, or a prefixed spelling of a gazetteer entity:
     EU_Commission -> European_Commission); the uncertain pairs go to
     `report["identity"]["candidates"]` (data/08_reporting/entity_candidates.json)
  4. resolve type, is_a and kind for every entity (gazetteer > declared is_a >
     head-noun keyword > declared type); optionally confirm low-confidence
     kinds against Wikidata (P31 vs P279)
  5. split entities into `classes` (kind=class) and `individuals`
  6. canonical actions (+ action_object), structured constraints, canonical
     relations; merge rules/relationships that became identical
  7. consistency report: rule-slot typing, undefined references, isolated
     entities, low-confidence decisions for human review
  8. review layers (utils/review_layers.py): every element gets a
     `review_status`; `split_review_layers` writes the core ontology and the
     unreviewed layer (elements only from chunks that never passed review)
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ...utils.changelog import change, class_target, stamp
from ...utils.concept_linking import apply_links, link_decisions, load_links
from ...utils.entity_identity import candidate_clusters, concept_info, find_identities
from ...utils.entity_linking import WikidataLinker, load_gazetteer
from ...utils.ontology_normalize import CORE_ENTITIES, split_composite, type_entity
from ...utils.ontology_schema import RULE_KINDS
from ...utils.provenance import evidence_of, merge_evidence
from ...utils.review_layers import assign_review_status, layer_counts, split_layers
from ...utils.review_layers import load_chunk_reviews as _load_chunk_reviews
from ...utils.vocabulary import load_vocabulary

MAX_DESCRIPTIONS = 3
MAX_EVIDENCE = 10      # evidence items kept per entity, rule and constraint


def _dicts(value: Any) -> list[dict]:
    return [i for i in value if isinstance(i, dict)] if isinstance(value, list) else []


def _support(obj: dict) -> dict:
    s = obj.get("support")
    if isinstance(s, dict):
        return {k: int(v) for k, v in s.items() if isinstance(v, (int, float))}
    if isinstance(s, (int, float)):
        return {"chunks": int(s)}
    return {"chunks": 1}


def _add_support(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0) + v
    return out


def load_merged_ontology(input_path: str) -> dict:
    return json.loads(Path(input_path).read_text(encoding="utf-8"))


def rule_id(kind: str, rule: dict) -> str:
    """Stable id of a rule: same action, object, party and asset -> same id."""
    key = "|".join(str(rule.get(k) or "") for k in ("action", "action_object", "party", "asset"))
    prefix = {"permissions": "permission", "prohibitions": "prohibition", "duties": "duty"}[kind]
    return f"{prefix}_{hashlib.sha1(f'{kind}|{key}'.encode()).hexdigest()[:12]}"


def _item_id(kind: str, subject: str) -> str:
    return f"{kind}:{hashlib.sha1(subject.encode()).hexdigest()[:10]}"


def load_concept_links(path: str | None) -> dict:
    """Concept links (Wikidata / EuroVoc) written by scripts/link_concepts.py, {} if absent."""
    return load_links(path)


def load_chunk_reviews(directory: str | None) -> dict:
    """Review verdict per chunk, from the partition merge provenance (`chunk_reviews`)."""
    return _load_chunk_reviews(directory)


def extract_entity_candidates(report: dict) -> dict:
    """The identity part of the refinement report: merges done and candidate clusters
    for a person (data/08_reporting/entity_candidates.json)."""
    return report.get("identity") or {"merged": [], "candidates": [], "counts": {}}


def split_review_layers(refined: dict) -> tuple[dict, dict]:
    """(core ontology, unreviewed layer) of a refined ontology with review_status."""
    return split_layers(refined)


def load_curation(path: str | None) -> list[dict]:
    """Accepted curation decisions (JSONL written by the MCP server / scripts/curation.py).
    Only `status: accepted` lines are applied; pending and rejected ones are ignored."""
    if not path or not Path(path).exists():
        return []
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            if d.get("status") == "accepted":
                out.append(d)
    return out


def refine_ontology(merged: dict, wikidata: dict | None = None,
                    vocabulary_path: str | None = None,
                    curation: list[dict] | None = None,
                    min_documents_for_class: int = 3,
                    links: dict | None = None,
                    chunk_reviews: dict | None = None,
                    layers: str = "split") -> tuple[dict, dict]:
    """See module docstring. `curation` holds accepted decisions (set_typing,
    merge_entities, keep_distinct, remove_rule, promote_class, demote_class,
    accept_link, reject_link, set_link, ...); they are applied last, so a person's
    decision always wins over heuristics.
    Classes supported by fewer than `min_documents_for_class` acts get
    status `candidate` (kept, flagged) unless promoted by a decision.
    `links` (scripts/link_concepts.py, via load_concept_links) adds Wikidata /
    EuroVoc links; gazetteer identifiers are never overwritten.
    `chunk_reviews` (load_chunk_reviews) says why each unapproved chunk is out;
    `layers`: 'split' (core = elements with approved support, see
    utils/review_layers.py) or 'all' (everything in the core, as before).
    The output holds both layers, each element with its `review_status`."""
    curation = curation or []
    links = links or {}
    vocab = load_vocabulary(vocabulary_path)
    gazetteer = load_gazetteer(None, vocabulary_path)
    wikidata = wikidata or {}
    linker = None
    if wikidata.get("enabled"):
        linker = WikidataLinker(wikidata["cache_path"], wikidata["user_agent"],
                                int(wikidata.get("max_lookups", 200)))

    changes: Counter = Counter()
    log: dict[str, list] = defaultdict(list)
    events: list[dict] = []      # before/after change events (utils/changelog.py)

    # ---------------------------------------------------- 1-3: names
    rename: dict[str, str | None] = {}           # old name -> new name (None = removed)
    composites: dict[str, list[str]] = {}
    for cls in _dicts(merged.get("classes")):
        name = cls.get("name")
        if not isinstance(name, str):
            continue
        leak = vocab.metamodel_leakage(name)
        if leak:
            rename[name] = None
            changes["leakage_removed"] += 1
            log["leakage_removed"].append(leak)
            events.append(change("leakage_removed", leak, target=class_target(name), before=name))
            continue
        parts = split_composite(name, gazetteer)
        if parts:
            composites[name] = parts
            rename[name] = None
            changes["composite_split"] += 1
            log["composite_split"].append(f"{name} -> {parts}")
            events.append(change("composite_split", name, target=class_target(name),
                                 before=name, after=parts))
            continue
        hit = gazetteer.lookup(name)
        if hit and hit.name != name:
            rename[name] = hit.name
            changes["renamed_to_gazetteer"] += 1
            log["renamed_to_gazetteer"].append(f"{name} -> {hit.name}")
            events.append(change("renamed_to_gazetteer", name, target=class_target(name),
                                 before=name, after=hit.name))

    # same entity under several spellings (utils/entity_identity.py): the pairs with
    # an automatic signal are merged now, the others become candidates for a person
    decisions = link_decisions(curation)
    info: dict[str, dict] = {}
    for cls in _dicts(merged.get("classes")):
        name = cls.get("name")
        if not isinstance(name, str) or rename.get(name, name) is None:
            continue
        current = rename.get(name) or name
        if current not in info:
            info[current] = concept_info(current, cls, gazetteer, links, decisions)
    keep_distinct = [d["entities"] for d in curation if d.get("type") == "keep_distinct" and d.get("entities")]
    identity_merges, identity_pairs = find_identities(list(info.values()), gazetteer, keep_distinct)
    for m in identity_merges:
        code = "entities_merged_by_id" if "strong_id" in m["signals"] else "entities_merged_by_variant"
        for member in m["members"]:
            if member == m["into"]:
                continue
            for original, now in list(rename.items()) + [(member, member)]:
                if (now or original) == member:
                    rename[original] = m["into"]
            changes[code] += 1
            log[code].append(f"{member} -> {m['into']} ({', '.join(m['signals'])})")
            events.append(change(code, ", ".join(m["signals"]), actor="merger", target=class_target(member),
                                 before=member, after=m["into"]))

    # curated merges: every listed name is renamed to the target
    for d in curation:
        if d.get("type") == "merge_entities":
            for n in d.get("entities", []):
                if n != d["into"]:
                    rename[n] = d["into"]
                    changes["curated_merge"] += 1
                    events.append(change("curated_merge", str(d.get("id") or d.get("rationale") or ""),
                                         actor="human", target=class_target(n),
                                         before=n, after=d["into"]))

    def resolve(name: Any) -> str | None:
        if not isinstance(name, str) or not name.strip():
            return None
        if name in rename:
            return rename[name]
        if vocab.metamodel_leakage(name):
            return None
        hit = gazetteer.lookup(name)
        return hit.name if hit else name

    def expand(name: Any) -> list[str]:
        if isinstance(name, str) and name in composites:
            return composites[name]
        r = resolve(name)
        return [r] if r else []

    # ---------------------------------------------------- 4: entities
    entities: dict[str, dict] = {}
    for cls in _dicts(merged.get("classes")):
        target = resolve(cls.get("name"))
        if not target:
            continue
        e = entities.setdefault(target, {"name": target, "descriptions": [], "support": {},
                                         "type_votes": Counter(), "is_a_votes": Counter(),
                                         "kind_votes": Counter(), "variants": [], "sources": set(),
                                         "provenance": []})
        e["variants"].append(cls["name"])
        for b in cls.get("broader") or []:
            e.setdefault("broader", set()).add(resolve(b))   # None (removed, composite) is dropped later
        e["sources"].update(cls.get("sources") or [])
        e["provenance"] = merge_evidence(e["provenance"], evidence_of(cls), MAX_EVIDENCE)
        sup = _support(cls)
        e["support"] = _add_support(e["support"], sup)
        weight = sup.get("chunks", 1)
        if cls.get("type"):
            e["type_votes"][cls["type"]] += weight
        if cls.get("is_a"):
            e["is_a_votes"][cls["is_a"]] += weight
        if cls.get("kind"):
            e["kind_votes"][cls["kind"]] += weight
        for piece in str(cls.get("description") or "").split(" | "):
            if piece and piece not in e["descriptions"] and len(e["descriptions"]) < MAX_DESCRIPTIONS:
                e["descriptions"].append(piece)
    # composite parts must exist as entities
    for parts in composites.values():
        for p in parts:
            entities.setdefault(p, {"name": p, "descriptions": [], "support": {}, "type_votes": Counter(),
                                    "is_a_votes": Counter(), "kind_votes": Counter(), "variants": [],
                                    "sources": set()})

    review_queue = []
    typed: dict[str, dict] = {}
    for name, e in entities.items():
        declared_type = e["type_votes"].most_common(1)[0][0] if e["type_votes"] else None
        declared_is_a = e["is_a_votes"].most_common(1)[0][0] if e["is_a_votes"] else None
        declared_kind = e["kind_votes"].most_common(1)[0][0] if e["kind_votes"] else None
        if len(e["type_votes"]) > 1:
            log["type_vote_conflict"].append(f"{name}: {dict(e['type_votes'])}")
        t = type_entity(name, " ".join(e["descriptions"]), vocab, gazetteer,
                        declared_type, declared_is_a, declared_kind)
        if linker and t.get("type_source") != "gazetteer" and t["kind_confidence"] == "low":
            kind, info = linker.kind_of(name)
            if kind:
                t["kind"], t["kind_confidence"] = kind, "medium"
                t["wikidata"] = info["qid"]
                changes["kind_from_wikidata"] += 1
        if declared_type and declared_type != t["type"]:
            changes["retyped"] += 1
            log["retyped"].append(f"{name}: {declared_type} -> {t['type']} ({t['type_source']})")
            events.append(change("retyped", str(t["type_source"]), target=class_target(name) + ".type",
                                 before=declared_type, after=t["type"]))
        if declared_kind != t["kind"]:
            changes[f"kind_set_{t['kind']}"] += 1
        if t["kind_confidence"] == "low" and t["kind"] == "individual":
            review_queue.append({"id": _item_id("entity_kind", name), "kind": "entity_kind",
                                 "subject": name, "question": "individual or class?",
                                 "current": {"kind": t["kind"], "is_a": t["is_a"]},
                                 "evidence": t.get("type_source")})
        if len(e["type_votes"]) > 1 and t.get("type_source") != "gazetteer":
            review_queue.append({"id": _item_id("type_conflict", name), "kind": "type_conflict",
                                 "subject": name, "question": "which core type and upper class?",
                                 "current": {"type": t["type"], "is_a": t["is_a"]},
                                 "evidence": f"generator votes {dict(e['type_votes'])}; {t.get('type_source')}"})
        typed[name] = t

    # curated typing overrides (a person's decision wins over every heuristic)
    for d in curation:
        if d.get("type") == "set_typing" and d.get("entity") in typed:
            t = typed[d["entity"]]
            before = {k: t.get(k) for k in ("type", "is_a", "kind")}
            if d.get("is_a") in vocab.upper:
                t["is_a"], t["type"] = d["is_a"], vocab.core_type_of(d["is_a"])
            elif d.get("type_value") in vocab.core_types:
                t["type"] = d["type_value"]
            if d.get("kind") in ("class", "individual"):
                t["kind"] = d["kind"]
            t["type_source"], t["kind_confidence"] = "curated", "high"
            changes["curated_typing"] += 1
            events.append(change("curated_typing", str(d.get("id") or ""), actor="human",
                                 target=class_target(d["entity"]), before=before,
                                 after={k: t.get(k) for k in ("type", "is_a", "kind")}))

    hierarchy = class_hierarchy(entities, typed, changes, log)
    events.extend(hierarchy_drop_events(_dicts(merged.get("classes")), resolve, log))

    # ---------------------------------------------------- 6: rules
    rules: dict[str, dict[tuple, dict]] = {k: {} for k in RULE_KINDS}
    rm = merged.get("rights_model") or {}
    for kind in RULE_KINDS:
        for rule in _dicts(rm.get(kind)):
            parties = expand(rule.get("party"))
            if not parties:
                changes["rule_dropped_party"] += 1
                continue
            asset = resolve(rule.get("asset")) if rule.get("asset") else None
            if rule.get("asset") and not asset:
                changes["rule_asset_cleared"] += 1
            norm = vocab.normalize_action(rule.get("action"), rule.get("action_label"))
            obj = rule.get("action_object") or norm["action_object"] or None
            if norm["action"] != rule.get("action"):
                changes["action_normalized"] += 1
            constraints = []
            for c in _dicts(rule.get("constraints")):
                sc = vocab.structure_constraint(c)
                if sc:
                    if evidence_of(c):
                        sc["provenance"] = evidence_of(c)
                    constraints.append(sc)
                    if "left_operand" not in c:
                        changes["constraint_structured"] += 1
            for party in parties:
                key = (norm["action"], obj, party, asset)
                entry = rules[kind].setdefault(key, {
                    "action": norm["action"], "action_object": obj,
                    "action_label": norm["action_label"], "action_controlled": norm["controlled"],
                    "odrl_parent_action": norm["included_in"],
                    "party": party, "asset": asset, "constraints": [], "support": {}})
                if entry["support"]:
                    changes["rule_merged"] += 1
                entry["support"] = _add_support(entry["support"], _support(rule))
                entry.setdefault("sources", set()).update(rule.get("sources") or [])
                entry["provenance"] = merge_evidence(entry.get("provenance", []), evidence_of(rule),
                                                     MAX_EVIDENCE)
                if rule.get("provision"):
                    entry.setdefault("provision", rule["provision"])
                # every label / provision of rules that became identical is kept
                for field, values in (("action_labels", rule.get("action_labels") or [rule.get("action_label")]),
                                      ("provisions", rule.get("provisions") or [rule.get("provision")])):
                    for v in values:
                        if v and v not in entry.setdefault(field, []):
                            entry[field].append(v)
                by_key = {(c["left_operand"], c["operator"], c["right_operand"]): c
                          for c in entry["constraints"]}
                for c in constraints:
                    k = (c["left_operand"], c["operator"], c["right_operand"])
                    if k in by_key:
                        merged_prov = merge_evidence(by_key[k].get("provenance", []),
                                                     c.get("provenance", []), MAX_EVIDENCE)
                        if merged_prov:
                            by_key[k]["provenance"] = merged_prov
                    else:
                        c = dict(c)
                        entry["constraints"].append(c)
                        by_key[k] = c

    # ---------------------------------------------------- relations
    relationships: dict[tuple, dict] = {}
    for rel in _dicts(merged.get("relationships")):
        for src in expand(rel.get("source")):
            for tgt in expand(rel.get("target")):
                relation, s_, t_, controlled = vocab.normalize_relation(rel.get("relation"), src, tgt)
                if not relation or s_ == t_:
                    changes["relationship_dropped"] += 1
                    continue
                if relation != rel.get("relation") or s_ != src:
                    changes["relation_normalized"] += 1
                key = (s_, relation, t_)
                entry = relationships.setdefault(key, {"source": s_, "relation": relation, "target": t_,
                                                       "description": rel.get("description", ""),
                                                       "relation_controlled": controlled, "support": {}})
                entry["support"] = _add_support(entry["support"], _support(rel))
    # derived links: "EGF_Mobilization concerns EGF"
    for name, t in typed.items():
        rel_ind = t.get("related_individual")
        if rel_ind and rel_ind in typed and rel_ind != name:
            relationships.setdefault((name, "concerns", rel_ind), {
                "source": name, "relation": "concerns", "target": rel_ind,
                "description": "derived from the entity name", "relation_controlled": True,
                "support": {}, "derived": True})
            changes["derived_relationship"] += 1

    # ---------------------------------------------------- patterns, examples
    patterns = []
    for p in _dicts(merged.get("legal_patterns")):
        ents = []
        for e in p.get("entities_involved") or []:
            ents += expand(e)
        ents = list(dict.fromkeys(ents))
        if len(ents) >= 2:
            patterns.append({**p, "entities_involved": ents})
        else:
            changes["pattern_dropped"] += 1
    examples = []
    for ex in _dicts(merged.get("example_instances")):
        target = resolve(ex.get("entity"))
        if target:
            examples.append({**ex, "entity": target})

    # ---------------------------------------------------- 5: TBox / ABox
    promoted = {d["entity"] for d in curation if d.get("type") == "promote_class"}
    demoted = {d["entity"] for d in curation if d.get("type") == "demote_class"}
    classes, individuals = [], []
    for name, e in entities.items():
        t = typed[name]
        record = {"name": name, "type": t["type"], "is_a": t["is_a"],
                  "description": " | ".join(e["descriptions"]),
                  "support": e["support"], "type_source": t.get("type_source"),
                  "kind_confidence": t.get("kind_confidence")}
        if e["sources"]:
            record["sources"] = sorted(e["sources"])
            record["support"] = {**record["support"], "documents": len(e["sources"])}
        for k in ("iri", "member_state", "related_individual", "wikidata"):
            if t.get(k) is not None:
                record[k] = t[k]
        if len(e["variants"]) > 1 or set(e["variants"]) - {name}:     # merged or renamed
            record["merged_from"] = sorted(set(e["variants"]))
        if e.get("provenance"):
            record["provenance"] = e["provenance"]
        linked = apply_links(record, links, decisions)
        if linked:
            changes["concept_linked"] += 1
            events.extend(linked)
        if hierarchy.get(name):
            record["broader"] = hierarchy[name]
        if t["kind"] == "individual":
            record["instance_of"] = record.pop("is_a")
            individuals.append(record)
        else:
            docs = int(record["support"].get("documents", 0))
            if name in demoted:
                record["status"] = "candidate"
                events.append(change("curated_demote", name, actor="human",
                                     target=class_target(name) + ".status", after="candidate"))
            elif name in promoted or docs >= min_documents_for_class:
                record["status"] = "accepted"
                if name in promoted and docs < min_documents_for_class:
                    events.append(change("curated_promote", name, actor="human",
                                         target=class_target(name) + ".status",
                                         before="candidate", after="accepted"))
            else:
                record["status"] = "candidate"
                if docs == min_documents_for_class - 1:
                    review_queue.append({
                        "id": _item_id("class_promotion", name), "kind": "class_promotion",
                        "subject": name, "question": f"promote to an accepted class? ({docs} acts, "
                                                     f"threshold {min_documents_for_class})",
                        "current": {"status": "candidate", "is_a": record["is_a"]},
                        "evidence": record.get("description", "")[:300]})
            changes[f"class_{record['status']}"] += 1
            classes.append(record)

    removed_rules = {d["rule_id"] for d in curation if d.get("type") == "remove_rule"}
    rights_model = {}
    for k in RULE_KINDS:
        out = []
        for r in rules[k].values():
            rid = rule_id(k, r)
            if rid in removed_rules:
                changes["curated_rule_removed"] += 1
                events.append(change("curated_rule_removed", rid, actor="human",
                                     target=f"rights_model.{k}[{rid}]",
                                     before={k2: r.get(k2) for k2 in ("action", "party", "asset")}))
                continue
            r = {k: v for k, v in r.items() if k not in ("action_labels", "provisions") or len(v) > 1}
            out.append({**r, "id": rid, "sources": sorted(r.get("sources") or [])})
        rights_model[k] = out

    # rule-slot problems become review items with their rule id
    kinds = {c["name"]: c["type"] for c in classes + individuals}
    for k, rs in rights_model.items():
        for r in rs:
            if kinds.get(r["party"]) not in (None, "Party"):
                review_queue.append({
                    "id": _item_id("rule_slot", r["id"] + "party"), "kind": "rule_slot", "subject": r["id"],
                    "question": f"party '{r['party']}' is typed {kinds.get(r['party'])}: fix the typing, "
                                "or remove the rule?",
                    "current": {k2: r.get(k2) for k2 in ("action", "action_label", "party", "asset")},
                    "evidence": ", ".join(r["sources"][:5])})
            if r.get("asset") and kinds.get(r["asset"]) == "Party":
                review_queue.append({
                    "id": _item_id("rule_slot", r["id"] + "asset"), "kind": "rule_slot", "subject": r["id"],
                    "question": f"asset '{r['asset']}' is a Party: fix the typing, or remove the rule?",
                    "current": {k2: r.get(k2) for k2 in ("action", "action_label", "party", "asset")},
                    "evidence": ", ".join(r["sources"][:5])})

    refined = {
        "ontology_name": merged.get("ontology_name", "EurLex ODRL Ontology") + " (refined)",
        "description": merged.get("description", ""),
        "odrl_alignment": {
            "core_entities": CORE_ENTITIES,
            "extensions": sorted(c["name"] for c in classes if c["type"] == "Legal_extension"),
        },
        "upper_ontology": [{"name": n, "core_type": s["core_type"], "description": s["description"]}
                           for n, s in vocab.upper.items()],
        "classes": sorted(classes, key=lambda c: c["name"]),
        "individuals": sorted(individuals, key=lambda c: c["name"]),
        "relationships": list(relationships.values()),
        "rights_model": rights_model,
        "legal_patterns": patterns,
        "example_instances": examples,
    }

    events.extend(assign_review_status(refined, chunk_reviews, curation, layers))
    rules_of: Counter = Counter()
    for rs in rights_model.values():
        for r in rs:
            rules_of[r["party"]] += 1
            if r.get("asset"):
                rules_of[r["asset"]] += 1
    clusters = candidate_clusters(identity_pairs, info, rename, rules_of)
    consistency = check_consistency(refined)
    if linker:
        linker.save()
    report = {
        "changes": dict(changes),
        "change_log": {k: v for k, v in log.items()},
        "events": stamp(events, stage="refinement"),
        "consistency_issues": consistency,
        "review_queue": review_queue,
        "curation_applied": len(curation),
        "min_documents_for_class": min_documents_for_class,
        "counts": {"classes": len(classes), "individuals": len(individuals),
                   "accepted_classes": sum(1 for c in classes if c.get("status") == "accepted"),
                   "candidate_classes": sum(1 for c in classes if c.get("status") == "candidate"),
                   "relationships": len(relationships),
                   **{k: len(v) for k, v in rights_model.items()}},
        "layers": {"mode": layers, **layer_counts(refined)},
        "identity": {"merged": identity_merges, "candidates": clusters,
                     "counts": {"merged": len(identity_merges), "candidate_clusters": len(clusters),
                                "candidate_pairs": sum(len(c["pairs"]) for c in clusters)}},
    }
    return refined, report


def class_hierarchy(entities: dict[str, dict], typed: dict[str, dict],
                    changes: Counter, log: dict[str, list]) -> dict[str, list[str]]:
    """Narrower -> broader class links (`broader`, from the merge's pair judge), checked:
    both ends must be classes of the same core type (Party / Asset / Legal_extension are disjoint,
    so a cross-type link would make the narrower class unsatisfiable) and the link must not be a
    self-loop (ends merged into one entity). Every link that lies on a cycle is dropped: the
    verdicts contradict each other (A < B < A), so none of them is trusted. The result does not
    depend on the order of the input."""
    up: dict[str, set[str]] = defaultdict(set)
    for name in sorted(entities):
        n_none = sum(1 for x in entities[name].get("broader") or () if x is None)
        if n_none:
            changes["hierarchy_dropped_removed"] += n_none
        for b in sorted(x for x in entities[name].get("broader") or () if x is not None):
            if b == name:
                reason = "self"
            elif b not in typed:
                reason = "undefined"
            elif "individual" in (typed[name]["kind"], typed[b]["kind"]):
                reason = "individual"
            elif typed[name]["type"] != typed[b]["type"]:
                reason = "type_mismatch"
            else:
                up[name].add(b)
                continue
            changes[f"hierarchy_dropped_{reason}"] += 1
            log[f"hierarchy_dropped_{reason}"].append(f"{name} -> {b}")

    def reaches(src: str, dst: str) -> bool:
        stack, seen = [src], set()
        while stack:
            x = stack.pop()
            if x == dst:
                return True
            if x not in seen:
                seen.add(x)
                stack.extend(up.get(x, ()))
        return False

    out: dict[str, list[str]] = {}
    for name in sorted(up):
        keep = []
        for b in sorted(up[name]):
            if reaches(b, name):           # name -> b -> ... -> name
                changes["hierarchy_dropped_cycle"] += 1
                log["hierarchy_dropped_cycle"].append(f"{name} -> {b}")
            else:
                keep.append(b)
        if keep:
            out[name] = keep
            changes["hierarchy_link"] += len(keep)
    return out


def hierarchy_drop_events(classes: list[dict], resolve, log: dict[str, list]) -> list[dict]:
    """One `hierarchy_link_dropped` event per `broader` link the refinement drops (detail: the
    reason). class_hierarchy counts and lists its drops (`hierarchy_dropped_<reason>`, "a -> b");
    a link to a name resolved to nothing (leakage, composite split) reaches it as None, so it is
    read here from the merged classes, with its original name."""
    events: list[dict] = []
    seen: set[tuple] = set()

    def add(reason: str, name: str, broader: str) -> None:
        if (reason, name, broader) not in seen:
            seen.add((reason, name, broader))
            events.append(change("hierarchy_link_dropped", reason, target=class_target(name), before=broader))

    for cls in classes:
        name = resolve(cls.get("name"))
        for b in (cls.get("broader") or []) if name else []:
            if resolve(b) is None:
                add("removed", name, str(b))
    for key in sorted(k for k in log if k.startswith("hierarchy_dropped_")):
        for link in log[key]:
            name, _, broader = link.partition(" -> ")
            add(key.removeprefix("hierarchy_dropped_"), name, broader)
    return events


def check_consistency(onto: dict) -> dict:
    """Rule-slot typing, undefined references and isolated entities."""
    types = {e["name"]: e["type"] for e in onto.get("classes", []) + onto.get("individuals", [])}
    issues: dict[str, list] = defaultdict(list)
    used: set[str] = set()
    for kind, rules in (onto.get("rights_model") or {}).items():
        for r in rules:
            used.update(x for x in (r.get("party"), r.get("asset")) if x)
            if types.get(r["party"]) not in ("Party", None):
                issues["party_not_party"].append(f"{kind}: {r['action']} party={r['party']} ({types.get(r['party'])})")
            if r.get("asset") and types.get(r["asset"]) == "Party":
                issues["asset_is_party"].append(f"{kind}: {r['action']} asset={r['asset']}")
            for x in (r.get("party"), r.get("asset")):
                if x and x not in types:
                    issues["undefined_reference"].append(x)
    for rel in onto.get("relationships", []):
        used.update([rel["source"], rel["target"]])
        for x in (rel["source"], rel["target"]):
            if x not in types:
                issues["undefined_reference"].append(x)
    for p in onto.get("legal_patterns", []):
        used.update(p.get("entities_involved") or [])
    used.update(e.get("entity") for e in onto.get("example_instances", []))
    issues["isolated_entities"] = sorted(set(types) - used)
    issues["undefined_reference"] = sorted(set(issues["undefined_reference"]))
    return {k: v for k, v in issues.items()}


def persist_refined_ontology(refined: dict, report: dict, output_path: str, report_path: str) -> str:
    for path, payload in ((output_path, refined), (report_path, report)):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path
