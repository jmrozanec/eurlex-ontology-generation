"""L1: gold rule rows (+ their enrichment) -> ODRL rules and eo: facts, with a round trip back to gold rows.

Inputs per act
  gold CSV          Claude/results/eval/gold/<CELEX>.csv (gold v3; never changed here)
  enrichment JSON   entities, canonical action, typed constraints, validity / amendment / derogation facts and
                    non-fit notes per gold row (spec: runs/2026-11-28_t17-l1-gold/ENRICHMENT_SPEC.md)
  act text          Claude/results/eval/gold/source/<CELEX>.txt (only to check that quotes are verbatim)

Outputs
  accepted graph    rules, policies, eo: facts, links to entity IRIs (eo:source "gold", eo:status "accepted"), and the
                    entity typing of acts a human has checked (--typing-accepted)
  candidate graph   entity typing of unchecked acts and inferred bearers of rules whose gold assignee is unspecified
  non-fit records   T16 format (one JSON object per line), for everything no approved construct can hold
  round trip        the gold rows read back out of the accepted graph, field by field

Usage (from the project folder):
  uv run python -m eurlex_ontology_generation.ontology_build.gold --gold-dir DIR --enrichment-dir DIR \
      --out DIR [--typing-accepted 32014R0833,32018R1300] [--links-dir DIR --links-accepted CELEX,...] \
      32014R0833 32018R1300 ...
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
from pathlib import Path

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, SKOS, XSD

from ..nonfit.record import CATEGORIES as NONFIT_CATEGORIES
from ..nonfit.record import NonFitRecord, is_anchored, norm, write_jsonl
from ..utils.rdf_export import DEFAULT_BASE_IRI, EU_CURRENCY, ODRL, RULE_CLASS, RULE_LINK, local_name, namespaces, parse_celex
from ..utils.vocabulary import Vocabulary, load_vocabulary
from .schema import CELEX, FD375, QUDT_UNIT, bind_prefixes

RUN_NAME = "gold-ontology"
KIND_OF = {"permission": "permissions", "prohibition": "prohibitions", "duty": "duties"}
TYPE_OF_CLASS = {RULE_CLASS[k]: t for t, k in KIND_OF.items()}
FLAGS = ("exception", "nested_condition", "sanction", "amendment", "validity")
OPERATIONS = {"J", "R", "A", "DEL", "M"}
VALIDITY_KINDS = {"entryIntoForce", "application", "endOfValidity"}
NUMERIC = {"payAmount", "percentage", "count", "elapsedTime"}
NESTED_RULE_PREFIX = "Nested rule, not a constraint: "
LINK_RELATIONS = {"subClassOf", "type", "partOf", "sameAsAct"}
UNITS = {"t": QUDT_UNIT.TONNE, "tonne": QUDT_UNIT.TONNE, "tonnes": QUDT_UNIT.TONNE, "kg": QUDT_UNIT["KiloGM"],
         "kilogrammes": QUDT_UNIT["KiloGM"], "day": QUDT_UNIT.DAY, "days": QUDT_UNIT.DAY,
         "month": QUDT_UNIT.MO, "months": QUDT_UNIT.MO, "year": QUDT_UNIT.YR, "years": QUDT_UNIT.YR}
# Exception rows that T5 found do not fit eo:overrides (results/research/legalruleml-2026-11-24.md section 6.1).
# Rows whose override target is a rule_type `none` row (misfit D) are caught by the builder itself.
EXCEPTION_MISFITS = {
    "32015D1901-005": "A: exception to one condition of the rule, not to the rule",
    "32017D0204-009": "A: exception to part of the object, not to the rule",
    "32014R0833-036": "B: exception to a sanction (liability), needs the sanction construct",
    "32014R0833-039": "C: saving clause that qualifies the rule (different bearer), not a conflict",
    "32018D0559-030": "C: qualification ('but may delegate'), not a conflict",
}


# ----------------------------------------------------------------------------------------------- helpers
def split_pieces(cell: str) -> list[str]:
    return [p.strip() for p in (cell or "").split(" ; ") if p.strip()]


def split_ids(cell: str) -> list[str]:
    return [p.strip() for p in re.split(r"\s*;\s*", cell or "") if p.strip()]


def split_flags(cell: str) -> set[str]:
    return {p.strip() for p in (cell or "").split(";") if p.strip()}


def read_gold(gold_dir: Path, celex: str) -> list[dict]:
    with open(Path(gold_dir) / f"{celex}.csv", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------------------------------- enrichment checks
def check_enrichment(rows: list[dict], enr: dict, act_text: str, vocab: Vocabulary) -> list[str]:
    """Problems in an enrichment file: missing rows, undefined names, values not in the vocabulary, quotes
    that are not verbatim. Returned as readable lines; the build still runs (bad items fall back)."""
    out: list[str] = []
    text_n = norm(act_text)
    ents = {e.get("name"): e for e in enr.get("entities", [])}
    if len(ents) != len(enr.get("entities", [])):
        out.append("duplicate entity names")
    for name, e in ents.items():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name or ""):
            out.append(f"entity {name!r}: name is not IRI-safe")
        if e.get("kind") not in ("class", "individual"):
            out.append(f"entity {name}: kind {e.get('kind')!r}")
        if e.get("upper") not in vocab.upper:
            out.append(f"entity {name}: upper {e.get('upper')!r} not in the upper ontology")
        if e.get("evidence") and norm(e["evidence"]) not in text_n:
            out.append(f"entity {name}: evidence not verbatim in the act text")
    by_id = {r["gold_id"]: r for r in enr.get("rows", [])}
    gold_ids = [r["gold_id"] for r in rows]
    for gid in gold_ids:
        if gid not in by_id:
            out.append(f"{gid}: no enrichment row")
    for gid in by_id:
        if gid not in gold_ids:
            out.append(f"{gid}: enrichment row without gold row")
    for g in rows:
        e = by_id.get(g["gold_id"])
        if not e:
            continue
        gid = g["gold_id"]
        for key in ("assignee", "inferred_assignee", "target"):
            if e.get(key) and e[key] not in ents:
                out.append(f"{gid}: {key} {e[key]!r} is not a listed entity")
        for key in ("assignee", "inferred_assignee"):
            if e.get(key) in ents and vocab.core_type_of(ents[e[key]].get("upper")) != "Party":
                out.append(f"{gid}: {key} {e[key]} is not typed as a Party")
        if e.get("action") and e["action"] not in vocab.actions:
            out.append(f"{gid}: action {e['action']!r} not in the vocabulary")
        pieces = split_pieces(g["constraints"])
        got = [c.get("text", "") for c in e.get("constraints", [])]
        if [norm(p) for p in pieces] != [norm(t) for t in got]:
            out.append(f"{gid}: constraint pieces differ from the gold cell ({len(got)} vs {len(pieces)})")
        cs = e.get("constraints", [])
        single_alt = [c.get("form") == "any_of" and len(c.get("items") or []) == 1 for c in cs]
        for k, c in enumerate(cs):
            if c.get("form") not in ("all_of", "any_of", "nested_rule"):
                out.append(f"{gid}: constraint form {c.get('form')!r}")
            in_run = single_alt[k] and ((k > 0 and single_alt[k - 1]) or (k + 1 < len(cs) and single_alt[k + 1]))
            if c.get("form") == "any_of" and len(c.get("items") or []) < 2 and not in_run:
                out.append(f"{gid}: any_of with fewer than two items and no neighbouring alternative")
            for it in c.get("items") or []:
                if it.get("left") not in vocab.left_operands:
                    out.append(f"{gid}: left operand {it.get('left')!r} not in the vocabulary")
                if it.get("op") not in vocab.operators:
                    out.append(f"{gid}: operator {it.get('op')!r} not an ODRL operator")
                v = str(it.get("value") or "")
                if (not re.fullmatch(r"\d{4}(-\d{2}-\d{2})?|-?\d+(\.\d+)?", v)
                        and norm(v) not in text_n and norm(v) not in norm(c.get("text", ""))):
                    out.append(f"{gid}: value {v[:50]!r} is not verbatim in the act or the gold piece")
        for v in e.get("validity") or []:
            if v.get("kind") not in VALIDITY_KINDS:
                out.append(f"{gid}: validity kind {v.get('kind')!r}")
        a = e.get("amendment")
        if a and a.get("operation") not in OPERATIONS:
            out.append(f"{gid}: amendment operation {a.get('operation')!r}")
        for n in e.get("nonfit") or []:
            if n.get("category") not in NONFIT_CATEGORIES:
                out.append(f"{gid}: non-fit category {n.get('category')!r}")
    return out


# ----------------------------------------------------------------------------------------------- builder
class GoldBuilder:
    """Builds the accepted and candidate graphs for one or more acts (shared entity IRIs across acts)."""

    def __init__(self, base_iri: str = DEFAULT_BASE_IRI, vocabulary_path: str | None = None,
                 typing_accepted: set[str] | frozenset[str] = frozenset()):
        """`typing_accepted`: CELEX ids of acts whose entity typing a human has checked. Entities those acts define go
        into the accepted graph; all other entity typing (and every inferred bearer) stays in the candidate graph."""
        self.typing_accepted = frozenset(typing_accepted)
        self.vocab = load_vocabulary(vocabulary_path)
        self.ns = namespaces(base_iri)
        self.eo, self.ent, self.act, self.pol = (self.ns[k] for k in ("eo", "ent", "act", "pol"))
        self.accepted = bind_prefixes(Graph(), base_iri)
        self.candidates = bind_prefixes(Graph(), base_iri)
        self.nonfit: list[NonFitRecord] = []
        self.entities: dict[str, dict] = {}       # name -> entity spec (first definition wins)
        self.entity_conflicts: list[str] = []
        self.stats: dict[str, dict] = {}
        self.links: list[dict] = []               # L1b links collected per act, emitted by finish_links()
        self.link_report: dict = {}

    # -------------------------------------------------------------------- IRIs
    def rule_iri(self, gold_id: str) -> URIRef:
        return self.pol[f"rule/{gold_id}"]

    def fact_iri(self, gold_id: str, kind: str, i: int = 1) -> URIRef:
        return self.pol[f"fact/{gold_id}/{kind}-{i}"]

    def ent_iri(self, name: str) -> URIRef:
        return self.ent[local_name(name)]

    # ------------------------------------------------------------- non-fit log
    def add_nonfit(self, celex: str, g: dict, category: str, detector: str, why: str,
                   text: str = "", suggested: str = "", act_text: str = "") -> None:
        """One record in T16's format (nonfit/record.py); chunk_id is empty because gold rows are act-level."""
        quote = g.get("quote", "")
        self.nonfit.append(NonFitRecord(run=RUN_NAME, CELEX=celex, chunk_id="", category=category, detector=detector,
                                        quote=quote, anchored=is_anchored(quote, act_text),
                                        article=g.get("article", ""), why=why, text=text,
                                        linked_rule_ids=[g["gold_id"]], suggested_term=suggested))

    # --------------------------------------------------------------- entities
    def add_entities(self, celex: str, specs: list[dict], checked: bool | None = None) -> None:
        """Typing of each entity, written once (first definition wins). It goes into the accepted graph when the act is
        in `typing_accepted` (or `checked` says so); an entity first written as a candidate moves to the accepted graph
        when a later checked act defines it the same way (same kind and upper class). A conflicting definition is
        listed, never promoted."""
        eo = self.eo
        if checked is None:
            checked = celex in self.typing_accepted
        for e in specs:
            name = e.get("name")
            if not name:
                continue
            if name in self.entities:
                old = self.entities[name]
                if (old.get("kind"), old.get("upper")) != (e.get("kind"), e.get("upper")):
                    self.entity_conflicts.append(
                        f"{name}: {old.get('kind')}/{old.get('upper')} ({old['_celex']}) vs "
                        f"{e.get('kind')}/{e.get('upper')} ({celex})")
                elif checked and not old["_accepted"]:
                    self._promote_entity(name)
                continue
            self.entities[name] = {**e, "_celex": celex, "_accepted": checked}
            c = self.accepted if checked else self.candidates
            node = self.ent_iri(name)
            upper = e.get("upper") if e.get("upper") in self.vocab.upper else "Concept"
            core = self.vocab.core_type_of(upper)
            if e.get("kind") == "individual":
                c.add((node, RDF.type, OWL.NamedIndividual))
                c.add((node, RDF.type, eo[upper]))
            else:
                c.add((node, RDF.type, OWL.Class))
                c.add((node, RDFS.subClassOf, eo[upper]))
            c.add((node, RDFS.label, Literal(e.get("label") or name, lang="en")))
            c.add((node, eo.entityKind, Literal("individual" if e.get("kind") == "individual" else "class")))
            c.add((node, eo.coreType, Literal(core)))
            c.add((node, eo.status, Literal("accepted" if checked else "candidate")))
            c.add((node, eo.source, Literal("gold")))
            if e.get("evidence"):
                c.add((node, eo.quote, Literal(e["evidence"])))

    def _promote_entity(self, name: str) -> None:
        node = self.ent_iri(name)
        for p, o in list(self.candidates.predicate_objects(node)):
            self.candidates.remove((node, p, o))
            if p != self.eo.status:
                self.accepted.add((node, p, o))
        self.accepted.add((node, self.eo.status, Literal("accepted")))
        self.entities[name]["_accepted"] = True

    # ------------------------------------------------------------- L1b links
    def add_links(self, celex: str, spec: dict, accepted: bool, act_text: str = "") -> None:
        """Entity-to-entity links of one act (spec: runs/2026-12-01_t17-l1-gold-all/LINKS_SPEC.md). New parent entities
        are typed at once; the links are collected and written by finish_links(), after every act is in, so that
        guards (cycles across acts) see all of them."""
        self.add_entities(celex, spec.get("new_entities", []), checked=accepted)
        text_n = norm(act_text)
        for ln in spec.get("links", []):
            self.links.append({**ln, "_celex": celex, "_accepted": accepted,
                               "_verbatim": bool(ln.get("evidence")) and norm(ln["evidence"]) in text_n})

    def _link_problem(self, ln: dict) -> str | None:
        rel, c, p = ln.get("relation"), self.entities.get(ln.get("child") or ""), self.entities.get(ln.get("parent") or "")
        if rel not in LINK_RELATIONS:
            return f"relation {rel!r}"
        if not c:
            return f"child {ln.get('child')!r} is not an entity"
        if not ln["_verbatim"]:
            return "evidence is not verbatim in the act text"
        if rel == "sameAsAct":
            if c.get("kind") != "individual" or c.get("upper") != "LegalAct":
                return "sameAsAct child is not a LegalAct individual"
            return None if re.fullmatch(r"[1-9]\d{4}[A-Z]{1,2}\d{4}", str(ln.get("celex") or "")) else f"celex {ln.get('celex')!r}"
        if not p:
            return f"parent {ln.get('parent')!r} is not an entity"
        if ln["child"] == ln["parent"]:
            return "self-link"
        if rel in ("subClassOf", "type"):
            want = "class" if rel == "subClassOf" else "individual"
            if c.get("kind") != want or p.get("kind") != "class":
                return f"{rel} needs a {want} child and a class parent"
            if self.vocab.core_type_of(c.get("upper")) != self.vocab.core_type_of(p.get("upper")):
                return "child and parent have different core types (Party / Asset / LegalExtension are disjoint)"
        return None

    def finish_links(self) -> dict:
        """Write the collected links. Guards drop: unknown entities, non-verbatim evidence, wrong kinds, cross-core-type
        subClassOf / type (unsatisfiable under the disjoint core classes), self-links, duplicates and every subClassOf on
        a cycle (contradicting links: none is trusted). partOf has no approved term yet (T16 card): it is written with
        dcterms:isPartOf to the candidate graph only. Each written link carries an owl:Axiom annotation with its quote,
        so checked structure can be told from the upper-class scaffolding."""
        from rdflib.namespace import DCTERMS
        eo = self.eo
        kept, dropped, seen = [], [], set()
        for ln in self.links:
            why = self._link_problem(ln)
            key = (ln.get("relation"), ln.get("child"), ln.get("parent") or ln.get("celex"))
            if not why and key in seen:
                why = "duplicate"
            seen.add(key)
            (dropped if why else kept).append({**ln, "_why": why} if why else ln)
        # cycles among subClassOf links
        edges = collections.defaultdict(set)
        for ln in kept:
            if ln["relation"] == "subClassOf":
                edges[ln["child"]].add(ln["parent"])

        def reaches(a, b, seen_=None):
            seen_ = seen_ or set()
            if a == b:
                return True
            seen_.add(a)
            return any(reaches(n, b, seen_) for n in edges.get(a, ()) if n not in seen_)
        on_cycle = {(ln["child"], ln["parent"]) for ln in kept
                    if ln["relation"] == "subClassOf" and reaches(ln["parent"], ln["child"])}
        final = []
        for ln in kept:
            if ln["relation"] == "subClassOf" and (ln["child"], ln["parent"]) in on_cycle:
                dropped.append({**ln, "_why": "on a subClassOf cycle"})
            else:
                final.append(ln)
        counts = collections.Counter()
        for ln in final:
            rel, c = ln["relation"], self.ent_iri(ln["child"])
            g = self.accepted if (ln["_accepted"] and rel != "partOf") else self.candidates
            if rel == "sameAsAct":
                # skos:exactMatch, as the project shapes expect for authority IRIs (owl:sameAs is kept for Wikidata)
                prop, obj = SKOS.exactMatch, CELEX[ln["celex"]]
                g.add((obj, RDF.type, OWL.NamedIndividual))
            else:
                prop, obj = {"subClassOf": RDFS.subClassOf, "type": RDF.type, "partOf": DCTERMS.isPartOf}[rel], \
                    self.ent_iri(ln["parent"])
            g.add((c, prop, obj))
            ax = BNode()
            for t in ((ax, RDF.type, OWL.Axiom), (ax, OWL.annotatedSource, c), (ax, OWL.annotatedProperty, prop),
                      (ax, OWL.annotatedTarget, obj), (ax, eo.source, Literal("gold-link")),
                      (ax, eo.quote, Literal(ln.get("evidence", ""))),
                      (ax, eo.status, Literal("accepted" if g is self.accepted else "candidate"))):
                g.add(t)
            basis = ln.get("basis") or ""
            if ln.get("from_hint"):
                basis += "; proposed by the T13 hierarchy classifier, confirmed against the act text"
            if basis:
                g.add((ax, RDFS.comment, Literal(basis.strip("; "))))
            counts[(rel, "accepted" if g is self.accepted else "candidate")] += 1
        self.link_report = {
            "written": {f"{r}/{s}": n for (r, s), n in sorted(counts.items())},
            "dropped": [{"celex": d["_celex"], "relation": d.get("relation"), "child": d.get("child"),
                         "parent": d.get("parent") or d.get("celex"), "why": d["_why"]} for d in dropped]}
        return self.link_report

    # ------------------------------------------------------------ constraints
    def _operand(self, left: str):
        spec = self.vocab.left_operands.get(left)
        if spec is None:
            return self.eo.condition
        return ODRL[left] if spec.get("odrl") else self.eo[left]

    def _constraint(self, g: Graph, item: dict, label: str | None) -> BNode:
        left = item.get("left") if item.get("left") in self.vocab.left_operands else "condition"
        op = item.get("op") if item.get("op") in self.vocab.operators else "eq"
        value = str(item.get("value") or "").strip()
        unit = str(item.get("unit") or "").strip()
        cn = BNode()
        g.add((cn, RDF.type, ODRL.Constraint))
        g.add((cn, ODRL.leftOperand, self._operand(left)))
        g.add((cn, ODRL.operator, ODRL[op]))
        if left == "dateTime" and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            g.add((cn, ODRL.rightOperand, Literal(value, datatype=XSD.date)))
        elif left == "dateTime" and re.fullmatch(r"\d{4}", value):
            g.add((cn, ODRL.rightOperand, Literal(value, datatype=XSD.gYear)))
        elif left in NUMERIC and re.fullmatch(r"-?\d+(\.\d+)?", value):
            g.add((cn, ODRL.rightOperand, Literal(value, datatype=XSD.decimal)))
        else:
            g.add((cn, ODRL.rightOperand, Literal(value or (label or ""))))
        if re.fullmatch(r"[A-Z]{3}", unit):
            g.add((cn, ODRL.unit, EU_CURRENCY[unit]))
        elif unit.lower() in UNITS:
            g.add((cn, ODRL.unit, UNITS[unit.lower()]))
        if item.get("about"):
            g.add((cn, RDFS.comment, Literal(str(item["about"]))))
        if label:
            g.add((cn, RDFS.label, Literal(label)))
        return cn

    def _logical_or(self, node, members: list[BNode], label: str | None) -> None:
        """odrl:LogicalConstraint with one odrl:or value per member. The W3C ODRL JSON-LD context maps "or" as a
        plain property (no @list), so ODRL's own JSON serialisation yields exactly these triples, not an rdf:List."""
        g = self.accepted
        lc = BNode()
        g.add((lc, RDF.type, ODRL.LogicalConstraint))
        if label:
            g.add((lc, RDFS.label, Literal(label)))
        for m in members:
            g.add((lc, ODRL["or"], m))
        g.add((node, ODRL.constraint, lc))

    def add_constraints(self, node, piece_specs: list[dict], pieces: list[str]) -> None:
        """One piece of the gold cell -> one or more ODRL constraints (AND). An `any_of` piece with two or more items
        is an odrl:or inside the piece; consecutive `any_of` pieces with one item each are alternatives of each
        other (lettered points the gold cell splits on ' ; ') and become one odrl:or across the pieces."""
        g = self.accepted
        specs = {norm(s.get("text", "")): s for s in piece_specs}
        resolved = []
        for piece in pieces:
            s = specs.get(norm(piece), {"form": "all_of", "items": []})
            items = [it for it in (s.get("items") or []) if it.get("value") not in (None, "")]
            resolved.append((piece, s.get("form"), items))
        i = 0
        while i < len(resolved):
            piece, form, items = resolved[i]
            if form == "any_of" and len(items) == 1:
                j = i
                while j < len(resolved) and resolved[j][1] == "any_of" and len(resolved[j][2]) == 1:
                    j += 1
                if j - i >= 2:     # a run of single-item alternatives
                    self._logical_or(node, [self._constraint(g, resolved[k][2][0], resolved[k][0]) for k in range(i, j)], None)
                    i = j
                    continue
                form = "all_of"    # a lone single-item alternative is just a constraint
            i += 1
            if form == "nested_rule":
                # a rule of its own (an example, a deeming rule, a duty inside a condition): as an odrl:constraint it
                # would narrow the rule, so only its wording is kept; the enrichment logs it as a non-fit
                g.add((node, RDFS.comment, Literal(NESTED_RULE_PREFIX + piece)))
            elif form == "any_of" and len(items) >= 2:
                self._logical_or(node, [self._constraint(g, it, None) for it in items], piece)
            elif items:
                for it in items:
                    g.add((node, ODRL.constraint, self._constraint(g, it, piece)))
            else:   # untyped piece: keep the wording as a free-text condition
                g.add((node, ODRL.constraint, self._constraint(g, {"left": "condition", "op": "eq", "value": piece}, piece)))

    # --------------------------------------------------------------- one act
    def add_act(self, celex: str, rows: list[dict], enr: dict, act_text: str = "") -> dict:
        eo, g, pol = self.eo, self.accepted, self.pol
        self.add_entities(celex, enr.get("entities", []))
        by_id = {r["gold_id"]: r for r in enr.get("rows", [])}
        types = {r["gold_id"]: r["rule_type"].strip() for r in rows}
        act_iri = CELEX[celex]
        policy = pol[f"act/{celex}"]
        info = parse_celex(celex)
        g.add((policy, RDF.type, ODRL.Set))
        g.add((policy, ODRL.uid, policy))
        g.add((policy, ODRL.profile, URIRef(str(eo).rstrip("#"))))
        g.add((policy, RDFS.label, Literal(f"Gold rules of {info['label']} (CELEX {celex})", lang="en")))
        g.add((policy, eo.celex, Literal(celex)))
        g.add((policy, eo.actType, Literal(info["act_type"])))
        g.add((policy, RDFS.seeAlso, act_iri))
        g.add((policy, eo.source, Literal("gold")))
        g.add((act_iri, RDF.type, OWL.NamedIndividual))
        g.add((act_iri, RDFS.label, Literal(info["label"], lang="en")))
        st = {"rows": len(rows), "rules": 0, "facts_validity": 0, "facts_amendment": 0, "overrides": 0,
              "derogations": 0, "inferred_assignees": 0, "rows_without_node": 0}
        overrides_here = False

        for gr in rows:
            gid, rtype = gr["gold_id"], gr["rule_type"].strip()
            e = by_id.get(gid, {})
            for n in e.get("nonfit") or []:
                cat = n.get("category") if n.get("category") in NONFIT_CATEGORIES else "other"
                self.add_nonfit(celex, gr, cat, "gold-enrichment", n.get("why", ""), suggested=n.get("suggested_term", ""),
                                act_text=act_text)
            nodes = []
            if rtype in KIND_OF:
                kind = KIND_OF[rtype]
                node = self.rule_iri(gid)
                nodes.append(node)
                g.add((policy, RULE_LINK[kind], node))
                g.add((node, RDF.type, RULE_CLASS[kind]))
                canon = e.get("action") or ""
                if canon in self.vocab.actions:
                    g.add((node, ODRL.action, self.act[canon]))
                else:
                    a = self.act[local_name(gr["action"] or "unknown_action")]
                    g.add((a, RDF.type, ODRL.Action))
                    g.add((a, RDFS.comment, Literal("Action outside the controlled vocabulary.", lang="en")))
                    g.add((node, ODRL.action, a))
                if e.get("assignee"):
                    g.add((node, ODRL.assignee, self.ent_iri(e["assignee"])))
                elif e.get("inferred_assignee"):
                    self.candidates.add((node, ODRL.assignee, self.ent_iri(e["inferred_assignee"])))
                    if e.get("inferred_assignee_why"):
                        self.candidates.add((node, RDFS.comment, Literal(
                            f"Inferred assignee: {e['inferred_assignee_why']}", lang="en")))
                    st["inferred_assignees"] += 1
                if e.get("target"):
                    g.add((node, ODRL.target, self.ent_iri(e["target"])))
                d = e.get("derogation")
                if d and d.get("act"):
                    g.add((node, eo.derogatesFrom, CELEX[d["act"]]))
                    if d.get("provision"):
                        g.add((node, eo.derogatedProvision, Literal(d["provision"])))
                    st["derogations"] += 1
                self.add_constraints(node, e.get("constraints") or [], split_pieces(gr["constraints"]))
                for target_id in split_ids(gr["exception_of"]):
                    why = None
                    if gid in EXCEPTION_MISFITS:
                        why = EXCEPTION_MISFITS[gid]
                    elif types.get(target_id) not in KIND_OF:
                        why = f"D: overridden row {target_id} is not a rule (rule_type {types.get(target_id) or 'missing'})"
                    if why:
                        self.add_nonfit(celex, gr, "exception", "gold-build:exception-misfit",
                                        f"exception_of {target_id} does not fit eo:overrides ({why}).",
                                        text=target_id, suggested="eo:overrides", act_text=act_text)
                        continue
                    g.add((node, eo.overrides, self.rule_iri(target_id)))
                    st["overrides"] += 1
                    overrides_here = True
                strength = e.get("strength")
                if strength == "defeater" and (node, eo.overrides, None) not in g:
                    # a defeater only blocks another rule; without an override link it would say nothing
                    self.add_nonfit(celex, gr, "exception", "gold-build:defeater-without-override",
                                    "Enrichment marks the row a defeater, but no eo:overrides link could be made.",
                                    suggested="eo:strength", act_text=act_text)
                elif strength in ("defeater", "strict", "defeasible"):
                    g.add((node, eo.strength, eo[strength]))
                st["rules"] += 1
            else:
                d = e.get("derogation")
                if d and d.get("act"):
                    self.add_nonfit(celex, gr, "exception", "gold-build:derogation-not-rule",
                                    f"Derogation from {d.get('provision', '')} of {d['act']} by a statement that is not "
                                    "a rule; eo:derogatesFrom applies to rules only.", suggested="eo:derogatesFrom",
                                    act_text=act_text)
            for i, v in enumerate(e.get("validity") or [], 1):
                if v.get("kind") not in VALIDITY_KINDS:
                    continue
                f = self.fact_iri(gid, "validity", i)
                nodes.append(f)
                g.add((f, RDF.type, eo.ValidityStatement))
                g.add((f, eo.validityKind, eo[v["kind"]]))
                g.add((f, eo.validityOf, act_iri))
                if v.get("date") and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(v["date"])):
                    g.add((f, eo.onDate, Literal(v["date"], datatype=XSD.date)))
                if v.get("expression"):
                    g.add((f, eo.dateExpression, Literal(v["expression"])))
                st["facts_validity"] += 1
            a = e.get("amendment")
            if a and a.get("amended_act") and a.get("operation") in OPERATIONS:
                f = self.fact_iri(gid, "amendment")
                nodes.append(f)
                g.add((f, RDF.type, eo.Amendment))
                g.add((f, eo.amendingAct, act_iri))
                g.add((f, eo.amendedAct, CELEX[a["amended_act"]]))
                g.add((CELEX[a["amended_act"]], RDF.type, OWL.NamedIndividual))
                if a.get("location"):
                    g.add((f, eo.amendedLocation, Literal(a["location"])))
                g.add((f, eo.amendmentOperation, FD375[a["operation"]]))
                for rid in a.get("inserted_rules") or []:
                    if types.get(rid) in KIND_OF:
                        g.add((f, eo.introducesRule, self.rule_iri(rid)))
                st["facts_amendment"] += 1
            if not nodes:
                st["rows_without_node"] += 1
                if not (e.get("nonfit")):
                    self.add_nonfit(celex, gr, "other", "gold-build:no-construct",
                                    f"Gold row of type {rtype or 'empty'} has no rule, validity or amendment construct.",
                                    act_text=act_text)
            for n in nodes:     # provenance and the gold wording, so the row can be read back
                g.add((n, eo.goldId, Literal(gid)))
                g.add((n, eo.source, Literal("gold")))
                g.add((n, eo.status, Literal("accepted")))
                g.add((n, eo.article, Literal(gr["article"])))
                if gr.get("quote"):
                    g.add((n, eo.quote, Literal(gr["quote"])))
                if gr.get("action"):
                    g.add((n, eo.actionLabel, Literal(gr["action"])))
                if gr.get("target"):
                    g.add((n, eo.actionObject, Literal(gr["target"])))
                if gr.get("assignee"):
                    g.add((n, eo.assigneeText, Literal(gr["assignee"])))
            if not (rtype in KIND_OF):
                for n in nodes:      # constraint wording of fact rows: kept as comments for the round trip
                    for p in split_pieces(gr["constraints"]):
                        g.add((n, RDFS.comment, Literal(p)))
        if overrides_here:
            g.add((policy, ODRL.conflict, eo.priority))
        self.stats[celex] = st
        return st

    # ------------------------------------------------------------- lost flags
    def log_lost_flags(self, rows_by_act: dict[str, list[dict]], round_trip: dict, act_texts: dict[str, str]) -> None:
        """A gold flag the graph does not show, with no non-fit record of that category yet, gets one now."""
        have = {(n.linked_rule_ids[0], n.category) for n in self.nonfit}
        for celex, rows in rows_by_act.items():
            for gr in rows:
                for flag in sorted(round_trip["rows"][gr["gold_id"]]["flags_lost"]):
                    if (gr["gold_id"], flag) not in have:
                        self.add_nonfit(celex, gr, flag, "gold-build:flag-lost",
                                        f"Gold flag '{flag}' has no construct in the graph.",
                                        act_text=act_texts.get(celex, ""))


# ---------------------------------------------------------------------------------------------- round trip
def read_back(g: Graph, base_iri: str = DEFAULT_BASE_IRI) -> dict[str, dict]:
    """Gold rows as the accepted graph states them, keyed by gold_id."""
    eo = namespaces(base_iri)["eo"]
    out: dict[str, dict] = {}
    for node, gid in g.subject_objects(eo.goldId):
        row = out.setdefault(str(gid), {"rule_type": "none", "flags": set(), "constraints": set(),
                                        "exception_of": set()})
        for cls, t in TYPE_OF_CLASS.items():
            if (node, RDF.type, cls) in g:
                row["rule_type"] = t
        for key, prop in (("assignee", eo.assigneeText), ("action", eo.actionLabel), ("target", eo.actionObject),
                          ("quote", eo.quote), ("article", eo.article)):
            v = g.value(node, prop)
            if v is not None:
                row[key] = str(v)
        for c in g.objects(node, ODRL.constraint):
            label = g.value(c, RDFS.label)
            if label is not None:
                row["constraints"].add(str(label))
            if (c, RDF.type, ODRL.LogicalConstraint) in g:
                row["flags"].add("nested_condition")
                for m in g.objects(c, ODRL["or"]):      # alternatives across pieces carry the piece wording
                    if g.value(m, RDFS.label) is not None:
                        row["constraints"].add(str(g.value(m, RDFS.label)))
            if g.value(c, ODRL.leftOperand) in (ODRL.dateTime, ODRL.elapsedTime):
                row["flags"].add("validity")
        for p in g.objects(node, RDFS.comment):       # fact rows and nested rules keep their constraint wording here
            if str(p).startswith(NESTED_RULE_PREFIX):
                row["constraints"].add(str(p)[len(NESTED_RULE_PREFIX):])
            elif (node, RDF.type, eo.ValidityStatement) in g or (node, RDF.type, eo.Amendment) in g:
                row["constraints"].add(str(p))
        for o in g.objects(node, eo.overrides):
            row["exception_of"].add(str(g.value(o, eo.goldId) or o))
            row["flags"].add("exception")
        if (node, eo.derogatesFrom, None) in g or (node, eo.strength, eo.defeater) in g:
            row["flags"].add("exception")
        if (node, RDF.type, eo.ValidityStatement) in g:
            row["flags"].add("validity")
        if (node, RDF.type, eo.Amendment) in g or (None, eo.introducesRule, node) in g:
            row["flags"].add("amendment")
    return out


def round_trip(rows_by_act: dict[str, list[dict]], g: Graph, base_iri: str = DEFAULT_BASE_IRI) -> dict:
    """Compare every gold row with what the graph states. Text fields are kept verbatim, so a mismatch there is a
    builder bug; rule type, constraints, exception links and flags measure what the ontology can express."""
    back = read_back(g, base_iri)
    per_row, totals = {}, {"rows": 0, "rows_in_graph": 0, "rule_type": 0, "assignee": 0, "action": 0, "target": 0,
                           "quote": 0, "article": 0, "constraints": 0, "exception_of": 0, "rows_all_flags": 0}
    flag_tot = {f: {"gold": 0, "kept": 0} for f in FLAGS}
    for celex, rows in rows_by_act.items():
        for gr in rows:
            gid = gr["gold_id"]
            b = back.get(gid)
            totals["rows"] += 1
            gold_flags = split_flags(gr["flags"]) & set(FLAGS)
            res = {"in_graph": b is not None}
            if b is None:
                res.update({"lost": ["row"], "flags_lost": sorted(gold_flags)})
                for f in gold_flags:
                    flag_tot[f]["gold"] += 1
                per_row[gid] = res
                continue
            totals["rows_in_graph"] += 1
            lost = []
            checks = {
                "rule_type": (gr["rule_type"].strip() or "none") == b["rule_type"],
                "assignee": gr["assignee"] == b.get("assignee", ""),
                "action": gr["action"] == b.get("action", ""),
                "target": gr["target"] == b.get("target", ""),
                "quote": gr["quote"] == b.get("quote", ""),
                "article": gr["article"] == b.get("article", ""),
                "constraints": set(split_pieces(gr["constraints"])) == b["constraints"],
                "exception_of": set(split_ids(gr["exception_of"])) == b["exception_of"],
            }
            for k, ok in checks.items():
                totals[k] += int(ok)
                if not ok:
                    lost.append(k)
            flags_lost = sorted(gold_flags - b["flags"])
            for f in gold_flags:
                flag_tot[f]["gold"] += 1
                flag_tot[f]["kept"] += int(f in b["flags"])
            totals["rows_all_flags"] += int(not flags_lost)
            res.update({"lost": lost, "flags_lost": flags_lost, "flags_extra": sorted(b["flags"] - gold_flags)})
            per_row[gid] = res
    return {"totals": totals, "flags": flag_tot, "rows": per_row}


# ------------------------------------------------------------------------------------------------- driver
def build(celexes: list[str], gold_dir: Path, enrichment_dir: Path, source_dir: Path | None = None,
          base_iri: str = DEFAULT_BASE_IRI, typing_accepted: set[str] | frozenset[str] = frozenset(),
          links_dir: Path | None = None, links_accepted: set[str] | frozenset[str] = frozenset()) -> dict:
    b = GoldBuilder(base_iri, typing_accepted=typing_accepted)
    rows_by_act, texts, checks = {}, {}, {}
    for celex in celexes:
        rows = read_gold(gold_dir, celex)
        enr = json.loads((Path(enrichment_dir) / f"{celex}.json").read_text(encoding="utf-8"))
        src = Path(source_dir or Path(gold_dir) / "source") / f"{celex}.txt"
        text = src.read_text(encoding="utf-8") if src.exists() else ""
        rows_by_act[celex], texts[celex] = rows, text
        checks[celex] = check_enrichment(rows, enr, text, b.vocab)
        b.add_act(celex, rows, enr, text)
    if links_dir:     # L1b: after all acts, so a link may point at an entity another act defines
        for celex in celexes:
            p = Path(links_dir) / f"{celex}.json"
            if p.exists():
                b.add_links(celex, json.loads(p.read_text(encoding="utf-8")), celex in links_accepted, texts[celex])
        b.finish_links()
    rt = round_trip(rows_by_act, b.accepted, base_iri)
    b.log_lost_flags(rows_by_act, rt, texts)
    return {"builder": b, "round_trip": rt, "enrichment_checks": checks, "rows_by_act": rows_by_act}


def coverage_rows(result: dict) -> list[dict]:
    b: GoldBuilder = result["builder"]
    out = []
    for celex, st in b.stats.items():
        nf = [n for n in b.nonfit if n.CELEX == celex]
        ents = {n for n, e in b.entities.items() if e["_celex"] == celex}
        out.append({"CELEX": celex, **st, "entities_defined": len(ents),
                    "typing_accepted": celex in b.typing_accepted,
                    **{f"nonfit_{c}": sum(n.category == c for n in nf) for c in NONFIT_CATEGORIES},
                    "nonfit_total": len(nf)})
    return out


def main() -> None:
    from .schema import schema_graph, validate

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("celex", nargs="+")
    ap.add_argument("--gold-dir", required=True)
    ap.add_argument("--enrichment-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--typing-accepted", default=[], metavar="CELEX,CELEX",
                    type=lambda s: [x.strip() for x in s.split(",") if x.strip()],
                    help="comma-separated acts whose entity typing a human has checked; their typing goes into the "
                         "accepted graph")
    ap.add_argument("--links-dir", default=None, help="L1b entity links, one <CELEX>.json per act (optional)")
    ap.add_argument("--links-accepted", default=[], metavar="CELEX,CELEX",
                    type=lambda s: [x.strip() for x in s.split(",") if x.strip()],
                    help="comma-separated acts whose links a human has checked; their links go into the accepted graph")
    ap.add_argument("--no-reasoner", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for flag, acts in (("--typing-accepted", a.typing_accepted), ("--links-accepted", a.links_accepted)):
        unknown = set(acts) - set(a.celex)
        if unknown:
            ap.error(f"{flag} names acts that are not built: {sorted(unknown)}")
    res = build(a.celex, Path(a.gold_dir), Path(a.enrichment_dir), typing_accepted=set(a.typing_accepted),
                links_dir=Path(a.links_dir) if a.links_dir else None, links_accepted=set(a.links_accepted))
    b: GoldBuilder = res["builder"]
    schema = schema_graph()
    schema.serialize(out / "l0_schema.ttl", format="turtle")
    b.accepted.serialize(out / "l1_gold.ttl", format="turtle")
    b.candidates.serialize(out / "l1_gold_candidates.ttl", format="turtle")
    write_jsonl(b.nonfit, out / "nonfit.jsonl")
    cov = coverage_rows(res)
    with open(out / "coverage.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cov[0]))
        w.writeheader()
        w.writerows(cov)
    report = {"typing_accepted": sorted(b.typing_accepted),
              "entities": {"accepted": sum(e["_accepted"] for e in b.entities.values()),
                           "candidate": sum(not e["_accepted"] for e in b.entities.values())},
              "round_trip": res["round_trip"], "enrichment_checks": res["enrichment_checks"],
              "entity_conflicts": b.entity_conflicts, "coverage": cov,
              "links": {"accepted_acts": sorted(a.links_accepted), **b.link_report}, "validation": {}}
    for name, graphs in (("accepted", [b.accepted]), ("accepted_plus_candidates", [b.accepted, b.candidates])):
        g = schema_graph()
        for part in graphs:
            g += part
        v = validate(g, reasoner=not a.no_reasoner)
        report["validation"][name] = {"triples": len(g), "violations": v["violations"],
                                      "project": v["project_shapes"], "extension": v["extension_shapes"],
                                      "hermit": v.get("hermit")}
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=sorted), encoding="utf-8")
    t = res["round_trip"]["totals"]
    print(json.dumps({"round_trip": t, "flags": res["round_trip"]["flags"],
                      "violations": {k: v["violations"] for k, v in report["validation"].items()},
                      "hermit": {k: (v["hermit"] or {}).get("consistent") for k, v in report["validation"].items()},
                      "nonfit": len(b.nonfit), "enrichment_problems": {k: len(v) for k, v in res["enrichment_checks"].items()}},
                     indent=1))


if __name__ == "__main__":
    main()
