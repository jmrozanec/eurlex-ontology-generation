"""L3 identity layer: aliases between entities and external identifiers, on top of L0-L2 (T17).

Reads the entities of an L1 graph (subjects with eo:entityKind) and writes two graphs:

* accepted (`l3_identity.ttl`): acronym labels that the act itself defines (T13 F1, "Animal and Plant Health
  Inspection Service (APHIS)" -> skos:altLabel "APHIS"), and alias joins once they were checked by hand
  (`accept_joins=True`): skos:exactMatch between individuals (the project shapes allow owl:sameAs only towards
  Wikidata), owl:equivalentClass between classes.
* candidates (`l3_identity_candidates.ttl`): unchecked alias joins, and gazetteer identifiers (Wikidata QID as
  owl:sameAs, EU authority IRI as skos:exactMatch, the exporter's convention). The gazetteer QIDs were collected
  from web search and never verified, so they never enter the accepted graph here.

Alias joins come from the merge code of T13: F1 (an entity named by an acronym that the act defines, joined to
the entity named by its long form, inside that act only) and F2 (the word-order key `group_key`: "X of Y" ==
"Y X"). Every written statement carries an owl:Axiom annotation with eo:source, eo:status and the evidence, as in
L1. Nothing here adds a type, label or rule to an L1 subject (`check_no_overwrite`). No network, no LLM.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, SKOS

from ..utils.entity_linking import Gazetteer, load_gazetteer
from ..utils.ontology_merge_common.act_aliases import _camel, acronym_definitions
from ..utils.ontology_merge_common.entity_resolution import group_key
from ..utils.rdf_export import DEFAULT_BASE_IRI, namespaces
from .schema import bind_prefixes

WD = "http://www.wikidata.org/entity/"
# the only predicates L3 may add to a subject that L1 already describes
IDENTITY_PREDICATES = {SKOS.altLabel, OWL.sameAs, OWL.equivalentClass, SKOS.exactMatch}
_RULE_CELEX = re.compile(r"/rule/(\d{5}[A-Z]\d{4})-")
GAZETTEER_NOTE = ("Gazetteer identifier (resources/gazetteer.yml); the QIDs there were collected from web search and "
                  "never verified; the T10 entity-linking design is not approved. Candidate only.")


def _key(name: str) -> str:
    return group_key("class", name)


def entities_of(l1: Graph, base_iri: str = DEFAULT_BASE_IRI) -> dict[str, dict]:
    """{entity IRI: {iri, label, local, kind, acts}} for every subject with eo:entityKind; `acts` = the CELEX of the
    rules that name it (assignee, target, constraint operand), empty for parent classes reached only by links."""
    ns = namespaces(base_iri)
    eo, ent = ns["eo"], str(ns["ent"])
    out: dict[str, dict] = {}
    for s, kind in l1.subject_objects(eo.entityKind):
        if isinstance(s, URIRef) and str(s).startswith(ent):
            out[str(s)] = {"iri": str(s), "local": str(s)[len(ent):], "kind": str(kind),
                           "label": str(l1.value(s, RDFS.label) or ""), "acts": set()}
    for s in set(l1.subjects()):
        m = _RULE_CELEX.search(str(s)) if isinstance(s, URIRef) else None
        if not m:
            continue
        stack, seen = [s], set()
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            for o in l1.objects(n, None):
                if str(o) in out:
                    out[str(o)]["acts"].add(m.group(1))
                elif isinstance(o, BNode):
                    stack.append(o)
    return out


class IdentityBuilder:
    def __init__(self, base_iri: str = DEFAULT_BASE_IRI, accept_joins: bool = False):
        self.eo = namespaces(base_iri)["eo"]
        self.accepted = bind_prefixes(Graph(), base_iri)
        self.candidates = bind_prefixes(Graph(), base_iri)
        for g in (self.accepted, self.candidates):
            g.bind("wd", WD)
            g.add((SKOS.altLabel, RDF.type, OWL.AnnotationProperty))   # declared for HermiT
        self.accept_joins = accept_joins
        self.rows: list[dict] = []        # one row per proposal, for the report and the hand check

    def _add(self, accepted: bool, s: URIRef, p: URIRef, o, source: str, evidence: str, comment: str = "") -> None:
        g = self.accepted if accepted else self.candidates
        g.add((s, p, o))
        ax = BNode()
        for t in ((ax, RDF.type, OWL.Axiom), (ax, OWL.annotatedSource, s), (ax, OWL.annotatedProperty, p),
                  (ax, OWL.annotatedTarget, o), (ax, self.eo.source, Literal(source)),
                  (ax, self.eo.status, Literal("accepted" if accepted else "candidate"))):
            g.add(t)
        if evidence:
            g.add((ax, self.eo.quote, Literal(evidence)))
        if comment:
            g.add((ax, RDFS.comment, Literal(comment)))

    # ------------------------------------------------------------------ aliases (T13 F1 + F2)
    def add_aliases(self, entities: dict[str, dict], act_texts: dict[str, str]) -> None:
        by_act: dict[str, list[dict]] = defaultdict(list)
        for e in entities.values():
            for celex in e["acts"]:
                by_act[celex].append(e)
        joined: set[frozenset] = set()
        for celex, text in sorted(act_texts.items()):
            for acr, long_form in acronym_definitions(text).items():
                lf_keys = {_key(long_form), _key(_camel(long_form))}
                longs = [e for e in by_act.get(celex, []) if _key(e["label"]) in lf_keys or _key(e["local"]) in lf_keys
                         or _key(re.sub(r"\s*\([^)]*\)\s*$", "", e["label"])) in lf_keys]
                shorts = [e for e in by_act.get(celex, []) if _key(e["local"]) == _key(acr) or e["label"].strip() == acr]
                evidence = f"{long_form} ({acr})"
                for e in longs:     # F1 label: the act's own acronym for an entity named by the long form
                    self.rows.append({"kind": "acronym-label", "act": celex, "entity": e["local"], "value": acr,
                                      "evidence": evidence, "status": "accepted"})
                    self._add(True, URIRef(e["iri"]), SKOS.altLabel, Literal(acr), "act-text-acronym", evidence,
                              f"Acronym defined in {celex}.")
                for s in shorts:    # F1 join: acronym-named entity = long-form entity
                    for e in longs:
                        if s["iri"] != e["iri"]:
                            self._join(s, e, "f1-acronym", celex, evidence, joined)
        by_key: dict[tuple, list[dict]] = defaultdict(list)
        for e in entities.values():     # F2: the word-order key over label and local name
            by_key[(e["kind"], _key(e["label"] or e["local"]))].append(e)
        for (_, k), group in by_key.items():
            for other in group[1:]:
                self._join(group[0], other, "f2-word-order", "", f"same key '{k}'", joined)

    def _join(self, a: dict, b: dict, how: str, celex: str, evidence: str, joined: set) -> None:
        pair = frozenset((a["iri"], b["iri"]))
        if pair in joined:
            return
        joined.add(pair)
        if a["kind"] != b["kind"]:
            self.rows.append({"kind": how, "act": celex, "entity": a["local"], "value": b["local"],
                              "evidence": evidence, "status": "refused: class vs individual"})
            return
        # the project shapes keep owl:sameAs for Wikidata IRIs only, so two individuals are joined by skos:exactMatch
        prop = SKOS.exactMatch if a["kind"] == "individual" else OWL.equivalentClass
        self.rows.append({"kind": how, "act": celex, "entity": a["local"], "value": b["local"], "evidence": evidence,
                          "status": "accepted" if self.accept_joins else "candidate"})
        self._add(self.accept_joins, URIRef(a["iri"]), prop, URIRef(b["iri"]), how, evidence)

    # ------------------------------------------------------------------ gazetteer identifiers
    def add_gazetteer(self, entities: dict[str, dict], gazetteer: Gazetteer) -> None:
        for e in sorted(entities.values(), key=lambda x: x["local"]):
            hit = gazetteer.lookup(e["label"]) or gazetteer.lookup(e["local"])
            if not hit:
                continue
            if e["kind"] != "individual":
                self.rows.append({"kind": "gazetteer", "act": "", "entity": e["local"], "value": hit.name,
                                  "evidence": "", "status": "refused: gazetteer names an individual, entity is a class"})
                continue
            s = URIRef(e["iri"])
            if hit.wikidata:
                self.rows.append({"kind": "gazetteer-qid", "act": "", "entity": e["local"], "value": hit.wikidata,
                                  "evidence": f"gazetteer entry {hit.name}", "status": "candidate"})
                self._add(False, s, OWL.sameAs, URIRef(WD + hit.wikidata), "gazetteer",
                          f"gazetteer entry {hit.name}", GAZETTEER_NOTE)
            if hit.iri:
                self.rows.append({"kind": "gazetteer-eu-iri", "act": "", "entity": e["local"], "value": hit.iri,
                                  "evidence": f"gazetteer entry {hit.name}", "status": "candidate"})
                self._add(False, s, SKOS.exactMatch, URIRef(hit.iri), "gazetteer",
                          f"gazetteer entry {hit.name}", GAZETTEER_NOTE)


def check_no_overwrite(l1: Graph, l3: Graph) -> list[tuple]:
    """Triples of L3 on L1 subjects other than identity predicates, plus alt labels that repeat an L1 label. Must be []."""
    l1_subjects = set(l1.subjects())
    bad = []
    for s, p, o in l3:
        if s not in l1_subjects:
            continue
        if p not in IDENTITY_PREDICATES or (p == SKOS.altLabel and (s, RDFS.label, None) in l1
                                             and any(str(x).lower() == str(o).lower() for x in l1.objects(s, RDFS.label))):
            bad.append((s, p, o))
    return bad


def counts(l1: Graph, layers: list[Graph], entities: dict[str, dict]) -> dict:
    """Entities, entities with an external identifier, alias labels and joins, over L1 plus the given L3 graphs."""
    g = Graph()
    g += l1
    for x in layers:
        g += x
    iris = [URIRef(i) for i in entities]
    ext = lambda s: any(not str(o).startswith(str(s).rsplit("/", 1)[0]) for o in
                        list(g.objects(s, SKOS.exactMatch)) + list(g.objects(s, OWL.sameAs)))
    return {"entities": len(iris),
            "individuals": sum(e["kind"] == "individual" for e in entities.values()),
            "with_external_id": sum(1 for s in iris if ext(s)),
            "individuals_with_external_id": sum(1 for s in iris if entities[str(s)]["kind"] == "individual" and ext(s)),
            "with_alt_label": sum(1 for s in iris if (s, SKOS.altLabel, None) in g),
            "alias_joins": sum(1 for s in iris for p in (SKOS.exactMatch, OWL.equivalentClass) for o in g.objects(s, p)
                               if str(o) in entities)}


def main() -> None:
    from .schema import validate

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build", required=True, help="folder with l0_schema.ttl, l1_gold.ttl, l2_cellar.ttl; read only")
    ap.add_argument("--out", required=True)
    ap.add_argument("--source-dir", required=True, help="folder with <CELEX>.txt act texts (F1 acronyms)")
    ap.add_argument("--gazetteer", default=None)
    ap.add_argument("--accept-joins", action="store_true", help="alias joins were checked by hand: write them as accepted")
    ap.add_argument("--no-reasoner", action="store_true")
    a = ap.parse_args()
    build, out = Path(a.build), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    l0 = Graph().parse(build / "l0_schema.ttl")
    l1 = Graph().parse(build / "l1_gold.ttl")
    l2 = Graph().parse(build / "l2_cellar.ttl")
    ents = entities_of(l1)
    acts = sorted({c for e in ents.values() for c in e["acts"]})
    texts = {c: (Path(a.source_dir) / f"{c}.txt").read_text(encoding="utf-8") for c in acts
             if (Path(a.source_dir) / f"{c}.txt").exists()}
    b = IdentityBuilder(accept_joins=a.accept_joins)
    b.add_aliases(ents, texts)
    b.add_gazetteer(ents, load_gazetteer(a.gazetteer))
    clash = check_no_overwrite(l1, b.accepted) + check_no_overwrite(l1, b.candidates)
    if clash:
        raise SystemExit(f"L3 would add {len(clash)} non-identity triples to L1 subjects, e.g. {clash[:3]}")
    b.accepted.serialize(out / "l3_identity.ttl", format="turtle")
    b.candidates.serialize(out / "l3_identity_candidates.ttl", format="turtle")
    (out / "l3_proposals.json").write_text(json.dumps(b.rows, indent=1, ensure_ascii=False), encoding="utf-8")
    report = {"acts_with_text": len(texts),
              "counts": {"before_l0_l2": counts(l1, [], ents), "after_accepted": counts(l1, [b.accepted], ents),
                         "after_with_candidates": counts(l1, [b.accepted, b.candidates], ents)},
              "proposals": {k: sum(r["kind"] == k for r in b.rows) for k in sorted({r["kind"] for r in b.rows})},
              "validation": {}}
    for name, parts in (("l0_l1_l2", [l0, l1, l2]), ("l0_l1_l2_l3", [l0, l1, l2, b.accepted]),
                        ("l0_l1_l2_l3_candidates", [l0, l1, l2, b.accepted, b.candidates])):
        g = Graph()
        for p in parts:
            g += p
        v = validate(g, reasoner=not a.no_reasoner)
        report["validation"][name] = {"triples": len(g), "violations": v["violations"],
                                      "project": v["project_shapes"], "extension": v["extension_shapes"],
                                      "hermit": v.get("hermit")}
    (out / "report_l3.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("acts_with_text", "counts", "proposals")}
                     | {"violations": {k: v["violations"] for k, v in report["validation"].items()},
                        "hermit": {k: (v["hermit"] or {}).get("consistent") for k, v in report["validation"].items()}},
                     indent=1))


if __name__ == "__main__":
    main()
