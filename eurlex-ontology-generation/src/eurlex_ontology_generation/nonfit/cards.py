"""P2: proposal cards. One card per cluster, written by one LLM call, plus seed cards for the eo: terms
already approved for the T17 build (T5 exceptions, T6 validity and amendments) and the ODRL logical
constraints T17 uses for alternatives.

A card proposes how a pattern of non-fitting provisions should be encoded: reuse a standard term
first (ODRL 2.2, LegalRuleML, CDM, an existing eo: term), then align (a new eo: term declared as a
subclass / subproperty of a standard one), and only then a new eo: term with a reason. It carries a
Turtle snippet (the declarations it needs), a SHACL shape, 3 real cases encoded with it and 1-2
cases of its cluster it does *not* fit.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from rdflib import BNode, Graph, URIRef
from rdflib.namespace import RDF

from .cases import Case
from .cluster import Cluster

PREFIXES = """@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix odrl: <http://www.w3.org/ns/odrl/2/> .
@prefix lrmlmm: <http://docs.oasis-open.org/legalruleml/ns/v1.0/metamodel#> .
@prefix cdm: <http://publications.europa.eu/ontology/cdm#> .
@prefix fd335: <http://publications.europa.eu/resource/authority/fd_335/> .
@prefix fd375: <http://publications.europa.eu/resource/authority/fd_375/> .
@prefix celex: <http://publications.europa.eu/resource/celex/> .
@prefix eo: <https://w3id.org/eurlex-odrl/ontology#> .
@prefix eosh: <https://w3id.org/eurlex-odrl/shapes#> .
@prefix pol: <https://w3id.org/eurlex-odrl/policy/> .
@prefix ent: <https://w3id.org/eurlex-odrl/entity/> .
@prefix act: <https://w3id.org/eurlex-odrl/action/> .
@prefix unit: <http://qudt.org/vocab/unit/> .
"""

EO = "https://w3id.org/eurlex-odrl/ontology#"


@dataclass
class Card:
    card_id: str
    origin: str                                  # llm | seed
    category: str
    name: str
    definition: str
    mapping: dict                                # decision (reuse|align|new), terms, relation, reason
    tbox_ttl: str = ""                           # declarations the card needs (empty for a pure reuse)
    shape_ttl: str = ""
    examples: list[dict] = field(default_factory=list)   # case_id, turtle, note
    misfits: list[dict] = field(default_factory=list)    # case_id, why
    case_ids: list[str] = field(default_factory=list)
    acts: list[str] = field(default_factory=list)
    cluster_id: str = ""
    tags: list[str] = field(default_factory=list)
    note: str = ""
    gate: dict = field(default_factory=dict)
    llm: dict = field(default_factory=dict)

    @property
    def support_acts(self) -> int:
        return len(self.acts)

    @property
    def support_cases(self) -> int:
        return len(self.case_ids)

    def content_hash(self) -> str:
        d = {k: v for k, v in asdict(self).items() if k not in ("gate", "llm")}
        return hashlib.sha1(json.dumps(d, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


def write_cards(cards: list[Card], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps([asdict(c) for c in cards], ensure_ascii=False, indent=1),
                          encoding="utf-8", newline="\n")


def read_cards(path: str | Path) -> list[Card]:
    return [Card(**d) for d in json.loads(Path(path).read_text(encoding="utf-8"))]


# ------------------------------------------------------------------ LLM card draft
class ExampleDraft(BaseModel):
    case_id: str = Field(description="id of a case from the cluster")
    turtle: str = Field(description="Turtle triples (no @prefix lines) encoding this case with the construct; "
                                    "every node carries eo:quote with a verbatim span of the case quote")
    note: str = Field(default="", description="one sentence: how the construct captures the case")


class MisfitDraft(BaseModel):
    case_id: str
    why: str = Field(description="one sentence: why the construct does not fit this case")


class MappingDraft(BaseModel):
    decision: Literal["reuse", "align", "new"]
    terms: list[str] = Field(description="prefixed names of the standard or eo: terms the card uses or aligns with")
    relation: str = Field(default="", description="for align: rdfs:subClassOf / rdfs:subPropertyOf / skos:closeMatch ...")
    reason: str = Field(description="why reuse is enough, or why a new term is needed")


class CardDraft(BaseModel):
    name: str = Field(description="short name of the construct, e.g. 'Deadline for a duty'")
    definition: str = Field(description="plain-English definition, 1-3 sentences")
    mapping: MappingDraft
    tbox_ttl: str = Field(default="", description="Turtle declarations of NEW eo: terms only (no @prefix lines); "
                                                  "empty when the card only reuses existing terms")
    shape_ttl: str = Field(description="one SHACL sh:NodeShape in Turtle (no @prefix lines) named eosh:<Something>Shape, "
                                       "with a target that matches the examples")
    examples: list[ExampleDraft] = Field(description="up to 3 cases of the cluster encoded with the construct")
    misfits: list[MisfitDraft] = Field(default_factory=list, description="1-2 cases of the cluster the construct does not fit")


SYSTEM = """You are an ontology engineer. EU legal acts are encoded as W3C ODRL 2.2 policies (one odrl:Set per act;
rules are odrl:Permission / odrl:Prohibition / odrl:Duty with odrl:action, odrl:assignee, odrl:target,
odrl:constraint), plus an extension namespace eo: for what ODRL cannot hold. You receive a cluster of provisions
that did not fit this rule schema well, all of one gap category. Propose ONE construct that encodes the cluster.

Order of preference, strictly:
1. reuse: an existing term encodes it (ODRL 2.2, an existing eo: term, LegalRuleML, CDM). tbox_ttl stays empty.
2. align: a new eo: term declared rdfs:subClassOf / rdfs:subPropertyOf (or skos:closeMatch) a standard term.
3. new: a new eo: term, with a reason why 1 and 2 fail.
Use only terms from the lists given; never invent an ODRL, LegalRuleML or CDM name. A name not in the lists will be
rejected by an automatic check. New terms go in the eo: namespace and are declared in tbox_ttl with rdf:type,
rdfs:label, skos:definition (and rdfs:domain / rdfs:range for properties). Do not redeclare existing terms.

Encoding conventions (copy them):
- prefixes are fixed and are added for you; do not write @prefix lines. Available: rdf rdfs owl xsd skos sh odrl
  lrmlmm cdm fd335 fd375 celex eo eosh pol ent act.
- policy of an act: <https://w3id.org/eurlex-odrl/policy/act/<CELEX>> a odrl:Set ; odrl:uid (the same IRI) ;
  odrl:permission|odrl:prohibition|odrl:obligation <rule> .  (add odrl:conflict eo:priority when rules use eo:overrides)
- every rule in an example is attached to its policy and has odrl:assignee.
- a rule: pol:rule/<CELEX>-<case_id> a odrl:Duty ; odrl:action act:<verb> ; odrl:assignee ent:<Party> ;
  eo:quote "<verbatim span of the case quote>" .  (pol:rule/... must be written as a full IRI in angle brackets:
  <https://w3id.org/eurlex-odrl/policy/rule/32014R0833-abc123>, since '/' is not allowed in a prefixed name.)
- a fact that is not a rule (validity, amendment ...): <https://w3id.org/eurlex-odrl/policy/fact/<CELEX>-<case_id>/<kind>-1>
- an act: celex:<CELEX>.
- every example node that rests on the text carries eo:quote with a VERBATIM span (copy exactly, at least 6 words)
  of that case's quote.
- dates as "2018-06-30"^^xsd:date; free text as plain literals.
- the SHACL shape: one sh:NodeShape, sh:targetClass or sh:targetSubjectsOf matching your examples, sh:property
  with sh:path / sh:minCount / sh:maxCount / sh:class / sh:datatype / sh:nodeKind and sh:message.
Answer with one JSON object only."""


def term_digest(schema: Graph, prefix_ns: str = EO) -> str:
    """'eo:name - label: definition' lines for the eo: terms of the schema (no actions or entities)."""
    from rdflib.namespace import RDFS, SKOS
    lines = []
    for s in sorted({s for s in schema.subjects(RDF.type, None) if isinstance(s, URIRef) and str(s).startswith(prefix_ns)}):
        label = schema.value(s, RDFS.label) or ""
        definition = schema.value(s, SKOS.definition) or schema.value(s, RDFS.comment) or ""
        lines.append(f"eo:{str(s)[len(prefix_ns):]} - {label}{': ' + str(definition)[:200] if definition else ''}")
    return "\n".join(lines)


def build_prompt(cluster: Cluster, cases: dict[str, Case], eo_digest: str, odrl: list[str], lrml: list[str],
                 max_cases: int = 12) -> str:
    cs = [cases[i] for i in cluster.case_ids][:max_cases]
    body = [f"Gap category: {cluster.category}",
            f"Cluster {cluster.cluster_id}: {cluster.support_cases} provisions in {cluster.support_acts} acts; "
            f"drafting formulas: {', '.join(cluster.cues) or 'none'}."]
    if cluster.category == "nested_condition":
        body.append("Note: ODRL 2.2 already has odrl:LogicalConstraint with odrl:and / odrl:or / odrl:xone / "
                    "odrl:andSequence; prefer it when the nesting is a combination of conditions.")
    body.append("\nProvisions (case_id | act | article | quote | why it did not fit, if known | model wording):")
    for c in cs:
        why = " / ".join(c.whys[:2]) or "-"
        txt = " / ".join(c.texts[:2]) or "-"
        sugg = f" | suggested: {', '.join(c.suggested_terms)}" if c.suggested_terms else ""
        body.append(f"- {c.case_id} | {c.CELEX} | {c.article or '-'} | \"{c.quote[:700]}\" | {why[:300]} | {txt[:200]}{sugg}")
    if len(cluster.case_ids) > max_cases:
        body.append(f"(+{len(cluster.case_ids) - max_cases} more provisions of the same cluster)")
    body += ["\nExisting eo: terms (reuse them when they fit):", eo_digest,
             "\nODRL 2.2 terms (odrl:): " + " ".join(sorted(odrl)),
             "\nLegalRuleML metamodel terms (lrmlmm:): " + " ".join(sorted(lrml)),
             "\nCDM (cdm:): use only cdm:resource_legal_amends_resource_legal, cdm:resource_legal_date_entry-into-force, "
             "cdm:resource_legal_date_end-of-validity, cdm:resource_legal_derogates_resource_legal, unless you are certain.",
             "\nReturn JSON with keys: name, definition, mapping {decision, terms, relation, reason}, tbox_ttl, shape_ttl, "
             "examples [{case_id, turtle, note}] (3, or fewer if the cluster is smaller), misfits [{case_id, why}] "
             "(1-2 cases of this cluster the construct does not fit; empty only if all fit)."]
    return "\n".join(body)


def card_from_draft(draft: CardDraft, cluster: Cluster, usage: dict) -> Card:
    tags = ["reuse" if draft.mapping.decision == "reuse" else "new-term" if draft.mapping.decision == "new" else "align"]
    if cluster.nested:
        tags.append("nested-pending")
    return Card(
        card_id=f"C-{cluster.cluster_id}", origin="llm", category=cluster.category, name=draft.name.strip(),
        definition=draft.definition.strip(), mapping=draft.mapping.model_dump(), tbox_ttl=draft.tbox_ttl.strip(),
        shape_ttl=draft.shape_ttl.strip(), examples=[e.model_dump() for e in draft.examples],
        misfits=[m.model_dump() for m in draft.misfits], case_ids=list(cluster.case_ids), acts=list(cluster.acts),
        cluster_id=cluster.cluster_id, tags=tags, llm=usage)


def draft_card(cluster: Cluster, cases: dict[str, Case], backend: dict, model: str, eo_digest: str,
               odrl: list[str], lrml: list[str], seed: int = 42) -> tuple[Card | None, dict]:
    """One LLM call. Returns (card or None, usage incl. raw text and error)."""
    from ..utils.llm_client import llm_chat
    prompt = build_prompt(cluster, cases, eo_digest, odrl, lrml)
    res = llm_chat(backend, model, SYSTEM, prompt, 0.2, schema_model=CardDraft, seed=seed, max_tokens=4000)
    usage = {"model": model, "prompt_tokens": res.prompt_tokens, "output_tokens": res.output_tokens,
             "finish": res.done_reason}
    draft, note = parse_draft(res.content)
    if draft is None:
        usage["error"] = note
        usage["raw"] = res.content[:12000]
        return None, usage
    if note:
        usage["repaired"] = note
    return card_from_draft(draft, cluster, usage), usage


def parse_draft(text: str) -> tuple[CardDraft | None, str]:
    """(draft, note). If the JSON does not parse, try dropping one line that holds only a brace (a stray
    '}' was the failure seen in P2); the repair is kept only if the result validates against CardDraft."""
    body = _json_part(text)
    try:
        return CardDraft.model_validate_json(body), ""
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {str(exc)[:300]}"
    lines = body.splitlines()
    for i, line in enumerate(lines):
        if line.strip() in ("}", "},"):
            try:
                return CardDraft.model_validate_json("\n".join(lines[:i] + lines[i + 1:])), f"removed stray brace line {i + 1}"
            except Exception:  # noqa: BLE001
                continue
    return None, error


def _json_part(text: str) -> str:
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    return t[t.find("{"): t.rfind("}") + 1] if "{" in t else t


# ------------------------------------------------------------------ seed cards
SEEDS = [
    {"id": "S-exception-override", "category": "exception", "name": "Exception overrides a rule",
     "terms": ["overrides", "Strength", "strength", "defeasible", "strict", "defeater", "priority"],
     "shapes": ["OverrideShape", "OverrideQualityShape", "UnresolvedConflictShape", "DefeaterShape", "PolicyConflictShape"],
     "example_pred": "overrides", "decision": "align", "standard": ["lrmlmm:Override", "lrmlmm:over", "lrmlmm:under", "odrl:ConflictTerm"],
     "reason": "ODRL has no rule-to-rule precedence; LegalRuleML Override is not an RDF term, so eo:overrides mirrors it (T5)."},
    {"id": "S-derogation", "category": "exception", "name": "Rule derogates from another act",
     "terms": ["derogatesFrom", "derogatedProvision"], "shapes": ["DerogationShape", "DerogationQualityShape"],
     "example_pred": "derogatesFrom", "decision": "align", "standard": ["cdm:resource_legal_derogates_resource_legal"],
     "reason": "CDM states derogation between whole acts; the rule-level link needs an eo: property (T5/T6)."},
    {"id": "S-validity", "category": "validity", "name": "Validity statement (entry into force, application, end)",
     "terms": ["ValidityStatement", "ValidityKind", "entryIntoForce", "application", "endOfValidity", "validityKind",
               "validityOf", "onDate", "dateExpression"], "shapes": ["ValidityStatementShape"],
     "example_class": "ValidityStatement", "decision": "align",
     "standard": ["cdm:resource_legal_date_entry-into-force", "cdm:resource_legal_date_end-of-validity"],
     "reason": "Cellar gives act-level dates (T6); the statement with its wording and kind needs an eo: class."},
    {"id": "S-amendment", "category": "amendment", "name": "Amending instruction",
     "terms": ["Amendment", "amendingAct", "amendedAct", "amendedLocation", "amendmentOperation", "introducesRule"],
     "shapes": ["AmendmentShape", "AmendmentQualityShape"], "example_class": "Amendment", "decision": "align",
     "standard": ["cdm:resource_legal_amends_resource_legal"],
     "reason": "Cellar has act-to-act amendment links without sub-act locations or inserted text (T6)."},
    {"id": "S-logical-constraint", "category": "nested_condition", "name": "Combined conditions (ODRL logical constraint)",
     "terms": [], "shapes": ["LogicalConstraintShape"], "example_class_odrl": "LogicalConstraint", "decision": "reuse",
     "standard": ["odrl:LogicalConstraint", "odrl:and", "odrl:or", "odrl:xone", "odrl:andSequence"],
     "reason": "ODRL 2.2 logical constraints already combine conditions; used by T17 for alternatives.",
     "tags": ["nested-pending"]},
]


def _closure(g: Graph, node, out: Graph) -> None:
    for p, o in g.predicate_objects(node):
        if (node, p, o) in out:
            continue
        out.add((node, p, o))
        if isinstance(o, BNode):
            _closure(g, o, out)


_PREFIX_PAIRS = re.findall(r"@prefix (\w+): <([^>]+)>", PREFIXES)


def _ttl(g: Graph) -> str:
    """Turtle without the @prefix lines that PREFIXES already supplies (other prefixes are kept)."""
    for p, ns in _PREFIX_PAIRS:
        g.bind(p, ns, override=True, replace=True)
    known = {p for p, _ in _PREFIX_PAIRS}
    text = g.serialize(format="turtle")
    return "\n".join(line for line in text.splitlines()
                     if not (line.startswith("@prefix") and line.split()[1].rstrip(":") in known)).strip()


def _example_graph(gold: Graph, subject) -> Graph:
    from ..utils.rdf_export import ODRL
    """The node, the rules it points to (whole), and the policy triples that hold them (type, uid, conflict)."""
    rule_types = {ODRL.Permission, ODRL.Prohibition, ODRL.Duty}
    out = Graph()
    _closure(gold, subject, out)
    objs = [o for o in out.objects() if isinstance(o, URIRef)]
    for node in [subject, *objs]:
        types = set(gold.objects(node, RDF.type))
        for t in types:
            out.add((node, RDF.type, t))
        if node != subject and types & rule_types:
            _closure(gold, node, out)
        for pol, p in gold.subject_predicates(node):
            if p in (ODRL.permission, ODRL.prohibition, ODRL.obligation):
                out.add((pol, p, node))
                for q in (RDF.type, ODRL.uid, ODRL.conflict):
                    for v in gold.objects(pol, q):
                        out.add((pol, q, v))
    return out


def seed_cards(extension: Graph, shapes: Graph, gold: Graph | None, act_of=lambda gid: gid.split("-")[0]) -> list[Card]:
    """Cards for the eo: terms in eo_extension.ttl (approved for T17 on 2026-11-28) and ODRL logical constraints.

    Examples come from T17's L1 gold graph (``gold``): up to 3 nodes that use the card's main term.
    """
    from rdflib.namespace import SKOS

    from ..utils.rdf_export import ODRL
    shp ="https://w3id.org/eurlex-odrl/shapes#"
    out = []
    for s in SEEDS:
        tbox = Graph()
        for t in s["terms"]:
            _closure(extension, URIRef(EO + t), tbox)
        sg = Graph()
        for name in s["shapes"]:
            _closure(shapes, URIRef(shp + name), sg)
        _closure(shapes, URIRef(shp), sg)                      # eosh: sh:declare (SPARQL prefixes)
        defs = [str(extension.value(URIRef(EO + t), SKOS.definition) or "") for t in s["terms"][:1]]
        examples = []
        if gold is not None:
            if "example_pred" in s:
                subjects = sorted({x for x in gold.subjects(URIRef(EO + s["example_pred"]), None)})
            elif "example_class" in s:
                subjects = sorted(set(gold.subjects(RDF.type, URIRef(EO + s["example_class"]))))
            else:                                               # rules whose constraint is a logical constraint
                subjects = sorted({r for r in gold.subjects(ODRL.constraint, None)
                                   if any((c, RDF.type, ODRL[s["example_class_odrl"]]) in gold
                                          for c in gold.objects(r, ODRL.constraint))})
            seen_acts: set = set()
            for x in subjects:
                gid = str(gold.value(x, URIRef(EO + "goldId")) or "")
                if not gid or (act_of(gid) in seen_acts and len(subjects) > 3):
                    continue
                seen_acts.add(act_of(gid))
                examples.append({"case_id": gid, "turtle": _ttl(_example_graph(gold, x)), "note": "from the T17 L1 gold graph"})
                if len(examples) == 3:
                    break
        definition = defs[0] if defs and defs[0] else s["reason"]
        if s["id"] == "S-logical-constraint":
            definition = "Several conditions on one rule combined with odrl:and / odrl:or / odrl:xone / odrl:andSequence (ODRL 2.2 logical constraint)."
        out.append(Card(
            card_id=s["id"], origin="seed", category=s["category"], name=s["name"], definition=definition,
            mapping={"decision": s["decision"], "terms": [f"eo:{t}" for t in s["terms"]] + s["standard"],
                     "relation": "rdfs:seeAlso / skos:closeMatch" if s["decision"] == "align" else "", "reason": s["reason"]},
            tbox_ttl=_ttl(tbox), shape_ttl=_ttl(sg), examples=examples,
            case_ids=[e["case_id"] for e in examples], acts=sorted({act_of(e["case_id"]) for e in examples}),
            tags=["seed", "reuse" if s["decision"] == "reuse" else "align", *s.get("tags", [])],
            note="Term already in resources/eo_extension.ttl, approved for the T17 build on 2026-11-28; confirm or change it here."
            if s["terms"] else "Standard ODRL 2.2 construct already used by the T17 build; confirm it as the encoding for nested conditions."))
    return out
