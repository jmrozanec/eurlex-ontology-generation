"""Tests for the layered ontology build (T17): L0 eo: extension terms and the L1 gold builder."""
import shutil

import pytest
from rdflib import Literal, URIRef
from rdflib.namespace import RDF

from eurlex_ontology_generation.ontology_build.gold import (
    GoldBuilder, check_enrichment, read_back, round_trip, split_pieces)
from eurlex_ontology_generation.ontology_build.schema import CELEX, FD375, schema_graph, validate
from eurlex_ontology_generation.utils.rdf_export import ODRL, namespaces

NS = namespaces()
EO, POL, ENT = NS["eo"], NS["pol"], NS["ent"]
HAS_JAVA = shutil.which("java") is not None


def _row(gid, rtype, assignee, action, target, constraints="", exc="", flags="", quote="q", article="Art. 1"):
    return {"gold_id": gid, "CELEX": gid.split("-")[0], "article": article, "rule_type": rtype, "assignee": assignee,
            "action": action, "target": target, "constraints": constraints, "exception_of": exc, "flags": flags,
            "quote": quote, "confidence": "high", "notes": ""}


# Three gold rows of 32014R0833 (Art. 2(2): a prohibition and its exception) and three of 32018R1300
# (an amending instruction, the rule its inserted annex holds, and the entry-into-force clause).
R0833 = [
    _row("32014R0833-002", "prohibition", "the competent authorities", "grant an authorisation",
         "exports of dual-use goods and technology",
         "to any natural or legal person, entity or body in Russia or for use in Russia ; if they have reasonable "
         "grounds to believe that the end-user might be a military end-user or that the goods might have a military end-use",
         flags="nested_condition", quote="the competent authorities shall not grant an authorisation"),
    _row("32014R0833-003", "permission", "the competent authorities", "grant an authorisation",
         "exports of dual-use goods and technology",
         "where the export concerns the execution of an obligation arising from a contract or an agreement concluded before 1 August 2014",
         exc="32014R0833-002", flags="exception", quote="The competent authorities may, however, grant an authorisation"),
    _row("32014R0833-027", "duty", "Member States", "lay down the rules on penalties", "penalties",
         "the penalties must be effective, proportionate and dissuasive", flags="sanction", quote="lay down the rules on penalties"),
]
E0833 = {
    "celex": "32014R0833",
    "entities": [
        {"name": "CompetentAuthority", "label": "competent authority", "kind": "class", "upper": "PublicAuthority",
         "evidence": "the competent authorities"},
        {"name": "DualUseGoodsAndTechnology", "label": "dual-use goods and technology", "kind": "class",
         "upper": "Resource", "evidence": "dual-use goods"},
        {"name": "MemberState", "label": "Member State", "kind": "class", "upper": "Country", "evidence": "Member States"},
        {"name": "Penalty", "label": "penalty", "kind": "class", "upper": "Measure", "evidence": "penalties"},
    ],
    "rows": [
        {"gold_id": "32014R0833-002", "assignee": "CompetentAuthority", "target": "DualUseGoodsAndTechnology",
         "action": "grant", "constraints": [
             {"text": "to any natural or legal person, entity or body in Russia or for use in Russia", "form": "any_of",
              "items": [{"left": "spatial", "op": "eq", "value": "in Russia"},
                        {"left": "purpose", "op": "eq", "value": "for use in Russia"}]},
             {"text": "if they have reasonable grounds to believe that the end-user might be a military end-user or "
                      "that the goods might have a military end-use", "form": "all_of",
              "items": [{"left": "condition", "op": "eq", "value": "reasonable grounds to believe"}]}]},
        {"gold_id": "32014R0833-003", "assignee": "CompetentAuthority", "target": "DualUseGoodsAndTechnology",
         "action": "grant", "constraints": [
             {"text": "where the export concerns the execution of an obligation arising from a contract or an agreement "
                      "concluded before 1 August 2014", "form": "all_of",
              "items": [{"left": "dateTime", "op": "lt", "value": "2014-08-01"}]}]},
        {"gold_id": "32014R0833-027", "assignee": "MemberState", "target": "Penalty", "action": "adopt",
         "constraints": [{"text": "the penalties must be effective, proportionate and dissuasive", "form": "all_of",
                          "items": [{"left": "condition", "op": "eq", "value": "effective, proportionate and dissuasive"}]}],
         "nonfit": [{"category": "sanction", "why": "Duty to lay down penalties; no sanction construct yet.",
                     "suggested_term": "odrl:remedy"}]},
    ],
}
R1300 = [
    _row("32018R1300-003", "none", "", "replace point I.H of Annex I", "Regulation (EC) No 2535/2001 Annex I point I.H",
         flags="amendment", quote="in Annex I, point I.H is replaced"),
    _row("32018R1300-004", "permission", "unspecified", "import at exemption from duty within the tariff quotas",
         "products under quota order numbers", "09.4179: 7 200 t annually", flags="amendment ; validity",
         quote="Applicable duty: exemption"),
    _row("32018R1300-015", "none", "", "enter into force", "this Regulation",
         "third day following publication in the Official Journal", flags="validity",
         quote="This Regulation shall enter into force on the third day"),
]
E1300 = {
    "celex": "32018R1300",
    "entities": [
        {"name": "Importer", "label": "importer", "kind": "class", "upper": "Undertaking", "evidence": "importers"},
        {"name": "DairyProduct", "label": "dairy product", "kind": "class", "upper": "Resource", "evidence": "products"},
        {"name": "Regulation_EC_2535_2001", "label": "Regulation (EC) No 2535/2001", "kind": "individual",
         "upper": "LegalAct", "evidence": "Regulation (EC) No 2535/2001"},
        {"name": "MemberState", "label": "Member State", "kind": "class", "upper": "Country", "evidence": "Member States"},
    ],
    "rows": [
        {"gold_id": "32018R1300-003", "target": "Regulation_EC_2535_2001", "action": "amend",
         "amendment": {"amended_act": "32001R2535", "location": "Annex I point I.H", "operation": "R",
                       "inserted_rules": ["32018R1300-004"]}},
        {"gold_id": "32018R1300-004", "assignee": None, "inferred_assignee": "Importer",
         "inferred_assignee_why": "Licence holders import within the quota.", "target": "DairyProduct", "action": "import",
         "constraints": [{"text": "09.4179: 7 200 t annually", "form": "all_of",
                          "items": [{"left": "count", "op": "lteq", "value": "7200", "unit": "t"}]}]},
        {"gold_id": "32018R1300-015", "target": None, "action": "",
         "constraints": [{"text": "third day following publication in the Official Journal", "form": "all_of",
                          "items": [{"left": "condition", "op": "eq", "value": "third day following publication"}]}],
         "validity": [{"kind": "entryIntoForce", "date": None,
                       "expression": "on the third day following that of its publication"}]},
    ],
}
ACT_TEXT = ("the competent authorities shall not grant an authorisation dual-use goods Member States penalties "
            "importers products Regulation (EC) No 2535/2001 in Russia for use in Russia reasonable grounds to believe "
            "effective, proportionate and dissuasive third day following publication")


@pytest.fixture(scope="module")
def built():
    b = GoldBuilder()
    b.add_act("32014R0833", R0833, E0833, ACT_TEXT)
    b.add_act("32018R1300", R1300, E1300, ACT_TEXT)
    return b


def full(b, candidates=True):
    g = schema_graph()
    g += b.accepted
    if candidates:
        g += b.candidates
    return g


# ------------------------------------------------------------------------------------------------ L0
def test_schema_declares_the_approved_terms():
    g = schema_graph()
    from rdflib.namespace import OWL
    for term in ("overrides", "strength", "derogatesFrom", "validityKind", "validityOf", "amendingAct",
                 "amendedAct", "amendmentOperation", "introducesRule"):
        assert (EO[term], RDF.type, OWL.ObjectProperty) in g, term
    assert (EO.priority, RDF.type, ODRL.ConflictTerm) in g
    assert (EO.Amendment, RDF.type, OWL.Class) in g and (EO.ValidityStatement, RDF.type, OWL.Class) in g


def test_schema_moves_with_the_base_iri():
    g = schema_graph(base_iri="https://example.org/x/")
    assert (URIRef("https://example.org/x/ontology#overrides"), None, None) in g
    assert (EO.overrides, None, None) not in g


# ------------------------------------------------------------------------------------------------ L1
def test_exception_becomes_override_and_policy_declares_priority(built):
    g = built.accepted
    assert (POL["rule/32014R0833-003"], EO.overrides, POL["rule/32014R0833-002"]) in g
    assert (POL["act/32014R0833"], ODRL.conflict, EO.priority) in g
    assert (POL["act/32018R1300"], ODRL.conflict, EO.priority) not in g


def test_alternatives_become_an_odrl_or(built):
    g = built.accepted
    logical = [c for c in g.objects(POL["rule/32014R0833-002"], ODRL.constraint)
               if (c, RDF.type, ODRL.LogicalConstraint) in g]
    assert len(logical) == 1
    assert len(list(g.objects(logical[0], ODRL["or"]))) == 2       # one odrl:or value per member (ODRL JSON-LD form)


def test_typed_constraints(built):
    g = built.accepted
    vals = [g.value(c, ODRL.rightOperand) for c in g.objects(POL["rule/32014R0833-003"], ODRL.constraint)]
    assert Literal("2014-08-01", datatype=URIRef("http://www.w3.org/2001/XMLSchema#date")) in vals
    c = next(iter(g.objects(POL["rule/32018R1300-004"], ODRL.constraint)))
    assert g.value(c, ODRL.unit) == URIRef("http://qudt.org/vocab/unit/TONNE")


def test_amendment_and_validity_facts(built):
    g = built.accepted
    a = POL["fact/32018R1300-003/amendment-1"]
    assert (a, RDF.type, EO.Amendment) in g
    assert (a, EO.amendedAct, CELEX["32001R2535"]) in g
    assert (a, EO.amendmentOperation, FD375.R) in g
    assert (a, EO.introducesRule, POL["rule/32018R1300-004"]) in g
    v = POL["fact/32018R1300-015/validity-1"]
    assert (v, EO.validityKind, EO.entryIntoForce) in g and (v, EO.validityOf, CELEX["32018R1300"]) in g


def test_entities_and_inferred_bearers_are_candidates(built):
    assert (ENT.CompetentAuthority, RDF.type, None) not in built.accepted
    assert (ENT.CompetentAuthority, EO.status, Literal("candidate")) in built.candidates
    assert (POL["rule/32018R1300-004"], ODRL.assignee, ENT.Importer) in built.candidates
    assert (POL["rule/32018R1300-004"], ODRL.assignee, None) not in built.accepted
    assert built.entity_conflicts == []          # MemberState defined the same way in both acts


def test_checked_typing_goes_into_the_accepted_graph():
    b = GoldBuilder(typing_accepted={"32018R1300"})
    b.add_act("32014R0833", R0833, E0833, ACT_TEXT)     # unchecked act first: its typing starts as candidate
    b.add_act("32018R1300", R1300, E1300, ACT_TEXT)
    # only in the unchecked act -> candidate
    assert (ENT.CompetentAuthority, EO.status, Literal("candidate")) in b.candidates
    assert (ENT.CompetentAuthority, None, None) not in b.accepted
    # only in the checked act -> accepted
    assert (ENT.Importer, EO.status, Literal("accepted")) in b.accepted
    assert (ENT.Importer, None, None) not in b.candidates
    # in both, same typing: promoted out of the candidate file, one status only
    assert (ENT.MemberState, EO.status, Literal("accepted")) in b.accepted
    assert (ENT.MemberState, None, None) not in b.candidates
    assert len(list(b.accepted.objects(ENT.MemberState, EO.status))) == 1
    # inferred bearers stay candidates whatever the act's typing status
    assert (POL["rule/32018R1300-004"], ODRL.assignee, ENT.Importer) in b.candidates
    assert (POL["rule/32018R1300-004"], ODRL.assignee, None) not in b.accepted


def test_nested_rule_piece_is_not_a_constraint_but_round_trips():
    import copy
    e = copy.deepcopy(E0833)
    row = next(r for r in e["rows"] if r["gold_id"] == "32014R0833-027")
    row["constraints"][0] = {"text": row["constraints"][0]["text"], "form": "nested_rule", "items": []}
    b = GoldBuilder()
    b.add_act("32014R0833", R0833, e, ACT_TEXT)
    node = POL["rule/32014R0833-027"]
    assert list(b.accepted.objects(node, ODRL.constraint)) == []          # does not narrow the rule
    rt = round_trip({"32014R0833": R0833}, b.accepted)
    assert "constraints" not in rt["rows"]["32014R0833-027"]["lost"]      # wording still reads back


def test_conflicting_typing_is_never_promoted():
    e1300 = {**E1300, "entities": [dict(x, upper="PublicAuthority") if x["name"] == "MemberState" else x
                                   for x in E1300["entities"]]}
    b = GoldBuilder(typing_accepted={"32018R1300"})
    b.add_act("32014R0833", R0833, E0833, ACT_TEXT)
    b.add_act("32018R1300", R1300, e1300, ACT_TEXT)
    assert (ENT.MemberState, EO.status, Literal("candidate")) in b.candidates
    assert (ENT.MemberState, RDF.type, None) not in b.accepted
    assert len(b.entity_conflicts) == 1


def test_round_trip_keeps_text_and_lists_lost_flags(built):
    rows = {"32014R0833": R0833, "32018R1300": R1300}
    rt = round_trip(rows, built.accepted)
    t = rt["totals"]
    assert t["rows"] == t["rows_in_graph"] == 6
    for k in ("rule_type", "assignee", "action", "target", "quote", "article", "constraints", "exception_of"):
        assert t[k] == 6, k
    assert rt["rows"]["32014R0833-027"]["flags_lost"] == ["sanction"]
    # amendment is kept (the instruction row introduces the rule); validity is lost (no date constraint)
    assert rt["rows"]["32018R1300-004"]["flags_lost"] == ["validity"]
    assert rt["rows"]["32014R0833-003"]["flags_lost"] == []
    assert rt["rows"]["32018R1300-015"]["flags_lost"] == []


def test_nonfit_records_use_the_t16_shape(built):
    n = [x for x in built.nonfit if x.linked_rule_ids == ["32014R0833-027"]]
    assert len(n) == 1 and n[0].category == "sanction" and n[0].run == "gold-ontology" and len(n[0].id) == 12


def test_enrichment_check_catches_bad_items():
    bad = {"entities": [{"name": "X y", "kind": "thing", "upper": "Nope", "evidence": "not in text"}],
           "rows": [{"gold_id": "32014R0833-003", "assignee": "Missing", "action": "fly",
                     "constraints": [{"text": "other", "form": "all_of", "items": []}]}]}
    from eurlex_ontology_generation.utils.vocabulary import load_vocabulary
    problems = check_enrichment([R0833[1]], bad, ACT_TEXT, load_vocabulary())
    text = "\n".join(problems)
    for needle in ("not IRI-safe", "kind", "upper", "evidence", "not a listed entity", "action", "constraint pieces"):
        assert needle in text, needle


def test_lettered_alternatives_across_pieces_and_defeater_misfit():
    rows = [
        _row("32014R0833-037", "prohibition", "unspecified", "satisfy claims", "claims",
             "if made by: (a) entities listed in Annex III ; (b) any other Russian person, entity or body"),
        _row("32014R0833-039", "permission", "the persons", "seek judicial review", "non-performance",
             exc="32014R0833-037", flags="exception"),
    ]
    enr = {"entities": [{"name": "Claim", "kind": "class", "upper": "Document"}],
           "rows": [{"gold_id": "32014R0833-037", "target": "Claim", "action": "pay", "constraints": [
                        {"text": "if made by: (a) entities listed in Annex III", "form": "any_of",
                         "items": [{"left": "recipient", "op": "eq", "value": "entities listed in Annex III"}]},
                        {"text": "(b) any other Russian person, entity or body", "form": "any_of",
                         "items": [{"left": "recipient", "op": "eq", "value": "any other Russian person"}]}]},
                    {"gold_id": "32014R0833-039", "action": "request", "strength": "defeater"}]}
    b = GoldBuilder()
    b.add_act("32014R0833", rows, enr, "")
    g = b.accepted
    cs = list(g.objects(POL["rule/32014R0833-037"], ODRL.constraint))
    assert len(cs) == 1 and (cs[0], RDF.type, ODRL.LogicalConstraint) in g      # (a) OR (b), not (a) AND (b)
    assert round_trip({"32014R0833": rows}, g)["rows"]["32014R0833-037"]["lost"] == []
    assert (POL["rule/32014R0833-039"], EO.strength, None) not in g           # misfit C: no override, no defeater
    assert {n.detector for n in b.nonfit} >= {"gold-build:exception-misfit", "gold-build:defeater-without-override"}


def test_split_pieces():
    assert split_pieces("a ; b ;c") == ["a", "b ;c"]


# ------------------------------------------------------------------------------------- SHACL and HermiT
def test_valid_build_has_no_violations(built):
    v = validate(full(built), reasoner=False)
    assert v["violations"] == 0, [r for r in v["project_shapes"]["results"] + v["extension_shapes"]["results"]
                                  if r["severity"] == "Violation"]


NO_ASSIGNEE = "A rule needs an odrl:assignee (the party holding the permission, prohibition or duty)."
GOLD_UNSPECIFIED = "Gold rule without odrl:assignee: the act names no bearer (gold assignee 'unspecified')."


def _messages(v, severity):
    return [r["message"] for r in v["project_shapes"]["results"] + v["extension_shapes"]["results"]
            if r["severity"] == severity]


def test_gold_rule_with_unspecified_bearer_is_a_warning_not_a_violation(built):
    # 32018R1300-004: gold assignee "unspecified", inferred bearer only in the candidate file (Jernej 2026-11-28)
    v = validate(full(built, candidates=False), reasoner=False)
    assert _messages(v, "Violation") == []
    assert GOLD_UNSPECIFIED in _messages(v, "Warning")


@pytest.mark.parametrize("fault", [
    lambda g: g.remove((POL["rule/32014R0833-003"], ODRL.assignee, None)),          # gold names a bearer, link lost
    lambda g: (g.remove((POL["rule/32018R1300-004"], EO.source, None)),              # not gold: pipeline-like rule
               g.remove((POL["rule/32018R1300-004"], ODRL.assignee, None))),
])
def test_missing_assignee_is_still_a_violation_outside_unspecified_gold(built, fault):
    g = full(built)
    fault(g)
    assert NO_ASSIGNEE in _messages(validate(g, reasoner=False), "Violation")


@pytest.mark.parametrize("fault, message", [
    (lambda g: g.add((POL["rule/32014R0833-002"], EO.overrides, POL["rule/32014R0833-002"])), "cycle"),
    (lambda g: g.add((POL["rule/32014R0833-003"], EO.overrides, ENT.CompetentAuthority)), "must point to an ODRL rule"),
    (lambda g: g.add((POL["rule/32014R0833-003"], EO.overrides, POL["rule/32018R1300-004"])), "two different policies"),
    (lambda g: g.remove((POL["fact/32018R1300-003/amendment-1"], EO.amendmentOperation, None)), "fd_375"),
    (lambda g: g.add((POL["fact/32018R1300-015/validity-1"], EO.validityKind, EO.application)), "eo:validityKind"),
    (lambda g: g.add((POL["rule/32014R0833-002"], EO.strength, EO.defeater)), "defeater must override"),
])
def test_shapes_catch_faults(built, fault, message):
    g = full(built)
    fault(g)
    v = validate(g, reasoner=False)
    found = [r["message"] for r in v["project_shapes"]["results"] + v["extension_shapes"]["results"]
             if r["severity"] == "Violation"]
    assert any(message in m for m in found), found


LINK_TEXT = ACT_TEXT + " Member States such as Croatia; importers of dairy products; Annex I to this Regulation"


def _linked(links, accepted=True, extra_entities=()):
    b = GoldBuilder(typing_accepted={"32014R0833", "32018R1300"})
    b.add_act("32014R0833", R0833, E0833, ACT_TEXT)
    b.add_act("32018R1300", R1300, E1300, ACT_TEXT)
    b.add_links("32018R1300", {"new_entities": list(extra_entities), "links": links}, accepted, LINK_TEXT)
    b.finish_links()
    return b


def _link(rel, child, parent=None, celex=None, ev="Member States"):
    return {"relation": rel, "child": child, "parent": parent, "celex": celex, "evidence": ev, "basis": "test"}


def test_links_are_written_with_their_quote_and_guards_drop_bad_ones():
    croatia = {"name": "Croatia", "label": "Croatia", "kind": "individual", "upper": "Country", "evidence": "Croatia"}
    b = _linked([
        _link("type", "Croatia", "MemberState", ev="Member States such as Croatia"),               # kept
        _link("sameAsAct", "Regulation_EC_2535_2001", celex="32001R2535", ev="Regulation (EC) No 2535/2001"),  # kept
        _link("subClassOf", "Importer", "DairyProduct", ev="importers of dairy products"),        # Party vs Asset
        _link("subClassOf", "DairyProduct", "Importer", ev="not in the text"),                    # not verbatim
        _link("partOf", "Regulation_EC_2535_2001", "Regulation_EC_2535_2001", ev="Annex I"),      # self-link
        _link("subClassOf", "Ghost", "MemberState"),                                              # unknown entity
    ], extra_entities=[croatia])
    g = b.accepted
    assert (ENT.Croatia, RDF.type, ENT.MemberState) in g
    from rdflib.namespace import OWL, SKOS
    assert (ENT.Regulation_EC_2535_2001, SKOS.exactMatch, CELEX["32001R2535"]) in g
    ax = [a for a in g.subjects(OWL.annotatedSource, ENT.Croatia)]
    assert len(ax) == 1 and g.value(ax[0], EO.quote) == Literal("Member States such as Croatia")
    whys = sorted(d["why"] for d in b.link_report["dropped"])
    assert len(whys) == 4 and any("core types" in w for w in whys) and any("verbatim" in w for w in whys)
    assert (ENT.Importer, None, ENT.DairyProduct) not in g


def test_subclass_cycle_is_dropped_and_partof_stays_candidate():
    cls = lambda n, up: {"name": n, "label": n, "kind": "class", "upper": up, "evidence": "Member States"}
    b = _linked([_link("subClassOf", "A1", "B1"), _link("subClassOf", "B1", "A1"),
                 _link("subClassOf", "A1", "C1"),
                 _link("partOf", "CompetentAuthority", "MemberState")],
                extra_entities=[cls("A1", "Resource"), cls("B1", "Resource"), cls("C1", "Resource")])
    from rdflib.namespace import DCTERMS, RDFS
    assert (ENT.A1, RDFS.subClassOf, ENT.B1) not in b.accepted and (ENT.B1, RDFS.subClassOf, ENT.A1) not in b.accepted
    assert (ENT.A1, RDFS.subClassOf, ENT.C1) in b.accepted
    assert sum("cycle" in d["why"] for d in b.link_report["dropped"]) == 2
    assert (ENT.CompetentAuthority, DCTERMS.isPartOf, ENT.MemberState) in b.candidates   # no approved term yet
    assert (ENT.CompetentAuthority, DCTERMS.isPartOf, None) not in b.accepted


def test_unchecked_links_go_to_the_candidate_graph():
    from rdflib.namespace import RDFS
    b = _linked([_link("subClassOf", "Importer", "MemberState", ev="Member States")], accepted=False)
    assert (ENT.Importer, RDFS.subClassOf, ENT.MemberState) in b.candidates
    assert (ENT.Importer, RDFS.subClassOf, ENT.MemberState) not in b.accepted


@pytest.mark.skipif(not HAS_JAVA, reason="HermiT needs Java")
def test_links_keep_the_graph_valid_and_consistent():
    croatia = {"name": "Croatia", "label": "Croatia", "kind": "individual", "upper": "Country", "evidence": "Croatia"}
    b = _linked([_link("type", "Croatia", "MemberState", ev="Member States such as Croatia"),
                 _link("sameAsAct", "Regulation_EC_2535_2001", celex="32001R2535", ev="Regulation (EC) No 2535/2001")],
                extra_entities=[croatia])
    v = validate(full(b), reasoner=True)
    assert v["violations"] == 0, v["project_shapes"]["results"]
    assert v["hermit"]["consistent"] is True


@pytest.mark.skipif(not HAS_JAVA, reason="HermiT needs Java")
def test_hermit_consistent_and_catches_self_override(built):
    g = full(built)
    from eurlex_ontology_generation.utils.rdf_validate import reasoner_check
    from rdflib.namespace import XSD
    # xsd:date is outside the OWL 2 datatype map: HermiT must still load a dated validity statement
    g.add((POL["fact/32018R1300-015/validity-1"], EO.onDate, Literal("2018-10-01", datatype=XSD.date)))
    ok = reasoner_check(g)
    assert ok["consistent"] is True, ok
    g.add((POL["rule/32014R0833-003"], EO.overrides, POL["rule/32014R0833-003"]))
    assert reasoner_check(g)["consistent"] is False
