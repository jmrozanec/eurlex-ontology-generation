"""L2 Cellar layer: mapping of Cellar facts to approved eo: terms, no overwrite of L1, comparison with gold."""
from rdflib import Graph, Literal
from rdflib.namespace import OWL, RDF, XSD

from eurlex_ontology_generation.ontology_build.cellar import (
    CellarBuilder, check_no_overwrite, compare, extract, gold_facts, location_key, readable_location)
from eurlex_ontology_generation.ontology_build.schema import CELEX, FD375, schema_graph, validate
from eurlex_ontology_generation.utils.rdf_export import namespaces

FD = "http://publications.europa.eu/resource/authority/fd_335/"
EO = namespaces()["eo"]
POL = namespaces()["pol"]


def _ann_code(code: str, table: str = "fd_335") -> str:
    return "{%s|http://publications.europa.eu/resource/authority/%s/%s}" % (code, table, code)


FACTS = {
    "celex": "32099L0001",
    "work": "http://publications.europa.eu/resource/cellar/x",
    "direct": [{"p": "cdm:resource_legal_date_entry-into-force", "o": "2099-01-21"},
               {"p": "cdm:resource_legal_in-force", "o": "1"}],
    "incoming": [{"s": "32099R0009", "p": "cdm:resource_legal_amends_resource_legal"}],
    "axioms": [
        {"src": "32099L0001", "prop": "cdm:resource_legal_date_entry-into-force", "tgt": "2099-01-21",
         "ann": {"ann:comment_on_date": [f"{_ann_code('DATPUB')} +20 {_ann_code('V')} {_ann_code('ART')} 3"],
                 "ann:type_of_date": [_ann_code("EV")]}},
        {"src": "32099L0001", "prop": "cdm:resource_legal_date_entry-into-force", "tgt": "2099-06-01",
         "ann": {"ann:type_of_date": [_ann_code("MA")]}},
        {"src": "32099L0001", "prop": "cdm:resource_legal_date_entry-into-force", "tgt": "2099-01-05",
         "ann": {"ann:type_of_date": [_ann_code("PE")]}},
        {"src": "32099L0001", "prop": "cdm:resource_legal_date_end-of-validity", "tgt": "9999-12-31", "ann": {}},
        {"src": "32099L0001", "prop": "cdm:directive_date_transposition", "tgt": "2100-01-01", "ann": {}},
        {"src": "32099L0001", "prop": "cdm:resource_legal_amends_resource_legal", "tgt": "31990L0001",
         "ann": {"ann:reference_to_modified_location": [f"{_ann_code('AR', 'fd_370')} 22 {_ann_code('PA', 'fd_370')} 3a L1"],
                 "ann:role2": [_ann_code("R", "fd_375")], "ann:start_of_validity": ["2099/01/21"]}},
        # the newer axiom repeats the same instruction with the modifying location: folded into the one above
        {"src": "32099L0001", "prop": "cdm:resource_legal_does_replacement_of_resource_legal", "tgt": "31990L0001",
         "ann": {"ann:reference_to_modified_location": ["ART:22 PAR:3a"],
                 "ann:reference_to_modifying_location": ["ART:1 PNT:5"], "ann:start_of_validity": ["2099-01-21"]}},
        {"src": "32099L0001", "prop": "cdm:resource_legal_repeals_resource_legal", "tgt": "31980L0001", "ann": {}},
        {"src": "32099L0001", "prop": "cdm:resource_legal_derogates_resource_legal", "tgt": "31970L0001",
         "ann": {"ann:reference_to_modified_location": [f"{_ann_code('AR', 'fd_370')} 5"]}},
        # incoming link held by another act: not this act's fact
        {"src": "32099R0009", "prop": "cdm:resource_legal_amends_resource_legal", "tgt": "32099L0001", "ann": {}},
    ],
}


def test_locations_are_read_in_gold_wording():
    assert readable_location("{AR} 22 {PA} 3a L1") == "Art. 22(3a) first subparagraph"
    assert readable_location("{AR} 3.4") == "Art. 3(4)"
    assert readable_location("{AN} III {PTA} A {TXT}") == "Annex III point A"
    assert readable_location("{AR} 5 {PO} (h)") == "Art. 5(h)"
    assert readable_location("ART:18.A ALN:2") == "Art. 18a subparagraph 2"
    assert location_key("ART:18.A ALN:2") == ("Art", "18a")
    assert location_key("Art. 4(1a)-(1c)") == ("Art", "4")
    assert location_key("Annex I point I.H") == location_key("{AN} I {PO} I.H") == ("Annex", "I")
    assert location_key("whole act") == ("Act", "")


def test_mapping_uses_only_approved_terms_and_logs_the_rest():
    mapped, unmapped = extract(FACTS)
    val = {(f["kind"], f["date"]) for f in mapped if f["fact"] == "validity"}
    assert val == {("entryIntoForce", "2099-01-21"), ("application", "2099-06-01")}   # open end 9999 dropped
    am = [f for f in mapped if f["fact"] == "amendment"]
    assert [(f["target"], f["op"], f["key"]) for f in am] == [("31990L0001", "R", ("Art", "22")),
                                                              ("31980L0001", "A", ("Act", ""))]
    assert am[0]["date"] == "2099-01-21" and am[0]["modifying"] == "ART:1 PNT:5"
    assert {u["prop"] for u in unmapped} == {
        "cdm:resource_legal_date_entry-into-force", "cdm:directive_date_transposition",
        "cdm:resource_legal_derogates_resource_legal"}   # in-force flag is skipped, not logged
    assert len(unmapped) == 3
    pe = next(u for u in unmapped if u["prop"].endswith("entry-into-force"))
    assert pe["category"] == "validity" and pe["suggested"] == "eo:entryIntoForce"


def test_graph_is_valid_consistent_and_labelled_as_cellar():
    b = CellarBuilder(retrieved="2099-12-01")
    st = b.add_act(FACTS)
    assert st == {"validity": 2, "validity_entryIntoForce": 1, "validity_application": 1, "validity_endOfValidity": 0,
                  "amendment": 2, "nonfit": 3}
    g = b.graph
    eif = POL["fact/cellar/32099L0001/entryIntoForce-1"]
    assert (eif, EO.onDate, Literal("2099-01-21", datatype=XSD.date)) in g
    assert (eif, EO.source, Literal("cellar")) in g and (eif, EO.status, Literal("accepted")) in g
    assert any("not as enacted" in str(c) for c in g.objects(eif, None))
    am = POL["fact/cellar/32099L0001/amendment-1"]
    assert (am, EO.amendmentOperation, FD375.R) in g and (am, EO.amendedAct, CELEX["31990L0001"]) in g
    assert all(n.category in ("validity", "exception") for n in b.nonfit)
    data = schema_graph() + g
    v = validate(data, reasoner=True)
    assert v["violations"] == 0
    assert v["hermit"]["consistent"] is True


def test_nonfit_quote_only_when_one_sentence_writes_the_date():
    one = "Article 2\nMember States shall comply with this Directive by 1 January 2100. Other text follows here."
    b = CellarBuilder()
    b.add_act(FACTS, one)
    tr = next(n for n in b.nonfit if "transposition" in n.text)
    assert tr.anchored and "1 January 2100" in tr.quote
    two = one + " Reports are due by 1 January 2100 as well."
    b = CellarBuilder()
    b.add_act(FACTS, two)
    tr = next(n for n in b.nonfit if "transposition" in n.text)
    assert tr.quote == "" and not tr.anchored


def test_no_overwrite_guard():
    b = CellarBuilder()
    b.add_act(FACTS)
    l1 = Graph()
    gold_node = POL["fact/32099L0001-010/validity-1"]
    l1.add((gold_node, RDF.type, EO.ValidityStatement))
    l1.add((CELEX["32099L0001"], RDF.type, OWL.NamedIndividual))
    assert check_no_overwrite(l1, b.graph) == []            # shared act IRI typing is allowed
    b.graph.add((gold_node, EO.onDate, Literal("2000-01-01", datatype=XSD.date)))
    assert len(check_no_overwrite(l1, b.graph)) == 1


def test_comparison_statuses():
    b = CellarBuilder()
    b.add_act(FACTS)
    l1 = Graph()
    for gid, kind, date in (("32099L0001-030", "entryIntoForce", None), ("32099L0001-031", "application", "2099-07-01"),
                            ("32099L0001-032", "endOfValidity", "2120-01-01")):
        n = POL[f"fact/{gid}/validity-1"]
        l1.add((n, RDF.type, EO.ValidityStatement))
        l1.add((n, EO.validityKind, EO[kind]))
        l1.add((n, EO.validityOf, CELEX["32099L0001"]))
        l1.add((n, EO.goldId, Literal(gid)))
        l1.add((n, EO.dateExpression, Literal("wording")))
        if date:
            l1.add((n, EO.onDate, Literal(date, datatype=XSD.date)))
    n = POL["fact/32099L0001-001/amendment-1"]
    for p, o in ((RDF.type, EO.Amendment), (EO.amendingAct, CELEX["32099L0001"]), (EO.amendedAct, CELEX["31990L0001"]),
                 (EO.amendmentOperation, FD375.J), (EO.amendedLocation, Literal("Art. 22(3a)")),
                 (EO.goldId, Literal("32099L0001-001"))):
        l1.add((n, p, o))
    rows = compare(b.facts, gold_facts(l1))
    got = {(r["what"].split()[0], r["gold_id"]): r["status"] for r in rows}
    assert got[("entryIntoForce", "32099L0001-030")] == "agree, Cellar adds the date"
    assert got[("application", "32099L0001-031")] == "disagree"
    assert got[("endOfValidity", "32099L0001-032")] == "only gold"
    assert got[("31990L0001", "32099L0001-001")] == "disagree"           # same article, operation J vs R
    assert got[("31980L0001", "")] == "only Cellar"
