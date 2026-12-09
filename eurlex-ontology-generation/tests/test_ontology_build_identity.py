"""L3 identity layer: acronym labels, F1/F2 joins (accepted only after a hand check), gazetteer IDs as candidates,
no overwrite of L1, valid with the L0 schema."""
from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, SKOS

from eurlex_ontology_generation.ontology_build.identity import (
    WD, IdentityBuilder, check_no_overwrite, counts, entities_of)
from eurlex_ontology_generation.ontology_build.schema import schema_graph, validate
from eurlex_ontology_generation.utils.entity_linking import Gazetteer, GazetteerEntry
from eurlex_ontology_generation.utils.rdf_export import namespaces

NS = namespaces()
EO, ENT, ODRL = NS["eo"], NS["ent"], URIRef("http://www.w3.org/ns/odrl/2/")
CELEX = "32099D0001"
TEXT = ("The Animal and Plant Health Inspection Service (APHIS) shall approve facilities. "
        "Facilities approved by APHIS shall keep records.")


def _l1() -> Graph:
    g = Graph()
    ents = {"AnimalAndPlantHealthInspectionService": ("Animal and Plant Health Inspection Service", "individual"),
            "APHIS": ("APHIS", "individual"),
            "ImporterApproval": ("importer approval", "class"),
            "ApprovalOfImporter": ("approval of importer", "class"),
            "Ireland": ("Ireland", "individual"),
            "Spain": ("Spain", "class")}       # wrongly typed on purpose: gazetteer must refuse it
    for local, (label, kind) in ents.items():
        s = ENT[local]
        g.add((s, RDFS.label, Literal(label, lang="en")))
        g.add((s, EO.entityKind, Literal(kind)))
        g.add((s, EO.source, Literal("gold")))
        g.add((s, RDF.type, OWL.NamedIndividual if kind == "individual" else OWL.Class))
    rule = URIRef(f"https://w3id.org/eurlex-odrl/policy/rule/{CELEX}-001")
    c = BNode()
    g.add((rule, URIRef(str(ODRL) + "assignee"), ENT.AnimalAndPlantHealthInspectionService))
    g.add((rule, URIRef(str(ODRL) + "target"), ENT.ImporterApproval))
    g.add((rule, URIRef(str(ODRL) + "constraint"), c))
    for local in ("APHIS", "ApprovalOfImporter", "Ireland", "Spain"):
        g.add((c, URIRef(str(ODRL) + "rightOperand"), ENT[local]))
    return g


def _gaz() -> Gazetteer:
    return Gazetteer([GazetteerEntry("Ireland", "Country", "Party", iri="http://publications.europa.eu/resource/authority/country/IRL",
                                     wikidata="Q27"),
                      GazetteerEntry("Spain", "Country", "Party", wikidata="Q29")], {})


def _build(accept_joins=False):
    l1 = _l1()
    ents = entities_of(l1)
    b = IdentityBuilder(accept_joins=accept_joins)
    b.add_aliases(ents, {CELEX: TEXT})
    b.add_gazetteer(ents, _gaz())
    return l1, ents, b


def test_entities_get_their_act_through_rules_and_constraints():
    ents = entities_of(_l1())
    assert len(ents) == 6
    assert all(e["acts"] == {CELEX} for e in ents.values())


def test_acronym_label_accepted_and_joins_stay_candidates_by_default():
    _, _, b = _build()
    s = ENT.AnimalAndPlantHealthInspectionService
    assert (s, SKOS.altLabel, Literal("APHIS")) in b.accepted
    # F1 join (acronym entity = long-form entity) and F2 join (word order) are candidates until checked by hand
    assert (ENT.APHIS, SKOS.exactMatch, s) in b.candidates and (ENT.APHIS, SKOS.exactMatch, s) not in b.accepted
    assert not list(b.candidates.triples((ENT.APHIS, OWL.sameAs, None)))     # sameAs is for Wikidata only
    f2 = {(x, y) for x, _, y in b.candidates.triples((None, OWL.equivalentClass, None))}
    assert f2 & {(ENT.ImporterApproval, ENT.ApprovalOfImporter), (ENT.ApprovalOfImporter, ENT.ImporterApproval)}
    # every written statement has an owl:Axiom with source and status
    for g, status in ((b.accepted, "accepted"), (b.candidates, "candidate")):
        axioms = list(g.subjects(RDF.type, OWL.Axiom))
        assert axioms and all((a, EO.status, Literal(status)) in g for a in axioms)


def test_joins_accepted_after_hand_check():
    _, _, b = _build(accept_joins=True)
    assert (ENT.APHIS, SKOS.exactMatch, ENT.AnimalAndPlantHealthInspectionService) in b.accepted
    assert not list(b.candidates.triples((None, OWL.equivalentClass, None)))


def test_gazetteer_ids_only_as_candidates_and_never_on_a_class():
    _, _, b = _build(accept_joins=True)
    assert (ENT.Ireland, OWL.sameAs, URIRef(WD + "Q27")) in b.candidates
    assert (ENT.Ireland, SKOS.exactMatch, URIRef("http://publications.europa.eu/resource/authority/country/IRL")) in b.candidates
    assert not list(b.accepted.triples((None, None, URIRef(WD + "Q27"))))
    assert not list(b.candidates.triples((ENT.Spain, None, None)))
    assert any(r["entity"] == "Spain" and r["status"].startswith("refused") for r in b.rows)


def test_no_overwrite_guard():
    l1, _, b = _build()
    assert check_no_overwrite(l1, b.accepted) == [] and check_no_overwrite(l1, b.candidates) == []
    bad = Graph()
    bad.add((ENT.Ireland, RDF.type, OWL.Class))                                       # retyping an L1 entity
    bad.add((ENT.Ireland, SKOS.altLabel, Literal("ireland")))                          # repeats the L1 label
    bad.add((ENT.Ireland, SKOS.altLabel, Literal("IE")))                               # fine
    assert len(check_no_overwrite(l1, bad)) == 2


def test_counts_before_after():
    l1, ents, b = _build()
    before, after = counts(l1, [], ents), counts(l1, [b.accepted, b.candidates], ents)
    assert before["with_external_id"] == 0 and after["with_external_id"] == 1      # Ireland only
    assert before["with_alt_label"] == 0 and counts(l1, [b.accepted], ents)["with_alt_label"] == 1
    assert after["alias_joins"] == 2


def test_valid_with_schema():
    l1, _, b = _build()
    base = schema_graph() + l1          # the toy L1 is not shape-complete; L3 must add no violation to it
    g = base + b.accepted + b.candidates
    before, after = validate(base, reasoner=False), validate(g, reasoner=True)
    assert after["violations"] == before["violations"]
    assert after["hermit"]["consistent"] is True
