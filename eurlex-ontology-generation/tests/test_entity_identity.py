"""Tests for the identity of entities (utils/entity_identity.py) and its use in the
refinement: what merges by itself, what waits for a person, what never pairs.
The names are those of the batch 49-53 runs."""
import pytest

from eurlex_ontology_generation.pipelines.ontology_refinement.nodes import (
    extract_entity_candidates,
    refine_ontology,
)
from eurlex_ontology_generation.utils.entity_identity import (
    gazetteer_readings,
    initials,
    strip_prefix,
)
from eurlex_ontology_generation.utils.entity_linking import load_gazetteer

MFA = "http://eurovoc.europa.eu/c_4d5b6dbd"


def _cls(name, type_="Party", kind="individual", chunks=1, quote=None):
    return {"name": name, "type": type_, "is_a": "EUInstitution" if type_ == "Party" else "FinancialInstrument",
            "kind": kind, "description": "", "sources": ["32016D2371"],
            "support": {"chunks": chunks, "documents": 1, "approved_chunks": 1},
            "provenance": [{"celex": "32016D2371", "chunk_id": "32016D2371_8", "quote": quote or f"the {name}"}]}


def _merged(*classes, rules=()):
    return {"ontology_name": "t", "description": "", "classes": list(classes), "relationships": [],
            "rights_model": {"permissions": [], "prohibitions": [], "duties": list(rules)},
            "legal_patterns": [], "example_instances": []}


def _link(id_, method, relation="exact"):
    return {"id": id_, "relation": relation, "method": method, "confidence": "high"}


def _names(refined):
    return {e["name"] for e in refined["classes"] + refined["individuals"]}


def _duty(party):
    return {"action": "submit", "action_label": "submit_report", "party": party, "asset": "",
            "provision": "article", "support": {"chunks": 1, "approved_chunks": 1},
            "provenance": [{"chunk_id": "32016D2371_8", "quote": "The Commission shall submit"}]}


# ------------------------------------------------------------------- names
@pytest.mark.parametrize(("name", "readings"), [
    ("EU_Commission", {"European_Commission"}), ("EUParliament", {"European_Parliament"}),
    ("ECourtOfAuditors", {"Court_of_Auditors"}), ("ECouncil", {"Council", "European_Council"}),
    ("EUInstitution", set()), ("Ericsson", set())])
def test_gazetteer_readings_of_prefixed_spellings(name, readings):
    assert gazetteer_readings(name, load_gazetteer()) == readings


def test_prefixes_and_initials():
    assert strip_prefix("Union’s_macro-financial_assistance") == strip_prefix("MacroFinancialAssistance")
    assert initials("European_Commission") == "ec" and initials("EU_Court_of_Justice") == "ecj"


# ------------------------------------------------------------- refinement
def test_prefixed_spelling_of_a_gazetteer_entity_is_merged():
    refined, report = refine_ontology(_merged(_cls("EU_Commission"), _cls("European_Commission"),
                                              rules=[_duty("EU_Commission")]))
    assert "EU_Commission" not in _names(refined)
    assert refined["rights_model"]["duties"][0]["party"] == "European_Commission"
    commission = next(e for e in refined["individuals"] if e["name"] == "European_Commission")
    assert "EU_Commission" in commission["merged_from"]
    event = next(e for e in report["events"] if e["code"] == "entities_merged_by_variant")
    assert (event["actor"], event["before"], event["after"]) == ("merger", "EU_Commission", "European_Commission")


def test_same_trusted_identifier_merges_a_pending_one_does_not():
    links = {"MacroFinancialAssistance": {"eurovoc": _link(MFA, "label_exact")},
             "EU_MacroFinancialAssistance": {"eurovoc": _link(MFA, "label_exact")},
             "UnionMacroAssistanceOperation": {"eurovoc": _link(MFA, "retriever_llm")}}
    refined, report = refine_ontology(_merged(
        _cls("MacroFinancialAssistance", "Asset", "class", chunks=3), _cls("EU_MacroFinancialAssistance", "Asset", "class"),
        _cls("UnionMacroAssistanceOperation", "Asset", "class")), links=links)
    names = _names(refined)
    assert "MacroFinancialAssistance" in names and "EU_MacroFinancialAssistance" not in names
    assert report["identity"]["merged"][0]["signals"][0] == "strong_id"
    pair = report["identity"]["candidates"][0]["pairs"][0]
    assert "same_id" in pair["signals"]                    # an LLM chose that link: a person decides


def test_same_identifier_with_another_core_type_never_pairs():
    links = {"MacroFinancialAssistance": {"eurovoc": _link(MFA, "label_exact")},
             "MacroFinancialAssistance_Decision": {"eurovoc": _link(MFA, "label_exact")}}
    _, report = refine_ontology(_merged(_cls("MacroFinancialAssistance", "Asset", "class"),
                                        _cls("MacroFinancialAssistance_Decision", "Party")), links=links)
    assert not report["identity"]["merged"] and not report["identity"]["candidates"]


def test_ambiguous_spellings_and_acronyms_wait_for_a_person():
    refined, report = refine_ontology(_merged(_cls("ECouncil"), _cls("Council"), _cls("European_Council"),
                                              _cls("EC"), _cls("European_Commission")))
    assert {"ECouncil", "EC"} <= _names(refined)                 # nothing merged by itself
    clusters = report["identity"]["candidates"]
    council = next(c for c in clusters if "ECouncil" in {m["name"] for m in c["members"]})
    assert {m["name"] for m in council["members"]} >= {"ECouncil", "Council", "European_Council"}
    ec = [p for c in clusters for p in c["pairs"] if "EC" in (p["a"], p["b"])]
    assert ec and all(p["ambiguous"] for p in ec)                # European Commission or Council
    assert extract_entity_candidates(report)["candidates"] == clusters


def test_decisions_of_a_person_merge_or_keep_apart():
    merged = _merged(_cls("Union’s_macro-financial_assistance", "Asset", "class"),
                     _cls("MacroFinancialAssistance", "Asset", "class"))
    links = {"Union’s_macro-financial_assistance": {"eurovoc": _link(MFA, "retriever_llm")}}
    _, report = refine_ontology(merged, links=links)
    assert report["identity"]["candidates"]
    apart = [{"type": "keep_distinct", "entities": ["Union’s_macro-financial_assistance",
                                                     "MacroFinancialAssistance"], "status": "accepted"}]
    _, report = refine_ontology(merged, links=links, curation=apart)
    assert not report["identity"]["candidates"]
    join = [{"type": "merge_entities", "entities": ["Union’s_macro-financial_assistance"],
             "into": "MacroFinancialAssistance", "status": "accepted"},
            {"type": "accept_link", "entity": "Union’s_macro-financial_assistance", "target": "eurovoc",
             "status": "accepted"}]
    refined, report = refine_ontology(merged, links=links, curation=join)
    mfa = next(e for e in refined["classes"] if e["name"] == "MacroFinancialAssistance")
    # the link of the merged spelling follows it (merged_from), confirmed by the person
    assert mfa["eurovoc"]["id"] == MFA and mfa["link_status"] == {"eurovoc": "confirmed"}
    assert not report["identity"]["candidates"]


def test_prefixed_spelling_is_renamed_even_without_the_gazetteer_entity():
    refined, report = refine_ontology(_merged(_cls("ECentralBank"), rules=[_duty("ECentralBank")]))
    assert "European_Central_Bank" in _names(refined) and "ECentralBank" not in _names(refined)
    assert refined["rights_model"]["duties"][0]["party"] == "European_Central_Bank"
    assert report["identity"]["merged"][0]["signals"] == ["gazetteer_variant"]


def test_no_single_canonical_for_two_gazetteer_entities():
    _, report = refine_ontology(_merged(_cls("ECouncil"), _cls("Council"), _cls("European_Council")))
    assert report["identity"]["candidates"][0]["proposed_canonical"] is None
