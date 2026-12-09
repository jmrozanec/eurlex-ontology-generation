"""Tests for the review layers: the core ontology keeps what passed review, the
unreviewed layer the rest, with the reason; people promote or reject.
Embeddings are unavailable here, so classes merge by exact key."""
import json

import pandas as pd
import pytest
from pydantic import ValidationError
from rdflib import Namespace, URIRef
from rdflib.namespace import OWL, RDFS

from eurlex_ontology_generation.agent.workbench import Decision
from eurlex_ontology_generation.pipelines.ontology_export.nodes import (
    export_and_validate,
)
from eurlex_ontology_generation.pipelines.ontology_merge_partition.nodes import (
    load_partition_revisions,
    merge_partition,
)
from eurlex_ontology_generation.pipelines.ontology_refinement.nodes import (
    refine_ontology,
    split_review_layers,
)
from eurlex_ontology_generation.utils.ontology_cleanup import empty_ontology
from eurlex_ontology_generation.utils.review_layers import (
    chunk_verdict,
    combine_layers,
    layer_counts,
    verdict_text,
)

NO_EMBEDDINGS = {"provider": "unavailable"}
ODRL = Namespace("http://www.w3.org/ns/odrl/2/")
BASE = "https://w3id.org/eurlex-odrl/"


def _cls(name, type_="Party", is_a="EUInstitution", kind="individual"):
    return {"name": name, "type": type_, "is_a": is_a, "kind": kind, "description": f"The {name}."}


def _rule(action, party, asset, chunk_id, quote):
    return {"action": action, "action_label": action, "party": party, "asset": asset, "provision": "article",
            "constraints": [], "source": {"chunk_id": chunk_id, "celex": chunk_id.split("_")[0],
                                          "quote": quote, "match": "exact"}}


def _row(chunk_id, classes, duties, relationships=()):
    onto = empty_ontology()
    onto["classes"] = [{**c, "source": {"chunk_id": chunk_id, "celex": chunk_id.split("_")[0],
                                        "quote": c["name"], "match": "exact"}}
                       for c in classes]
    onto["rights_model"]["duties"] = list(duties)
    onto["relationships"] = list(relationships)
    return {"chunk_id": chunk_id, "CELEX": chunk_id.split("_")[0], "ontology": json.dumps(onto)}


def _revisions():
    approved = _row("32016D2371_13", [_cls("European_Commission"), _cls("Loan", "Asset", "Contract", "class")],
                    [_rule("inform", "European_Commission", "Loan", "32016D2371_13",
                           "The Commission shall inform the Council of the loan.")],
                    [{"source": "European_Commission", "relation": "manages", "target": "Loan"}])
    unapproved = _row("32016D2371_14", [_cls("European_Commission"), _cls("Report", "Asset", "Document", "class")],
                      [_rule("submit", "European_Commission", "Report", "32016D2371_14",
                             "The Commission shall submit a report."),
                       # a party that no chunk declares: defined by the merge from the rule
                       _rule("adopt", "Committee", "Report", "32016D2371_14", "The committee shall adopt it.")])
    return [approved, unapproved]


REVIEWS = [
    {"chunk_id": "32016D2371_13", "round": 2, "approved": True, "status": "reused_unchanged",
     "review": "{}", "automatic_checks": "[]"},
    {"chunk_id": "32016D2371_14", "round": 2, "approved": False, "status": "ok",
     "review": json.dumps({"blocking_findings": ["modal_without_rule"], "overall_score": 3, "odrl_compliance": 4,
                           "weaknesses": [{"claim": "x"}]}),
     "automatic_checks": json.dumps([{"code": "modal_without_rule", "severity": "warning"},
                                     {"code": "uncontrolled_action", "severity": "info"}])},
]


@pytest.fixture()
def merged(tmp_path):
    (tmp_path / "rev").mkdir()
    (tmp_path / "revw").mkdir()
    pd.DataFrame(_revisions()).to_csv(tmp_path / "rev/part_000.csv", index=False)
    pd.DataFrame(REVIEWS).to_csv(tmp_path / "revw/part_000.csv", index=False)
    rows = load_partition_revisions(0, str(tmp_path / "rev"), str(tmp_path / "revw"))
    merged, provenance, _ = merge_partition(rows, 0, "none", 0.86, NO_EMBEDDINGS)
    return merged, provenance["chunk_reviews"]


def _refine(merged, curation=None, layers="split"):
    return refine_ontology(json.loads(json.dumps(merged[0])), chunk_reviews=merged[1],
                           curation=curation, layers=layers)


def _rules(onto):
    return {r["action"]: r for rs in onto["rights_model"].values() for r in rs}


def _names(onto):
    return {e["name"] for e in onto["classes"] + onto["individuals"]}


# ------------------------------------------------------------------ verdicts
def test_merge_keeps_the_verdict_of_every_chunk(merged):
    reviews = merged[1]
    assert reviews["32016D2371_13"] == {"approved": True, "round": 2, "status": "reused_unchanged"}
    out = reviews["32016D2371_14"]
    assert out["blocking"] == ["modal_without_rule"]
    assert out["findings"] == {"modal_without_rule": 1}       # info findings are not reasons
    assert (out["overall_score"], out["verified_weaknesses"]) == (3, 1)
    assert "blocking modal_without_rule; score 3/5" in verdict_text({"chunk_id": "c", **out})


def test_round_zero_approval_is_not_enough():
    verdict = chunk_verdict({"round": 0, "review": "{}"}, approved=False)
    assert verdict["note"].startswith("only the first draft")


# -------------------------------------------------------------------- split
def test_core_keeps_only_what_passed_review(merged):
    refined, report = _refine(merged)
    core, unreviewed = split_review_layers(refined)
    assert set(_rules(core)) == {"notify"}                      # inform -> canonical action
    assert set(_rules(unreviewed)) == {"submit", "adopt"}
    # the shared concept is one entity of the core, referenced by the unreviewed rules
    assert "European_Commission" in _names(core) and "European_Commission" not in _names(unreviewed)
    assert _rules(unreviewed)["submit"]["party"] == "European_Commission"
    assert {"Report", "Committee"} <= _names(unreviewed)
    # the reason travels with the element
    status = _rules(unreviewed)["submit"]["review_status"]
    assert status["status"] == "unreviewed"
    assert status["chunks"][0]["chunk_id"] == "32016D2371_14"
    assert status["chunks"][0]["blocking"] == ["modal_without_rule"]
    assert [r["review_status"]["layer"] for r in core["relationships"]] == ["core"]
    assert report["layers"]["core"]["rules"] == 1 and report["layers"]["unreviewed"]["rules"] == 2  # noqa: PLR2004


def test_a_class_defined_from_a_rule_of_an_approved_chunk_is_approved():
    rows = pd.DataFrame([{**_row("32016D2371_13", [_cls("Loan", "Asset", "Contract", "class")],
                                 [_rule("inform", "Committee", "Loan", "32016D2371_13", "x")]), "approved": True}])
    merged, _, _ = merge_partition(rows, 0, "none", 0.86, NO_EMBEDDINGS)
    committee = next(c for c in merged["classes"] if c["name"] == "Committee")
    assert committee["defined_by_merge"] == "class_defined_from_rule"
    assert committee["support"]["approved_chunks"] == 1


def test_layers_all_keeps_everything_in_the_core(merged):
    refined, _ = _refine(merged, layers="all")
    core, unreviewed = split_review_layers(refined)
    assert len(_rules(core)) == 3 and not _rules(unreviewed)  # noqa: PLR2004
    assert _rules(core)["submit"]["review_status"]["status"] == "unreviewed"   # still recorded
    with pytest.raises(ValueError, match="layers must be one of"):
        _refine(merged, layers="core_only")


def test_combine_layers_is_the_inverse_of_split(merged):
    refined, _ = _refine(merged)
    again = combine_layers(*split_review_layers(refined))
    assert _names(again) == _names(refined) and set(_rules(again)) == set(_rules(refined))
    assert layer_counts(again) == layer_counts(refined)


# ---------------------------------------------------------------- decisions
def _rule_id(merged, action):
    refined, _ = _refine(merged)
    return _rules(refined)[action]["id"]


def test_a_person_promotes_or_rejects_unreviewed_rules(merged):
    submit, adopt = _rule_id(merged, "submit"), _rule_id(merged, "adopt")
    curation = [{"type": "promote_rule", "rule_id": submit, "status": "accepted", "id": "d1"},
                {"type": "reject_rule", "rule_id": adopt, "status": "accepted", "id": "d2"}]
    refined, report = _refine(merged, curation)
    core, unreviewed = split_review_layers(refined)
    assert _rules(core)["submit"]["review_status"]["status"] == "human_approved"
    # the promoted rule takes its asset into the core
    assert "Report" in _names(core)
    assert next(e for e in core["classes"] + core["individuals"]
                if e["name"] == "Report")["review_status"]["status"] == "referenced_by_core_rule"
    assert _rules(unreviewed)["adopt"]["review_status"]["status"] == "rejected"
    codes = {(e["code"], e["actor"]) for e in report["events"]}
    assert {("curated_rule_promoted", "human"), ("curated_rule_rejected", "human")} <= codes


def test_approving_a_chunk_moves_all_its_elements(merged):
    curation = [{"type": "approve_chunk", "chunk_id": "32016D2371_14", "status": "accepted", "id": "d3"}]
    core, unreviewed = split_review_layers(_refine(merged, curation)[0])
    assert set(_rules(core)) == {"notify", "submit", "adopt"} and not _rules(unreviewed)
    assert not unreviewed["classes"] + unreviewed["individuals"]


def test_new_decision_types_need_their_fields():
    Decision(type="approve_chunk", chunk_id="32016D2371_14", rationale="checked every rule by hand")
    with pytest.raises(ValidationError, match="chunk_id"):
        Decision(type="approve_chunk", rationale="checked every rule by hand")
    with pytest.raises(ValidationError, match="rule_id"):
        Decision(type="promote_rule", rationale="the sentence is a duty of the Commission")


# ------------------------------------------------------------------- export
def test_unreviewed_layer_imports_the_core_and_reuses_its_iris(merged):
    core, unreviewed = split_review_layers(_refine(merged)[0])
    graph, _, summary, layer = export_and_validate(core, BASE, None, None, True, False, None, unreviewed)
    assert (URIRef(BASE + "ontology/unreviewed"), OWL.imports, URIRef(BASE + "ontology")) in layer
    commission = URIRef(BASE + "entity/European_Commission")
    assert (None, ODRL.assignee, commission) in layer            # referenced ...
    assert (commission, RDFS.label, None) not in layer           # ... not described again
    assert (commission, RDFS.label, None) in graph
    assert (URIRef(BASE + "policy/unreviewed/act/32016D2371"), ODRL.obligation, None) in layer
    assert summary["shacl"]["results_by_severity"].get("Violation", 0) == 0
    assert summary["unreviewed_layer"]["shacl_with_core"]["results_by_severity"].get("Violation", 0) == 0
    reasons = [str(o) for o in layer.objects(None, URIRef(BASE + "ontology#reviewReason"))]
    assert any("32016D2371_14 (round 2): blocking modal_without_rule" in r for r in reasons)


def test_broader_links_across_the_layers_go_to_the_unreviewed_layer(merged):
    core, unreviewed = split_review_layers(_refine(merged)[0])
    loan = next(c for c in core["classes"] if c["name"] == "Loan")
    report = next(c for c in unreviewed["classes"] if c["name"] == "Report")
    report["broader"], loan["broader"] = ["Loan"], ["Report"]
    graph, _, summary, layer = export_and_validate(core, BASE, None, None, True, False, None, unreviewed)
    loan_iri, report_iri = URIRef(BASE + "entity/Loan"), URIRef(BASE + "entity/Report")
    assert (report_iri, RDFS.subClassOf, loan_iri) in layer       # layer class under a core class
    assert (loan_iri, RDFS.subClassOf, report_iri) in layer       # core class under a layer class
    assert (loan_iri, RDFS.subClassOf, report_iri) not in graph   # the core does not depend on the layer
    assert summary["unreviewed_layer"]["shacl_with_core"]["results_by_severity"].get("Violation", 0) == 0
