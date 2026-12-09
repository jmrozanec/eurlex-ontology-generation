"""'X shall not apply' lifts an obligation: a permission (PR #5 fix 2), not a prohibition."""
import pytest

from eurlex_ontology_generation.utils.changelog import load_events
from eurlex_ontology_generation.utils.deontic import classify, modal_sentences
from eurlex_ontology_generation.utils.ontology_cleanup import empty_ontology
from eurlex_ontology_generation.utils.provenance import attach_provenance
from eurlex_ontology_generation.utils.rule_checks import modal_issue
from eurlex_ontology_generation.utils.rule_repair import repair_rules

EXEMPT = "The reporting obligation laid down in Article 4 shall not apply to Jordan."


@pytest.mark.parametrize("sentence, kind", [
    (EXEMPT, "permissions"),
    ("Jordan shall not use the funds for military purposes.", "prohibitions"),
    ("The Commission shall not, in principle, release the funds.", "prohibitions"),
    ("Jordan shall report every year.", "duties"),
])
def test_kind_of_sentence(sentence, kind):
    assert classify(sentence)[0] == kind


def test_shall_not_apply_is_checked_as_permission():
    assert modal_issue("permissions", {"action_label": "apply_obligation"}, EXEMPT) is None
    assert modal_issue("prohibitions", {"action_label": "apply_obligation"}, EXEMPT)["code"] == "modal_mismatch"
    text = f"§ Article 5\nArticle 5 {EXEMPT}"
    assert [s["kind"] for s in modal_sentences(text)] == ["permissions"]


def test_repair_moves_the_rule_to_permissions():
    text = f"§ Article 5\nArticle 5 {EXEMPT}"
    onto = empty_ontology()
    onto["classes"] = [{"name": "Jordan", "type": "Party", "is_a": "Country", "kind": "individual",
                        "description": ""}]
    onto["rights_model"]["prohibitions"] = [{
        "action": "apply", "action_label": "apply_reporting_obligation", "party": "Jordan",
        "asset": "", "provision": "article", "evidence": EXEMPT, "constraints": []}]
    attach_provenance(onto, text, celex="32016D2371", chunk_id="32016D2371_12")
    events = repair_rules(onto, text, celex="32016D2371", chunk_id="32016D2371_12")
    assert onto["rights_model"]["prohibitions"] == []
    assert [r["action_label"] for r in onto["rights_model"]["permissions"]] == ["apply_reporting_obligation"]
    assert "rule_kind_corrected" in [e["code"] for e in load_events(events)]
