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
    # lifting worded with a bare 'shall' (32015D1050, gold rows 002, 014, 019)
    ("The prohibition set out in Article 3a(1) shall be suspended until 7 July 2015 in so far as it "
     "concerns the transport of Iranian crude oil.", "permissions"),
    ("The prohibitions set out in Article 18b shall be suspended until 7 July 2015.", "permissions"),
    ("any other transfer below EUR 400 000 shall be carried out without any prior authorisation.",
     "permissions"),
    # a suspension of something that is not a rule stays a duty of whoever suspends
    ("The licence shall be suspended where the holder fails to comply.", "duties"),
    ("Payments shall be suspended until the report is received.", "duties"),
    ("The transfer shall be notified to the competent authority.", "duties"),
    # cues the table lacked (gold rows of 32014R0833, 32014D0075, 32016R0009, 32015L0720)
    ("It shall be prohibited to sell, supply, transfer or export dual-use goods.", "prohibitions"),
    ("The Commission shall be empowered to amend Annex I.", "permissions"),
    ("The registrant shall have the right to request itemisation.", "permissions"),
    ("Prior to giving the consent, the applicant shall have access to the data.", "permissions"),
    # the month of May is not a modal (classify used to read it as a permission)
    ("By 27 May 2017, the Commission shall adopt an implementing act.", "duties"),
    ("From 27 May 2018 Member States shall report on the annual consumption.", "duties"),
])
def test_kind_of_sentence(sentence, kind):
    assert classify(sentence)[0] == kind


SUSPENDED = "The prohibitions set out in Article 18b shall be suspended until 7 July 2015."


def test_repair_keeps_a_suspension_as_permission():
    """PR #6 smoke run 2026-12-07: the check moved these permissions to duties ('shall' states duties)."""
    text = f"§ Article 1\nArticle 1 {SUSPENDED}"
    onto = empty_ontology()
    onto["rights_model"]["permissions"] = [{
        "action": "suspend", "action_label": "suspend_prohibitions_in_article_18b", "party": "",
        "asset": "", "provision": "article", "evidence": SUSPENDED, "constraints": []}]
    attach_provenance(onto, text, celex="32015D1050", chunk_id="32015D1050_5")
    events = repair_rules(onto, text, celex="32015D1050", chunk_id="32015D1050_5")
    assert [r["action_label"] for r in onto["rights_model"]["permissions"]] == ["suspend_prohibitions_in_article_18b"]
    assert onto["rights_model"].get("duties", []) == []
    assert "rule_kind_corrected" not in [e["code"] for e in load_events(events)]
    assert [s["kind"] for s in modal_sentences(text)] == ["permissions"]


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
