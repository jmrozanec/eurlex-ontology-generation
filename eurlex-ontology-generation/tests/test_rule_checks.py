"""Tests for the deterministic checks of a rule against its sentence.

The sentences are (shortened) those of the outputs the supervisor commented on."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from eurlex_ontology_generation.utils.rule_checks import (
    class_issues,
    expected_operator,
    full_sentence_spans,
    modal_cues,
    modal_issue,
    name_in_quote,
    operator_issues,
    quote_issue,
    rule_issues,
    sentence_of,
    slot_issues,
)

SUBMIT = ("By 30 June of each year, the Commission shall submit to the European Parliament and to the "
          "Council a report on the implementation of this Decision in the preceding year.")
RELEASE = ("The release of the second instalment shall not, in principle, take place earlier than "
           "3 months after the release of the first instalment.")
SUSPEND = ("Where the conditions are not met, the Commission shall temporarily suspend or cancel the "
           "disbursement of the Union's macro-financial assistance.")
EURO = ("The borrowing operations shall be carried out in euro and shall not involve the Union in the "
        "transformation of maturities.")
LOAN = ("The Loan Agreement shall contain provisions: (a) ensuring that Jordan takes measures to prevent "
        "fraud; (b) ensuring that the Union is entitled to early repayment of the loan.")
COSTS = "All costs incurred by the Union which relate to the operations shall be borne by Jordan."
TEXT = f"§ Article 4(1)–(3), Article 5\nArticle 4 1. {SUBMIT} 2. {RELEASE} 3. {LOAN} Article 5 {COSTS}"


def codes(issues):
    return [i["code"] for i in issues if i]


# ---------------------------------------------------------------- quotes
@pytest.mark.parametrize("quote, code", [
    (RELEASE, None),
    (RELEASE.rstrip("."), None),
    (LOAN, None),
    ("2. " + RELEASE, None),
    ("", "quote_missing"),
    ("Article 4(4)–(5), Article 5(1)–(4)", "quote_header"),
    ("Article 1(1)", "quote_header"),
    ("(b) ensuring that the Union is entitled to early repayment of the loan.", "quote_fragment"),
    (RELEASE[:60], "quote_fragment"),
    ("The Council shall adopt the budget by qualified majority.", "quote_not_in_text"),
])
def test_quote_is_a_full_sentence(quote, code):
    issue = quote_issue(quote, TEXT)
    assert (issue and issue["code"]) == code


def test_quote_cut_inside_a_word():
    assert quote_issue("The release of the second instal", TEXT)["detail"] == "cut inside a word"


def test_list_points_belong_to_their_sentence():
    assert any(TEXT[a:b].endswith(LOAN) for a, b in full_sentence_spans(TEXT))
    point = "(b) ensuring that the Union is entitled to early repayment of the loan"
    assert sentence_of(point, TEXT).endswith(LOAN)


# ----------------------------------------------------------------- names
@pytest.mark.parametrize("name, quote, found", [
    ("European_Commission", SUBMIT, True),
    ("EU_Commission", SUBMIT, True),
    ("EUParliament", SUBMIT, True),
    ("European_Commission", RELEASE, False),
    ("Jordan", SUBMIT, False),
    ("second_instalment", RELEASE, True),
    ("Union’s_macro-financial_assistance", SUSPEND, True),
    ("EC", "DECISION OF THE EUROPEAN PARLIAMENT", False),
    ("EC", "as laid down by the EC in its decision", True),
])
def test_name_in_quote(name, quote, found):
    assert name_in_quote(name, quote) is found


# ---------------------------------------------------------------- modals
@pytest.mark.parametrize("kind, label, sentence, code", [
    ("permissions", "submit_report", SUBMIT, "modal_mismatch"),
    ("duties", "submit_report", SUBMIT, None),
    ("permissions", "release_second_instalment", RELEASE, "modal_mismatch"),
    ("prohibitions", "release_second_instalment", RELEASE, None),
    ("prohibitions", "cancel_disbursement", SUSPEND, "modal_mismatch"),
    ("permissions", "suspend_disbursement", "The Commission may suspend the disbursement.", None),
    # two modals: the one in front of the action's verb decides
    ("prohibitions", "involve_union", EURO, None),
    ("duties", "carry_out_borrowing", EURO, None),
    ("prohibitions", "expose_union", EURO, "modal_ambiguous"),
    ("duties", "reform", "The conditions of the programme are laid down in the Memorandum.", "no_modal"),
])
def test_modal_matches_rule_kind(kind, label, sentence, code):
    issue = modal_issue(kind, {"action_label": label}, sentence)
    assert (issue and issue["code"]) == code


def test_month_and_formal_clauses_are_not_modals():
    assert modal_cues("The Decision of 30 May 2016 shall enter into force.") == []


# ------------------------------------------------------------- deadlines
@pytest.mark.parametrize("value, sentence, operator", [
    ("2 years after the expiry", "Not later than 2 years after the expiry, the Commission shall report.", "lteq"),
    ("3 months", RELEASE, "gteq"),
    ("30 June", SUBMIT, "lteq"),
    ("2019-01-01", "It shall report before 1 January 2019.", "lteq"),
    ("6 months", "It shall reply within 6 months of the request.", "lteq"),
    ("1 March 2017", "The scheme shall run from 1 March 2017.", "gteq"),
    ("1 March 2017", "It shall reply on 1 March 2017 at the latest.", "lteq"),
    ("5 years", "The loan has a maturity of 5 years.", None),
])
def test_expected_operator(value, sentence, operator):
    assert expected_operator(value, sentence)[0] == operator


def _operator_codes(kind, operator, left="elapsedTime"):
    constraint = {"left_operand": left, "operator": operator, "right_operand": "3 months"}
    return codes(operator_issues(kind, {"constraints": [constraint]}, RELEASE))


def test_operator_of_a_deadline():
    assert _operator_codes("duties", "gteq") == []
    assert _operator_codes("duties", "lteq") == ["operator_mismatch"]
    # forbidden while the delay is shorter than 3 months
    assert _operator_codes("prohibitions", "lt") == []
    assert _operator_codes("prohibitions", "gteq") == ["operator_mismatch"]
    assert _operator_codes("duties", "eq", left="purpose") == []


# ------------------------------------------------------------------ slots
def test_slots():
    assert codes(slot_issues({"party": "EU_Act", "asset": "EU_Act"}, "")) == ["party_is_asset"]
    assert codes(slot_issues({"party": "Commission", "asset": "Jordan"}, "", {"jordan"})) == ["asset_is_party"]
    rule = {"action_label": "bear_costs", "party": "European_Union", "asset": "costs"}
    assert codes(slot_issues(rule, COSTS)) == ["passive_agent"]
    assert codes(slot_issues({**rule, "party": "Jordan"}, COSTS)) == []


# --------------------------------------------------------------- elements
def _rule(quote, **kw):
    return {"action_label": "submit_report", "party": "European_Commission", "asset": "report",
            "provenance": [{"chunk_id": "c1", "quote": quote}], **kw}


def test_rule_issues():
    assert rule_issues("duties", _rule(SUBMIT), {"c1": TEXT}) == []
    assert codes(rule_issues("permissions", _rule(SUBMIT, asset="Jordan"), {"c1": TEXT})) == [
        "entity_not_in_quote", "modal_mismatch"]
    header = codes(rule_issues("duties", _rule("Article 1(1)"), {"c1": TEXT}))
    assert header == ["quote_header", "entity_not_in_quote", "entity_not_in_quote"]


def test_one_good_evidence_is_enough():
    rule = _rule(SUBMIT)
    rule["provenance"].append({"chunk_id": "c1", "quote": "Article 1(1)"})
    assert rule_issues("duties", rule, {"c1": TEXT}) == []


def test_chunk_level_source_and_class():
    rule = {"action_label": "submit_report", "party": "Commission", "asset": "report",
            "source": {"chunk_id": "c1", "quote": SUBMIT, "match": "exact"}}
    assert rule_issues("duties", rule, {"c1": TEXT}) == []
    cls = {"name": "EC", "provenance": [{"chunk_id": "c1", "quote": COSTS}]}
    assert codes(class_issues(cls, {"c1": TEXT})) == ["entity_not_in_quote"]


# ----------------------------------------------------------------- report
def _batch_report():
    path = Path(__file__).resolve().parent.parent / "scripts" / "batch_report.py"
    spec = importlib.util.spec_from_file_location("batch_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_layers_checks_and_identity_sections():
    br = _batch_report()
    refined = {
        "rights_model": {
            "permissions": [_rule(SUBMIT, support={"chunks": 1, "approved_chunks": 0})],
            "duties": [_rule(SUBMIT, support={"chunks": 1, "approved_chunks": 1})]},
        "individuals": [
            {"name": "European_Commission", "type": "Party", "wikidata": "Q8880",
             "support": {"approved_chunks": 1}, "provenance": [{"chunk_id": "c1", "quote": SUBMIT}]},
            {"name": "EU_Commission", "type": "Party", "wikidata": "Q8880",
             "link_method": {"wikidata": "relik_llm"}, "support": {"approved_chunks": 0},
             "provenance": [{"chunk_id": "c1", "quote": RELEASE}]}]}
    reviews = pd.DataFrame([
        {"chunk_id": "c1", "round": 1, "approved": "True", "text": TEXT, "automatic_checks": "[]"},
        {"chunk_id": "c2", "round": 0, "approved": "True", "text": TEXT, "automatic_checks": "[]"},
        {"chunk_id": "c3", "round": 1, "approved": "False", "text": TEXT,
         "automatic_checks": '[{"code": "modal_without_rule", "severity": "warning"}]'}])
    layers = br.layers_report(refined, reviews, {"modal_without_rule"})
    assert layers["rules"]["core"]["total"] == layers["rules"]["unreviewed"]["permissions"] == 1
    # an approval at round 0 judged the candidate, not the revision that is merged
    assert layers["chunks"] == {"approved": 1, "unapproved": 2}
    assert layers["unapproved_chunks"]["c3"]["blocking"] == ["modal_without_rule"]

    checks = br.checks_report(refined, {"c1": TEXT})
    assert checks["rules"]["by_code"] == {"modal_mismatch": {"total": 1, "unreviewed": 1}}
    assert checks["concepts"]["by_code"]["entity_not_in_quote"]["total"] == 1
    assert list(br.identity_report(refined)["groups"]) == ["wikidata:Q8880"]
