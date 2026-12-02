"""Tests for the repair of rules that contradict their own sentence, the full-sentence
quotes it rests on, and the review findings for what it cannot repair.
The sentences are (shortened) those of the outputs the supervisor commented on."""
import json

import pandas as pd

from eurlex_ontology_generation.pipelines.ontology_generation import nodes as gen_nodes
from eurlex_ontology_generation.pipelines.ontology_review.ontology_checks import (
    run_deterministic_checks,
)
from eurlex_ontology_generation.utils.changelog import load_events
from eurlex_ontology_generation.utils.deontic import covered, modal_sentences
from eurlex_ontology_generation.utils.llm_client import LLMResult
from eurlex_ontology_generation.utils.ontology_cleanup import empty_ontology
from eurlex_ontology_generation.utils.provenance import attach_provenance
from eurlex_ontology_generation.utils.rule_repair import repair_rules

SUBMIT = ("By 30 June of each year, the Commission shall submit to the European Parliament and to the "
          "Council a report on the implementation of this Decision.")
EX_POST = ("Not later than 2 years after the expiry of the availability period, the Commission shall "
           "submit an ex post evaluation report.")
RELEASE = ("The release of the second instalment shall not, in principle, take place earlier than "
           "3 months after the release of the first instalment.")
COSTS = "All costs incurred by the Union which relate to the operations shall be borne by Jordan."
LOAN = ("The Loan Agreement shall contain provisions: (a) ensuring that Jordan takes measures to prevent "
        "fraud; and (b) ensuring that the Union is entitled to early repayment of the loan.")
TEXT = f"§ Article 4(4)–(5), Article 5\nArticle 4 1. {SUBMIT} 2. {EX_POST} 3. {RELEASE} 4. {LOAN} 5. {COSTS}"
RECITAL = "§ Recitals (1)–(2)\n(1) The Commission shall assist Jordan. (2) Jordan may request support."


def _cls(name, type_="Party"):
    return {"name": name, "type": type_, "is_a": "EUInstitution", "kind": "individual", "description": ""}


def _rule(label, party, asset, evidence, constraints=()):
    return {"action": label.split("_")[0], "action_label": label, "party": party, "asset": asset,
            "provision": "article", "evidence": evidence, "constraints": list(constraints)}


def _onto(**rules):
    onto = empty_ontology()
    onto["classes"] = [_cls("European_Commission"), _cls("Jordan"), _cls("report", "Asset"),
                       _cls("second_instalment", "Asset"), _cls("costs", "Asset")]
    for kind, rs in rules.items():
        onto["rights_model"][kind] = list(rs)
    return onto


def _repair(onto, text=TEXT):
    attach_provenance(onto, text, celex="32016D2371", chunk_id="32016D2371_11")
    return repair_rules(onto, text, celex="32016D2371", chunk_id="32016D2371_11")


def _codes(events):
    return [e["code"] for e in events]


# --------------------------------------------------------------- quotes
def test_quotes_are_full_sentences_and_keep_the_llm_fragment():
    onto = _onto(duties=[_rule("submit_report", "European_Commission", "report", "the Commission shall submit")])
    attach_provenance(onto, TEXT, celex="32016D2371", chunk_id="c")
    src = onto["rights_model"]["duties"][0]["source"]
    assert src["quote"] == SUBMIT and src["fragment"] == "the Commission shall submit"
    assert TEXT[src["chunk_start"]:src["chunk_end"]] == SUBMIT


def test_a_quote_of_the_header_line_does_not_count():
    onto = _onto(duties=[_rule("submit_report", "European_Commission", "report", "Article 4(4)–(5), Article 5")])
    attach_provenance(onto, TEXT, celex="32016D2371", chunk_id="c")
    src = onto["rights_model"]["duties"][0]["source"]
    assert src["match"] == "inferred" and src["quote"] == SUBMIT


# ---------------------------------------------------------------- kinds
def test_duty_recorded_as_permission_moves_to_duties():
    onto = _onto(permissions=[_rule("submit_report", "European_Commission", "report", SUBMIT)])
    events = _repair(onto)
    rm = onto["rights_model"]
    assert not rm["permissions"] and rm["duties"][0]["action_label"] == "submit_report"
    kind = next(e for e in events if e["code"] == "rule_kind_corrected")
    assert (kind["before"], kind["after"], kind["actor"]) == ("permissions", "duties", "normalizer")


def test_shall_not_is_a_prohibition_with_the_complement_operator():
    c = {"left_operand": "elapsedTime", "operator": "gteq", "right_operand": "3 months"}
    onto = _onto(permissions=[_rule("release_second_instalment", "European_Commission", "second_instalment",
                                    RELEASE, [c])])
    events = _repair(onto)
    rule = onto["rights_model"]["prohibitions"][0]
    # forbidden while less than 3 months have passed
    assert rule["constraints"][0]["operator"] == "lt"
    assert _codes(events) == ["rule_kind_corrected", "constraint_operator_corrected"]
    # an agentless passive keeps its sentence: the missing party is reported, not guessed
    assert rule["source"]["quote"] == RELEASE


def test_moved_rule_that_already_exists_is_removed():
    rule = _rule("submit_report", "European_Commission", "report", SUBMIT)
    onto = _onto(permissions=[dict(rule)], duties=[dict(rule)])
    assert "rule_duplicate_removed" in _codes(_repair(onto))
    assert len(onto["rights_model"]["duties"]) == 1 and not onto["rights_model"]["permissions"]


def test_list_point_takes_the_kind_of_its_sentence():
    onto = _onto(permissions=[_rule("ensure_repayment", "European_Commission", "report",
                                    "(b) ensuring that the Union is entitled to early repayment of the loan")])
    _repair(onto)
    assert onto["rights_model"]["duties"] and not onto["rights_model"]["permissions"]


def test_recital_rules_keep_their_kind():
    onto = _onto(permissions=[_rule("assist_jordan", "European_Commission", "Jordan",
                                    "The Commission shall assist Jordan.")])
    assert "rule_kind_corrected" not in _codes(_repair(onto, RECITAL))


# ------------------------------------------------------------- deadlines
def test_deadline_operator_follows_the_wording():
    c = {"left_operand": "timeInterval", "operator": "gteq", "right_operand": "2 years after the expiry"}
    onto = _onto(duties=[_rule("submit_ex_post_evaluation_report", "European_Commission", "report", EX_POST, [c])])
    events = _repair(onto)
    assert onto["rights_model"]["duties"][0]["constraints"][0]["operator"] == "lteq"
    fix = next(e for e in events if e["code"] == "constraint_operator_corrected")
    assert (fix["before"], fix["after"]) == ("gteq", "lteq")


# ----------------------------------------------------------------- slots
def test_passive_agent_becomes_the_party():
    onto = _onto(duties=[_rule("bear_costs", "European_Union", "costs", COSTS)])
    events = _repair(onto)
    assert onto["rights_model"]["duties"][0]["party"] == "Jordan"
    assert "rule_party_corrected" in _codes(events)


def test_passive_agent_that_is_the_asset_swaps_the_slots():
    onto = _onto(duties=[_rule("bear_costs", "costs", "Jordan", COSTS)])
    assert "rule_slots_swapped" in _codes(_repair(onto))
    rule = onto["rights_model"]["duties"][0]
    assert (rule["party"], rule["asset"]) == ("Jordan", "costs")


# ------------------------------------------------------------ relocation
def test_quote_that_lacks_the_action_moves_to_the_sentence_that_has_it():
    onto = _onto(duties=[_rule("submit_implementation_report", "European_Commission", "report", RELEASE)])
    events = _repair(onto)
    rule = onto["rights_model"]["duties"][0]
    assert rule["source"]["quote"] == SUBMIT and rule["source"]["match"] == "relocated"
    assert rule["evidence"] == SUBMIT          # the next provenance step finds it again
    assert "evidence_relocated" in _codes(events)


def test_two_equally_good_sentences_move_nothing():
    # 'submit ... report' is in the annual and in the ex post sentence: no guess
    onto = _onto(duties=[_rule("submit_report", "European_Commission", "report", RELEASE)])
    assert "evidence_relocated" not in _codes(_repair(onto))


def test_class_quote_moves_to_a_sentence_that_names_it():
    onto = _onto()
    onto["classes"][1]["evidence"] = SUBMIT           # Jordan is not in that sentence
    _repair(onto)
    assert "Jordan" in onto["classes"][1]["source"]["quote"]


# -------------------------------------------------------------- coverage
def test_a_rule_covers_only_sentences_of_its_kind():
    sentences = modal_sentences(TEXT)
    submit = next(s for s in sentences if s["sentence"].startswith("By 30 June"))
    duty = {"source": {"chunk_start": submit["start"], "chunk_end": submit["end"]}}
    assert covered(submit, [("duties", duty)]) and not covered(submit, [("permissions", duty)])
    point = next(s for s in sentences if "entitled" in s["sentence"] and s["kind"] == "permissions")
    assert "duties" in point["kinds"]          # the list point belongs to a 'shall' sentence


# ---------------------------------------------------------------- review
def test_review_reports_what_the_repair_could_not_fix():
    onto = _onto(duties=[_rule("submit_report", "European_Commission", "Jordan", SUBMIT)])
    _repair(onto)
    _, findings = run_deterministic_checks(json.dumps(onto), TEXT)
    left = [f for f in findings if f["code"] == "entity_not_in_quote"]
    assert left and left[0]["severity"] == "warning" and "asset Jordan" in left[0]["message"]


def test_generation_repairs_after_locating_the_sources(monkeypatch):
    onto = _onto(permissions=[_rule("submit_report", "European_Commission", "report", SUBMIT)])
    monkeypatch.setattr(gen_nodes, "llm_chat", lambda *a, **k: LLMResult(json.dumps(onto), "stop", 0, 0))
    chunks = pd.DataFrame([{"chunk_id": "32016D2371_11", "CELEX": "32016D2371", "chunk_text": TEXT}])
    out = gen_nodes.generate_partial_ontologies(chunks, 0, "m", 0.1, "sys", "{text}", True, {"max_workers": 1},
                                                structured_output=False)
    result = json.loads(out.loc[0, "ontology"])
    assert result["rights_model"]["duties"] and not result["rights_model"]["permissions"]
    assert "rule_kind_corrected" in {e["code"] for e in load_events(out.loc[0, "change_log"])}
