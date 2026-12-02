"""Tests for the per-item answers to the review's to_add list (phase 3 of the second
supervisor feedback): every item gets an outcome (added / declined / open), answers
are checked in code, declined items stop blocking the next review.
The sentences are (shortened) those of the batch 49-53 runs."""
import json

import pandas as pd
import pytest

from eurlex_ontology_generation.pipelines.ontology_review import nodes as review_nodes
from eurlex_ontology_generation.pipelines.ontology_review.ontology_checks import (
    apply_declined_rules,
    build_to_add,
    check_to_add,
    run_deterministic_checks,
    to_add_id,
)
from eurlex_ontology_generation.pipelines.ontology_revision import missing_items
from eurlex_ontology_generation.pipelines.ontology_revision import (
    nodes as revision_nodes,
)
from eurlex_ontology_generation.utils.entity_linking import load_gazetteer
from eurlex_ontology_generation.utils.llm_client import LLMResult
from eurlex_ontology_generation.utils.ontology_cleanup import empty_ontology
from eurlex_ontology_generation.utils.rule_checks import named_actor

COSTS = ("All costs incurred by the Union which relate to the borrowing and lending operations "
         "shall be borne by Jordan.")
LOANS = "The loans shall have a maximum average maturity of 15 years."
INFORM = "The Commission shall regularly inform the European Parliament and the Council of developments."
SENTENCES = (LOANS, INFORM, COSTS)
TEXT = f"§ Article 1(1)–(3)\nArticle 1 1. {LOANS} 2. {INFORM} 3. {COSTS}"
CONFIG = {"enabled": True, "max_attempts": 2, "rule_system_prompt": "sys", "concept_system_prompt": "sys",
          "rule_user_prompt_template": "{sentence}|{list}|{feedback}",
          "concept_user_prompt_template": "{term}|{sentence}|{feedback}"}


def _onto():
    onto = empty_ontology()
    onto["classes"] = [{"name": "European_Commission", "type": "Party", "is_a": "EUInstitution",
                        "kind": "individual", "description": "", "evidence": INFORM}]
    return onto


def _item(sentence, kind="duties"):
    return {"id": to_add_id("rule", sentence), "kind": "rule", "list": kind, "sentence": sentence}


def _concept(term, evidence=""):
    return {"id": to_add_id("concept", term), "kind": "concept", "term": term, "evidence": evidence}


def _llm(monkeypatch, *answers):
    """Fake LLM: returns the answers in order and records the user prompts."""
    prompts, queue = [], list(answers)

    def fake(backend, model, system, user, temperature, **kw):
        prompts.append(user)
        return LLMResult(json.dumps(queue.pop(0)), "stop", 0, 0)
    monkeypatch.setattr(missing_items, "llm_chat", fake)
    return prompts


def _resolve(onto, to_add, previous=None):
    return missing_items.resolve_missing_items(
        onto, TEXT, to_add, CONFIG, previous=previous, llm_backend={}, model="m", temperature=0.0,
        structured_output=False, located={"celex": "32016D2371", "chunk_id": "c"})


def _rule(label, party, asset=""):
    return {"action": label.split("_")[0], "action_label": label, "party": party, "asset": asset,
            "constraints": [], "evidence": "anything"}


# ------------------------------------------------------------------- rules
def test_added_rule_quotes_its_sentence_and_defines_its_party(monkeypatch):
    _llm(monkeypatch, {"decision": "add_rule", "rule": _rule("bear_costs", "Jordan", "costs")})
    onto = _onto()
    resolution, events = _resolve(onto, [_item(COSTS)])
    rule = onto["rights_model"]["duties"][0]
    assert rule["evidence"] == COSTS and rule["provision"] == "article"
    assert resolution[0]["outcome"] == "added" and resolution[0]["added"] == "bear_costs"
    assert "Jordan" in {c["name"] for c in onto["classes"]}
    assert {e["code"] for e in events} >= {"missing_item_added", "rule_entity_defined"}


def test_sentence_without_addressee_can_be_declined(monkeypatch):
    _llm(monkeypatch, {"decision": "not_a_rule", "reason_code": "no_addressee", "reason": "nobody acts"})
    resolution, events = _resolve(_onto(), [_item(LOANS)])
    assert resolution[0]["outcome"] == "declined" and resolution[0]["reason_code"] == "no_addressee"
    assert events[0]["code"] == "missing_item_declined" and events[0]["actor"] == "llm_reviser"


def test_sentence_that_names_who_acts_cannot_be_declined(monkeypatch):
    decline = {"decision": "not_a_rule", "reason_code": "descriptive_statement", "reason": "x"}
    prompts = _llm(monkeypatch, decline, decline)
    resolution, events = _resolve(_onto(), [_item(COSTS)])
    assert resolution[0]["outcome"] == "open" and resolution[0]["attempts"] == CONFIG["max_attempts"]
    assert "names who acts (Jordan)" in resolution[0]["reason"]
    assert "not accepted" in prompts[1]                 # the refusal is sent back once
    assert events[-1]["code"] == "missing_item_open"


def test_refused_rule_is_asked_again_with_the_reason(monkeypatch):
    prompts = _llm(monkeypatch, {"decision": "add_rule", "rule": _rule("inform_council", "Member_States")},
                   {"decision": "add_rule", "rule": _rule("inform_parliament", "European_Commission")})
    onto = _onto()
    resolution, _ = _resolve(onto, [_item(INFORM)])
    assert "entity_not_in_quote" in prompts[1]
    assert resolution[0]["outcome"] == "added" and resolution[0]["attempts"] == CONFIG["max_attempts"]
    assert [r["party"] for r in onto["rights_model"]["duties"]] == ["European_Commission"]


def test_already_covered_must_name_an_existing_rule(monkeypatch):
    covered = {"decision": "not_a_rule", "reason_code": "already_covered", "covered_by": "notify_parliament"}
    _llm(monkeypatch, covered, covered)
    assert _resolve(_onto(), [_item(INFORM)])[0][0]["outcome"] == "open"
    onto = _onto()
    # an existing duty that rests on another sentence
    onto["rights_model"]["duties"] = [{**_rule("notify_parliament", "European_Commission"), "evidence": LOANS}]
    _llm(monkeypatch, covered)
    res = _resolve(onto, [_item(INFORM)])[0][0]
    assert (res["outcome"], res["covered_by"]) == ("declined", "notify_parliament")


def test_sentence_covered_by_the_revision_needs_no_call(monkeypatch):
    prompts = _llm(monkeypatch)
    onto = _onto()
    onto["rights_model"]["duties"] = [{**_rule("inform_parliament", "European_Commission"), "evidence": INFORM}]
    res = _resolve(onto, [_item(INFORM)])[0][0]
    assert (res["outcome"], res["by"]) == ("added", "revision") and not prompts


def test_declined_items_of_earlier_rounds_are_not_asked_again(monkeypatch):
    prompts = _llm(monkeypatch)
    earlier = [{"id": to_add_id("rule", LOANS), "kind": "rule", "outcome": "declined", "reason_code": "no_addressee"}]
    resolution, _ = _resolve(_onto(), [_item(LOANS)], previous=earlier)
    assert resolution == earlier and not prompts


# ----------------------------------------------------------------- concepts
def test_terms_that_cannot_be_classes_are_declined_in_code(monkeypatch):
    prompts = _llm(monkeypatch)
    resolution, events = _resolve(_onto(), [_concept("shall"), _concept("Article 2"), _concept("30 June 2017")])
    assert [r["reason_code"] for r in resolution] == ["not_an_entity", "provision_reference", "value_or_date"]
    assert not prompts and {e["actor"] for e in events} == {"normalizer"}


def test_added_class_must_be_named_in_its_sentence(monkeypatch):
    cls = {"type": "Asset", "is_a": "FinancialInstrument", "kind": "class", "description": ""}
    _llm(monkeypatch, {"decision": "add_class", "class": {**cls, "name": "Bonds"}},
         {"decision": "add_class", "class": {**cls, "name": "Loan"}})
    onto = _onto()
    resolution, _ = _resolve(onto, [_concept("loans", LOANS)])
    assert resolution[0]["outcome"] == "added" and resolution[0]["added"] == "Loan"
    assert onto["classes"][-1]["evidence"] == LOANS


# ------------------------------------------------------------------- review
def test_ids_are_stable_across_rounds():
    findings = [{"code": "modal_without_rule", "severity": "warning", "message": "m",
                 "data": {"rule_kind": "duties", "sentence": LOANS, "cue": "shall"}}]
    a, b = build_to_add(["loans"], [], findings, TEXT), build_to_add(["Loans "], [], findings, TEXT)
    assert [i["id"] for i in a] == [i["id"] for i in b] == [to_add_id("concept", "loans"), to_add_id("rule", LOANS)]


def test_review_does_not_block_on_declined_items():
    onto = _onto()
    _, findings = run_deterministic_checks(json.dumps(onto), TEXT)
    assert sum(f["code"] == "modal_without_rule" for f in findings) == len(SENTENCES)
    declined = [{"id": to_add_id("rule", LOANS), "kind": "rule", "outcome": "declined", "reason_code": "no_addressee"}]
    after = apply_declined_rules(findings, declined)
    assert sum(f["code"] == "modal_without_rule" for f in after) == len(SENTENCES) - 1
    info = next(f for f in after if f["code"] == "missing_declined")
    assert info["severity"] == "info" and "no_addressee" in info["message"]


def test_check_to_add_reads_the_outcomes():
    onto = _onto()
    onto["classes"].append({"name": "TransitionalPeriod", "type": "Asset"})
    to_add = [_concept("transitional period of 12 years"), _concept("redundancies"), _concept("IMF")]
    resolution = [{"id": to_add[0]["id"], "kind": "concept", "outcome": "added", "added": "TransitionalPeriod"},
                  {"id": to_add[1]["id"], "kind": "concept", "outcome": "declined", "reason_code": "too_generic"}]
    codes = [(f["code"], f["severity"]) for f in check_to_add(onto, to_add, resolution)]
    assert codes == [("missing_declined", "info"), ("missing_not_addressed", "warning")]


# --------------------------------------------------------------- end to end
def test_revision_records_an_outcome_for_every_item(tmp_path, monkeypatch):
    onto = _onto()
    to_add = [_item(LOANS), _item(COSTS), _concept("shall")]
    pd.DataFrame([{"batch_id": 0, "chunk_id": "c", "round": 0, "CELEX": "32016D2371", "text": TEXT,
                   "ontology": json.dumps(onto), "review": json.dumps({"to_add": to_add}),
                   "revision_required": True, "to_add": json.dumps(to_add)}]).to_csv(
        tmp_path / "part_000.csv", index=False)
    monkeypatch.setattr(revision_nodes, "llm_chat", lambda *a, **k: LLMResult(json.dumps(onto), "stop", 0, 0))
    _llm(monkeypatch, {"decision": "not_a_rule", "reason_code": "no_addressee", "reason": "nobody acts"},
         {"decision": "add_rule", "rule": _rule("bear_costs", "Jordan", "costs")})
    out = revision_nodes.revise_ontologies(0, 1000, str(tmp_path), "m", 0.0, "sys", "{ontology}{text}{review}",
                                           False, list(onto), 100, 100, {"max_workers": 1},
                                           missing_items=CONFIG)
    resolution = json.loads(out.loc[0, "to_add_resolution"])
    assert [r["outcome"] for r in resolution] == ["declined", "added", "declined"]
    revised = json.loads(out.loc[0, "ontology"])
    assert revised["rights_model"]["duties"][0]["source"]["quote"] == COSTS
    # the next review: the declined sentence is info, the added one is covered
    _, findings = run_deterministic_checks(out.loc[0, "ontology"], TEXT)
    findings = apply_declined_rules(findings, resolution)
    open_rules = [f["data"]["sentence"] for f in findings if f["code"] == "modal_without_rule"]
    assert open_rules == [INFORM]
    assert review_nodes._json_list(out.loc[0, "to_add_resolution"]) == resolution


# ------------------------------------------------------------------- actors
ACTORS = [
    ("The Commission shall regularly inform the European Parliament.", "European_Commission"),
    ("By 30 June of each year, the Commission shall submit a report.", "European_Commission"),
    ("The Commission shall be empowered, on behalf of the Union, to borrow the funds.", "European_Commission"),
    (COSTS, "Jordan"),
    ("Progress in attaining those objectives shall be regularly monitored by the Commission.", "the Commission"),
    ("In such cases, it shall inform the European Parliament.", "it"),
    (LOANS, None),
    ("The Union's macro-financial assistance shall be implemented in accordance with Regulation No 966/2012.", None),
    ("The detailed financial terms of the Union's macro-financial assistance shall be laid down in a Loan "
     "Agreement.", None),
    ("The Commission shall be assisted by a committee.", None),
    ("Subject to the Memorandum of Understanding, the Union funds may be transferred to the Ministry.", None),
]


@pytest.mark.parametrize(("sentence", "actor"), ACTORS)
def test_named_actor(sentence, actor):
    names = missing_items.party_names({"classes": [{"name": "Jordan", "type": "Party"}]}, load_gazetteer())
    assert named_actor(sentence, names) == actor


# ------------------------------------------- after the first Colab run (phase 3b)
def test_invented_party_on_a_sentence_without_actor_is_declined_in_code(monkeypatch):
    # gemma3:4b answered add_rule with an invented party instead of declining
    invented = {"decision": "add_rule", "rule": _rule("have_maturity", "European_Union", "loans")}
    prompts = _llm(monkeypatch, invented, invented)
    res, events = _resolve(_onto(), [_item(LOANS)])
    assert (res[0]["outcome"], res[0]["reason_code"], res[0]["actor"]) == ("declined", "no_addressee", "normalizer")
    assert "names nobody who acts" in prompts[1]               # the hint went with the refusal
    assert events[-1]["code"] == "missing_item_declined"


def test_asset_not_named_in_the_sentence_is_cleared(monkeypatch):
    _llm(monkeypatch, {"decision": "add_rule", "rule": _rule("inform_parliament", "European_Commission",
                                                             "UnionMacroFinancialAssistance")})
    onto = _onto()
    res = _resolve(onto, [_item(INFORM)])[0][0]
    assert res["outcome"] == "added" and "cleared" in res["reason"]
    assert onto["rights_model"]["duties"][0]["asset"] == ""


@pytest.mark.parametrize(("term", "code"), [
    ("may", "not_an_entity"), ("shall not", "not_an_entity"), ("monitor", "not_an_entity"),
    ("report", None), ("Memorandum of Understanding", None)])
def test_code_declines(term, code):
    text = "The Commission shall monitor the assistance and submit a report. The report may be published."
    assert (missing_items.code_decline(term, text) or (None,))[0] == code


def test_items_of_a_chunk_that_is_not_revised_are_marked(tmp_path):
    to_add = [_concept("IMF"), _concept("World Bank")]
    earlier = [{"id": to_add[0]["id"], "kind": "concept", "outcome": "declined", "reason_code": "too_generic"}]
    pd.DataFrame([{"batch_id": 0, "chunk_id": "c", "round": 1, "CELEX": "32016D2371", "text": TEXT,
                   "ontology": json.dumps(_onto()), "review": "{}", "revision_required": False, "approved": True,
                   "to_add": json.dumps(to_add), "to_add_resolution": json.dumps(earlier)}]).to_csv(
        tmp_path / "part_000.csv", index=False)
    out = revision_nodes.revise_ontologies(0, 1000, str(tmp_path), "m", 0.0, "sys", "{ontology}", False,
                                           list(_onto()), 100, 100, {"max_workers": 1}, revision_round=2,
                                           missing_items=CONFIG)
    resolution = json.loads(out.loc[0, "to_add_resolution"])
    assert [r["outcome"] for r in resolution] == ["declined", "not_revised"]
    assert resolution[1]["reason"] == "chunk approved: not revised"


def test_junk_term_is_declined_even_if_a_class_name_contains_it(monkeypatch):
    prompts = _llm(monkeypatch)
    onto = _onto()
    onto["classes"].append({"name": "ShallRequirement", "type": "Legal_extension"})
    res = _resolve(onto, [_concept("shall")])[0][0]
    assert (res["outcome"], res["reason_code"]) == ("declined", "not_an_entity") and not prompts
