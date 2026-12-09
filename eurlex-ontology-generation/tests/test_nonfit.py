"""Tests for the T16 non-fit detectors, record format and recall check."""
import json

import pandas as pd
import pytest

from eurlex_ontology_generation.nonfit import detectors as D
from eurlex_ontology_generation.nonfit.evaluate import evaluate, expected_categories, quotes_overlap
from eurlex_ontology_generation.nonfit.record import (
    NonFitRecord, article_at, is_anchored, norm, read_jsonl, sentence_containing, write_jsonl)
from eurlex_ontology_generation.nonfit.scan import load_run, scan

TEXT = ("Whereas: (1) Member States should be able to derogate where needed. HAS ADOPTED THIS REGULATION: "
        "Article 1 Subject matter 1. Operators shall register their vessels. "
        "2. By way of derogation from paragraph 1, Member States may exempt vessels below 12 metres. "
        "Article 2 Amendments Regulation (EU) No 1234/2010 is amended as follows: "
        "(a) Article 3 is replaced by the following text. "
        "Article 3 Penalties Member States shall lay down the rules on penalties applicable to infringements of this Regulation. "
        "Article 4 Entry into force This Regulation shall enter into force on the twentieth day following its publication. "
        "It shall apply from 1 January 2016.")


def test_categories_closed():
    with pytest.raises(ValueError):
        NonFitRecord(run="r", CELEX="c", chunk_id="c_0", category="new_type", detector="x")


def test_id_stable_and_distinct():
    a = NonFitRecord(run="r", CELEX="c", chunk_id="c_0", category="validity", detector="text_cue", quote="Q one")
    b = NonFitRecord(run="r", CELEX="c", chunk_id="c_0", category="validity", detector="text_cue", quote="Q  ONE")
    c = NonFitRecord(run="r", CELEX="c", chunk_id="c_0", category="validity", detector="text_cue", quote="Q two")
    assert a.id == b.id != c.id


@pytest.mark.parametrize("sentence,cat", [
    ("Regulation (EU) No 1234/2010 is amended as follows:", "amendment"),
    ("Decision 2003/56/EC is repealed.", "amendment"),
    ("This Regulation shall enter into force on the day following its publication.", "validity"),
    ("It shall apply from 1 January 2016.", "validity"),
    ("Member States shall lay down the rules on penalties applicable to infringements.", "sanction"),
    ("By way of derogation from paragraph 1, Member States may grant an authorisation.", "exception"),
    ("Paragraph 1 shall not apply to vessels below 12 metres.", "exception"),
    ("Where the operator is established in a third country and if the goods are perishable, the authority shall decide.", "nested_condition"),
    ("Operators shall register their vessels.", None),
])
def test_classify_sentence(sentence, cat):
    assert D.classify_sentence(sentence) == cat


def test_exception_word_does_not_fire_except_cue_inside_other_words():
    assert D.classify_sentence("The exceptional nature of the measure is recognised by operators.") is None


def test_classify_label():
    assert D.classify_label("exempt_very_lightweight_plastic_carrier_bags") == "exception"
    assert D.classify_label("not_apply_paragraphs_2_and_3") == "exception"
    assert D.classify_label("approval_considered_valid_from") == "validity"
    assert D.classify_label("display_bundle_number_and_label") == "other"


def test_sentence_and_article():
    q, pos = sentence_containing(TEXT, "Member States may exempt vessels below 12 metres")
    assert q.startswith("2. By way of derogation") and is_anchored(q, TEXT)
    assert article_at(TEXT, pos) == "Art. 1"
    q, pos = sentence_containing(TEXT, "shall apply from 1 January 2016")
    assert article_at(TEXT, pos) == "Art. 4"
    # a mention ("referred to in Article 9") is not a heading
    assert article_at("Article 2 Scope See the rules referred to in Article 9 and the list.", 60) == "Art. 2"
    assert sentence_containing(TEXT, "not in the text at all") == ("", -1)


def test_detect_text_skips_preamble():
    body = D.body_offsets([("c_0", TEXT)])["c_0"]
    recs = D.detect_text(TEXT, run="r", celex="c", chunk_id="c_0", body_from=body)
    cats = [r.category for r in recs]
    assert "exception" in cats and "amendment" in cats and "sanction" in cats and cats.count("validity") == 2
    assert not any("should be able to derogate" in r.quote for r in recs)
    assert all(r.anchored for r in recs)


def test_body_offsets_without_adoption_formula_keeps_everything():
    assert D.body_offsets([("c_0", "Article 1 text"), ("c_1", "more")]) == {"c_0": 0, "c_1": 0}
    offs = D.body_offsets([("c_0", "Whereas recital"), ("c_1", "x HAVE ADOPTED THIS DIRECTIVE: y"), ("c_2", "z")])
    assert offs["c_0"] == len("Whereas recital") and offs["c_2"] == 0 and 0 < offs["c_1"] < 30


ONTO = {
    "rights_model": {
        "permissions": [{"action": "other", "action_label": "exempt_small_vessels",
                         "action_object": "vessels below 12 metres", "provision": "article", "constraints": []}],
        "duties": [{"action": "register", "action_label": "register_vessels", "action_object": "their vessels",
                    "provision": "article",
                    "constraints": [{"left_operand": "condition", "operator": "eq",
                                     "right_operand": "By way of derogation from paragraph 1"},
                                    {"left_operand": "condition", "operator": "eq", "right_operand": "for fishing"}]},
                   {"action": "other", "action_label": "derogate_more", "provision": "recital", "constraints": []}],
    },
    "legal_patterns": [{"pattern_name": "TransitionalLimitValue", "description": "values valid until 2020"}],
    "relationships": [{"source": "ThisRegulation", "relation": "amends", "target": "Regulation1234_2010"}],
}


def test_detect_output():
    recs = D.detect_output(ONTO, TEXT, run="r", celex="c", chunk_id="c_0")
    by = {(r.detector, r.category) for r in recs}
    assert ("action_other", "exception") in by
    assert ("condition_cue", "exception") in by
    assert ("legal_pattern", "validity") in by
    assert ("amends_relation", "amendment") in by
    assert not any(r.text == "for fishing" for r in recs)          # plain condition: no cue, no record
    assert not any(r.text == "derogate_more" for r in recs)        # recital rules skipped
    other = next(r for r in recs if r.detector == "action_other")
    assert other.anchored and other.article == "Art. 1" and other.linked_rule_ids == ["c_0#permissions#0"]
    assert D.detect_output(None, TEXT, run="r", celex="c", chunk_id="c_0") == []


def test_jsonl_roundtrip(tmp_path):
    recs = D.detect_output(ONTO, TEXT, run="r", celex="c", chunk_id="c_0")
    p = tmp_path / "log" / "c.jsonl"
    assert write_jsonl(recs, p) == len(recs)
    back = read_jsonl(p)
    assert [r.id for r in back] == [r.id for r in recs] and back[0].linked_rule_ids == recs[0].linked_rule_ids


def test_quotes_overlap():
    a = norm("By way of derogation from paragraph 1, Member States may exempt vessels below 12 metres.")
    assert quotes_overlap(a, norm("Member States may exempt vessels below 12 metres"))
    assert not quotes_overlap(a, norm("Operators shall register their vessels."))
    assert not quotes_overlap("", a)


def _run_dir(tmp_path, onto):
    d = tmp_path / "run" / "data" / "04_feature"
    for sub in ("ontology_candidates", "ontology_reviews"):
        (d / sub).mkdir(parents=True)
    pd.DataFrame([{"chunk_id": "32099R0001_0", "CELEX": "32099R0001", "ontology": json.dumps(onto)}]).to_csv(
        d / "ontology_candidates" / "part_001.csv", index=False)
    pd.DataFrame([{"chunk_id": "32099R0001_0", "CELEX": "32099R0001", "text": TEXT}]).to_csv(
        d / "ontology_reviews" / "part_001.csv", index=False)
    return str(tmp_path / "run")


def test_main_splits_cases_and_hints(tmp_path):
    from eurlex_ontology_generation.nonfit.scan import main
    run = _run_dir(tmp_path, ONTO)
    assert main([run, "--name", "t", "--out", str(tmp_path / "out")]) == 0
    cases = read_jsonl(tmp_path / "out" / "nonfit_log" / "32099R0001.jsonl")
    hints = read_jsonl(tmp_path / "out" / "hints" / "32099R0001.jsonl")
    assert cases and all(r.anchored for r in cases)
    assert hints and all(not r.anchored for r in hints) and {r.detector for r in hints} >= {"legal_pattern"}
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["nested_min"] == 2


def _tool_log(run):
    recs = [NonFitRecord(run="", CELEX="32099R0001", chunk_id="32099R0001_0", category="nested_condition",
                         detector="report_nonfit", quote="Operators shall register their vessels.", anchored=True),
            NonFitRecord(run="", CELEX="32099R0001", chunk_id="32099R0001_9", category="exception",   # not in the run
                         detector="report_nonfit", quote="Operators shall register their vessels.", anchored=True),
            NonFitRecord(run="old", CELEX="32099R0001", chunk_id="32099R0001_0", category="sanction",  # recomputed
                         detector="text_cue", quote="Member States shall lay down the rules on penalties", anchored=True)]
    write_jsonl(recs, f"{run}/data/04_feature/nonfit_log/32099R0001.jsonl")


def test_scan_carries_agent_reports_and_main_can_write_in_place(tmp_path):
    from eurlex_ontology_generation.nonfit.scan import main
    run = _run_dir(tmp_path, ONTO)
    _tool_log(run)
    recs = scan(run, "t")
    tool = [r for r in recs if r.detector == "report_nonfit"]
    assert [(r.chunk_id, r.run) for r in tool] == [("32099R0001_0", "t")]
    assert not any(r.run == "old" for r in recs)
    # writing the scan into the run's own log keeps the tool's record exactly once, also when repeated
    for _ in range(2):
        assert main([run, "--name", "t", "--out", f"{run}/data/04_feature"]) == 0
    back = read_jsonl(f"{run}/data/04_feature/nonfit_log/32099R0001.jsonl")
    assert sum(r.detector == "report_nonfit" for r in back) == 1 and len(back) == len({r.id for r in back})


def test_evaluate_reports_what_the_tool_adds_over_the_text_detector(tmp_path):
    run = _run_dir(tmp_path, ONTO)
    _tool_log(run)
    gold = pd.DataFrame([
        {"gold_id": "g1", "CELEX": "32099R0001", "article": "Art. 1(2)", "rule_type": "permission",
         "flags": "exception", "quote": "By way of derogation from paragraph 1, Member States may exempt vessels below 12 metres."},
        {"gold_id": "g3", "CELEX": "32099R0001", "article": "Art. 1(1)", "rule_type": "duty",
         "flags": "nested_condition", "quote": "Operators shall register their vessels."},
    ])
    gold["flag_set"] = gold["flags"].map(lambda s: {s} if s else set())
    gold["gap"] = gold.flag_set.map(bool) | (gold.rule_type == "none")
    gold["qn"] = gold.quote.map(norm)
    summary, per_gold, _ = evaluate(scan(run, "t"), gold, load_run(run))
    assert summary["recall_text_detector"] == 50.0 and summary["recall_report_nonfit"] == 50.0
    assert summary["recall_text_or_report_nonfit"] == 100.0
    assert summary["gap_rows_report_nonfit_only_over_text"] == 1
    assert summary["recall_report_nonfit_right_category"] == 50.0
    assert summary["report_nonfit_records"]["records"] == 1 and summary["report_nonfit_records"]["on_gap_rows"] == 1


def test_scan_and_evaluate(tmp_path):
    run = _run_dir(tmp_path, ONTO)
    chunks = load_run(run)
    assert chunks.iloc[0].text == TEXT and isinstance(chunks.iloc[0].ontology, dict)
    recs = scan(run, "test")
    gold = pd.DataFrame([
        {"gold_id": "g1", "CELEX": "32099R0001", "article": "Art. 1(2)", "rule_type": "permission",
         "flags": "exception", "quote": "By way of derogation from paragraph 1, Member States may exempt vessels below 12 metres."},
        {"gold_id": "g2", "CELEX": "32099R0001", "article": "Art. 4", "rule_type": "none", "flags": "",
         "quote": "It shall apply from 1 January 2016."},
        {"gold_id": "g3", "CELEX": "32099R0001", "article": "Art. 1(1)", "rule_type": "duty", "flags": "",
         "quote": "Operators shall register their vessels."},
        {"gold_id": "g4", "CELEX": "32099R0001", "article": "Art. 9", "rule_type": "duty", "flags": "validity",
         "quote": "This sentence is not in any processed chunk of the act at all."},
    ])
    gold["flag_set"] = gold["flags"].map(lambda s: {s} if s else set())
    gold["gap"] = gold.flag_set.map(bool) | (gold.rule_type == "none")
    gold["qn"] = gold.quote.map(norm)
    summary, per_gold, per_rec = evaluate(recs, gold, chunks)
    assert summary["gap_rows_total"] == 3 and summary["gap_rows_in_input"] == 2
    assert summary["recall"] == 100.0 and summary["recall_right_category"] == 100.0
    assert summary["per_flag"]["none"]["caught"] == 1
    assert set(per_gold.gold_id) == {"g1", "g2"}
    assert expected_categories(gold.iloc[1]) == {"amendment", "validity"}
