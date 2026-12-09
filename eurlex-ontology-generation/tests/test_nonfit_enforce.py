"""Tests for T16 P4: approved catalog, agent schema and guidance, statement checks, construct evaluation. No network."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from eurlex_ontology_generation.agent.extraction import run_chunk
from eurlex_ontology_generation.nonfit import construct_eval as CE
from eurlex_ontology_generation.nonfit.cards import Card
from eurlex_ontology_generation.nonfit.cases import Case
from eurlex_ontology_generation.nonfit.catalog import affected_chunks, build_catalog, guidance
from eurlex_ontology_generation.nonfit.decisions import make_decision
from eurlex_ontology_generation.utils.ontology_normalize import normalize_chunk_ontology
from eurlex_ontology_generation.utils.ontology_schema import build_ontology_model

sys.path.insert(0, str(Path(__file__).parent))
from test_agent_extraction import FakeLLM, cfg, make_act, onto, submit  # noqa: E402

QUOTE = "Article 3\nBy way of derogation from Article 2(1), Member States may postpone the notification."


def card(cid, cases, **kw):
    return Card(card_id=cid, origin="llm", category="validity", name=f"name {cid}", definition="def",
                mapping={"decision": "reuse", "terms": []}, case_ids=cases, acts=["32099L0001"], **kw)


def test_schema_without_constructs_is_unchanged_and_with_them_adds_fields():
    plain = build_ontology_model()
    assert "eo_statements" not in plain.model_fields
    ext = build_ontology_model(None, ("validity", "exception", "constraint_logic", "parties"))
    assert "eo_statements" in ext.model_fields
    o = onto()
    o["rights_model"]["duties"][0].update(constraint_logic="or", parties=["MemberState", "Commission"])
    o["eo_statements"] = [{"construct": "exception", "kind": "derogates_from", "quote": "x", "location": "Art. 2(1)"}]
    dumped = ext.model_validate(o).model_dump()
    assert dumped["eo_statements"][0]["construct"] == "exception"
    assert dumped["rights_model"]["duties"][0]["parties"] == ["MemberState", "Commission"]
    with pytest.raises(Exception):
        ext.model_validate({**o, "eo_statements": [{"construct": "amendment", "kind": "repeal", "quote": "x"}]})


def test_normalize_passes_extension_fields_through():
    o = onto()
    o["rights_model"]["duties"][0].update(constraint_logic="or", parties=["MemberState", "Commission"],
                                          constraints=[{"left_operand": "dateTime", "operator": "lteq", "right_operand": "2019-12-31"},
                                                       {"left_operand": "condition", "operator": "eq", "right_operand": "if asked"}])
    o["eo_statements"] = [{"construct": "validity", "kind": "application", "quote": "q"}]
    out, _ = normalize_chunk_ontology(o)
    rule = out["rights_model"]["duties"][0]
    assert rule["constraint_logic"] == "or" and rule["parties"] == ["MemberState", "Commission"]
    assert out["eo_statements"][0]["kind"] == "application"
    plain, _ = normalize_chunk_ontology(onto())
    assert "eo_statements" not in plain and "parties" not in plain["rights_model"]["duties"][0]


def test_catalog_replays_decisions_and_switches_constructs():
    cases = {"k1": Case(case_id="k1", CELEX="32099L0001", quote="This Directive shall apply from 1 May 2020.", category="validity"),
             "k2": Case(case_id="k2", CELEX="32099L0001", quote="second quote of the card", category="validity")}
    v = card("C-validity-03", ["k1", "k2"])
    scope = card("C-other-02", ["k1"])
    ds = [make_decision(v, "approve_partial", who="J", cases_out=["k2"]),
          make_decision(scope, "approve", who="J"), make_decision(scope, "reject", who="J", reason="no")]
    cat = build_catalog([v, scope], ds, cases)
    assert [a.card_id for a in cat.approved] == ["C-validity-03"] and cat.approved[0].cases_in == ["k1"]
    assert cat.constructs == ["validity"] and cat.enabled("validity") and not cat.enabled("scope")
    g = guidance(cat)
    assert 'construct "validity"' in g and "This Directive shall apply from 1 May 2020." in g and "scope" not in g
    assert "IN ADDITION" in g and cat.version in g
    assert "dates and conditions on the rule as constraints" in g and "never takes them over" in g
    assert "without prejudice to the right of" in g and "still extracted as a permission" in g
    assert "lifts or relaxes another rule" in g and "never replaces the permission" in g
    assert build_catalog([v], [], cases).constructs == [] and guidance(build_catalog([v], [], cases)) == ""
    assert affected_chunks(cat, {"c1": ("32099L0001", "x. This Directive shall apply from 1 May 2020. y"),
                                 "c2": ("32099L0001", "other")}) == {"c1": ["k1"]}


def test_agent_uses_catalog_schema_and_flags_unanchored_statements(tmp_path):
    good = onto()
    good["eo_statements"] = [{"construct": "exception", "kind": "derogates_from",
                              "quote": "By way of derogation from Article 2(1), Member States may postpone",
                              "applies_to": "postpone_notification", "location": "Article 2(1)"}]
    bad = json.loads(json.dumps(good))
    bad["eo_statements"][0]["quote"] = "Member States may always postpone everything"
    llm = FakeLLM([submit(bad)], default=submit(good))
    res = run_chunk(make_act(), "32099L0001_3", cfg(tmp_path, llm, eo_constructs=("exception",),
                                                    eo_guidance="\nAPPROVED EXTENSION CONSTRUCTS (catalog abc)"))
    assert "APPROVED EXTENSION CONSTRUCTS" in llm.calls[0]["messages"][0]["content"]
    second = "\n".join(m["content"] for m in llm.calls[1]["messages"] if m.get("role") == "tool")
    assert "eo_statement_quote" in second                      # first submission bounced on the quote
    assert res.normalized["eo_statements"][0]["kind"] == "derogates_from"
    plain = FakeLLM([], default=submit(onto()))
    run_chunk(make_act(), "32099L0001_3", cfg(tmp_path, plain))
    assert "APPROVED EXTENSION" not in plain.calls[0]["messages"][0]["content"]


def test_m3_credit_counts_only_correct_statements_on_none_rows():
    from eurlex_ontology_generation.nonfit.m3_credit import credit, m3
    q1, q2, q3 = ("This Directive shall enter into force on the twentieth day following its publication.",
                  "Directive 94/62/EC is amended as follows for the second time today.",
                  "Member States shall report by 31 December 2020 on the measures taken.")
    gs = pd.DataFrame([
        {"gold_id": "A-1", "CELEX": "A", "rule_type": "none", "flags": "validity", "quote": q1, "found": "False", "in_input": "True"},
        {"gold_id": "A-2", "CELEX": "A", "rule_type": "none", "flags": "amendment", "quote": q2, "found": "False", "in_input": "True"},
        {"gold_id": "A-3", "CELEX": "A", "rule_type": "duty", "flags": "validity", "quote": q3, "found": "False", "in_input": "True"},
        {"gold_id": "A-4", "CELEX": "A", "rule_type": "duty", "flags": "", "quote": "plain", "found": "True", "in_input": "True"},
    ])
    st = [{"construct": "validity", "kind": "entry_into_force", "date": "", "CELEX": "A", "chunk_id": "A_1", "nq": " ".join(q1.lower().replace(".", "").split())},
          {"construct": "amendment", "kind": "repeal", "CELEX": "A", "chunk_id": "A_1", "nq": " ".join(q2.lower().replace(".", "").replace("/", " ").split())},
          {"construct": "validity", "kind": "application", "CELEX": "A", "chunk_id": "A_1", "nq": " ".join(q3.lower().replace(".", "").split())}]
    out = credit(gs, st, {"A-1": {"validity_kind": "entryIntoForce", "date": ""}, "A-2": {"operations": ["M"]}})
    assert out.set_index("gold_id")["credited"].to_dict() == {"A-1": True, "A-2": False, "A-3": False, "A-4": False}
    assert "fields differ" in out.set_index("gold_id").loc["A-2", "credit_note"]   # repeal vs gold M
    res = m3(out)
    assert res["M3 (v2, rules only)"].startswith("0.0%") and res["M3 with statement credit"] == "33.3% (1/3)"


def test_construct_eval_counts_recall_fields_and_landing(tmp_path, monkeypatch):
    text = ("Article 4 This Directive shall apply from 1 May 2020. Directive 94/62/EC is amended as follows: "
            "Article 5 is repealed.")
    o = onto()
    o["eo_statements"] = [
        {"construct": "validity", "kind": "application", "quote": "This Directive shall apply from 1 May 2020.", "date": "2020-05-01"},
        {"construct": "amendment", "kind": "replacement", "quote": "Directive 94/62/EC is amended as follows:"},
        {"construct": "exception", "kind": "defeater", "quote": "Article 5 is repealed and nothing else"},
    ]
    monkeypatch.setattr(CE, "load_run", lambda run: pd.DataFrame(
        [{"chunk_id": "32099L0001_4", "CELEX": "32099L0001", "text": text, "ontology": o}]))
    gold = tmp_path / "gold"
    gold.mkdir()
    pd.DataFrame([
        {"gold_id": "32099L0001-001", "quote": "This Directive shall apply from 1 May 2020.", "flags": "validity", "exception_of": ""},
        {"gold_id": "32099L0001-002", "quote": "Directive 94/62/EC is amended as follows:", "flags": "amendment", "exception_of": ""},
        {"gold_id": "32099L0001-003", "quote": "Somewhere else entirely in another chunk", "flags": "validity", "exception_of": ""},
    ]).to_csv(gold / "32099L0001.csv", index=False)
    monkeypatch.setattr(CE, "gold_facts", lambda p: {"32099L0001-001": {"validity_kind": "application", "date": "2020-05-01"},
                                                     "32099L0001-002": {"operations": ["M"]}})
    res = CE.evaluate("run", str(gold), "graph")
    v, a = res["constructs"]["validity"], res["constructs"]["amendment"]
    assert (v["gold_rows"], v["found"], v["field_ok"], v["field_checked"]) == (1, 1, 1, 1)
    assert (a["gold_rows"], a["found"], a["field_ok"]) == (1, 1, 0)           # replacement vs gold M
    assert res["statement_landing"] == {"on a gold row with the matching flag": 2, "on no gold row": 1}
    assert "| validity | 1 | 1 |" in CE.to_markdown(res)
    # wording check: validity date written in the quote; amendment "amended" is not "replacement"
    assert res["wording_check"] == {"validity": {"ok": 1, "checked": 1}, "amendment": {"ok": 0, "checked": 1}}


def test_wording_check():
    from eurlex_ontology_generation.nonfit.construct_eval import wording_ok
    assert wording_ok({"construct": "validity", "kind": "application", "date": "2020-05-01",
                       "quote": "It shall apply from 1 May 2020."}) is True
    assert wording_ok({"construct": "validity", "kind": "application", "date": "2020-06-01",
                       "quote": "It shall apply from 1 May 2020."}) is False
    assert wording_ok({"construct": "validity", "kind": "entry_into_force", "date": "",
                       "quote": "This Decision shall apply from 1 May 2020."}) is False
    assert wording_ok({"construct": "amendment", "kind": "repeal", "quote": "Decision 2003/56/EC is repealed."}) is True
    assert wording_ok({"construct": "exception", "kind": "defeater", "quote": "x"}) is None
