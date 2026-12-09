"""T21: review dashboard v2 — case verdicts, merged cases on the target, readable lines, in-place edit
re-check, merge ranking, and the Streamlit app end to end (AppTest)."""
import json
import os
from dataclasses import asdict
from pathlib import Path

import pytest

from eurlex_ontology_generation.nonfit.cases import Case, write_cases
from eurlex_ontology_generation.nonfit.catalog import build_catalog, load_catalog
from eurlex_ontology_generation.nonfit.decisions import (
    DecisionError, append, card_states, make_decision, merge_target, merged_cases, read)
from eurlex_ontology_generation.nonfit.review import (
    Bundle, case_rows, decision_summary, duplicate_check, extracted_lines, gold_line, load_bundle, merge_candidates,
    merge_effect, rule_line)

from .test_nonfit_cards import ACT, make_card

LIVE = Path(os.environ.get("NONFIT_LIVE_DIR", r"E:\EurLex\runs\2026-12-01_t16-p2-cards"))
APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def case(cid, quote="Operators shall register their vessels by 31 December 2020.", celex=ACT):
    return Case(case_id=cid, CELEX=celex, quote=quote, category="validity", article="Art. 1")


# ------------------------------------------------------------------ case lines
def test_case_lines_validate_replay_and_keep_card_status():
    card = make_card(case_ids=["k1", "k2", "k3"])
    with pytest.raises(DecisionError):
        make_decision(card, "case", who="J", case_id="zz", verdict="accept")
    with pytest.raises(DecisionError):
        make_decision(card, "case", who="J", case_id="k1", verdict="maybe")
    d = make_decision(card, "case", who="J", case_id="k2", verdict="reject", reason="not a validity fact")
    assert d["action"] == "case" and d["case_id"] == "k2" and d["verdict"] == "reject" and d["cases_in"] == []
    lines = [d, make_decision(card, "case", who="J", case_id="k1", verdict="accept"),
             make_decision(card, "case", who="J", case_id="k1", verdict="clear")]
    s = card_states([card], lines)[card.card_id]
    assert s.status == "proposed" and s.version == 1                 # case lines change neither status nor version
    assert set(s.case_verdicts) == {"k2"} and s.case_verdicts["k2"]["reason"] == "not a validity fact"
    summ = decision_summary(card, s)
    assert (summ["accepted"], summ["rejected"], summ["unreviewed"]) == (0, 1, 2)
    assert summ["action"] == "approve_partial" and summ["cases_out"] == ["k2"] and "2 unreviewed" in summ["label"]


def test_approve_line_from_case_verdicts_is_todays_line():
    """The card button writes exactly the T16 line: same keys, same cases_in / cases_out as the old tick box."""
    card = make_card(case_ids=["k1", "k2", "k3"])
    s = card_states([card], [make_decision(card, "case", who="J", case_id="k2", verdict="reject")])[card.card_id]
    summ = decision_summary(card, s)
    new = make_decision(card, summ["action"], who="J", cases_out=summ["cases_out"])
    old = make_decision(card, "approve_partial", who="J", cases_out=["k2"])
    assert set(new) == set(old) and new["cases_in"] == old["cases_in"] == ["k1", "k3"] and new["cases_out"] == ["k2"]
    s0 = card_states([card], [])[card.card_id]
    assert decision_summary(card, s0)["action"] == "approve" and set(make_decision(card, "approve", who="J")) == set(old)


def test_old_partial_approval_shows_as_rejected_cases_and_stale_flag(tmp_path):
    card = make_card(case_ids=["k1", "k2"])
    b = Bundle(folder=tmp_path, cards=[card], cases={"k1": case("k1"), "k2": case("k2")})
    append(b.decisions_path, make_decision(card, "approve_partial", who="J", cases_out=["k2"], reason="too broad"))
    s = b.states()[card.card_id]
    rows = {r["case_id"]: r for r in case_rows(b, card, s)}
    assert rows["k2"]["verdict"] == "reject" and rows["k2"]["verdict_source"] == "approve_partial"
    assert rows["k1"]["verdict"] is None and rows["k1"]["header"].startswith("⚪")
    assert not decision_summary(card, s)["stale"]
    append(b.decisions_path, make_decision(card, "case", who="J", case_id="k1", verdict="reject"))
    assert decision_summary(card, b.states()[card.card_id])["stale"]  # approval on record no longer matches
    s = b.states()[card.card_id]
    assert not decision_summary(card, s)["possible"]                   # every case rejected: no approve


# ------------------------------------------------------------------ merged cases join the target (plan §2.4)
def test_merged_cases_count_only_after_accept_on_target():
    tgt = make_card(card_id="S-validity", origin="seed", case_ids=["k1"])
    src = make_card(card_id="C-validity-02", case_ids=["k2", "k3"])
    cases = {k: case(k) for k in ("k1", "k2", "k3")}
    ds = [make_decision(tgt, "approve", who="J"), make_decision(src, "merge", who="J", merge_into="S-validity")]
    states = card_states([tgt, src], ds)
    assert merged_cases([tgt, src], states) == {"S-validity": [("k2", "C-validity-02"), ("k3", "C-validity-02")]}
    assert build_catalog([tgt, src], ds, cases).approved[0].cases_in == ["k1"]   # merged, not yet accepted
    with pytest.raises(DecisionError):
        make_decision(tgt, "case", who="J", case_id="k2", verdict="accept")      # not on the target without extra
    ds.append(make_decision(tgt, "case", who="J", case_id="k2", verdict="accept", extra_cases=["k2", "k3"]))
    ds.append(make_decision(tgt, "case", who="J", case_id="k3", verdict="reject", extra_cases=["k2", "k3"]))
    cat = build_catalog([tgt, src], ds, cases)
    assert cat.approved[0].cases_in == ["k1", "k2"] and [q["case_id"] for q in cat.approved[0].quotes] == ["k1", "k2"]
    summ = decision_summary(tgt, card_states([tgt, src], ds)["S-validity"], [("k2", "x"), ("k3", "x")])
    assert (summ["merged_accepted"], summ["merged_rejected"], summ["merged_open"]) == (1, 1, 0)
    assert not summ["stale"]                                                     # merged cases are not in the approve line
    ds.append(make_decision(src, "reopen", who="J"))                             # undoing the merge takes them back
    assert build_catalog([tgt, src], ds, cases).approved[0].cases_in == ["k1"]


def test_merge_chains_and_cycles():
    a, b_, c = (make_card(card_id=i, case_ids=[f"{i}1"]) for i in ("A", "B", "C"))
    ds = [make_decision(a, "merge", who="J", merge_into="B"), make_decision(b_, "merge", who="J", merge_into="C")]
    st = card_states([a, b_, c], ds)
    assert merge_target("A", st) == "C"
    assert merged_cases([a, b_, c], st) == {"C": [("A1", "A"), ("B1", "B")]}
    ds.append(make_decision(c, "merge", who="J", merge_into="A"))                # A → B → C → A
    st = card_states([a, b_, c], ds)
    assert merge_target("A", st) == "" and merged_cases([a, b_, c], st) == {}


def test_merge_effect_and_case_rows_of_merged_cases(tmp_path):
    tgt = make_card(card_id="T", case_ids=["k1"])
    src = make_card(card_id="S", case_ids=["k1", "k2"], examples=[])
    b = Bundle(folder=tmp_path, cards=[tgt, src], cases={"k1": case("k1"), "k2": case("k2")})
    eff = merge_effect(b, b.states(), "S", "T")
    assert [r["case_id"] for r in eff["moving"]] == ["k2"] and eff["already_on_target"] == ["k1"]
    append(b.decisions_path, make_decision(src, "merge", who="J", merge_into="T"))
    st = b.states()
    rows = case_rows(b, tgt, st["T"], b.merged(st)["T"])
    assert [(r["case_id"], r["from_card"]) for r in rows] == [("k1", ""), ("k2", "S")]


# ------------------------------------------------------------------ in-place edits (plan §2.3)
def test_edit_compares_with_current_text_and_can_go_back():
    card = make_card()
    d1 = make_decision(card, "edit", who="J", name="Deadline (duty)")
    s = card_states([card], [d1])[card.card_id]
    d2 = make_decision(card, "edit", who="J", name=card.name, definition=s.definition,
                       current_name=s.name, current_definition=s.definition)
    assert d2["edits"] == {"name": card.name}                                    # back to the drafted name
    with pytest.raises(DecisionError):
        make_decision(card, "edit", who="J", name=s.name, current_name=s.name, current_definition=s.definition)
    assert card_states([card], [d1, d2])[card.card_id].name == card.name


def test_duplicate_recheck_flags_only_near_duplicates(tmp_path):
    a = make_card(card_id="C-a", name="Entry into force of the act", definition="The date on which the act enters into force.")
    b = make_card(card_id="C-b", name="Penalties for infringements", definition="Member States lay down penalties.")
    c = make_card(card_id="C-c", name="Reporting duty", definition="A duty to report to the Commission each year.")
    bun = Bundle(folder=tmp_path, cards=[a, b, c], cases={})
    st = bun.states()
    assert duplicate_check(bun, st, "C-c", "Entry into force", "The date the act enters into force.")[0][0] == "C-a"
    assert duplicate_check(bun, st, "C-c", "Reporting duty", "A duty to report to the Commission each year.") == []


# ------------------------------------------------------------------ readable lines (plan §1)
RULE = {"action": "approve", "action_label": "continue_allowing_placing_on_the_market", "party": "Croatia",
        "asset": "BiocidalProduct", "action_object": "that placing on the market", "provision": "article",
        "constraints": [{"left_operand": "condition", "operator": "eq", "right_operand": "if dossiers were submitted", "unit": ""},
                        {"left_operand": "dateTime", "operator": "lteq", "right_operand": "2014-12-31", "unit": ""}]}


def test_rule_line_and_grouping_across_runs():
    line = rule_line(RULE, "permissions")
    assert line == ('Permission · Croatia · may "continue allowing placing on the market" (odrl:approve) · '
                    'object: that placing on the market · if: if dossiers were submitted; dateTime ≤ 2014-12-31')
    assert rule_line({**RULE, "provision": "annex", "constraints": []}, "duties").endswith("(annex)")
    rows = [{"run": "agentA2", "kind": "permissions", "how": "linked", "rule": RULE},
            {"run": "pipe15", "kind": "permissions", "how": "word overlap 93%", "rule": RULE},
            {"run": "agentP1", "kind": "duties", "how": "word overlap 52%", "rule": {**RULE, "party": "Spain"}}]
    out = extracted_lines(rows)
    assert len(out) == 2
    assert out[0]["runs"] == ["agent A2", "pipeline fix 1–5"] and out[0]["how"] == "linked by detector" and not out[0]["weak"]
    assert out[1]["weak"] and out[1]["how"] == "matched by word overlap 52%" and out[1]["line"].startswith("Duty · Spain · must")


def test_gold_line():
    g = {"gold_id": "32014D0459-002", "article": "Art. 1(2)", "rule_type": "permission", "assignee": "Croatia",
         "action": "continue allowing", "target": "biocidal products", "constraints": "if dossiers ...",
         "exception_of": "", "flags": "validity ; nested_condition"}
    assert gold_line(g) == ("Gold 32014D0459-002 (Art. 1(2)): permission · Croatia · continue allowing · "
                            "biocidal products · if: if dossiers ... · flags: validity, nested_condition")


# ------------------------------------------------------------------ live data (read only; skipped elsewhere)
live = pytest.mark.skipif(not (LIVE / "cards.json").exists(), reason="live T16 card folder not on this machine")


@live
def test_live_replay_keeps_catalog_and_gate_merges_rank_top2():
    from eurlex_ontology_generation.utils.vocabulary import RESOURCES_DIR
    snap = json.loads((RESOURCES_DIR / "eo_catalog.json").read_text(encoding="utf-8"))
    cat = load_catalog(LIVE)
    if len(read(LIVE / "decisions.jsonl")) == 12:                                # the log the snapshot was built from
        assert cat.version == snap["version"] == "d3e9c274b853" and cat.constructs == snap["constructs"]
    b = load_bundle(LIVE)
    st = b.states()
    suggested = [c for c in b.cards if c.gate.get("merge_suggestion")       # the gate's own, not the rework's
                 and c.gate.get("rework", {}).get("action") != "merge"]
    assert suggested                     # 4 at plan time; 2 of them were reworked into merges on 2026-12-07
    for c in suggested:
        ids = [r["card_id"] for r in merge_candidates(b, st, c.card_id)]
        assert ids.index(c.gate["merge_suggestion"]) < 2, c.card_id
    lines = [x for c in b.cards for r in case_rows(b, c) for x in r["lines"] + r["weak_lines"]]
    assert lines and all("{" not in x["line"] for x in lines)                   # no raw JSON left


# ------------------------------------------------------------------ the app end to end (AppTest)
def _folder(tmp_path) -> Path:
    tgt = make_card(card_id="S-validity", origin="seed", case_ids=["k1", "k2"], acts=[ACT], gate={"passed": True})
    src = make_card(card_id="C-validity-02", case_ids=["k3"], acts=[ACT], gate={"passed": True, "merge_suggestion": "S-validity"},
                    examples=[])
    (tmp_path / "cards.json").write_text(json.dumps([asdict(tgt), asdict(src)]), encoding="utf-8")
    write_cases([case("k1"), case("k2", "Member States may exempt vessels below 12 metres."),
                 case("k3", "This Regulation shall enter into force on the twentieth day.")], tmp_path / "cases.jsonl")
    (tmp_path / "rules.json").write_text(json.dumps({"k1": {"extracted": [{"run": "agentA2", "kind": "duties", "how": "linked",
                                                                          "rule_id": "r1", "rule": RULE}], "gold": []}}),
                                         encoding="utf-8")
    return tmp_path


def _app(folder):
    from streamlit.testing.v1 import AppTest
    os.environ["NONFIT_CARDS_DIR"] = str(folder)
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def _button(at, key):
    return next(b for b in at.button if b.key == key)


def test_app_accept_reject_approve_history(tmp_path):
    folder = _folder(tmp_path)
    at = _app(folder)
    assert sum(e.label.startswith("⚪ ") for e in at.expander) == 2                # one unreviewed expander per case
    assert any("Duty · Croatia · must" in m.value for m in at.markdown)         # readable line, not JSON
    _button(at, "acc-S-validity-k1").click().run()
    _button(at, "rej-S-validity-k2").click().run()
    assert not at.exception
    lines = read(folder / "decisions.jsonl")
    assert [(d["action"], d.get("case_id"), d.get("verdict")) for d in lines] == [("case", "k1", "accept"), ("case", "k2", "reject")]
    assert _button(at, "approve-S-validity").label == "Approve without rejected"
    assert any("Approve without the 1 rejected" in c.value for c in at.caption)
    _button(at, "approve-S-validity").click().run()
    last = read(folder / "decisions.jsonl")[-1]
    assert last["action"] == "approve_partial" and last["cases_out"] == ["k2"] and last["cases_in"] == ["k1"]
    at.sidebar.radio(key="view").set_value("decided").run()                     # approved: left the queue
    assert any(e.label.startswith("History (3)") for e in at.expander)


def test_app_default_view_hides_technical_details(tmp_path):
    at = _app(_folder(tmp_path))
    assert not any(m.value.startswith("**Mapping:") for m in at.markdown) and len(at.code) == 0
    next(t for t in at.toggle if t.key == "tech-S-validity").set_value(True).run()
    assert any(m.value.startswith("**Mapping:") for m in at.markdown) and len(at.code) >= 2   # shape + example


def test_app_edit_in_place_and_merge_screen(tmp_path):
    folder = _folder(tmp_path)
    at = _app(folder)
    assert not [b for b in at.button if b.key == "save-S-validity"]             # no Save until the text changes
    next(t for t in at.text_input if t.key == "name-S-validity-v1").set_value("Validity of the act").run()
    _button(at, "save-S-validity").click().run()
    d = read(folder / "decisions.jsonl")[-1]
    assert d["action"] == "edit" and d["edits"] == {"name": "Validity of the act"}
    at.sidebar.radio(key="screen").set_value("merge").run()
    assert not at.exception
    assert at.selectbox(key="merge_tgt_box").value == "S-validity"              # the gate's suggestion is preselected
    _button(at, "do_merge").click().run()
    assert read(folder / "decisions.jsonl")[-1]["action"] == "merge"
    b = load_bundle(folder)
    assert b.merged()["S-validity"] == [("k3", "C-validity-02")]


# ------------------------------------------------------------------ rung 1: quote in its article, reasons, impact
def test_article_context_finds_quotes_also_across_the_heading(tmp_path):
    from eurlex_ontology_generation.nonfit.context import article_context
    (tmp_path / f"{ACT}.txt").write_text(
        "Whereas:\n(1) Recital text.\nHAS ADOPTED THIS REGULATION:\nArticle 1\nOperators shall register their vessels "
        "by 31 December 2020.\nArticle 2\nThis Regulation shall enter into force on the twentieth day.\n", encoding="utf-8")
    c = article_context(tmp_path, ACT, "Operators shall  register their vessels")      # spacing differs
    assert c.heading == "Article 1" and c.match.startswith("Operators shall register") and c.after.startswith(" by 31")
    c = article_context(tmp_path, ACT, "Article 2 This Regulation shall enter into force")
    assert c is not None and c.match.startswith("Article 2")
    assert article_context(tmp_path, ACT, "words that are not in the act at all") is None
    assert article_context(tmp_path, "39999R9999", "Operators shall register their vessels") is None


def test_case_reason_codes_and_via():
    card = make_card(case_ids=["k1"])
    d = make_decision(card, "case", who="J", case_id="k1", verdict="reject")
    assert d["reason_code"] == "other" and d["via"] == "click"
    assert make_decision(card, "case", who="J", case_id="k1", verdict="accept")["reason_code"] == ""
    with pytest.raises(DecisionError):
        make_decision(card, "case", who="J", case_id="k1", verdict="reject", reason_code="nonsense")
    with pytest.raises(DecisionError):
        make_decision(card, "case", who="J", case_id="k1", verdict="accept", via="robot")


def test_impact_effect_lines():
    from eurlex_ontology_generation.nonfit.catalog import Catalog
    from eurlex_ontology_generation.nonfit.impact import effect
    impact = {"constructs": {"validity": {"statements": 17, "gold_rows_credited": 10}}}
    off = Catalog(approved=[], constructs=[], version="x")
    e = effect("C-validity-01", ["k1"], off, impact, {"k1": {"gold": [{"gold_id": "39999R0001-001"}]}})
    assert e["construct"] == "validity" and e["what"].startswith("switches on") and e["gold_rows"] == ["39999R0001-001"]
    assert "17 'validity' statements" in e["measured"]
    e = effect("C-new-99", ["39999R0001-002"], off, None, {})
    assert e["construct"] == "" and "no extraction change" in e["what"] and e["gold_rows"] == ["39999R0001-002"]


# ------------------------------------------------------------------ tiers: the agent's pre-judgement and its trust
def _agent(**cases):
    return {"approve": True, "sure": "high", "reason": "ok",
            "cases": [{"case_id": k, "fits": f, "sure": s, "reason": "r", "reason_code": "" if f else "fits_schema"}
                      for k, (f, s) in cases.items()]}


def test_tiers_and_trust_gate_what_the_agent_may_decide():
    from eurlex_ontology_generation.nonfit.review import card_tier, case_tier, trusted_tiers
    card = make_card(case_ids=["k1", "k2", "k3"], gate={"passed": True})
    agent = _agent(k1=(True, "high"), k2=(False, "high"), k3=(True, "medium"))
    assert [case_tier(c) for c in agent["cases"]] == ["sure_fit", "sure_misfit", "unsure"]
    assert card_tier(card, agent) == "needs_you" and card_tier(card, None) == "needs_you"
    assert card_tier(make_card(case_ids=["k1"], gate={"passed": True}), _agent(k1=(True, "high"))) == "agent_approve"
    s = card_states([card], [])[card.card_id]
    assert decision_summary(card, s, agent=agent)["cases_out"] == []                  # misfit tier not trusted
    trusted_summary = decision_summary(card, s, agent=agent, trusted={"sure_misfit"})
    assert trusted_summary["cases_out"] == ["k2"] and trusted_summary["agent_rejected"] == 1
    agr = {"tiers": {"sure_fit": {"agree": 24, "disagree": 1}, "sure_misfit": {"agree": 0, "disagree": 6},
                     "unsure": {"agree": 3, "disagree": 2}}, "cards": {"agree": 8, "disagree": 5}}
    assert trusted_tiers(agr) == {"sure_fit"}                                         # the live backtest's numbers
    agr["tiers"]["sure_fit"] = {"agree": 8, "disagree": 0}
    assert trusted_tiers(agr) == set()                                                # too few verdicts yet


def test_agreement_counts_only_real_verdicts(tmp_path):
    from eurlex_ontology_generation.nonfit.review import agreement
    from eurlex_ontology_generation.nonfit.triage import card_key
    card = make_card(case_ids=["k1", "k2", "k3"], gate={"passed": True})
    b = Bundle(folder=tmp_path, cards=[card], cases={})
    b.triage = {card.card_id: {"key": card_key(card, card.case_ids),
                               "verdict": _agent(k1=(True, "high"), k2=(False, "high"), k3=(True, "high"))}}
    append(b.decisions_path, make_decision(card, "case", who="J", case_id="k1", verdict="accept"))
    append(b.decisions_path, make_decision(card, "case", who="J", case_id="k3", verdict="accept", via="group"))
    append(b.decisions_path, make_decision(card, "approve_partial", who="J", cases_out=["k2"]))
    a = agreement(b)
    assert a["tiers"]["sure_fit"] == {"agree": 1, "disagree": 0}                      # k3 (group click) left out
    assert a["tiers"]["sure_misfit"] == {"agree": 1, "disagree": 0}                   # k2 excluded = agent right
    assert a["cards"]["agree"] == 1
    b.triage[card.card_id]["key"] = "stale"                                           # card changed: verdict void
    assert agreement(b)["tiers"]["sure_fit"] == {"agree": 0, "disagree": 0}


def test_triage_writes_verdicts_and_pays_once(tmp_path, monkeypatch):
    from eurlex_ontology_generation.nonfit import triage as T
    from eurlex_ontology_generation.utils import llm_client
    folder = _folder(tmp_path)
    calls = []

    def fake(backend, model, system, prompt, temperature, **kw):
        calls.append(prompt)
        ids = [line.split("]")[0][1:] for line in prompt.splitlines() if line.startswith("[")]
        body = {"approve": True, "sure": "high", "reason": "fine",
                "cases": [{"case_id": i, "fits": True, "sure": "high", "reason": "r", "reason_code": ""} for i in ids]}
        return llm_client.LLMResult(json.dumps(body), "stop", 1000, 100)

    monkeypatch.setattr(llm_client, "llm_chat", fake)
    monkeypatch.setenv("LLM_USAGE_LOG", str(tmp_path / "usage.jsonl"))
    assert T.main([str(folder), "--source", str(tmp_path)]) == 0
    assert len(calls) == 2 and "CARD S-validity" in calls[0] and "Cards already approved" in calls[0]
    b = load_bundle(folder)
    assert b.agent(b.card("S-validity"))["cases"][0]["case_id"] == "k1"
    T.main([str(folder), "--source", str(tmp_path)])
    assert len(calls) == 2                                                            # cached: no second payment


def test_app_with_agent_verdicts_and_stats_screen(tmp_path):
    from eurlex_ontology_generation.nonfit.triage import card_key
    folder = _folder(tmp_path)
    b = load_bundle(folder)
    tgt = b.card("S-validity")
    line = {"key": card_key(tgt, tgt.case_ids), "card_id": "S-validity", "error": "",
            "verdict": _agent(k1=(True, "high"), k2=(False, "medium"))}
    (folder / "triage.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")
    at = _app(folder)
    assert any(m.value.startswith("🤖 **Agent: does not fit** (not sure)") for m in at.markdown)
    assert any(m.value.startswith("**If you approve:**") for m in at.markdown)
    assert not any(e.label.startswith("✅ The agent is sure") for e in at.expander)    # not trusted: still asked
    at.sidebar.radio(key="screen").set_value("stats").run()
    assert not at.exception and any(m.value.startswith("**Can the agent be trusted?**") for m in at.markdown)


# ------------------------------------------------------------------ rung 2: sample checks and the rework loop
def test_error_bound_values():
    from eurlex_ontology_generation.nonfit.review import error_bound
    assert round(error_bound(20, 0), 3) == 0.139 and round(error_bound(45, 0), 3) == 0.064
    assert 0.39 < error_bound(10, 1) < 0.40                       # Clopper-Pearson, one error in 10
    assert error_bound(0, 0) == 1.0 and error_bound(5, 5) == 1.0


def test_sample_pool_draw_and_result(tmp_path):
    from eurlex_ontology_generation.nonfit.review import draw_sample, sample_pool, sample_result
    from eurlex_ontology_generation.nonfit.triage import card_key
    a = make_card(card_id="C-a", case_ids=["k1", "k2", "k3"], gate={"passed": True})
    b_ = make_card(card_id="C-b", case_ids=["k4"], gate={"passed": True})
    b = Bundle(folder=tmp_path, cards=[a, b_], cases={})
    b.triage = {"C-a": {"key": card_key(a, a.case_ids), "verdict": _agent(k1=(False, "high"), k2=(False, "high"),
                                                                           k3=(True, "high"))},
                "C-b": {"key": card_key(b_, b_.case_ids), "verdict": _agent(k4=(False, "high"))}}
    append(b.decisions_path, make_decision(b_, "approve", who="J"))
    assert sample_pool(b, "sure_misfit") == [("C-a", "k1"), ("C-a", "k2"), ("C-b", "k4")]
    assert sample_pool(b, "sure_misfit", open_only=True) == [("C-a", "k1"), ("C-a", "k2")]
    s = draw_sample(sample_pool(b, "sure_misfit"), 2, seed=7)
    assert s == draw_sample(sample_pool(b, "sure_misfit"), 2, seed=7) and len(s) == 2      # reproducible
    append(b.decisions_path, make_decision(a, "case", who="J", case_id="k1", verdict="reject", via="sample"))
    append(b.decisions_path, make_decision(b_, "case", who="J", case_id="k4", verdict="accept", via="sample"))
    r = sample_result(b, [("C-a", "k1"), ("C-b", "k4")])
    assert (r["checked"], r["wrong"]) == (2, 1) and r["bound"] > 0.9
    assert ("C-a", "k1") not in sample_pool(b, "sure_misfit")                              # judged: out of the pool


def test_app_check_screen_writes_sample_verdicts(tmp_path):
    from eurlex_ontology_generation.nonfit.triage import card_key
    folder = _folder(tmp_path)
    b = load_bundle(folder)
    tgt = b.card("S-validity")
    line = {"key": card_key(tgt, tgt.case_ids), "card_id": "S-validity", "error": "",
            "verdict": _agent(k1=(False, "high"), k2=(True, "high"))}
    (folder / "triage.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")
    at = _app(folder)
    at.sidebar.radio(key="screen").set_value("check").run()
    _button(at, "chk_draw").click().run()
    assert not at.exception and (folder / "samples.jsonl").exists()
    _button(at, "chk-ok-k1").click().run()
    d = read(folder / "decisions.jsonl")[-1]
    assert (d["case_id"], d["verdict"], d["via"], d["reason_code"]) == ("k1", "reject", "sample", "fits_schema")
    assert any("1 checked, 0 where the agent was wrong" in m.value for m in at.markdown)


def test_rework_merges_or_redrafts_and_logs_every_paid_call(tmp_path, monkeypatch):
    from eurlex_ontology_generation.nonfit import gate as G
    from eurlex_ontology_generation.nonfit import rework as R
    from eurlex_ontology_generation.nonfit.cards import read_cards, write_cards
    from eurlex_ontology_generation.nonfit.cluster import Cluster, write_clusters
    from eurlex_ontology_generation.utils import llm_client
    seed = make_card(card_id="S-validity", origin="seed", case_ids=["k1"], gate={"passed": True})
    f1 = make_card(card_id="C-validity-02", case_ids=["k2"], cluster_id="validity-02", gate={"passed": False, "reasons": ["shacl: x"]})
    f2 = make_card(card_id="C-validity-03", case_ids=["k3"], cluster_id="validity-03", gate={"passed": False, "reasons": ["terms: y"]})
    write_cards([seed, f1, f2], tmp_path / "cards.json")
    write_cases([case("k1"), case("k2"), case("k3")], tmp_path / "cases.jsonl")
    write_clusters([Cluster("validity-02", "validity", ["k2"], [ACT]), Cluster("validity-03", "validity", ["k3"], [ACT])],
                   tmp_path / "clusters.json")
    append(tmp_path / "decisions.jsonl", make_decision(seed, "approve", who="J"))
    draft = {"name": "Deadline", "definition": "A date.", "mapping": {"decision": "reuse", "terms": ["odrl:dateTime"],
             "relation": "", "reason": "r"}, "tbox_ttl": "", "shape_ttl": "", "examples": [], "misfits": []}

    def fake(backend, model, system, prompt, temperature, **kw):
        body = ({"action": "merge", "merge_into": "S-validity", "reason": "instance of S-validity", "draft": None}
                if "validity-02" in prompt else {"action": "redraft", "merge_into": "", "reason": "fixed", "draft": draft})
        return llm_client.LLMResult(json.dumps(body), "stop", 1000, 100)

    monkeypatch.setattr(llm_client, "llm_chat", fake)
    monkeypatch.setattr(G, "run_gate", lambda card, ctx, earlier: {"passed": True, "checks": {}, "reasons": [],
                                                                    "merge_suggestion": ""})
    monkeypatch.setenv("LLM_USAGE_LOG", str(tmp_path / "usage.jsonl"))
    assert R.main([str(tmp_path), "--no-reasoner", "--cdm-props", str(tmp_path / "none.csv")]) == 0
    cards = {c.card_id: c for c in read_cards(tmp_path / "cards.json")}
    assert cards["C-validity-02"].gate["merge_suggestion"] == "S-validity" and not cards["C-validity-02"].gate["passed"]
    assert cards["C-validity-03"].gate["passed"] and cards["C-validity-03"].name == "Deadline"
    assert cards["C-validity-03"].gate["rework"]["previous_reasons"] == ["terms: y"]
    assert (tmp_path / "cards.before-t21-rework.json").exists()
    log = [json.loads(x) for x in (tmp_path / "rework_llm.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [x["outcome"] for x in log] == ["merge", "redraft"]
