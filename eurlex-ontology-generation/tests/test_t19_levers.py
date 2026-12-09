"""T19 levers adapted from NVIDIA auto-ontology: 3.1b verify pass, 3.2 actor resolution, 3.3 relation linking.
All passes are off by default and report-only unless asked. (3.1a rule quotes was retired 2026-12-07 in favour
of PR #6's `evidence` field.)"""
import json
import sys
from pathlib import Path

from eurlex_ontology_generation.utils.ontology_normalize import normalize_chunk_ontology
from eurlex_ontology_generation.utils.ontology_schema import build_ontology_model

sys.path.insert(0, str(Path(__file__).parent))
from test_agent_extraction import onto  # noqa: E402

GOOD_QUOTE = "Member States shall notify the Commission of the measures"


# ------------------------------------------------------------------ 3.1a retired: `evidence` is the rule's quote
def test_rule_quote_retired_evidence_is_the_verbatim_field():
    rule_model = build_ontology_model().model_fields["rights_model"].annotation.model_fields["duties"].annotation.__args__[0]
    assert "quote" not in rule_model.model_fields and "evidence" in rule_model.model_fields
    o = onto()
    o["rights_model"]["duties"][0]["quote"] = GOOD_QUOTE           # a stray quote from an old prompt is dropped
    o["rights_model"]["duties"][0]["evidence"] = GOOD_QUOTE
    out, _ = normalize_chunk_ontology(o)
    assert "quote" not in out["rights_model"]["duties"][0]
    assert out["rights_model"]["duties"][0]["evidence"] == GOOD_QUOTE


# ------------------------------------------------------------------ post-passes: shared run I/O
import pandas as pd  # noqa: E402

from eurlex_ontology_generation.postpass import actors as A  # noqa: E402
from eurlex_ontology_generation.postpass import relations as L  # noqa: E402
from eurlex_ontology_generation.postpass import verify_rules as V  # noqa: E402
from eurlex_ontology_generation.postpass.common import Chunk, JsonCache, iter_rules, load_run, write_derived  # noqa: E402
from eurlex_ontology_generation.utils.llm_client import LLMResult  # noqa: E402

CELEX = "32099L0001"
TEXT3 = ("Article 2 Notification 1. Member States shall notify the Commission of the measures by 31 December 2019. "
         "Article 3 Derogation 1. By way of derogation from Article 2(1), Member States may postpone the notification "
         "until 2021.")


def _onto(rules_by_kind):
    o = onto()
    o["rights_model"] = {"permissions": [], "prohibitions": [], "duties": [], **rules_by_kind}
    return o


def _rule(label, party="MemberState", obj="", action="notify"):
    return {"action": action, "action_label": label, "party": party, "asset": "Measure", "action_object": obj,
            "provision": "article", "constraints": []}


def _make_run(tmp_path, ontos: dict, texts: dict) -> Path:
    run = tmp_path / "base"
    for d in ("ontology_candidates", "ontology_revisions", "ontology_reviews"):
        (run / "data" / "04_feature" / d).mkdir(parents=True)
    ids = list(ontos)
    pd.DataFrame({"batch_id": 0, "chunk_id": ids, "CELEX": CELEX, "ontology": [json.dumps(ontos[i]) for i in ids]}) \
        .to_csv(run / "data/04_feature/ontology_candidates/part_000.csv", index=False)
    pd.DataFrame({"batch_id": 0, "chunk_id": ids, "CELEX": CELEX, "ontology": "", "text": [texts[i] for i in ids],
                  "revision_status": "skipped_not_required"}) \
        .to_csv(run / "data/04_feature/ontology_revisions/part_000.csv", index=False)
    pd.DataFrame({"batch_id": 0, "chunk_id": ids, "CELEX": CELEX, "text": [texts[i] for i in ids]}) \
        .to_csv(run / "data/04_feature/ontology_reviews/part_000.csv", index=False)
    return run


def test_load_and_write_derived_round_trip(tmp_path):
    base = _make_run(tmp_path, {f"{CELEX}_1": _onto({"duties": [_rule("notify_measures")]})}, {f"{CELEX}_1": TEXT3})
    chunks = load_run(base)
    assert [c.source for c in chunks] == ["candidate"] and chunks[0].text == TEXT3
    new = {f"{CELEX}_1": _onto({"permissions": [_rule("postpone_notification")]})}
    out = write_derived(base, tmp_path / "derived", new, {"pass": "test"})
    again = load_run(out)
    assert again[0].source == "revision"
    assert [r["action_label"] for _, _, _, r in iter_rules(again[0].ontology)] == ["postpone_notification"]
    assert load_run(base)[0].ontology["rights_model"]["duties"]       # the base is untouched


# ------------------------------------------------------------------ 3.1b verify
def test_verify_buckets_apply_and_omits(tmp_path, monkeypatch):
    chunk = Chunk(f"{CELEX}_1", CELEX, TEXT3,
                  _onto({"permissions": [_rule("postpone_notification", action="postpone")],
                         "duties": [_rule("notify_measures"), _rule("publish_report", action="publish")]}), "candidate")
    answer = {"verdicts": [
        {"number": 1, "verdict": "supported", "slots": dict.fromkeys(V.SLOTS, "supported"), "omits": "until 2021"},
        {"number": 2, "verdict": "supported", "slots": dict.fromkeys(V.SLOTS, "supported"), "omits": ""},
        {"number": 3, "verdict": "unsupported", "slots": dict.fromkeys(V.SLOTS, "unsupported"), "omits": ""}]}
    calls = []

    def fake(*args, **kw):
        calls.append(args)
        return LLMResult(json.dumps(answer), "stop", 10, 10)
    monkeypatch.setattr(V, "llm_chat", fake)
    cache = JsonCache(tmp_path / "cache.jsonl")
    checks = V.verify_run([chunk], {}, "m", cache)
    assert [c.verdict for c in checks] == ["supported", "supported", "unsupported"]
    assert [c.rid for c in checks] == [f"{CELEX}_1#0", f"{CELEX}_1#1", f"{CELEX}_1#2"]
    V.verify_run([chunk], {}, "m", JsonCache(tmp_path / "cache.jsonl"))        # served from the cache file
    assert len(calls) == 1
    dropped = V.apply([chunk], checks)[chunk.chunk_id]
    assert [r["action_label"] for _, _, _, r in iter_rules(dropped)] == ["postpone_notification", "notify_measures"]
    om = V.apply_omits([chunk], checks)[chunk.chunk_id]
    assert om["rights_model"]["permissions"][0]["constraints"][-1]["right_operand"] == "until 2021"
    assert chunk.ontology["rights_model"]["permissions"][0]["constraints"] == []   # input not mutated


def test_repair_structures_omits_with_guards_and_keeps_rule_ids(tmp_path, monkeypatch):
    from eurlex_ontology_generation.postpass import repair_rules as R
    cid = f"{CELEX}_1"
    chunk = Chunk(cid, CELEX, TEXT3,
                  _onto({"permissions": [_rule("postpone_notification", action="postpone", obj="the notification")],
                         "duties": [_rule("notify_measures", obj="the measures"),
                                    _rule("publish_report", action="publish")]}), "candidate")
    checks = [  # rule 0 and 1 flagged; rule 2 is unsupported, so its finding is ignored (as in OM)
        {"rid": f"{cid}#0", "chunk_id": cid, "kind": "permissions", "index": "0", "verdict": "supported",
         "omits": "until 2021 ; by way of derogation from Article 2(1)"},
        {"rid": f"{cid}#1", "chunk_id": cid, "kind": "duties", "index": "0", "verdict": "supported",
         "omits": "by 31 December 2019"},
        {"rid": f"{cid}#2", "chunk_id": cid, "kind": "duties", "index": "1", "verdict": "unsupported",
         "omits": "something"}]
    answer = {"patches": [
        {"number": 1, "add_constraints": [
            {"left_operand": "dateTime", "operator": "lteq", "right_operand": "2021", "unit": ""},
            {"left_operand": "legalBasis", "operator": "eq", "right_operand": "Article 2(1)", "unit": ""}],
         "action_object": "the notification of secret budgets", "note": ""},          # stray words: refused
        {"number": 2, "add_constraints": [
            {"left_operand": "dateTime", "operator": "lteq", "right_operand": "31 December 2019", "unit": ""},
            {"left_operand": "dateTime", "operator": "lteq", "right_operand": "31 December 2019", "unit": ""}],
         "action_object": "the notification of the measures", "note": ""},
        {"number": 3, "add_constraints": [
            {"left_operand": "condition", "operator": "eq", "right_operand": "x", "unit": ""}]}]}
    prompts = []

    def fake(backend, model, system, prompt, *a, **kw):
        prompts.append(prompt)
        assert "dateTime" in system and "legalBasis" in system
        return LLMResult(json.dumps(answer), "stop", 10, 10)
    monkeypatch.setattr(R, "llm_chat", fake)
    new, reps = R.repair_run([chunk], checks, {}, "m", JsonCache(tmp_path / "cache.jsonl"))
    assert len(prompts) == 1 and "FINDING: until 2021" in prompts[0] and "FINDING: something" not in prompts[0]
    by = {r.rid: r for r in reps}
    assert set(by) == {f"{cid}#0", f"{cid}#1"}
    o = new[cid]
    perm, duty = o["rights_model"]["permissions"][0], o["rights_model"]["duties"][0]
    assert [c["left_operand"] for c in perm["constraints"]] == ["dateTime", "legalBasis"]
    assert perm["action_object"] == "the notification" and by[f"{cid}#0"].rejected[0]["why"].startswith("words")
    assert [c["right_operand"] for c in duty["constraints"]] == ["2019-12-31"]   # duplicate dropped, date parsed
    assert duty["action_object"] == "the notification of the measures"
    assert o["rights_model"]["duties"][1]["constraints"] == []                   # unsupported rule untouched
    assert [r["action_label"] for _, _, _, r in iter_rules(o)] == \
        [r["action_label"] for _, _, _, r in iter_rules(chunk.ontology)]         # same rules, same order: ids hold
    assert chunk.ontology["rights_model"]["duties"][0]["constraints"] == []      # input not mutated
    R.repair_run([chunk], checks, {}, "m", JsonCache(tmp_path / "cache.jsonl"))  # served from the cache
    assert len(prompts) == 1


# ------------------------------------------------------------------ 3.2 actors
def test_actor_list_renames_variants_and_asks_only_for_suspects(tmp_path, monkeypatch):
    o = _onto({"duties": [_rule("notify_measures", party="Member_State"), _rule("x_report", party="ConsentTool"),
                          _rule("y_report", party="MemberState")]})
    o["classes"] = [{"name": "MemberState", "type": "Party", "is_a": "Country", "kind": "class", "description": ""},
                    {"name": "EuropeanCommission", "type": "Party", "is_a": "Organization", "kind": "individual",
                     "description": ""},
                    {"name": "ConsentTool", "type": "Asset", "is_a": "System", "kind": "class", "description": ""}]
    chunk = Chunk(f"{CELEX}_1", CELEX, TEXT3, o, "candidate")
    seen = []

    def fake(backend, model, system, prompt, *a, **kw):
        seen.append(prompt)
        return LLMResult(json.dumps({"choices": [{"number": 1, "party": "EuropeanCommission", "reason": "r"}]}),
                         "stop", 1, 1)
    monkeypatch.setattr(A, "llm_chat", fake)
    changes = A.resolve_run([chunk], {}, "m", JsonCache(tmp_path / "c.jsonl"))
    by = {c.old: c for c in changes}
    assert by["Member_State"].new == "MemberState" and by["Member_State"].step == "rename"
    assert by["ConsentTool"].new == "EuropeanCommission" and by["ConsentTool"].step == "choose"
    assert "MemberState" not in by                                  # already the label: untouched
    assert len(seen) == 1 and "ConsentTool" in seen[0] and "Member_State" not in seen[0]
    assert A.is_generic("Party") and A.is_generic("") and not A.is_generic("CompetentAuthority")


# ------------------------------------------------------------------ 3.3 relations
def test_relations_locate_derive_adjudicate_and_metric(tmp_path, monkeypatch):
    o = _onto({"permissions": [_rule("postpone_notification", action="postpone", obj="the notification")],
               "duties": [_rule("notify_measures", obj="the measures")]})
    chunk = Chunk(f"{CELEX}_1", CELEX, TEXT3, o, "candidate")
    loc = {x.rule["action_label"]: x for x in L.locate_act([chunk])}
    assert (loc["notify_measures"].article, loc["notify_measures"].paragraph) == ("2", "1")
    assert loc["postpone_notification"].article == "3" and loc["postpone_notification"].marker
    assert L.references(loc["postpone_notification"].sentence, "3")[0] == [("2", "1")]
    assert L.references("as laid down in Article 5 of Regulation (EU) No 1/2000", "3")[0] == []
    rep = L.link_run([chunk], None, "m", None, use_llm=False)            # one cited rule: derived, no LLM
    assert [(lk.source, lk.target, lk.how) for lk in rep.links] == [(f"{CELEX}_1#0", f"{CELEX}_1#1", "derive")]
    judged = pd.DataFrame({"rid": [f"{CELEX}_1#0", f"{CELEX}_1#1"], "j_gold_id": ["G-2", "G-1"]})
    gold = pd.DataFrame({"gold_id": ["G-1", "G-2"], "exception_of": ["", "G-1"]})
    m = L.link_metric(rep.links, judged, gold)
    assert m["recall_all"] == "1/1" and m["precision_on_gold"] == "1/1"
    assert L.shacl_check(rep)["conforms_without_violations"]


def test_relations_audit_drops_self_and_reverse_links():
    x = L.Located("a#0", "a", CELEX, "permissions", {}, "x shall not apply", "1", "", "shall not apply")
    y = L.Located("a#1", "a", CELEX, "duties", {}, "y shall", "1", "", "")
    rep = L.Report(located=[x, y], links=[L.Link("a#0", "a#0", "overrides", "adjudicate"),
                                          L.Link("a#0", "a#1", "overrides", "adjudicate"),
                                          L.Link("a#1", "a#0", "overrides", "adjudicate")])
    L.audit(rep)
    assert [(lk.source, lk.target) for lk in rep.links] == [("a#0", "a#1")] and len(rep.dropped) == 2
