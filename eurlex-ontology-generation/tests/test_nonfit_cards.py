"""Tests for T16 P2/P3: cases, clusters, terms, cards, gate, decisions and the review queue. No network."""
import json

import pytest
from rdflib import Graph

from eurlex_ontology_generation.nonfit import cards as C
from eurlex_ontology_generation.nonfit.cases import ActTexts, build_cases, classify, merge, read_cases, write_cases
from eurlex_ontology_generation.nonfit.cluster import cluster_cases
from eurlex_ontology_generation.nonfit.decisions import DecisionError, append, card_states, make_decision, read
from eurlex_ontology_generation.nonfit.gate import GateContext, gate_all, run_gate
from eurlex_ontology_generation.nonfit.record import NonFitRecord, write_jsonl
from eurlex_ontology_generation.nonfit.review import Bundle, case_rows, eurlex_link, queue
from eurlex_ontology_generation.nonfit.terms import TermRegistry

ACT = "39999R0001"
TEXT = """Whereas:
(1) Member States should be able to derogate where needed.
HAS ADOPTED THIS REGULATION:
Article 1
Operators shall register their vessels by 31 December 2020.
Article 2
By way of derogation from Article 1, Member States may exempt vessels below 12 metres.
Article 3
Regulation (EU) No 1234/2010 is amended as follows:
Article 4
This Regulation shall enter into force on the twentieth day following that of its publication.
This Regulation shall be binding in its entirety and directly applicable in all Member States.
ANNEX
List of vessels Code Description 0001 Trawler
"""


def rec(quote, category="validity", detector="text_cue", run="r1", why="", **kw):
    return NonFitRecord(run=run, CELEX=kw.pop("celex", ACT), chunk_id=f"{ACT}_0", category=category, detector=detector,
                        quote=quote, anchored=True, why=why, **kw)


@pytest.fixture
def source(tmp_path):
    d = tmp_path / "source"
    d.mkdir()
    (d / f"{ACT}.txt").write_text(TEXT, encoding="utf-8")
    return d


def records():
    return [
        rec("Operators shall register their vessels by 31 December 2020."),
        rec("Operators shall register their vessels by 31 December 2020.", run="r2", detector="condition_cue",
            linked_rule_ids=[f"{ACT}_0#duties#0"]),
        rec("By way of derogation from Article 1, Member States may exempt vessels below 12 metres.", "exception"),
        rec("Member States may exempt vessels below 12 metres", "other", detector="report_nonfit",
            why="Exemption that lifts the duty of Article 1."),
        rec("Regulation (EU) No 1234/2010 is amended as follows:", "amendment"),
        rec("This Regulation shall enter into force on the twentieth day following that of its publication."),
        rec("This Regulation shall be binding in its entirety and directly applicable in all Member States.", "other",
            detector="report_nonfit", why="Boilerplate, not a normative rule."),
        rec("(1) Member States should be able to derogate where needed.", "exception"),
        rec("List of vessels Code Description 0001 Trawler", "other", detector="action_other"),
        rec("Operators shall register their vessels.", celex="38888R0002"),
    ]


# ------------------------------------------------------------------ cases
def test_merge_dedupes_by_act_and_quote_and_containment():
    cases = merge(records())
    by_q = {c.quote: c for c in cases}
    reg = by_q["Operators shall register their vessels by 31 December 2020."]
    assert reg.runs == ["r1", "r2"] and reg.linked_rules == [f"r2|{ACT}_0#duties#0"]
    der = by_q["By way of derogation from Article 1, Member States may exempt vessels below 12 metres."]
    assert len(der.record_ids) == 2                      # the shorter report_nonfit quote joined it
    assert der.category == "other"                        # the model's vote wins over the template detector
    assert der.whys == ["Exemption that lifts the duty of Article 1."]
    assert der.cue == "by way of derogation" or der.category == "other"
    assert len({c.case_id for c in cases}) == len(cases)


def test_classify_leaves_out_non_normative_and_unknown_acts(source):
    cases = classify(merge(records()), ActTexts(source))
    def why(start):
        return next(c.excluded for c in cases if c.quote.startswith(start))
    assert why("(1) Member States should").startswith("recital")
    assert why("This Regulation shall be binding").startswith("boilerplate")
    assert why("List of vessels").startswith("annex")
    assert "no official text" in next(c.excluded for c in cases if c.CELEX == "38888R0002")
    kept = [c for c in cases if not c.excluded]
    assert all(c.verified and c.position == "enacting" for c in kept)
    assert {c.category for c in kept} >= {"validity", "amendment"}


def test_cases_roundtrip(tmp_path, source):
    log = tmp_path / "log.jsonl"
    write_jsonl(records(), log)
    cases = build_cases([str(log)], source)
    write_cases(cases, tmp_path / "cases.jsonl")
    assert [c.case_id for c in read_cases(tmp_path / "cases.jsonl")] == [c.case_id for c in cases]


def test_cluster_support_counts_acts():
    recs = [rec(f"Act {i} shall enter into force on the day following its publication.", celex=f"3999{i}R0001")
            for i in range(3)]
    recs.append(rec("Regulation (EU) No 1/2010 is amended as follows:", "amendment"))
    clusters = cluster_cases(merge(recs), threshold=0.1)
    top = clusters[0]
    assert top.category == "validity" and top.support_acts == 3 and top.support_cases == 3
    assert top.cluster_id == "validity-01" and top.cues == {"shall enter into force": 3}


# ------------------------------------------------------------------ terms
@pytest.fixture(scope="module")
def schema():
    from eurlex_ontology_generation.ontology_build.schema import schema_graph
    return schema_graph()


def test_terms_registry_refuses_invented_names(schema):
    reg = TermRegistry.load(schema)
    odrl = "http://www.w3.org/ns/odrl/2/"
    assert reg.check(odrl + "repeal") and reg.check(odrl + "exception")
    assert reg.check(odrl + "LogicalConstraint") is None and reg.check(odrl + "or") is None
    assert reg.check(odrl + "dateTime") is None
    assert reg.check(C.EO + "overrides") is None
    assert reg.check(C.EO + "madeUp") and reg.check(C.EO + "madeUp", {"madeUp"}) is None
    assert reg.check("http://docs.oasis-open.org/legalruleml/ns/v1.0/metamodel#Override") is None
    assert reg.check("http://docs.oasis-open.org/legalruleml/ns/v1.0/metamodel#Exceptionality")


# ------------------------------------------------------------------ gate
GOOD_EXAMPLE = """<https://w3id.org/eurlex-odrl/policy/act/39999R0001> a odrl:Set ;
  odrl:uid <https://w3id.org/eurlex-odrl/policy/act/39999R0001> ;
  odrl:obligation <https://w3id.org/eurlex-odrl/policy/rule/39999R0001-a> .
<https://w3id.org/eurlex-odrl/policy/rule/39999R0001-a> a odrl:Duty ;
  odrl:action act:register ; odrl:assignee ent:Operator ;
  odrl:constraint [ a odrl:Constraint ; odrl:leftOperand odrl:dateTime ; odrl:operator odrl:lteq ;
                    odrl:rightOperand "2020-12-31"^^xsd:date ] ;
  eo:quote "Operators shall register their vessels by 31 December 2020." ."""
GOOD_SHAPE = """eosh:DeadlineShape a sh:NodeShape ; sh:targetClass odrl:Duty ;
  sh:property [ sh:path odrl:constraint ; sh:minCount 1 ; sh:message "A deadline duty has a constraint." ] ."""


def make_card(**kw):
    base = dict(card_id="C-validity-01", origin="llm", category="validity", name="Deadline for a duty",
                definition="A date by which a duty must be done.",
                mapping={"decision": "reuse", "terms": ["odrl:dateTime", "odrl:lteq"], "relation": "", "reason": "ODRL has it."},
                shape_ttl=GOOD_SHAPE, examples=[{"case_id": "k1", "turtle": GOOD_EXAMPLE, "note": ""}],
                case_ids=["k1"], acts=[ACT])
    base.update(kw)
    return C.Card(**base)


@pytest.fixture
def ctx(schema, source):
    from eurlex_ontology_generation.nonfit.cases import Case
    from eurlex_ontology_generation.utils.rdf_validate import load_shapes
    from eurlex_ontology_generation.ontology_build.schema import EXTENSION_SHAPES_PATH
    cases = {"k1": Case(case_id="k1", CELEX=ACT, quote="Operators shall register their vessels by 31 December 2020.",
                        category="validity")}
    return GateContext(schema=schema, project_shapes=load_shapes(), extension_shapes=Graph().parse(EXTENSION_SHAPES_PATH),
                       registry=TermRegistry.load(schema), texts=ActTexts(source), cases=cases, reasoner=False)


def test_gate_passes_a_good_reuse_card(ctx):
    g = run_gate(make_card(), ctx, [])
    assert g["passed"], g["reasons"]
    assert g["checks"]["hermit"]["ok"] is None          # reasoner off in tests (needs Java)


def test_gate_catches_each_fault(ctx):
    bad_ttl = run_gate(make_card(examples=[{"case_id": "k1", "turtle": "<x> <y> ."}]), ctx, [])
    assert bad_ttl["checks"]["parse"]["ok"] is False
    bad_term = run_gate(make_card(mapping={"decision": "reuse", "terms": ["odrl:repeal"], "reason": "x"}), ctx, [])
    assert "odrl:repeal is not an ODRL 2.2 term" in bad_term["checks"]["terms"]["detail"]
    fake_quote = run_gate(make_card(examples=[{"case_id": "k1", "turtle": GOOD_EXAMPLE.replace(
        "Operators shall register", "Operators must always register")}]), ctx, [])
    assert fake_quote["checks"]["quotes"]["ok"] is False
    foreign_case = run_gate(make_card(examples=[{"case_id": "zz", "turtle": GOOD_EXAMPLE}]), ctx, [])
    assert "not a case of this card" in foreign_case["checks"]["quotes"]["detail"]
    vacuous = run_gate(make_card(shape_ttl=GOOD_SHAPE.replace("odrl:Duty", "odrl:Permission")), ctx, [])
    assert "targets none" in vacuous["checks"]["shacl"]["detail"]
    violating = run_gate(make_card(shape_ttl=GOOD_SHAPE.replace("sh:minCount 1", "sh:minCount 2")), ctx, [])
    assert violating["checks"]["shacl"]["ok"] is False
    reuse_but_new = run_gate(make_card(tbox_ttl='eo:Deadline a owl:Class ; rdfs:label "deadline" .'), ctx, [])
    assert "says reuse but declares new" in reuse_but_new["checks"]["terms"]["detail"]


def test_gate_flags_near_duplicate_new_terms(ctx):
    tbox = 'eo:Deadline a owl:Class ; rdfs:label "deadline" ; skos:definition "x" .'
    m = {"decision": "new", "terms": ["eo:Deadline"], "reason": "no ODRL term"}
    first = make_card(card_id="C-a", tbox_ttl=tbox, mapping=m)
    second = make_card(card_id="C-b", tbox_ttl=tbox, mapping=m)
    gate_all([first, second], ctx)
    assert first.gate["passed"], first.gate["reasons"]
    assert not second.gate["passed"] and "C-a" in second.gate["checks"]["duplicate"]["detail"]


def test_seed_cards_come_from_eo_extension(schema, ctx):
    from eurlex_ontology_generation.ontology_build.schema import EXTENSION_PATH, EXTENSION_SHAPES_PATH
    seeds = C.seed_cards(Graph().parse(EXTENSION_PATH), Graph().parse(EXTENSION_SHAPES_PATH), None)
    ids = {s.card_id for s in seeds}
    assert {"S-exception-override", "S-validity", "S-amendment", "S-derogation", "S-logical-constraint"} == ids
    val = next(s for s in seeds if s.card_id == "S-validity")
    assert "eo:ValidityStatement" in val.tbox_ttl and "ValidityStatementShape" in val.shape_ttl
    g = run_gate(val, ctx, [])
    assert g["checks"]["parse"]["ok"] and g["checks"]["terms"]["ok"], g["reasons"]
    assert not g["passed"] and "targets none" in g["checks"]["shacl"]["detail"]   # no gold graph -> no examples
    assert "nested-pending" in next(s for s in seeds if s.card_id == "S-logical-constraint").tags


# ------------------------------------------------------------------ LLM draft (fake model)
def test_draft_card_parses_and_reports_failures(monkeypatch):
    from eurlex_ontology_generation.nonfit.cluster import Cluster
    from eurlex_ontology_generation.utils import llm_client
    k = Cluster(cluster_id="validity-01", category="validity", case_ids=["k1"], acts=[ACT])
    cases = {"k1": merge([rec("Operators shall register their vessels by 31 December 2020.")])[0]}
    cases["k1"].case_id = "k1"
    good = {"name": "Deadline", "definition": "d", "mapping": {"decision": "reuse", "terms": ["odrl:dateTime"],
            "relation": "", "reason": "r"}, "tbox_ttl": "", "shape_ttl": GOOD_SHAPE,
            "examples": [{"case_id": "k1", "turtle": GOOD_EXAMPLE, "note": ""}], "misfits": []}
    seen = {}

    def fake(backend, model, system, user, temp, **kw):
        seen["prompt"] = user
        return llm_client.LLMResult(content="```json\n" + json.dumps(good) + "\n```", done_reason="stop",
                                    prompt_tokens=100, output_tokens=50)
    monkeypatch.setattr(llm_client, "llm_chat", fake)
    card, usage = C.draft_card(k, cases, {}, "m", "eo:x - y", ["dateTime"], ["Override"])
    assert card and card.card_id == "C-validity-01" and card.tags == ["reuse"] and usage["output_tokens"] == 50
    assert "k1 | 39999R0001" in seen["prompt"] and "odrl:" in seen["prompt"]
    monkeypatch.setattr(llm_client, "llm_chat", lambda *a, **kw: llm_client.LLMResult("not json", "stop", 1, 1))
    card, usage = C.draft_card(k, cases, {}, "m", "", [], [])
    assert card is None and "error" in usage


# ------------------------------------------------------------------ decisions and queue
def test_decisions_validate_and_replay(tmp_path):
    card = make_card(case_ids=["k1", "k2", "k3"])
    with pytest.raises(DecisionError):
        make_decision(card, "reject", who="J")                         # reason required
    with pytest.raises(DecisionError):
        make_decision(card, "approve_partial", who="J")                # nothing ticked
    with pytest.raises(DecisionError):
        make_decision(card, "approve_partial", who="J", cases_out=["zz"])
    with pytest.raises(DecisionError):
        make_decision(card, "merge", who="J", merge_into=card.card_id)
    with pytest.raises(DecisionError):
        make_decision(card, "approve", who="")
    path = tmp_path / "decisions.jsonl"
    d1 = make_decision(card, "approve_partial", who="J", cases_out=["k2"])
    assert d1["cases_in"] == ["k1", "k3"] and d1["card_hash"] == card.content_hash()
    append(path, d1)
    append(path, make_decision(card, "edit", who="J", name="Deadline (duty)"))
    append(path, make_decision(card, "reject", who="J", reason="ODRL dateTime already does it"))
    lines = read(path)
    assert len(lines) == 3 and path.read_text(encoding="utf-8").count("\n") == 3
    st = card_states([card], lines)[card.card_id]
    assert st.status == "rejected" and st.version == 2 and st.name == "Deadline (duty)" and st.cases_out == []
    append(path, make_decision(card, "reopen", who="J"))
    assert card_states([card], read(path))[card.card_id].status == "proposed"


def test_queue_views_and_case_rows(tmp_path):
    ok = make_card(card_id="C-a", acts=["A", "B"], gate={"passed": True})
    big = make_card(card_id="C-b", acts=["A", "B", "C"], gate={"passed": True})
    bad = make_card(card_id="C-c", gate={"passed": False, "reasons": ["x"]})
    seed = make_card(card_id="S-x", origin="seed", acts=["A"], gate={"passed": True})
    b = Bundle(folder=tmp_path, cards=[ok, big, bad, seed], cases={})
    assert [c.card_id for c, _ in queue(b)] == ["S-x", "C-b", "C-a"]
    assert [c.card_id for c, _ in queue(b, "rework")] == ["C-c"]
    append(b.decisions_path, make_decision(big, "approve", who="J"))
    assert [c.card_id for c, _ in queue(b)] == ["S-x", "C-a"]
    assert [c.card_id for c, _ in queue(b, "decided")] == ["C-b"]
    assert eurlex_link(ACT).endswith("CELEX:39999R0001")
    row = case_rows(b, seed)[0]
    assert row["why"].startswith("gold row") and row["quote"].startswith("Operators shall register")
