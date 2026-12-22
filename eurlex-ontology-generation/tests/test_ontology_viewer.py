"""Ontology viewer, data layer (viewer/data.py): file discovery, lookups, confirmed / not confirmed."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import pytest

from eurlex_ontology_generation.viewer.data import (
    RunPaths,
    chunk_header,
    chunk_verdicts,
    highlight,
    link_urls,
    load_run,
    location,
    review_history,
    rule_label,
)

BASELINE = Path(__file__).resolve().parents[1] / "data" / "09_baseline" / "pr5_batch_049-053"


def _prov(chunk: str, quote: str, **extra) -> list[dict]:
    return [{"celex": chunk.split("_")[0], "chunk_id": chunk, "quote": quote, **extra}]


CORE = {
    "ontology_name": "test",
    "upper_ontology": [{"name": "EUInstitution"}, {"name": "LegalAct"}],
    "classes": [
        {"name": "Loan", "type": "Asset", "is_a": "FinancialInstrument",
         "support": {"chunks": 1, "approved_chunks": 1}, "sources": ["32016D2371"],
         "provenance": _prov("32016D2371_8", "The loan shall be granted."),
         "review_status": {"status": "approved", "layer": "core"}},
    ],
    "individuals": [
        {"name": "European_Commission", "type": "Party", "instance_of": "EUInstitution",
         "support": {"chunks": 2, "approved_chunks": 1}, "sources": ["32016D2371"],
         "provenance": _prov("32016D2371_8", "The Commission shall manage the loan.",
                             article="1", paragraph=3),
         "review_status": {"status": "approved", "layer": "core"}},
        {"name": "Jordan", "type": "Party", "instance_of": "Country",
         "support": {"chunks": 1, "approved_chunks": 0}, "sources": ["32016D2371"],
         "provenance": _prov("32016D2371_9", "Jordan shall repay."),
         "review_status": {"status": "referenced_by_core_rule", "layer": "core"}},
        {"name": "Council", "type": "Party", "instance_of": "EUInstitution",
         "support": {"chunks": 1, "approved_chunks": 0}, "sources": ["32016D2371"],
         "provenance": _prov("32016D2371_9", "The Council decides."),
         "review_status": {"status": "human_approved", "layer": "core"}},
    ],
    "relationships": [
        {"source": "European_Commission", "relation": "manages", "target": "Loan",
         "support": {"chunks": 1, "approved_chunks": 1},
         "review_status": {"status": "approved", "layer": "core"}},
    ],
    "example_instances": [{"entity": "Loan", "example_value": "EUR 200 million"}],
    "legal_patterns": [{"pattern_name": "Lending", "entities_involved": ["Loan", "Jordan"]}],
    "rights_model": {
        "permissions": [],
        "prohibitions": [],
        "duties": [
            {"id": "duty_1", "action": "manage", "party": "European_Commission", "asset": "Loan",
             "support": {"chunks": 1, "approved_chunks": 1}, "sources": ["32016D2371"],
             "provenance": _prov("32016D2371_8", "The Commission shall manage the loan."),
             "review_status": {"status": "approved", "layer": "core"}},
            {"id": "duty_2", "action": "repay", "party": "Jordan", "asset": "Loan",
             "support": {"chunks": 1, "approved_chunks": 1}, "sources": ["32016D2371"],
             "provenance": _prov("32016D2371_8", "Jordan shall repay the loan."),
             "review_status": {"status": "approved", "layer": "core"}},
        ],
    },
}

UNREVIEWED_CHUNK = {"chunk_id": "32016D2371_11", "approved": False, "round": 2, "status": "ok",
                    "blocking": ["modal_without_rule"], "overall_score": 3, "odrl_compliance": 3}

UNREVIEWED = {
    "classes": [
        {"name": "Grant", "type": "Asset", "is_a": "Loan",
         "support": {"chunks": 1, "approved_chunks": 0}, "sources": ["32016D2371"],
         "provenance": _prov("32016D2371_11", "A grant may be given."),
         "pending_links": {"eurovoc": {"id": "http://eurovoc.europa.eu/1", "label": "grant",
                                       "method": "retriever_llm", "confidence": "medium"}},
         "review_status": {"status": "unreviewed", "layer": "unreviewed", "chunks": [UNREVIEWED_CHUNK]}},
    ],
    "individuals": [
        {"name": "EU_Commission", "type": "Party", "support": {"chunks": 1, "approved_chunks": 0},
         "provenance": _prov("32016D2371_11", "The Commission may give a grant."),
         "review_status": {"status": "unreviewed", "layer": "unreviewed"}},
    ],
    "relationships": [
        {"source": "Grant", "relation": "fundedBy", "target": "European_Commission",
         "support": {"chunks": 1, "approved_chunks": 0},
         "review_status": {"status": "unreviewed", "layer": "unreviewed"}},
    ],
    "rights_model": {
        "permissions": [
            {"id": "perm_1", "action": "grant", "party": "European_Commission", "asset": "Grant",
             "support": {"chunks": 1, "approved_chunks": 0}, "sources": ["32016D2371"],
             "provenance": _prov("32016D2371_11", "The Commission may give a grant."),
             "review_status": {"status": "unreviewed", "layer": "unreviewed", "chunks": [UNREVIEWED_CHUNK]}},
        ],
        "prohibitions": [
            {"id": "proh_1", "action": "use", "party": "Council", "asset": "Grant",
             "support": {"chunks": 1, "approved_chunks": 0},
             "provenance": _prov("32016D2371_12", "The Council shall not use the grant."),
             "review_status": {"status": "rejected", "layer": "unreviewed"}},
        ],
        "duties": [],
    },
}

CANDIDATES = {"candidates": [{"id": "c1", "members": [{"name": "European_Commission"},
                                                      {"name": "EU_Commission"}]}]}
DECISIONS = [
    {"id": "dec_1", "type": "merge_entities", "entities": ["EU_Commission", "European_Commission"],
     "into": "European_Commission", "status": "pending"},
    {"id": "dec_2", "type": "promote_rule", "rule_id": "perm_1", "status": "rejected"},
]
REVIEWS = pd.DataFrame([
    {"chunk_id": "32016D2371_8", "round": "0", "CELEX": "32016D2371", "text": "old", "approved": "False",
     "review": "{}", "automatic_checks": "[]", "status": "ok"},
    {"chunk_id": "32016D2371_8", "round": "1", "CELEX": "32016D2371", "text": "The Commission shall manage the loan.",
     "approved": "True", "review": "{}", "automatic_checks": "[]", "status": "ok"},
    {"chunk_id": "32016D2371_9", "round": "1", "CELEX": "32016D2371", "text": "Jordan shall repay.",
     "approved": "False", "review": json.dumps({"blocking_findings": ["modal_mismatch"], "overall_score": 2}),
     "automatic_checks": json.dumps([{"code": "modal_mismatch", "severity": "error"}]), "status": "ok"},
])


def _write_flat(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "eurlex_odrl_ontology_refined.json").write_text(json.dumps(CORE), encoding="utf-8")
    (root / "eurlex_odrl_ontology_unreviewed.json").write_text(json.dumps(UNREVIEWED), encoding="utf-8")
    (root / "entity_candidates.json").write_text(json.dumps(CANDIDATES), encoding="utf-8")
    (root / "decisions.jsonl").write_text("\n".join(json.dumps(d) for d in DECISIONS) + "\n", encoding="utf-8")
    (root / "ontology_reviews").mkdir()
    REVIEWS.to_csv(root / "ontology_reviews" / "part_000.csv", index=False)
    return root


@pytest.fixture
def view(tmp_path):
    return load_run(_write_flat(tmp_path / "run"))


# ------------------------------------------------------------------ discovery
def test_discover_flat_snapshot(tmp_path):
    paths = RunPaths.discover(_write_flat(tmp_path / "run"))
    assert paths.files["refined"].name == "eurlex_odrl_ontology_refined.json"
    assert paths.files["decisions"] is not None
    assert paths.files["batch_manifest"] is None
    assert [p.name for p in paths.parts("reviews")] == ["part_000.csv"]


def test_discover_live_layout(tmp_path):
    out = tmp_path / "data" / "07_model_output"
    out.mkdir(parents=True)
    (out / "eurlex_odrl_ontology_refined.json").write_text(json.dumps(CORE), encoding="utf-8")
    rev = tmp_path / "data" / "04_feature" / "ontology_reviews"
    rev.mkdir(parents=True)
    REVIEWS.to_csv(rev / "part_000.csv", index=False)
    v = load_run(tmp_path)
    assert v.paths.files["refined"] == out / "eurlex_odrl_ontology_refined.json"
    assert v.paths.files["unreviewed"] is None
    assert "European_Commission" in v.entities and "Grant" not in v.entities
    assert v.verdicts["32016D2371_8"]["approved"] is True


def test_empty_root_gives_empty_view(tmp_path):
    v = load_run(tmp_path)
    assert v.empty
    assert "refined" in v.missing_files()


def test_signature_changes_when_a_file_is_rewritten(tmp_path):
    root = _write_flat(tmp_path / "run")
    before = RunPaths.discover(root).signature()
    path = root / "eurlex_odrl_ontology_refined.json"
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    assert RunPaths.discover(root).signature() != before


def test_loading_never_writes(tmp_path):
    root = _write_flat(tmp_path / "run")

    def digest():
        return {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}

    before = digest()
    v = load_run(root)
    v.entity_rows(), v.rule_rows(), v.relationship_rows(), v.counts()
    assert digest() == before


# ------------------------------------------------------------------ lookups
def test_both_layers_are_indexed(view):
    assert set(view.entities) == {"Loan", "European_Commission", "Jordan", "Council", "Grant", "EU_Commission"}
    assert view.entity_kind["Loan"] == "class" and view.entity_kind["Jordan"] == "individual"
    assert view.rule_kind == {"duty_1": "duty", "duty_2": "duty", "perm_1": "permission",
                              "proh_1": "prohibition"}
    assert len(view.relationships) == len(CORE["relationships"]) + len(UNREVIEWED["relationships"])


def test_rules_of_entity(view):
    assert sorted(view.rules_of_entity("European_Commission")) == [("duty_1", "party"), ("perm_1", "party")]
    assert ("duty_2", "asset") in view.rules_of_entity("Loan")


def test_relations_of_includes_hierarchy(view):
    rel = view.relations_of("Loan")
    assert [r["source"] for r in rel["in"]] == ["European_Commission"]
    assert rel["up"] == [{"relation": "is_a", "target": "FinancialInstrument", "target_known": False,
                          "upper": False}]
    assert rel["down"] == [{"relation": "is_a", "source": "Grant"}]
    assert view.relations_of("European_Commission")["up"][0]["upper"] is True


def test_elements_of_chunk(view):
    assert view.elements_of_chunk("32016D2371_11") == {"entities": ["Grant", "EU_Commission"],
                                                       "rules": ["perm_1"]}


def test_examples_patterns_and_acts(view):
    assert view.examples_of("Loan")[0]["example_value"] == "EUR 200 million"
    assert view.patterns_of("Jordan")[0]["pattern_name"] == "Lending"
    assert view.acts() == ["32016D2371"]


def test_rule_label_and_location():
    assert rule_label({"party": "A", "action": "pay", "asset": None}) == "A -pay-> ?"
    assert location({"celex": "X", "article": "4", "paragraph": 5}) == "X, Article 4 par. 5"
    assert location({"celex": "X", "recital": 3}) == "X, Recital 3"
    assert location({"celex": "X", "section": "Annex"}) == "X, Annex"


def test_highlight_marks_quotes_and_escapes():
    text = "Art 1.\nThe Commission shall   manage <the> loan. Jordan shall repay."
    marked, missing = highlight(text, ["The Commission shall manage <the> loan.", "Jordan shall", "absent"])
    assert marked == ("Art 1.\n<mark>The Commission shall   manage &lt;the&gt; loan.</mark> "
                      "<mark>Jordan shall</mark> repay.")
    assert missing == ["absent"]


def test_highlight_merges_overlapping_quotes():
    marked, _ = highlight("abc def ghi", ["abc def", "def ghi"])
    assert marked == "<mark>abc def ghi</mark>"


def test_highlight_styles_and_priority():
    styles = {"yes": "<mark class=y>", "no": "<mark class=n>"}
    marked, _ = highlight("abc def ghi", [("abc def", "no"), ("def ghi", "yes")], styles)
    assert marked == "<mark class=n>abc def</mark><mark class=y> ghi</mark>"  # "no" is last: wins
    marked, _ = highlight("abc def", [("abc", "yes"), "def"], styles)
    assert marked == "<mark class=y>abc</mark> <mark>def</mark>"


def test_chunk_header():
    assert chunk_header("§ Article 1(1)–(5)\n1. The Union shall") == "Article 1(1)–(5)"
    assert chunk_header("No header") == ""
    assert chunk_header("") == ""


def test_review_history_keeps_every_round_in_order():
    hist = review_history(REVIEWS.iloc[::-1])
    assert [h["round"] for h in hist["32016D2371_8"]] == [0, 1]
    assert [h["approved"] for h in hist["32016D2371_8"]] == [False, True]
    assert hist["32016D2371_9"][0]["blocking"] == ["modal_mismatch"]


def test_chunk_text_falls_back_to_the_revisions(tmp_path):
    root = _write_flat(tmp_path / "run")
    (root / "ontology_revisions").mkdir()
    pd.DataFrame([{"chunk_id": "32016D2371_11", "round": "1", "CELEX": "32016D2371",
                   "text": "§ Article 4\nThe Commission may give a grant."},
                  {"chunk_id": "32016D2371_8", "round": "1", "CELEX": "32016D2371", "text": "other"}]
                 ).to_csv(root / "ontology_revisions" / "part_000.csv", index=False)
    v = load_run(root)
    assert v.chunk_texts["32016D2371_11"]["text"].endswith("give a grant.")
    assert v.chunk_texts["32016D2371_8"]["text"] == "The Commission shall manage the loan."  # review wins


def test_chunk_ids_and_rows(view):
    assert view.chunk_ids() == ["32016D2371_8", "32016D2371_9", "32016D2371_11", "32016D2371_12"]
    rows = {r["chunk_id"]: r for r in view.chunk_rows()}
    assert rows["32016D2371_8"]["approved"] and rows["32016D2371_8"]["round"] == 1
    assert rows["32016D2371_8"]["rules"] == rows["32016D2371_8"]["rules_confirmed"] == len(["duty_1", "duty_2"])
    assert rows["32016D2371_9"]["blocking"] == "modal_mismatch"
    assert not rows["32016D2371_11"]["reviewed"] and not rows["32016D2371_11"]["has_text"]
    assert rows["32016D2371_11"]["entities"] == len(["Grant", "EU_Commission"])
    assert rows["32016D2371_11"]["entities_confirmed"] == 0


def test_chunk_quotes(view):
    quotes = view.chunk_quotes("32016D2371_11")
    assert {(q["what"], q["ref"], q["confirmed"]) for q in quotes} == {
        ("entity", "Grant", False), ("entity", "EU_Commission", False), ("rule", "perm_1", False)}
    assert all(q["quote"] for q in quotes)
    assert view.chunk_quotes("nope") == []


def test_link_urls():
    links = link_urls({"wikidata": "Q8880", "iri": "http://publications.europa.eu/resource/authority/corporate-body/COM",
                       "eurovoc": {"id": "http://eurovoc.europa.eu/4038", "label": "European Commission",
                                   "relation": "exact"}})
    assert links[0] == ("Wikidata", "Q8880", "https://www.wikidata.org/wiki/Q8880")
    assert links[1] == ("EuroVoc", "European Commission (exact)", "http://eurovoc.europa.eu/4038")
    assert links[2][0] == "IRI"
    assert link_urls({}) == []


def test_chunk_verdicts_use_the_latest_round():
    v = chunk_verdicts(REVIEWS)
    assert v["32016D2371_8"] == {"chunk_id": "32016D2371_8", "approved": True, "round": 1, "status": "ok"}
    assert v["32016D2371_9"]["blocking"] == ["modal_mismatch"]
    assert v["32016D2371_9"]["findings"] == {"modal_mismatch": 1}


# ------------------------------------------------------------------ confirmed or not
def test_confirmation_approved(view):
    c = view.confirmation(view.entity("European_Commission"), entity="European_Commission")
    assert c.confirmed and c.status == "approved" and c.layer == "core"
    assert c.reasons[0] == "supported by 1 review-approved chunk(s)"
    assert "32016D2371_8" in c.reasons[1]


def test_confirmation_referenced_by_core_rule(view):
    c = view.confirmation(view.entity("Jordan"), entity="Jordan")
    assert c.confirmed and c.label == "used by a core rule"
    assert "duty_2" in c.reasons[0]


def test_confirmation_human_approved(view):
    c = view.confirmation(view.entity("Council"), entity="Council")
    assert c.confirmed and c.label == "approved by a person"


def test_confirmation_unreviewed_gives_the_review_verdict(view):
    c = view.confirmation(view.rule("perm_1"), rule_id="perm_1")
    assert not c.confirmed and c.layer == "unreviewed"
    assert c.reasons == ["32016D2371_11 (round 2): blocking modal_without_rule; score 3/5, ODRL 3/5"]
    assert c.notes == []  # dec_2 was rejected: not pending


def test_confirmation_unreviewed_without_chunk_verdicts(view):
    c = view.confirmation(view.entity("EU_Commission"), entity="EU_Commission")
    assert not c.confirmed
    assert c.reasons == ["only from chunks that did not pass review (approved chunks: 0 of 1)"]
    assert any("dec_1" in n and "pending" in n for n in c.notes)
    assert any("possible duplicate of European_Commission" in n for n in c.notes)


def test_confirmation_rejected(view):
    c = view.confirmation(view.rule("proh_1"), rule_id="proh_1")
    assert not c.confirmed and c.status == "rejected"
    assert c.reasons == ["kept out of the core by an accepted curation decision"]


def test_pending_link_is_a_note_not_a_status(view):
    c = view.confirmation(view.entity("Grant"), entity="Grant")
    assert c.notes == ["eurovoc link 'grant' waits for confirmation (retriever_llm, confidence medium)"]


def test_counts_confirmed_per_type(view):
    counts = view.counts()["confirmed"]
    assert counts["classes"] == {"confirmed": 1, "not_confirmed": 1}
    assert counts["individuals"] == {"confirmed": 3, "not_confirmed": 1}
    assert counts["relationships"] == {"confirmed": 1, "not_confirmed": 1}
    assert counts["duty"] == {"confirmed": 2, "not_confirmed": 0}
    assert counts["permission"] == {"confirmed": 0, "not_confirmed": 1}


def test_tables(view):
    ents = {r["name"]: r for r in view.entity_rows()}
    assert ents["European_Commission"]["rules"] == len(view.rules_of_entity("European_Commission")) and ents["European_Commission"]["pending"]
    assert ents["Loan"]["confirmed"] and not ents["Grant"]["confirmed"]
    rules = {r["id"]: r for r in view.rule_rows()}
    assert rules["perm_1"]["kind"] == "permission" and not rules["perm_1"]["confirmed"]
    assert [r["confirmed"] for r in view.relationship_rows()] == [True, False]


# ------------------------------------------------------------------ real run
@pytest.mark.skipif(not BASELINE.exists(), reason="baseline run not available")
def test_baseline_counts_match_the_refinement_report():
    v = load_run(BASELINE)
    layers = json.loads((BASELINE / "ontology_refinement_report.json").read_text(encoding="utf-8"))["layers"]
    counts = v.counts()["confirmed"]
    for layer, key in (("core", "confirmed"), ("unreviewed", "not_confirmed")):
        assert counts["classes"][key] == layers[layer]["classes"]
        assert counts["individuals"][key] == layers[layer]["individuals"]
        assert counts["relationships"][key] == layers[layer]["relationships"]
        assert sum(counts[k][key] for k in ("permission", "prohibition", "duty")) == layers[layer]["rules"]
    rows = v.rule_rows()
    unconfirmed = [r for r in rows if not r["confirmed"]]
    assert all(v.confirmation(v.rule(r["id"]), rule_id=r["id"]).reasons for r in unconfirmed)
