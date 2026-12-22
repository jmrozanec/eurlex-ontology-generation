"""Ontology viewer progress (viewer/progress.py): batches, chunks per step and round, merge state,
removed items, chunk problems, curation decisions."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from eurlex_ontology_generation.viewer.progress import load_progress
from tests.test_ontology_viewer import BASELINE, DECISIONS

MANIFEST = pd.DataFrame([
    {"batch_id": 0, "start_row": 0, "end_row": 4, "chunk_count": 5, "status": "completed"},
    {"batch_id": 1, "start_row": 5, "end_row": 9, "chunk_count": 5, "status": "failed"},
    {"batch_id": 2, "start_row": 10, "end_row": 12, "chunk_count": 3, "status": "running"},
    {"batch_id": 3, "start_row": 13, "end_row": 17, "chunk_count": 5, "status": "pending"},
])
# part_000 (chunks a, b) was merged; part_001 (chunk c) was not
CANDIDATES = {"part_000": [("0", "A_0"), ("0", "A_1")], "part_001": [("2", "C_0")]}
REVIEWS = {"part_000": [("A_0", 0, "False"), ("A_1", 0, "True"), ("A_0", 1, "True"), ("A_1", 1, "True")],
           "part_001": [("C_0", 0, "False")]}
REVISIONS = [("A_0", 1, "revised", "{}"), ("A_1", 1, "skipped_not_required", "{}"),
             ("C_0", 1, "revised", "{}")]
REMOVED = [("rule_ungrounded_dropped", "generation"), ("rule_ungrounded_dropped", "generation"),
           ("example_dropped", "revision")]
COVERAGE = {"source_concepts": 10, "mapped": 9, "dropped": 1, "coverage": 0.9, "silent_losses": [],
            "dropped_concepts": [{"name": "EUR 5", "reason": "amount_value", "chunks": ["A_1"]}],
            "concept_mapping": [{"source_id": "A_0", "name": "x"}, {"source_id": "A_1", "name": "y"}]}


def _write(root: Path, *, merge: bool = True) -> Path:
    for sub in ("ontology_candidates", "ontology_reviews", "ontology_revisions", "removed_items"):
        (root / sub).mkdir(parents=True)
    MANIFEST.to_csv(root / "chunk_batch_manifest.csv", index=False)
    for part, rows in CANDIDATES.items():
        pd.DataFrame([{"batch_id": b, "chunk_id": c, "CELEX": c[0]} for b, c in rows]).to_csv(
            root / "ontology_candidates" / f"{part}.csv", index=False)
    for part, rows in REVIEWS.items():
        pd.DataFrame([{"chunk_id": c, "round": r, "approved": a} for c, r, a in rows]).to_csv(
            root / "ontology_reviews" / f"{part}.csv", index=False)
    pd.DataFrame([{"chunk_id": c, "round": r, "revision_status": s, "ontology": o} for c, r, s, o in REVISIONS]
                 ).to_csv(root / "ontology_revisions" / "part_000.csv", index=False)
    pd.DataFrame([{"code": c, "stage": s, "chunk_id": "A_0", "status": "to_review"} for c, s in REMOVED]
                 ).to_csv(root / "removed_items" / "part_000.csv", index=False)
    if merge:
        (root / "merge_coverage").mkdir()
        (root / "merge_coverage" / "part_000.json").write_text(json.dumps(COVERAGE), encoding="utf-8")
    (root / "decisions.jsonl").write_text("\n".join(json.dumps(d) for d in DECISIONS), encoding="utf-8")
    pd.DataFrame([{"logged_at": "2026-12-01T10:00", "batch_id": "1", "step": "generation", "chunk_id": "B_0",
                   "status": "failed", "detail": "timeout"}]).to_csv(root / "chunk_issues.csv", index=False)
    return root


@pytest.fixture
def prog(tmp_path):
    return load_progress(_write(tmp_path / "run"))


def test_batches(prog):
    b = prog.batches()
    assert b["batches"] == {"completed": 1, "running": 1, "failed": 1, "pending": 1}
    assert b["chunks"] == {"completed": 5, "running": 3, "failed": 5, "pending": 5}
    assert b["total_chunks"] == sum(MANIFEST["chunk_count"])
    assert b["done"] == pytest.approx(5 / 18)
    assert set(prog.problem_batches()["status"]) == {"failed", "running"}


def test_steps(prog):
    assert prog.steps() == {"generated": 3, "reviewed": 3, "revised": 2, "approved": 2, "final_ontology": 3}


def test_rounds(prog):
    table = prog.rounds().set_index("round")
    assert table.loc[0, "reviewed"] == len(["A_0", "A_1", "C_0"]) and table.loc[0, "approved"] == 1
    assert table.loc[1, "approved"] == len(["A_0", "A_1"])
    assert table.loc[1, "revision revised"] == len(["A_0", "C_0"])
    assert table.loc[0, "revision revised"] == 0


def test_partitions_and_waiting_chunks(prog):
    parts = prog.partitions().set_index("part")
    assert bool(parts.loc["part_000", "merged"]) and not bool(parts.loc["part_001", "merged"])
    assert parts.loc["part_000", "coverage"] == pytest.approx(0.9)
    assert parts.loc["part_001", "generated"] == 1
    assert prog.waiting_for_merge() == ["C_0"]
    assert prog.dropped_concepts().to_dict("records") == [
        {"merge": "part_000", "name": "EUR 5", "reason": "amount_value", "chunks": "A_1"}]


def test_no_merge_output_means_unknown(tmp_path):
    prog = load_progress(_write(tmp_path / "run", merge=False))
    assert prog.merged_chunks is None
    assert prog.waiting_for_merge() == []


def test_merge_provenance_counts_as_merged(tmp_path):
    root = _write(tmp_path / "run", merge=False)
    (root / "ontology_merges_partition_provenance").mkdir()
    (root / "ontology_merges_partition_provenance" / "part_000.json").write_text(
        json.dumps({"chunk_reviews": {"A_0": {}, "A_1": {}, "C_0": {}}}), encoding="utf-8")
    assert load_progress(root).waiting_for_merge() == []


def test_removed_issues_and_decisions(prog):
    removed = prog.removed_by_code().to_dict("records")
    assert removed[0] == {"stage": "generation", "code": "rule_ungrounded_dropped", "items": 2}
    assert prog.issues.iloc[0]["detail"] == "timeout"
    counts = prog.decision_counts().set_index("type")
    assert counts.loc["merge_entities", "pending"] == 1 and counts.loc["promote_rule", "rejected"] == 1


def test_last_update_and_empty_run(prog, tmp_path):
    assert prog.last_update() is not None
    empty = load_progress(tmp_path / "nothing")
    assert empty.batches() == {} and empty.steps()["generated"] == 0
    assert empty.rounds().empty and empty.partitions().empty and empty.last_update() is None


def _write_agent_run(root: Path) -> Path:
    """Tables as pipelines/ontology_agent writes them: one review and one revision row per chunk,
    round 1, status "agent", revision_status agent_final (or agent_failed, no ontology)."""
    for sub in ("ontology_candidates", "ontology_reviews", "ontology_revisions", "merge_coverage"):
        (root / sub).mkdir(parents=True)
    chunks = [("G_0", "agent_final", '{"classes": []}', "True"), ("G_1", "agent_final", '{"classes": []}', "False"),
              ("G_2", "agent_failed", "", "False")]
    pd.DataFrame([{"batch_id": "0", "chunk_id": c, "CELEX": "G"} for c, *_ in chunks]).to_csv(
        root / "ontology_candidates" / "part_000.csv", index=False)
    pd.DataFrame([{"chunk_id": c, "round": 1, "status": "agent", "approved": a} for c, _, _, a in chunks]).to_csv(
        root / "ontology_reviews" / "part_000.csv", index=False)
    pd.DataFrame([{"chunk_id": c, "round": 1, "revision_status": s, "ontology": o} for c, s, o, _ in chunks]).to_csv(
        root / "ontology_revisions" / "part_000.csv", index=False)
    (root / "merge_coverage" / "part_000.json").write_text(
        json.dumps({"coverage": 1.0, "concept_mapping": [{"source_id": "G_0"}]}), encoding="utf-8")
    return root


def test_agent_run_counts_agent_final_rows(tmp_path):
    prog = load_progress(_write_agent_run(tmp_path / "agent"))
    steps = prog.steps()
    assert steps["final_ontology"] == len(["G_0", "G_1"])  # agent_failed has no ontology
    assert steps["approved"] == 1 and steps["revised"] == 0
    assert prog.waiting_for_merge() == ["G_1"]
    assert prog.rounds().set_index("round").loc[1, "revision agent_final"] == len(["G_0", "G_1"])


def test_shared_final_revisions_is_unchanged(tmp_path):
    """The scorer-export rule (utils/run_tables) still leaves agent rows out; only the viewer counts them."""
    from eurlex_ontology_generation.utils.run_tables import (  # noqa: PLC0415
        FINAL,
        final_revisions,
    )
    prog = load_progress(_write_agent_run(tmp_path / "agent"))
    assert not final_revisions(prog.revisions)[FINAL].any()


def test_mixed_run_counts_pipeline_and_agent_rows(prog):
    agent = pd.DataFrame([{"chunk_id": "H_0", "round": "1", "revision_status": "agent_final", "ontology": "{}"}])
    prog.revisions = pd.concat([prog.revisions, agent], ignore_index=True)
    assert prog.steps()["final_ontology"] == len(["A_0", "A_1", "C_0", "H_0"])
    assert prog.waiting_for_merge() == ["C_0", "H_0"]


@pytest.mark.skipif(not BASELINE.exists(), reason="baseline run not available")
def test_baseline_progress():
    prog = load_progress(BASELINE)
    steps = prog.steps()
    assert steps["generated"] == steps["reviewed"] == prog.reviews["chunk_id"].nunique()
    assert prog.waiting_for_merge() == []
    assert bool(prog.partitions().iloc[0]["merged"])
