"""scripts/export_scorer_run.py: the frozen scorer reads the final (latest-round) ontology of each chunk."""
import importlib.util
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


exporter = _load("export_scorer_run", ROOT / "scripts" / "export_scorer_run.py")
extract = _load("scorer_extract", ROOT / "evaluation" / "scorer" / "extract.py")   # the scorer, unchanged


def _onto(action: str) -> str:
    return json.dumps({"rights_model": {"duties": [{"party": "Commission", "action": action}]}})


def _write(run: Path, name: str, rows: list[dict]) -> None:
    (run / "data/04_feature" / name).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(run / "data/04_feature" / name / "part_000.csv", index=False)


def test_scorer_reads_the_latest_round(tmp_path):
    run = tmp_path / "run"
    _write(run, "ontology_candidates", [
        {"chunk_id": c, "CELEX": "32016D0001", "ontology": _onto("candidate")} for c in ("A_1", "A_2", "A_3")])
    _write(run, "ontology_reviews", [
        {"chunk_id": c, "CELEX": "32016D0001", "round": 0, "text": "t"} for c in ("A_1", "A_2", "A_3")])
    _write(run, "ontology_revisions", [
        # revised in round 1, approved after it: round 2 keeps the round-1 ontology
        {"chunk_id": "A_1", "round": 1, "revision_status": "revised", "ontology": _onto("revised_r1")},
        {"chunk_id": "A_1", "round": 2, "revision_status": "skipped_not_required", "ontology": _onto("revised_r1")},
        # revised in both rounds
        {"chunk_id": "A_2", "round": 1, "revision_status": "revised", "ontology": _onto("revised_r1")},
        {"chunk_id": "A_2", "round": 2, "revision_status": "revised", "ontology": _onto("revised_r2")},
        # agent run: scored on its candidate, as in Jernej's baseline
        {"chunk_id": "A_3", "round": 1, "revision_status": "agent_final", "ontology": _onto("agent_normalized")},
    ])
    before, status_before = extract.chunk_rules(str(run))
    assert status_before["A_1"] == "candidate"                       # the problem: round 1 is ignored

    out = tmp_path / "scored"
    report = exporter.export_run(run, out)
    rules, status = extract.chunk_rules(str(out))
    actions = dict(zip(rules["chunk_id"], rules["action"]))
    assert actions == {"A_1": "revised_r1", "A_2": "revised_r2", "A_3": "candidate"}
    assert status == {"A_1": "revision", "A_2": "revision", "A_3": "candidate"}
    assert report["remarked"] == {"skipped_not_required": 1}
    saved = pd.read_csv(out / "data/04_feature/ontology_revisions/part_000.csv", dtype=str)
    assert len(saved) == 3  # noqa: PLR2004
    assert set(saved["pipeline_revision_status"]) == {"skipped_not_required", "revised", "agent_final"}
    # candidates and reviews are copied byte for byte
    for name in ("ontology_candidates", "ontology_reviews"):
        f = Path("data/04_feature") / name / "part_000.csv"
        assert (out / f).read_bytes() == (run / f).read_bytes()
