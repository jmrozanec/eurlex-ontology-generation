"""run_ontology_batches.check_generation_failures: failed generation calls reach logs/chunk_issues.csv.

The generation node writes a failed chunk as an empty ontology with a `generation_failed`
event; Jernej's check_generation_output sees it only when the last answer was cut off.
"""
import importlib.util
import json
from pathlib import Path

import pandas as pd

from eurlex_ontology_generation.utils.changelog import change, stamp

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("runner", ROOT / "scripts" / "run_ontology_batches.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

EMPTY = json.dumps({"classes": [], "rights_model": {}})


def _log(chunk_id: str, *events: dict) -> str:
    return json.dumps(stamp(list(events), stage="generation", round=0, chunk_id=chunk_id, celex="32099R0001"))


def test_failed_calls_are_logged_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    failed = change("generation_failed", "attempt 3: ReadTimeout: timed out", actor="llm_generator", target="ontology")
    rows = [
        # fine
        {"chunk_id": "c_ok", "done_reason": "stop", "ontology": EMPTY, "change_log": _log("c_ok")},
        # cut off: Jernej's check logs it (truncated_output), not logged again here
        {"chunk_id": "c_cut", "done_reason": "length", "ontology": EMPTY,
         "change_log": _log("c_cut", change("generation_failed", "attempt 3: invalid JSON (done_reason=length)",
                                            actor="llm_generator", target="ontology"))},
        # timeouts: no answer, done_reason empty -> missed by Jernej's check
        {"chunk_id": "c_timeout", "done_reason": "", "ontology": EMPTY, "change_log": _log("c_timeout", failed)},
        # main answer fine, rules-only pass failed
        {"chunk_id": "c_rules", "done_reason": "stop", "ontology": EMPTY,
         "change_log": _log("c_rules", change("rules_pass_failed", "ConnectionError", actor="llm_generator"))},
    ]
    frame = pd.DataFrame(rows).assign(batch_id=7, CELEX="32099R0001", output_tokens=0)
    out = tmp_path / "data" / "04_feature" / "ontology_candidates"
    out.mkdir(parents=True)
    frame.to_csv(out / "part_000.csv", index=False)

    assert runner.check_generation_output(7) == ["c_cut"]
    assert runner.check_generation_failures(7) == ["c_timeout", "c_rules"]
    issues = pd.read_csv(tmp_path / "logs" / "chunk_issues.csv", keep_default_na=False)
    assert list(zip(issues["chunk_id"], issues["status"])) == [
        ("c_cut", "truncated_output"), ("c_timeout", "generation_failed"), ("c_rules", "rules_pass_failed")]
    assert "ReadTimeout" in issues.set_index("chunk_id").loc["c_timeout", "detail"]
    assert runner.check_generation_failures(8) == []          # another batch: nothing
