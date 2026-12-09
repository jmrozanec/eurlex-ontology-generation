"""The batch runner takes only the batch ids it is given (run_sample.sh, Claude batch mode)."""
import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _runner():
    spec = importlib.util.spec_from_file_location("runner", ROOT / "scripts" / "run_ontology_batches.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def test_claim_next_batch_respects_batch_ids(tmp_path, monkeypatch):
    runner = _runner()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "03_primary").mkdir(parents=True)
    manifest = pd.DataFrame({"batch_id": [10, 11, 12, 20, 21], "chunk_count": [5] * 5,
                             "status": ["pending"] * 5})
    runner.save_manifest(manifest)
    state = {"left": 10, "attempted": set()}
    claimed = []
    while (c := runner.claim_next_batch(manifest, state, None, None, ("pending", "failed"), {12, 20})):
        claimed.append(c[0])
    assert claimed == [12, 20]                                   # 11 lies between them but is not taken
    on_disk = pd.read_csv(tmp_path / "data" / "03_primary" / "chunk_batch_manifest.csv")
    assert list(on_disk["status"]) == ["pending", "pending", "running", "running", "pending"]
    state = {"left": 10, "attempted": set()}
    assert runner.claim_next_batch(manifest, state, 10, 11)[0] == 10   # without ids: the range, as before
