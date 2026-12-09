"""scripts/sample_batches.py: an evaluation sample's batch ranges follow the current chunking."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("sample_batches", ROOT / "scripts" / "sample_batches.py")
sb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sb)


def test_batch_ranges_are_recomputed(tmp_path):
    # two partition files, 6 chunks in all: act A in rows 1-3, act B in row 5
    (tmp_path / "parts").mkdir()
    pd.DataFrame({"CELEX": ["X", "A", "A"]}).to_csv(tmp_path / "parts/p0.csv", index=False)
    pd.DataFrame({"CELEX": ["A", "X", "B"]}).to_csv(tmp_path / "parts/p1.csv", index=False)
    partitions = pd.DataFrame({"part_id": [0, 1], "start_row": [0, 3], "file_path": ["parts/p0.csv", "parts/p1.csv"]})
    batches = pd.DataFrame({"batch_id": [0, 1, 2], "start_row": [0, 2, 4], "end_row": [1, 3, 5]})
    sample = pd.DataFrame({"CELEX": ["A", "B"], "Act_type": ["Regulation", "Decision"], "date": ["d", "d"],
                           "n": [9, 9], "chars": [1, 1], "bmin": [100, 200], "bmax": [101, 200], "name": ["a", "b"]})

    rows = sb.act_rows(partitions, {"A", "B"}, root=tmp_path)
    assert rows == {"A": [1, 2, 3], "B": [5]}
    out = sb.rebatch(sample, batches, rows)
    assert out[["CELEX", "n", "bmin", "bmax"]].values.tolist() == [["A", 3, 0, 1], ["B", 1, 2, 2]]
    assert list(out.columns) == list(sample.columns)      # run_sample.sh reads the columns by position

    with pytest.raises(SystemExit, match="not in the chunk files"):
        sb.rebatch(pd.concat([sample, sample.assign(CELEX="C")]), batches, rows)
