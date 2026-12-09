"""Recompute the batch range of every act of an evaluation sample for the current chunking.

`evaluation/samples/t3_sample.csv` (the 11-act scored sample) gives each act's batch ids
(`bmin`, `bmax`) for the 2000/200 window chunking it was made with. The project chunks by
structure (one section per chunk), so the same ids point at other acts. This script finds the
chunks of each act in the current chunk files (`chunk_partition_manifest.csv` and its parts)
and the batches that hold them (`chunk_batch_manifest.csv`), and writes the sample again with
the new `n`, `bmin`, `bmax`; columns and their order are kept, so `scripts/run_sample.sh` reads
it unchanged:

  uv run python scripts/sample_batches.py
  SAMPLE=data/03_primary/eval_sample_batches.csv bash /tmp/run_sample.sh . <run name> [env]

The sample file itself is not changed. Rerun after any change to the chunking.
"""
from __future__ import annotations

import argparse
import bisect
from pathlib import Path

import pandas as pd

PRIMARY = Path("data/03_primary")


def act_rows(partition_manifest: pd.DataFrame, celexes: set[str], root: Path = Path()) -> dict[str, list[int]]:
    """{CELEX: global chunk rows} over the partition files, in row order."""
    rows: dict[str, list[int]] = {}
    for part in partition_manifest.sort_values("start_row").itertuples():
        celex = pd.read_csv(root / part.file_path, usecols=["CELEX"], dtype=str)["CELEX"]
        for i, c in enumerate(celex):
            if c in celexes:
                rows.setdefault(c, []).append(int(part.start_row) + i)
    return rows


def rebatch(sample: pd.DataFrame, batch_manifest: pd.DataFrame, rows: dict[str, list[int]]) -> pd.DataFrame:
    """The sample with `n`, `bmin`, `bmax` of the current chunking."""
    missing = sorted(set(sample["CELEX"]) - set(rows))
    if missing:
        raise SystemExit(f"acts not in the chunk files: {missing}")
    manifest = batch_manifest.sort_values("start_row")
    starts, ids = manifest["start_row"].tolist(), manifest["batch_id"].tolist()

    def batch_of(row: int) -> int:
        return int(ids[bisect.bisect_right(starts, row) - 1])

    out = sample.copy()
    out["n"] = [len(rows[c]) for c in out["CELEX"]]
    out["bmin"] = [batch_of(min(rows[c])) for c in out["CELEX"]]
    out["bmax"] = [batch_of(max(rows[c])) for c in out["CELEX"]]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sample", default="evaluation/samples/t3_sample.csv")
    ap.add_argument("--out", default=str(PRIMARY / "eval_sample_batches.csv"))
    args = ap.parse_args()
    sample = pd.read_csv(args.sample, dtype={"CELEX": str})
    rows = act_rows(pd.read_csv(PRIMARY / "chunk_partition_manifest.csv"), set(sample["CELEX"]))
    out = rebatch(sample, pd.read_csv(PRIMARY / "chunk_batch_manifest.csv"), rows)
    out.to_csv(args.out, index=False, lineterminator="\n")   # LF: run_sample.sh reads it with bash
    changed = int(((out["bmin"] != sample["bmin"]) | (out["bmax"] != sample["bmax"])).sum())
    print(f"wrote {args.out}: {len(out)} acts, {changed} with a new batch range")  # noqa: T201


if __name__ == "__main__":
    main()
