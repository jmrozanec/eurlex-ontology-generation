"""Write a run folder that the frozen scorer (evaluation/scorer) reads as the final ontology of each chunk.

The scorer's extract.py keeps the last revision row of a chunk and uses it only when its
revision_status is "revised"; otherwise it scores the candidate. The pipeline keeps one revision
row per (chunk, round), and the latest round is the final one (it is what the merge reads,
ontology_merge_partition.load_partition_revisions). That row can be "skipped_not_required"
(approved after an earlier revision), "skipped_stalled", "revised_with_extra_keys_stripped" or a
failed revision that kept its input: in all these cases the scorer would score the raw candidate
instead of the final ontology.

This script copies candidates and reviews unchanged and writes, per chunk, only the latest-round
revision row, with revision_status "revised" so the scorer reads its ontology; the original
status goes to `pipeline_revision_status`. Rows of the extraction agent ("agent_*" statuses) are
copied unchanged: the agent's runs are scored on the candidate, as in its scored baseline.
The scorer is not changed.

Usage (from the project folder):
  uv run python scripts/export_scorer_run.py --out ../eurlex-runs/<name>-scored [--source <run dir>]
  then, from evaluation/scorer: score_run.py <name>=../eurlex-runs/<name>-scored ...
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

FEATURE = Path("data/04_feature")
COPIED = ("ontology_candidates", "ontology_reviews")
SCORED = "revised"


def final_revisions(revisions: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """One row per chunk, the latest round, marked so the scorer reads its ontology.
    Returns (rows, counts of the original statuses that were re-marked)."""
    if revisions.empty:
        return revisions, {}
    rows = revisions.copy()
    if "round" in rows.columns:
        rows["_round"] = pd.to_numeric(rows["round"], errors="coerce").fillna(0).astype(int)
        rows = rows.sort_values("_round", kind="stable").drop(columns="_round")
    rows = rows.drop_duplicates("chunk_id", keep="last").reset_index(drop=True)
    status = rows["revision_status"].fillna("").astype(str)
    has_ontology = rows["ontology"].fillna("").astype(str).str.strip() != ""
    remark = has_ontology & ~status.str.startswith("agent_") & (status != SCORED)
    rows["pipeline_revision_status"] = status
    rows.loc[remark, "revision_status"] = SCORED
    return rows, status[remark].value_counts().to_dict()


def export_run(source: Path, out: Path) -> dict:
    report: dict = {"source": str(source), "out": str(out), "remarked": {}}
    for name in COPIED:
        files = sorted((source / FEATURE / name).glob("part_*.csv"))
        if not files:
            raise SystemExit(f"no {name} part files under {source / FEATURE}")
        (out / FEATURE / name).mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copyfile(f, out / FEATURE / name / f.name)
    rev_dir = out / FEATURE / "ontology_revisions"
    rev_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted((source / FEATURE / "ontology_revisions").glob("part_*.csv")):
        rows, remarked = final_revisions(pd.read_csv(f, dtype=str, encoding="utf-8"))
        rows.to_csv(rev_dir / f.name, index=False, encoding="utf-8")
        for k, n in remarked.items():
            report["remarked"][k] = report["remarked"].get(k, 0) + n
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", default=".", help="project folder or run archive (default: this project)")
    ap.add_argument("--out", required=True, help="new run folder for score_run.py (must not exist)")
    args = ap.parse_args()
    source, out = Path(args.source), Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists: choose a new folder")
    report = export_run(source, out)
    print(f"wrote {out}; latest-round rows re-marked '{SCORED}' by original status: {report['remarked']}")  # noqa: T201


if __name__ == "__main__":
    main()
