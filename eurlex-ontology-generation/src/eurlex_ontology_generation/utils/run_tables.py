"""Which revision row holds a chunk's final ontology in a finished run folder.

Shared by the T19 post-passes (postpass/common.py) and the non-fit scan (nonfit/scan.py), so both read
the same final ontology as the scorer does.

- Runs with a ``round`` column (PR #6 pipeline: one revision row per chunk and round): the latest round
  is final whenever it has an ontology and is not an agent row. Its status may be
  ``skipped_not_required``, ``skipped_stalled`` and the like; scripts/export_scorer_run.py marks such
  rows ``revised`` before scoring, and this module reads them the same way, so a run folder and its
  export give the same final ontologies.
- Older runs (no ``round``): the last row of the chunk, final only when ``revision_status == "revised"``
  (the frozen scorer's own rule; unchanged so earlier derived runs reproduce).
"""
from __future__ import annotations

import pandas as pd

FINAL = "_final"


def final_revisions(rev: pd.DataFrame) -> pd.DataFrame:
    """One revision row per chunk, indexed by chunk_id, with a boolean column ``_final``."""
    if rev.empty:
        return rev
    rows = rev.copy()
    status = rows["revision_status"].fillna("").astype(str)
    if "round" in rows.columns:
        order = pd.to_numeric(rows["round"], errors="coerce").fillna(0)
        rows = rows.assign(_order=order).sort_values("_order", kind="stable").drop(columns="_order")
        status = rows["revision_status"].fillna("").astype(str)
        has_ontology = rows["ontology"].fillna("").astype(str).str.strip() != ""
        rows[FINAL] = has_ontology & ~status.str.startswith("agent_")
    else:
        rows[FINAL] = status == "revised"
    return rows.drop_duplicates("chunk_id", keep="last").set_index("chunk_id")
