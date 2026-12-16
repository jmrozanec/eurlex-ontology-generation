"""Progress of the run for the viewer: how far the pipeline got (batches, chunks per step and
review round), which chunks are not yet in the merge, what the cleanup removed, the logged chunk
problems and the curation decisions. Pure Python, reads only.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from ..utils.run_tables import FINAL, final_revisions
from .data import RunPaths, _jsonl, read_parts

BATCH_STATUSES = ("completed", "running", "failed", "pending")
AGENT_FINAL = "agent_final"  # revision row written by the extraction agent (--mode agent)


def _truthy(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().str.lower().isin(("true", "1", "yes"))


def final_chunks(revisions: pd.DataFrame) -> list[str]:
    """Chunks whose latest revision holds the ontology that goes to the merge.

    utils/run_tables.final_revisions (shared with the scorer export) leaves out agent rows,
    because agent runs are scored on their candidate; the merge reads them all the same, so
    here an `agent_final` row with an ontology counts as final too."""
    if revisions.empty:
        return []
    done = final_revisions(revisions)
    agent = (done["revision_status"].fillna("").astype(str) == AGENT_FINAL) & \
        (done["ontology"].fillna("").astype(str).str.strip() != "")
    return sorted(done.index[done[FINAL] | agent])


def _rounds(df: pd.DataFrame) -> pd.Series:
    return pd.to_numeric(df.get("round", pd.Series(0, index=df.index)), errors="coerce").fillna(0).astype(int)


@dataclass
class Progress:
    paths: RunPaths
    manifest: pd.DataFrame = field(default_factory=pd.DataFrame)
    candidates: pd.DataFrame = field(default_factory=pd.DataFrame)
    reviews: pd.DataFrame = field(default_factory=pd.DataFrame)
    revisions: pd.DataFrame = field(default_factory=pd.DataFrame)
    removed: pd.DataFrame = field(default_factory=pd.DataFrame)
    issues: pd.DataFrame = field(default_factory=pd.DataFrame)
    coverage: dict[str, dict] = field(default_factory=dict)  # part_000 / global -> coverage report
    merged_chunks: set[str] | None = None  # None: no merge output in this run
    decisions: list[dict] = field(default_factory=list)

    # ---------------------------------------------------------- batches
    def batches(self) -> dict:
        """Batches and chunks per manifest status, and the share of chunks completed."""
        m = self.manifest
        if m.empty:
            return {}
        chunks = pd.to_numeric(m.get("chunk_count", pd.Series(0, index=m.index)), errors="coerce").fillna(0)
        status = m["status"].fillna("pending").astype(str)
        out = {"batches": {s: int((status == s).sum()) for s in BATCH_STATUSES},
               "chunks": {s: int(chunks[status == s].sum()) for s in BATCH_STATUSES},
               "total_batches": len(m), "total_chunks": int(chunks.sum())}
        out["done"] = out["chunks"]["completed"] / out["total_chunks"] if out["total_chunks"] else 0.0
        return out

    def problem_batches(self) -> pd.DataFrame:
        m = self.manifest
        if m.empty:
            return m
        return m[m["status"].isin(("failed", "running"))]

    # ---------------------------------------------------------- chunks through the steps
    def steps(self) -> dict[str, int]:
        """Distinct chunks that reached each step; approved = approved by their latest review."""
        out = {"generated": self.candidates["chunk_id"].nunique() if not self.candidates.empty else 0,
               "reviewed": self.reviews["chunk_id"].nunique() if not self.reviews.empty else 0,
               "revised": 0, "approved": 0, "final_ontology": 0}
        if not self.revisions.empty:
            status = self.revisions["revision_status"].fillna("").astype(str)
            out["revised"] = self.revisions.loc[status == "revised", "chunk_id"].nunique()
            out["final_ontology"] = len(final_chunks(self.revisions))
        if not self.reviews.empty:
            latest = self.reviews.assign(_r=_rounds(self.reviews)).sort_values("_r", kind="stable") \
                .drop_duplicates("chunk_id", keep="last")
            out["approved"] = int(_truthy(latest["approved"]).sum())
        return out

    def rounds(self) -> pd.DataFrame:
        """Per review round: chunks reviewed and approved; per revision round: what the reviser did."""
        rows: dict[int, dict] = {}
        if not self.reviews.empty:
            for rnd, g in self.reviews.assign(_r=_rounds(self.reviews)).groupby("_r"):
                rows.setdefault(int(rnd), {})
                rows[int(rnd)].update(reviewed=g["chunk_id"].nunique(), approved=int(_truthy(g["approved"]).sum()))
        if not self.revisions.empty:
            for rnd, g in self.revisions.assign(_r=_rounds(self.revisions)).groupby("_r"):
                counts = g["revision_status"].fillna("").astype(str).value_counts()
                rows.setdefault(int(rnd), {})
                rows[int(rnd)].update({f"revision {k or '?'}": int(v) for k, v in counts.items()})
        table = pd.DataFrame([{"round": r, **v} for r, v in sorted(rows.items())])
        return table.fillna(0).astype(int) if not table.empty else table

    # ---------------------------------------------------------- merge
    def partitions(self) -> pd.DataFrame:
        """One row per part CSV: chunks, approved, merged or not, coverage of the merge."""
        parts: dict[str, dict] = {}
        for name, df in (("generated", self.candidates), ("reviewed", self.reviews)):
            if df.empty or "_part" not in df.columns:
                continue
            for part, g in df.groupby("_part"):
                parts.setdefault(part, {})[name] = g["chunk_id"].nunique()
        for part in self.coverage:
            if part != "global":
                parts.setdefault(part, {})
        rows = []
        for part, v in sorted(parts.items()):
            cov = self.coverage.get(part) or {}
            rows.append({"part": part, "generated": v.get("generated", 0), "reviewed": v.get("reviewed", 0),
                         "merged": bool(cov), "coverage": cov.get("coverage"),
                         "source_concepts": cov.get("source_concepts"), "dropped": cov.get("dropped"),
                         "silent_losses": len(cov.get("silent_losses") or []) if cov else None})
        return pd.DataFrame(rows)

    def waiting_for_merge(self) -> list[str]:
        """Chunks with a final revision that the partition merge has not seen yet
        (empty when the run has no merge output: then nothing can be said)."""
        if self.merged_chunks is None:
            return []
        return [c for c in final_chunks(self.revisions) if c not in self.merged_chunks]

    def dropped_concepts(self) -> pd.DataFrame:
        rows = []
        for part, cov in sorted(self.coverage.items()):
            for d in cov.get("dropped_concepts") or []:
                rows.append({"merge": part, "name": d.get("name"), "reason": d.get("reason"),
                             "chunks": ", ".join(d.get("chunks") or [])})
        return pd.DataFrame(rows)

    # ---------------------------------------------------------- removed, issues, decisions
    def removed_by_code(self) -> pd.DataFrame:
        if self.removed.empty:
            return self.removed
        return (self.removed.groupby(["stage", "code"]).size().reset_index(name="items")
                .sort_values("items", ascending=False, kind="stable"))

    def decision_counts(self) -> pd.DataFrame:
        if not self.decisions:
            return pd.DataFrame()
        df = pd.DataFrame([{"type": d.get("type", "?"), "status": d.get("status", "?")} for d in self.decisions])
        return df.groupby(["type", "status"]).size().unstack(fill_value=0).reset_index()

    def last_update(self) -> datetime | None:
        """Most recent modification among the run's files."""
        sig = self.paths.signature()
        return datetime.fromtimestamp(max(t for _, t in sig) / 1e9) if sig else None


def _with_part(paths: RunPaths, name: str, columns: list[str]) -> pd.DataFrame:
    frames = []
    for p in paths.parts(name):
        df = read_parts([p], columns)
        frames.append(df.assign(_part=p.stem))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=[*columns, "_part"])


def merged_chunk_ids(paths: RunPaths, coverage: dict[str, dict]) -> set[str] | None:
    """Chunks the partition merge has seen: `chunk_reviews` of its provenance files, plus the
    chunks named in the coverage `concept_mapping`. None when the run has neither."""
    found: set[str] = set()
    seen_any = False
    d = paths.dirs.get("merge_provenance")
    if d:
        for p in sorted(d.glob("part_*.json")):
            seen_any = True
            found |= set(json.loads(p.read_text(encoding="utf-8")).get("chunk_reviews") or {})
    for part, cov in coverage.items():
        if part != "global":
            seen_any = True
            found |= {m.get("source_id") for m in cov.get("concept_mapping") or [] if m.get("source_id")}
    return found if seen_any else None


def load_progress(root) -> Progress:
    paths = RunPaths.discover(root)
    coverage = {}
    if paths.dirs.get("merge_coverage"):
        for p in sorted(paths.dirs["merge_coverage"].glob("*.json")):
            coverage[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    manifest = (pd.read_csv(paths.files["batch_manifest"], dtype=str, keep_default_na=False,
                            usecols=lambda c: c in ("batch_id", "chunk_count", "status"))
                if paths.files["batch_manifest"] else pd.DataFrame())
    issues = (pd.read_csv(paths.files["chunk_issues"], dtype=str, keep_default_na=False)
              if paths.files["chunk_issues"] else pd.DataFrame())
    return Progress(
        paths=paths, manifest=manifest, issues=issues, coverage=coverage,
        candidates=_with_part(paths, "candidates", ["batch_id", "chunk_id", "CELEX"]),
        reviews=_with_part(paths, "reviews", ["batch_id", "chunk_id", "round", "approved"]),
        revisions=read_parts(paths.parts("revisions"), ["chunk_id", "round", "revision_status", "ontology"]),
        removed=read_parts(paths.parts("removed_items"),
                           ["code", "detail", "actor", "target", "stage", "round", "chunk_id", "celex", "status"]),
        merged_chunks=merged_chunk_ids(paths, coverage),
        decisions=_jsonl(paths.files["decisions"]),
    )
