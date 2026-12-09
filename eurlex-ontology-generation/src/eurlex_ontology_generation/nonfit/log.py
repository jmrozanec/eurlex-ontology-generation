"""Per-act non-fit log written while a run is going (the agent's `report_nonfit` tool).

One JSONL file per CELEX, ``<log_dir>/<CELEX>.jsonl``, the same place and format
``nonfit.scan`` writes. Records carry their chunk, so re-running a chunk first
drops what this writer wrote for it before (idempotent resume, as ActMemory
does). Records of other detectors in the same file are kept untouched.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

from .record import NonFitRecord, read_jsonl


class NonFitLog:
    def __init__(self, celex: str, log_dir: str | Path | None, detector: str = "report_nonfit"):
        self.celex, self.detector = celex, detector
        self.path = Path(log_dir) / f"{celex}.jsonl" if log_dir else None
        self.records: list[NonFitRecord] = read_jsonl(self.path) if self.path and self.path.exists() else []

    def own(self, chunk_id: str | None = None) -> list[NonFitRecord]:
        return [r for r in self.records if r.detector == self.detector and (chunk_id is None or r.chunk_id == chunk_id)]

    def forget_chunk(self, chunk_id: str) -> None:
        self.records = [r for r in self.records if not (r.detector == self.detector and r.chunk_id == chunk_id)]

    def add(self, rec: NonFitRecord) -> bool:
        """Add or replace (same id). Returns True if it replaced an earlier record."""
        before = len(self.records)
        self.records = [r for r in self.records if r.id != rec.id]
        self.records.append(rec)
        return len(self.records) == before

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(asdict(r), ensure_ascii=False) + "\n" for r in self.records),
                       encoding="utf-8", newline="\n")
        os.replace(tmp, self.path)
