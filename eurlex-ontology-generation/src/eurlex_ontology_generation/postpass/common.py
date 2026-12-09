"""Shared pieces of the T19 post-passes: read a finished run, enumerate rules the way the scorer does, write a
derived run, call the LLM with a cache.

A derived run is a copy of a finished run in which only the final per-chunk ontologies are replaced. The frozen
scorer (runs/scripts/eval_gold/extract.py) reads ``data/04_feature/ontology_candidates`` and
``ontology_revisions`` (final = the revision when ``revision_status == "revised"``, else the candidate) and the chunk
text from ``ontology_reviews``; this module reads and writes exactly those files, so a derived run scores like an
extraction run without any extraction call.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import pandas as pd

from ..utils.run_tables import FINAL, final_revisions

# Same order and names as the scorer's extract.KINDS: the rule id "<chunk_id>#<n>" counts rules in this order.
RULE_KINDS = ("permissions", "prohibitions", "duties", "obligations")
RULE_TYPE = {"permissions": "permission", "prohibitions": "prohibition", "duties": "duty", "obligations": "duty"}
FEATURE_DIRS = ("ontology_candidates", "ontology_revisions", "ontology_reviews")


@dataclass
class Chunk:
    chunk_id: str
    celex: str
    text: str
    ontology: dict | None       # final ontology (revision if revised, else candidate); None if invalid
    source: str                 # revision | candidate | invalid


def _load(run: str | Path, d: str) -> pd.DataFrame:
    fs = sorted(glob.glob(f"{run}/data/04_feature/{d}/part_*.csv"))
    return pd.concat([pd.read_csv(f, dtype=str) for f in fs]).fillna("") if fs else pd.DataFrame()


def load_run(run: str | Path) -> list[Chunk]:
    """Final ontology and text of every chunk of a run, in the scorer's order."""
    cand = _load(run, "ontology_candidates").drop_duplicates("chunk_id", keep="last").set_index("chunk_id")
    rev = final_revisions(_load(run, "ontology_revisions"))
    revw = _load(run, "ontology_reviews")
    texts = dict(zip(revw.chunk_id, revw.text)) if len(revw) else {}
    out = []
    for cid, c in cand.iterrows():
        src, txt = "candidate", c.ontology
        if len(rev) and cid in rev.index and rev.loc[cid, FINAL]:
            src, txt = "revision", rev.loc[cid, "ontology"]
        try:
            onto = json.loads(txt) if txt else None
        except json.JSONDecodeError:
            onto = None
        if not isinstance(onto, dict):
            onto, src = None, "invalid"
        out.append(Chunk(cid, c.CELEX, texts.get(cid, ""), onto, src))
    return out


def iter_rules(onto: dict | None) -> Iterator[tuple[int, str, int, dict]]:
    """(n, kind, index within kind, rule) in the scorer's order; n gives the rule id ``<chunk_id>#<n>``."""
    rm = (onto or {}).get("rights_model") or {}
    n = 0
    for kind in RULE_KINDS:
        for i, r in enumerate(rm.get(kind) or []):
            if isinstance(r, dict):
                yield n, kind, i, r
                n += 1


def rule_line(kind: str, r: dict) -> str:
    """One rule as the post-pass prompts show it."""
    cons = " ; ".join(" ".join(str(c.get(k, "") or "") for k in ("left_operand", "operator", "right_operand", "unit")).strip()
                      for c in (r.get("constraints") or []) if isinstance(c, dict)) or "none"
    target = str(r.get("action_object") or "").strip()
    asset = str(r.get("asset") or "").strip()
    tgt = f"{target} [class {asset}]" if target and asset else (target or (f"[class {asset}]" if asset else "none"))
    return (f"{RULE_TYPE[kind]} | assignee: {r.get('party', '')} | action: {r.get('action', '')} "
            f"({r.get('action_label', '')}) | target: {tgt} | constraints: {cons}")


def without_rules(onto: dict, drop: set[tuple[str, int]]) -> dict:
    """A copy of ``onto`` without the rules at (kind, index)."""
    out = json.loads(json.dumps(onto))
    rm = out.get("rights_model") or {}
    for kind in RULE_KINDS:
        if isinstance(rm.get(kind), list):
            rm[kind] = [r for i, r in enumerate(rm[kind]) if (kind, i) not in drop]
    return out


def write_derived(base: str | Path, out: str | Path, new: dict[str, dict], meta: dict) -> Path:
    """Copy ``base``'s chunk outputs to ``out`` and replace the final ontology of the chunks in ``new``.

    The replaced ontology goes into both the candidate row and the revision row (status ``revised``), so the
    scorer reads it whatever the base's revision status was. Everything else (texts, reviews) is copied as is.
    """
    base, out = Path(base), Path(out)
    for d in FEATURE_DIRS:
        dst = out / "data" / "04_feature" / d
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(base / "data" / "04_feature" / d, dst)
    for d, status in (("ontology_candidates", None), ("ontology_revisions", "revised")):
        for f in sorted((out / "data" / "04_feature" / d).glob("part_*.csv")):
            df = pd.read_csv(f, dtype=str).fillna("")
            hit = df.chunk_id.isin(new)
            if not hit.any():
                continue
            df.loc[hit, "ontology"] = df.loc[hit, "chunk_id"].map(lambda c: json.dumps(new[c], ensure_ascii=False))
            if status:
                df.loc[hit, "revision_status"] = status
            df.to_csv(f, index=False, encoding="utf-8")
    for extra in ("conf_env", "git_head.txt", "t14_dev_sample.csv"):
        src = base / extra
        if src.is_dir() and not (out / extra).exists():
            shutil.copytree(src, out / extra)
        elif src.is_file():
            shutil.copy2(src, out / extra)
    (out / "derived.json").write_text(json.dumps({"base": str(base), **meta}, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    return out


# ------------------------------------------------------------------ LLM access
def load_env_file(path: str | None) -> None:
    """KEY=value lines into the environment (keys already set win). The values are never printed."""
    if not path or not Path(path).is_file():
        return
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def claude_backend(run: str | Path) -> dict:
    """The run's Claude backend block (conf_env/globals.yml, written by make_api_env.py)."""
    import yaml
    g = yaml.safe_load((Path(run) / "conf_env" / "globals.yml").read_text(encoding="utf-8"))
    return dict(g["llm_backends"]["claude"])


class JsonCache:
    """Append-only JSONL cache of LLM answers keyed by a hash of the request, shared by spot and full runs."""

    def __init__(self, path: str | Path):
        self.path, self.lock, self.data = Path(path), threading.Lock(), {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    d = json.loads(line)
                    self.data[d["key"]] = d["value"]
                except (json.JSONDecodeError, KeyError):
                    continue        # a torn line is skipped, never trusted

    @staticmethod
    def key(*parts: Any) -> str:
        return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def get_or(self, key: str, compute: Callable[[], Any]) -> tuple[Any, bool]:
        if key in self.data:
            return self.data[key], True
        value = compute()
        with self.lock:
            self.data[key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")
        return value, False
