"""P2/P3: the rules next to each case, for the dashboard's case table.

- *extracted*: what the agent / pipeline made of the provision. Rules the detectors linked to the record
  come first (``how = linked``); when no rule was linked, the rule of the same chunk whose words overlap the
  quote most is shown (``how = word overlap``), since extracted rules carry no quote of their own.
- *gold*: the gold rows of the act whose quote overlaps the case quote (reference only).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .cases import Case
from .evaluate import quotes_overlap
from .record import norm

_RULE_KEYS = ("action", "action_label", "party", "asset", "action_object", "provision", "constraints")
_KINDS = ("permissions", "prohibitions", "duties", "obligations")


def _compact(rule: dict) -> dict:
    return {k: rule[k] for k in _RULE_KEYS if rule.get(k) not in (None, "", [])}


def _rule_words(rule: dict) -> set[str]:
    parts = [str(rule.get(k, "")) for k in ("action_label", "party", "action_object")]
    parts += [str(c.get("right_operand", "")) for c in rule.get("constraints") or [] if isinstance(c, dict)]
    return set(norm(" ".join(parts).replace("_", " ")).split())


def extracted_rules(cases: list[Case], runs: dict[str, str], per_case: int = 3) -> dict[str, list[dict]]:
    from .scan import load_run
    chunks: dict[tuple[str, str], tuple[dict | None, str]] = {}
    for name, folder in runs.items():
        df = load_run(folder)
        for cid, onto, text in zip(df.chunk_id, df.ontology, df.text):
            chunks[(name, cid)] = (onto, text)
    out: dict[str, list[dict]] = {}
    for c in cases:
        rows: list[dict] = []
        for ref in c.linked_rules:
            run, rid = ref.split("|", 1)
            cid, kind, i = (rid.split("#") + ["", ""])[:3]
            onto = chunks.get((run, cid), (None, ""))[0] or {}
            lst = ((onto.get("rights_model") or {}).get(kind) or [])
            if i.isdigit() and int(i) < len(lst) and isinstance(lst[int(i)], dict):
                rows.append({"run": run, "rule_id": rid, "kind": kind, "how": "linked", "rule": _compact(lst[int(i)])})
        if not rows:
            q = set(norm(c.quote).split())
            for ref in c.chunk_ids:
                run, cid = ref.split("|", 1)
                if run not in runs:
                    continue
                onto = chunks.get((run, cid), (None, ""))[0] or {}
                best = []
                for kind in _KINDS:
                    for i, r in enumerate(((onto.get("rights_model") or {}).get(kind) or [])):
                        if isinstance(r, dict):
                            w = _rule_words(r)
                            share = len(w & q) / max(1, len(w))
                            best.append((share, kind, i, r))
                best.sort(key=lambda x: -x[0])
                if best and best[0][0] >= 0.5:
                    share, kind, i, r = best[0]
                    rows.append({"run": run, "rule_id": f"{cid}#{kind}#{i}", "kind": kind,
                                 "how": f"word overlap {share:.0%}", "rule": _compact(r)})
        out[c.case_id] = rows[:per_case]
    return out


def gold_rules(cases: list[Case], gold_dir: str | Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    cache: dict[str, list[dict]] = {}
    for c in cases:
        if c.CELEX not in cache:
            p = Path(gold_dir) / f"{c.CELEX}.csv"
            cache[c.CELEX] = list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []
        q = norm(c.quote)
        out[c.case_id] = [
            {k: g.get(k, "") for k in ("gold_id", "article", "rule_type", "assignee", "action", "target",
                                        "constraints", "exception_of", "flags")}
            for g in cache[c.CELEX] if quotes_overlap(q, norm(g.get("quote", "")))][:4]
    return out


def write_rules(cases: list[Case], runs: dict[str, str], gold_dir: str | Path | None, path: str | Path) -> None:
    ext = extracted_rules(cases, runs) if runs else {}
    gold = gold_rules(cases, gold_dir) if gold_dir else {}
    data = {c.case_id: {"extracted": ext.get(c.case_id, []), "gold": gold.get(c.case_id, [])} for c in cases}
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
