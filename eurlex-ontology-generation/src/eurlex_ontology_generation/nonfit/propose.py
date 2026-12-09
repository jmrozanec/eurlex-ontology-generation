"""P2 end to end: logs -> cases -> clusters -> cards (seed + LLM) -> gate.

    uv run python -m eurlex_ontology_generation.nonfit.propose --logs <jsonl or glob> ... --out <dir>
        [--source evaluation/gold/source] [--gold-graph <T17 l1_gold.ttl>] [--cdm-props <cdm_props.csv>]
        [--llm off|spot|all] [--spot 3] [--model deepseek-v4-pro] [--env-file <file with DEEPSEEK_API_KEY>]
        [--max-cost 0.75] [--threshold 0.1] [--min-cases 2] [--no-reasoner]

Writes to <out>: cases.jsonl (every case, with why it was left out if it was), clusters.json,
cards.json (every card with its gate result; the dashboard reads this), rework.json (cards that failed,
with reasons), llm_calls.jsonl (one line per paid call: tokens, cost, errors) and summary.json.
LLM drafts are cached in llm_cards.jsonl by cluster id + case set, so rerunning never pays twice.
A cluster gets a card when it has >= min-cases cases, or one case with a model or gold explanation.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

from rdflib import Graph

from .cards import CardDraft, card_from_draft, draft_card, seed_cards, term_digest, write_cards
from .cases import ActTexts, build_cases, write_cases
from .cluster import Cluster, cluster_cases, write_clusters
from .gate import GateContext, gate_all
from .terms import TermRegistry

PRICE = {"deepseek-v4-pro": (1.32, 3.96), "deepseek-flash": (0.30, 1.20)}   # USD per 1M tokens, peak (FINDINGS, 2026-11-06)
DEEPSEEK_BACKEND = {"provider": "openai_compatible", "base_url": "https://api.deepseek.com",
                    "api_key_env": "DEEPSEEK_API_KEY", "structured_output": "json_object",
                    "extra_body": {"thinking": {"type": "disabled"}}, "timeout_s": 240, "max_retries": 2}


def off_peak(now: dt.datetime | None = None) -> bool:
    """DeepSeek half price: outside 01-04 and 06-10 UTC on weekdays (FINDINGS 'DeepSeek API')."""
    now = now or dt.datetime.now(dt.timezone.utc)
    if now.weekday() >= 5:
        return True
    return not (1 <= now.hour < 4 or 6 <= now.hour < 10)


def call_cost(model: str, prompt_tokens: int, output_tokens: int, half: bool) -> float:
    pin, pout = PRICE.get(model, PRICE["deepseek-v4-pro"])
    c = (prompt_tokens * pin + output_tokens * pout) / 1e6
    return c / 2 if half else c


def card_worthy(k: Cluster, cases: dict, min_cases: int) -> bool:
    return k.support_cases >= min_cases or any(cases[i].whys for i in k.case_ids)


def cache_key(k: Cluster) -> str:
    return k.cluster_id + ":" + hashlib.sha1("|".join(sorted(k.case_ids)).encode()).hexdigest()[:10]


def load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            prev = out.get(d["key"])
            if prev is not None:      # a retry: keep the cost of every paid call
                d["usage"]["cost_usd"] = d["usage"].get("cost_usd", 0) + prev["usage"].get("cost_usd", 0)
            out[d["key"]] = d
    return out


def load_env(path: str | None) -> None:
    if not path or os.environ.get("DEEPSEEK_API_KEY"):
        return
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"'))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default="evaluation/gold/source")
    ap.add_argument("--gold-graph", default=None)
    ap.add_argument("--cdm-props", default=None)
    ap.add_argument("--llm", choices=["off", "spot", "all"], default="off")
    ap.add_argument("--spot", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=None, help="cluster ids to draft (with --llm)")
    ap.add_argument("--model", default="deepseek-v4-pro")
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--max-cost", type=float, default=0.75)
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--min-cases", type=int, default=2)
    ap.add_argument("--no-reasoner", action="store_true")
    ap.add_argument("--retry-failed", action="store_true", help="call the LLM again for clusters whose cached draft failed")
    ap.add_argument("--runs", nargs="*", default=[], help="name=run_folder pairs, to show the rules extracted for each case")
    ap.add_argument("--gold-dir", default=None, help="gold CSV folder, to show the gold rule next to each case")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from ..ontology_build.schema import EXTENSION_PATH, EXTENSION_SHAPES_PATH, schema_graph
    from ..utils.rdf_validate import load_shapes

    cases = build_cases(a.logs, a.source)
    write_cases(cases, out / "cases.jsonl")
    by_id = {c.case_id: c for c in cases}
    if a.runs or a.gold_dir:
        from .rules import write_rules
        write_rules([c for c in cases if not c.excluded], dict(r.split("=", 1) for r in a.runs), a.gold_dir,
                    out / "rules.json")
    clusters = cluster_cases(cases, a.threshold)
    write_clusters(clusters, out / "clusters.json")
    worthy = [k for k in clusters if card_worthy(k, by_id, a.min_cases)]

    schema = schema_graph()
    registry = TermRegistry.load(schema, a.cdm_props)
    extension = Graph().parse(EXTENSION_PATH)
    ext_shapes = Graph().parse(EXTENSION_SHAPES_PATH)
    gold = Graph().parse(a.gold_graph) if a.gold_graph else None
    seeds = seed_cards(extension, ext_shapes, gold)

    # LLM drafts (cached)
    cache_path = out / "llm_cards.jsonl"
    cache = load_cache(cache_path)
    def needs_call(k: Cluster) -> bool:
        e = cache.get(cache_key(k))
        return e is None or (a.retry_failed and e.get("draft") is None)
    todo = [k for k in worthy if needs_call(k) and (a.only is None or k.cluster_id in a.only)]
    if a.llm == "spot":
        todo = todo[: a.spot]
    elif a.llm == "off":
        todo = []
    spent = sum(d.get("usage", {}).get("cost_usd", 0) for d in cache.values())
    if todo:
        load_env(a.env_file)
        digest = term_digest(schema)
        odrl, lrml = sorted(registry.odrl), sorted(registry.lrml)
        with cache_path.open("a", encoding="utf-8", newline="\n") as cfh, \
                (out / "llm_calls.jsonl").open("a", encoding="utf-8", newline="\n") as lfh:
            for k in todo:
                if spent >= a.max_cost:
                    print(f"stop: spent ${spent:.3f} >= max-cost ${a.max_cost}", file=sys.stderr)
                    break
                half = off_peak()
                try:
                    card, usage = draft_card(k, by_id, DEEPSEEK_BACKEND, a.model, digest, odrl, lrml)
                except Exception as exc:  # noqa: BLE001 - network / API error: log and go on
                    card, usage = None, {"model": a.model, "prompt_tokens": 0, "output_tokens": 0, "error": f"{type(exc).__name__}: {exc}"[:300]}
                usage["cost_usd"] = round(call_cost(a.model, usage["prompt_tokens"], usage["output_tokens"], half), 5)
                usage["off_peak"], usage["at"] = half, dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
                spent += usage["cost_usd"]
                lfh.write(json.dumps({"cluster_id": k.cluster_id, **usage}, ensure_ascii=False) + "\n")
                lfh.flush()
                entry = {"key": cache_key(k), "cluster_id": k.cluster_id, "usage": usage,
                         "draft": None if card is None else {f: getattr(card, f) for f in
                                                             ("name", "definition", "mapping", "tbox_ttl", "shape_ttl", "examples", "misfits")}}
                cfh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                cfh.flush()
                cache[entry["key"]] = entry
                print(f"{k.cluster_id}: {'ok' if card else 'FAILED ' + usage.get('error', '')[:80]} "
                      f"({usage['prompt_tokens']}+{usage['output_tokens']} tok, ${usage['cost_usd']:.4f}; total ${spent:.3f})", flush=True)

    llm_cards, failed_drafts = [], []
    for k in worthy:
        entry = cache.get(cache_key(k))
        if not entry:
            continue
        if entry["draft"] is None:
            failed_drafts.append({"cluster_id": k.cluster_id, "reason": entry["usage"].get("error", "no draft")})
            continue
        llm_cards.append(card_from_draft(CardDraft.model_validate(entry["draft"]), k, entry["usage"]))

    cards = seeds + sorted(llm_cards, key=lambda c: (-c.support_acts, -c.support_cases, c.card_id))
    ctx = GateContext(schema=schema, project_shapes=load_shapes(), extension_shapes=ext_shapes, registry=registry,
                      texts=ActTexts(a.source), cases=by_id, reasoner=not a.no_reasoner)
    gate_all(cards, ctx)
    write_cards(cards, out / "cards.json")
    rework = [{"card_id": c.card_id, "name": c.name, "reasons": c.gate["reasons"]} for c in cards if not c.gate["passed"]]
    rework += [{"card_id": f"C-{d['cluster_id']}", "name": "(no card: the draft did not parse)", "reasons": [d["reason"]]}
               for d in failed_drafts]
    (out / "rework.json").write_text(json.dumps(rework, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")

    kept = [c for c in cases if not c.excluded]
    calls_path = out / "llm_calls.jsonl"
    calls = [json.loads(x) for x in calls_path.read_text(encoding="utf-8").splitlines() if x.strip()] if calls_path.exists() else []
    summary = {
        "records_in": sum(len(c.record_ids) for c in cases), "cases": len(cases), "cases_kept": len(kept),
        "excluded": dict(collections.Counter(c.excluded for c in cases if c.excluded)),
        "acts": sorted({c.CELEX for c in kept}),
        "clusters": len(clusters), "clusters_card_worthy": len(worthy),
        "clusters_by_category": dict(collections.Counter(k.category for k in clusters)),
        "cards": {"seed": len(seeds), "llm": len(llm_cards), "draft_failed": len(failed_drafts)},
        "gate_passed": {"seed": sum(c.gate["passed"] for c in seeds), "llm": sum(c.gate["passed"] for c in llm_cards)},
        "gate_failed_by_check": dict(collections.Counter(k for c in cards for k, v in c.gate["checks"].items() if v["ok"] is not True)),
        "llm_cost_usd": round(sum(c["cost_usd"] for c in calls), 4),   # every paid call, retries included
        "llm_calls": len(calls), "threshold": a.threshold, "min_cases": a.min_cases, "model": a.model,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
