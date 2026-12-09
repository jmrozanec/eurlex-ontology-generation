"""Dollar cost of LLM calls from the usage ledger (LLM_USAGE_LOG, written by llm_client).

Prices are USD per 1M tokens at standard (non-batch) rates. Check them against the providers'
pricing pages before budgeting on them; an unknown model is priced at the most expensive
known rates so that a spend cap errs on the safe side.

Sources:
- Claude: platform.claude.com/docs/en/about-claude/pricing, read 2026-12-03 (5-minute cache
  writes 1.25x input; cache hits 0.05x on Sonnet 5.5 / Opus 5.5, 0.1x on Haiku 5.5).
- DeepSeek: api-docs.deepseek.com/quick_start/pricing, read 2026-11-06 (FINDINGS.md), peak rates;
  the cache-hit rate was not recorded, so cache reads are priced as normal input (an upper bound).
"""
from __future__ import annotations

import json
from pathlib import Path

PRICES: dict[str, dict[str, float]] = {
    "claude-sonnet-5-5": {"input": 2.00, "cache_write": 2.50, "cache_read": 0.10, "output": 10.00},
    "claude-opus-5-5": {"input": 4.00, "cache_write": 5.00, "cache_read": 0.20, "output": 20.00},
    # prompts up to 100K tokens; longer prompts cost $0.50 / $2.50
    "claude-haiku-5-5": {"input": 0.10, "cache_write": 0.125, "cache_read": 0.01, "output": 0.50},
    "deepseek-v4-pro": {"input": 1.32, "cache_write": 1.32, "cache_read": 1.32, "output": 3.96},
    "deepseek-flash": {"input": 0.30, "cache_write": 0.30, "cache_read": 0.30, "output": 1.20},
}
_FALLBACK = {k: max(p[k] for p in PRICES.values()) for k in ("input", "cache_write", "cache_read", "output")}


def price(model: str) -> dict[str, float]:
    return PRICES.get(model, _FALLBACK)


# Message Batches API: "50% discount on both input and output tokens", cache prices included (they stack);
# 1-hour cache writes cost 2x the input price (5-minute writes 1.25x). Source: platform.claude.com/docs/en/
# build-with-claude/batch-processing and .../prompt-caching, read 2026-12-03.
BATCH_FACTOR = 0.5
CACHE_1H_FACTOR = 2.0


def row_cost(row: dict) -> float:
    p = price(row.get("model", ""))
    usd = sum(row.get(k, 0) * p[k] for k in ("input", "cache_write", "cache_read", "output"))
    usd += row.get("cache_write_1h", 0) * p["input"] * CACHE_1H_FACTOR
    return usd / 1e6 * (BATCH_FACTOR if row.get("batch") else 1.0)


def ledger_cost(path: str | Path) -> dict:
    """Totals of a usage ledger: calls, tokens per kind, USD, and models seen."""
    tot = {"calls": 0, "input": 0, "cache_write": 0, "cache_write_1h": 0, "cache_read": 0, "output": 0,
           "usd": 0.0, "models": {}, "refusals": 0, "batch_calls": 0}
    path = Path(path)
    if not path.exists():
        return tot
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tot["calls"] += 1
        tot["batch_calls"] += bool(row.get("batch"))
        for k in ("input", "cache_write", "cache_write_1h", "cache_read", "output"):
            tot[k] += row.get(k, 0)
        tot["usd"] += row_cost(row)
        m = row.get("model", "?")
        tot["models"][m] = tot["models"].get(m, 0) + 1
        tot["refusals"] += row.get("stop") == "refusal"
    return tot
