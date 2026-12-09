"""Print what a run's LLM calls cost, from its usage ledger; exit 2 if the spend reached the cap.

Replaces the DeepSeek balance check for providers without a balance endpoint (Claude):
run_sample.sh writes every call to <run folder>/llm_usage.jsonl and checks this before each act.

Usage: uv run --no-sync python scripts/llm_spend.py <llm_usage.jsonl> [cap_usd]
"""
import sys

from eurlex_ontology_generation.utils.llm_pricing import ledger_cost

if len(sys.argv) < 2:
    raise SystemExit(__doc__)
t = ledger_cost(sys.argv[1])
print(f"{t['usd']:.4f}")
print(f"calls={t['calls']} batch_calls={t['batch_calls']} input={t['input']} cache_write={t['cache_write']} "
      f"cache_write_1h={t['cache_write_1h']} cache_read={t['cache_read']} output={t['output']} "
      f"refusals={t['refusals']} models={t['models']}", file=sys.stderr)
sys.exit(2 if len(sys.argv) > 2 and t["usd"] >= float(sys.argv[2]) else 0)
