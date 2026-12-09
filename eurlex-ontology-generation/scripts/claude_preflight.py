"""Preflight a Claude env on at most 5 chunks before a paid sample run.

Checks, in order, and stops at the first failure:
  1. the key is present (ANTHROPIC_API_KEY, or the KEY=value file in ANTHROPIC_ENV_FILE / --key-file;
     never printed) and the model is served (Models API);
  2. the generation step on --chunks chunks (default 3): stop reason, tokens, valid JSON, rule counts;
  3. the extraction agent on --agent-chunks chunks of one act (default 2): status, steps, tool calls,
     cache hits (only if the env has an ontology_agent block).
Every call goes to <out>/llm_usage.jsonl; the run is capped at --cap-usd (default 0.50) and the
total cost is printed at the end. Outputs go to --out only, not to data/04_feature.

Usage (from the project folder):
  ANTHROPIC_ENV_FILE=/e/EurLex/.secrets/anthropic.env \
  uv run --no-sync python scripts/claude_preflight.py --env api_claude --out ../../runs/<date>_claude-preflight
"""
import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd


def load_key(env_name: str, key_file: str | None) -> None:
    path = key_file or os.environ.get("ANTHROPIC_ENV_FILE")
    if not os.environ.get(env_name) and path and Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    if not os.environ.get(env_name):
        raise SystemExit(f"{env_name} is not set (environment, ANTHROPIC_ENV_FILE or --key-file)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="api_claude")
    ap.add_argument("--out", required=True)
    ap.add_argument("--key-file", default=None)
    ap.add_argument("--chunks", type=int, default=3)
    ap.add_argument("--agent-chunks", type=int, default=2)
    ap.add_argument("--cap-usd", type=float, default=0.50)
    args = ap.parse_args()
    if args.chunks + args.agent_chunks > 5:
        raise SystemExit("at most 5 chunks in a preflight")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["LLM_USAGE_LOG"] = str(out / "llm_usage.jsonl")
    os.environ["LLM_SPEND_CAP_USD"] = str(args.cap_usd)

    from eurlex_ontology_generation.agent.workbench import load_parameters
    from eurlex_ontology_generation.pipelines.ontology_generation.nodes import generate_partial_ontologies
    from eurlex_ontology_generation.utils.llm_client import _claude_client
    from eurlex_ontology_generation.utils.llm_pricing import ledger_cost

    params = load_parameters(Path("."), env=args.env)
    p = params["ontology_generation"]
    backend = p["llm_backend"]
    if backend.get("provider") != "anthropic":
        raise SystemExit(f"env {args.env}: ontology_generation does not use the anthropic provider")
    load_key(backend["api_key_env"], args.key_file)
    model = p["model"]
    info = _claude_client(backend).models.retrieve(model)
    print(f"key {backend['api_key_env']}: present; model {info.id} served "
          f"(max input {getattr(info, 'max_input_tokens', '?')}, max output {getattr(info, 'max_tokens', '?')}); "
          f"thinking={backend.get('thinking')} effort={backend.get('effort')}")

    manifest = pd.read_csv("data/03_primary/chunk_partition_manifest.csv")
    part = pd.read_csv(manifest.iloc[0]["file_path"], encoding="utf-8")

    # 2. generation
    if args.chunks:
        gen = generate_partial_ontologies(
            part.head(args.chunks), 0, model, p["temperature"], p["system_prompt"], p["user_prompt_template"],
            p["json_mode"], backend, p["structured_output"], p["vocabulary_path"], p.get("num_ctx"), p.get("seed"))
        gen.to_csv(out / "generation.csv", index=False, encoding="utf-8")
        for r in gen.itertuples():
            onto = json.loads(r.ontology)
            rules = {k: len(v) for k, v in (onto.get("rights_model") or {}).items() if isinstance(v, list)}
            print(f"generate {r.chunk_id}: done_reason={r.done_reason} prompt={r.prompt_tokens} "
                  f"output={r.output_tokens} valid_json={'error' not in onto} rules={rules}")

    # 3. agent, on the first act of the partition with enough chunks
    if args.agent_chunks and "ontology_agent" in params:
        from eurlex_ontology_generation.pipelines.ontology_agent.nodes import agent_extract_batch

        agent = dict(params["ontology_agent"])
        for key in ("memory_dir", "traces_dir", "nonfit_dir", "candidates_directory", "revisions_directory",
                    "reviews_directory"):
            agent[key] = str(out / "agent" / key)
        counts = part["CELEX"].value_counts()
        celex = counts[counts >= args.agent_chunks].index[0]
        batch = part[part["CELEX"] == celex].sort_values("chunk_number").head(args.agent_chunks)
        gp = params["ontology_generation"]
        res = agent_extract_batch(batch, manifest, 0, agent.get("batch_group_size", 1000), agent,
                                  gp["system_prompt"], gp["user_prompt_template"], gp["vocabulary_path"])
        print(f"agent {celex} x{args.agent_chunks}: {res}")
        cand = pd.read_csv(Path(agent["candidates_directory"]) / "part_000.csv", encoding="utf-8")
        cols = ["chunk_id", "agent_status", "agent_steps", "agent_submits", "agent_tool_calls", "prompt_tokens",
                "cache_hit_tokens", "output_tokens", "detail"]
        print(cand[[c for c in cols if c in cand.columns]].to_string(index=False))

    t = ledger_cost(out / "llm_usage.jsonl")
    print(f"cost {t['usd']:.4f} USD over {t['calls']} calls: input {t['input']}, cache write {t['cache_write']}, "
          f"cache read {t['cache_read']}, output {t['output']}, refusals {t['refusals']}")


if __name__ == "__main__":
    sys.exit(main())
