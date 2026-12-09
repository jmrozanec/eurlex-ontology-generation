# Running the pipeline and the extraction agent on DeepSeek

How to reproduce the scored runs in `evaluation/README.md`: the generate → review → revise pipeline on an API model, and the extraction agent that replaces those three steps. Commands are for bash (Git Bash on Windows) from the project folder (the one with `pyproject.toml`).

## 1. One-time setup
```
uv sync --extra reasoner --extra dev --extra agent   # a plain `uv sync` removes the extras again
```
- **Corpus and chunks** (not in git): put Kaggle `puskas78/eurlex-dataset` → `EurLex_all.csv` in `data/01_raw/`, then
  `uv run kedro run --pipelines eurlex_ingestion,eurlex_chunking,chunk_storage` (about 2 min, ~5 GB on disk).
  With 2000/200 chunking this rebuilds the 890,331 chunks and leaves the committed `chunk_partition_manifest.csv` byte-identical; the sample's batch ids refer to this chunking.
- **Key**: `export DEEPSEEK_API_KEY=...`, or keep it in a `KEY=value` file outside the repo and `export DEEPSEEK_ENV_FILE=/path/to/deepseek.env`. Nothing in the repo stores a key; configs only name the variable (`api_key_env: DEEPSEEK_API_KEY`).
- **Ollama** is still needed for the merge step's embeddings (`all-minilm`); generation, review, revision and the agent run on the API.

## 2. Make the API env
Kedro merges env config destructively per top-level key, so the env copies every `conf/base/parameters*.yml` and only swaps model and backend for the LLM steps:
```
uv run --no-sync python scripts/make_api_env.py --env api_deepseek --backend deepseek --model deepseek-v4-pro \
    --agent-skills-dir agent_skills_lib002
```
- Regenerate after any change to `conf/base` (generated envs are git-ignored).
- `--agent-skills-dir agent_skills_lib002` = the frozen skill library of the scored agent run; leave it out to use `agent_skills` (the library the learning phase writes to).
- Settings that matter, already in the generated profile: thinking **disabled** (on by default it adds ~7k reasoning tokens per call and multiplies cost ~5×); `structured_output: json_object` (DeepSeek rejects `json_schema`); seed 42, temperature 0.1.

## 3. Run the 11-act sample
Use a clean checkout or `git worktree` per run: outputs are upserted into the project's `data/04_feature/` folders. Run a copy of the driver, not the file itself (bash reads a script while running it).
```
cp scripts/run_sample.sh /tmp/run_sample.sh
# pipeline: generate -> review -> revise (2 review rounds)
RUNS_DIR=../../eurlex-runs bash /tmp/run_sample.sh . fix5-repro api_deepseek
# extraction agent instead of the three LLM steps
MODE=agent RUNS_DIR=../../eurlex-runs bash /tmp/run_sample.sh . agent-repro api_deepseek
```
- Before each act the driver checks the DeepSeek balance (`scripts/deepseek_balance.py`) and stops under `BALANCE_FLOOR_USD` (default 0.75).
- `SKIP_MERGE=1` stops after the batches; the scorer needs only the chunk-level outputs. Without it the driver also runs merge, refinement and Turtle/SHACL/HermiT export.
- The run folder gets the outputs, `driver.log`, the git head and a copy of the env config.
- Cost and time on the 100-chunk sample (deepseek-v4-pro, thinking off): pipeline ≈ $1.6–2.5 and ~50 min; agent ≈ $1.1. Off-peak hours are half price (see DeepSeek's pricing page).

## 4. Score
```
cd evaluation/scorer
uv run --no-project --with pandas --with scikit-learn --with tabulate python score_run.py \
    fix5=<run folder> agent=<run folder> --out scores/compare.md
```
Then `paired_compare.py` to see whether a difference is beyond noise (±6 points on M1 between seeds). Details, metrics and reference scores: `evaluation/README.md`.

## 5. Pitfalls we hit
- The runner only picks batches whose status in `data/03_primary/chunk_batch_manifest.csv` is `pending` or `failed`; `--from-round n` reruns completed batches from a revision round.
- A chunk cut off at the output cap fails alone, not its batch; every unclean chunk is logged under `logs/batches`.
- Same chunk, same seed can still give different text on a rerun (seen on local Ollama); compare runs on metrics, not on bytes.
- If the chunking changes (for example a new chunk size), the batch ids in `evaluation/samples/t3_sample.csv` no longer point at the same acts: recompute `bmin`/`bmax` for each CELEX before running.

## 7. Running on Claude instead of DeepSeek
Everything above works the same with the Claude backend; only the env, the key and the money check differ.
```
uv sync --extra reasoner --extra dev --extra agent --extra claude
uv run --no-sync python scripts/make_api_env.py --env api_claude --backend claude --model claude-sonnet-5-5 \
    --agent-skills-dir agent_skills_lib002
export ANTHROPIC_ENV_FILE=/path/outside/repo/anthropic.env      # one line: ANTHROPIC_API_KEY=sk-ant-...
uv run --no-sync python scripts/claude_preflight.py --env api_claude --out ../../eurlex-runs/claude-preflight
SPEND_CAP_USD=12 RUNS_DIR=../../eurlex-runs bash /tmp/run_sample.sh . fix5-claude api_claude
SPEND_CAP_USD=8 MODE=agent RUNS_DIR=../../eurlex-runs bash /tmp/run_sample.sh . agent-claude api_claude
```
- **Model**: `claude-sonnet-5-5` with thinking off (`thinking: {type: between_tools}`, Sonnet 5.5's lowest setting; `disabled` is rejected) and `effort: medium` (`--effort low|medium|high`). The same profile drives generation, review, revision, the agent and the alias pair judge.
- **Not like DeepSeek**: the Claude API accepts no `temperature` and no `seed`, so the steps' 0.1 / 42 are ignored and runs are not seed-pinned (expect more run-to-run variation; calibrate noise before paired comparisons). Forced tool choice is rejected, so the agent's last two "submit only" turns send `tool_choice: auto` plus a system notice naming `submit_ontology`.
- **Structured output** is enforced by the decoder (`output_config.format`), unlike DeepSeek's `json_object`; if a schema is ever rejected, the call falls back to the schema in the system prompt (logged once).
- **Prompt caching**: the system prompt (and the agent's growing history) is cached; cache reads cost 0.05× input on Sonnet 5.5.
- **Money**: Anthropic has no balance endpoint. Every API call (any provider) is written to `<run folder>/llm_usage.jsonl`; `scripts/llm_spend.py` prices it (`utils/llm_pricing.py`). `SPEND_CAP_USD` is required for Claude envs: the driver stops before the next act once the spend reaches it, and each call is refused past it (`LLM_SPEND_CAP_USD`). A workspace spend limit in the Claude Console is the outer cap.
- **Scorer**: the frozen scorer's LLM judge still calls DeepSeek (`evaluation/scorer/judge.py`); scoring a Claude run needs the DeepSeek key unless a new judge version is calibrated.

### 7.1 Batch mode (Message Batches API, half price), opt-in per run
```
CLAUDE_BATCH=1 SPEND_CAP_USD=8 SKIP_MERGE=1 RUNS_DIR=../../eurlex-runs bash /tmp/run_sample.sh . fix5-claude-batch api_claude
```
- **What changes**: generate, review and revise send their calls through the Message Batches API: every token at 50%, cache prices included. Unset (or `0`), every call is synchronous as before. The agent, the merge's pair judge and the scorer always stay synchronous; `MODE=agent` with `CLAUDE_BATCH=1` is refused.
- **When to use it**: full samples (the 11 tuning or 12 dev acts and larger), where the run is slow anyway. Not for spot tests, derived-run checks or anything under about 30 chunks: there every step waits for a batch (minutes, up to the 24-hour limit) instead of seconds.
- **How it runs**: `run_sample.sh` makes one runner call over all of the sample's Kedro batches (`--batch-ids`), `BATCH_PARALLEL` (default 13) at a time. Inside each `kedro run`, `llm_client` collects the step's calls and sends them as one API batch once none has arrived for 2 s (`CLAUDE_BATCH_WINDOW_S`), then polls it every 30 s (`CLAUDE_BATCH_POLL_S`). So a run waits about once per step (generate, review, revise, review, …), not once per step and Kedro batch.
- **Failures**: a server-side error is resubmitted (up to `max_retries`), an expired request once; an invalid request fails the call as a sync 400 would (the output-schema refusal falls back to the schema in the prompt, as in sync).
- **Run files** next to `llm_usage.jsonl`: `claude_batches.jsonl` (each API batch: id, requests, results handed back, time to finish), so a restarted run collects results already paid for instead of resubmitting them; `claude_schema_rejected.json` (schemas the model refused, shared by every process of the run).
- **Ledger and cap**: batch rows carry `"batch": true` and are priced at 50%; batch mode uses the 1-hour prompt cache (writes 2× input instead of 1.25×, because the gap between a run's steps can pass 5 minutes). The spend cap is re-read from the ledger before each API batch is sent, so the overshoot is at most the batches in flight.

## 6. The extraction agent in brief
`--mode agent` runs `pipelines/ontology_agent`: per chunk, an LLM loop (at most 12 turns, the last 2 may only submit) with 11 tools: act outline, read any chunk of the act, neighbouring chunks, keyword search in the act, the act's definitions, gazetteer lookup of known bodies, act memory read/write (definitions, entity names, open cross-references, rules from earlier chunks), load a skill, check a draft, and submit. Submissions are checked against the schema (at most 3; the last valid one is kept). It writes the same `ontology_candidates/revisions/reviews` tables as the pipeline, so merge, export and the scorer work unchanged. Config: `conf/base/parameters_ontology_agent.yml`; code: `src/eurlex_ontology_generation/agent/extraction/`. Skills are read-only during runs; `agent/extraction/reflect.py` (the learning phase) turns scored errors into new skills and lessons.
