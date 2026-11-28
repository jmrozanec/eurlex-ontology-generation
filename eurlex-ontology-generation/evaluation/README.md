# Evaluation: gold rules and scorer

Scores a run's extracted rules against hand-checked gold rules for an 11-act sample, so pipeline and agent changes can be compared on the same footing.

| Folder | What |
|---|---|
| `gold/` | gold v3: 11 acts, 283 rules, one CSV per act; `source/<CELEX>.txt` = official text the gold was written from; `GOLD_GUIDE.md` = how a rule is written down |
| `scorer/` | `score_run.py` (the metrics), `paired_compare.py` (is a difference real or noise?), `judge_cache.jsonl` (cached judge verdicts), `FROZEN.json` (hash check) |
| `samples/t3_sample.csv` | the 11 acts with their batch ids (100 chunks) |

## How a run is scored
1. **Locate.** Each gold rule is placed in the chunk(s) whose text contains its `quote`. Gold rules whose quote is in no processed chunk are not counted (273 of 283 are on the full sample).
2. **Candidates.** For each model rule, the most similar gold rule in the same chunk (TF-IDF on action + object + constraints, with plural stemming and acronyms expanded from the source acts) becomes a candidate if similarity ≥ 0.20.
3. **Judge.** An LLM (deepseek-v4-pro, temperature 0, thinking off, prompt `j1`) decides for each candidate pair: same rule? same actor? same object? constraints present? A model rule counts as matched only when the judge says same rule. Matcher + judge agree with 165 hand labels 93% of the time.
4. **Metrics** (targets in brackets):
   - **M1** recall, lenient: share of gold rules with a model rule of the right type, right actor, object at least partly right (≥ 75%).
   - **M1s** recall, strict: same, plus object complete and conditions present (≥ 50%).
   - **M2** precision: share of model rules that match some gold rule (≥ 60%).
   - **M3** hard-case recall: share of gold rules flagged exception / nested_condition / sanction / amendment / validity that are found at all (≥ 70%).

Noise: rerunning the same config with another seed moves M1 by up to about ±6 points. Use `paired_compare.py` (per-rule flips + sign test) before calling a change real. Scores can also move 1–2 points with the set of runs scored in one call (the TF-IDF vocabulary is fitted per call), so score runs you compare in the same call.

## Commands (from `evaluation/scorer`)
```
uv run --no-project --with pandas --with scikit-learn --with tabulate python score_run.py \
    fix5=<run dir> agent=<run dir> --out scores/compare.md
uv run --no-project --with pandas python paired_compare.py \
    A=scores/fix5_chunk_judged.csv B=scores/agent_chunk_judged.csv --run-a <run dir A> --run-b <run dir B>
```
A run dir is a project folder or a run archive (`scripts/run_sample.sh` writes one) with `data/04_feature/ontology_{candidates,revisions,reviews}/part_*.csv`.

Judge cost: verdicts are cached by pair text in `judge_cache.jsonl` (3,410 verdicts), so rescoring the runs below costs nothing and needs no key. New pairs need `DEEPSEEK_API_KEY` (or `DEEPSEEK_ENV_FILE`); about $0.0003 per pair off-peak, e.g. ~$0.10 for a new run. `--max-usd` (default 0.5) stops before a larger bill.

Frozen setup: `score_run.py` stops if any scorer file, gold CSV or source text differs from `FROZEN.json`. After a deliberate change, run `python freeze.py write` and rescore every run you want to compare. `.gitattributes` keeps these files byte-identical across operating systems.

## Reference scores (11-act sample, 273 gold rules in input)
| Run | M1 | M1s | M2 | M3 | API cost |
|---|---|---|---|---|---|
| Local small models (qwen2.5:3b + gemma3:4b), original prompts | 1 | 0 | 6 | 3 | 0 (12 h) |
| DeepSeek v4-pro, original prompts | 61 | 20 | 44 | 56 | ~$3 |
| DeepSeek v4-pro, pipeline with prompt fixes 1–5 (168bad1) | 71 | 53 | 66 | 65 | ~$2.4 |
| DeepSeek v4-pro, extraction agent + skill library lib_002, fix 1–5 prompts (a5df177) | 71 | 54 | 75 | 60 | ~$1.1 |

The last two rows were rescored with this copy of the scorer from their archived run folders: identical per-rule verdicts to the original scoring, 0 new judge calls. On 5 held-out acts (250 gold rules, not included here) the fix 1–5 pipeline scored 62 / 42 / 80 / 68.

## Provenance
This is a repo copy of the scorer frozen on 2026-11-10. Changes from the original: paths are relative to this folder (`paths.py`), the gold loader moved to `gold_rules.py`, the acronym table reads source files in sorted order (same result on every OS), and a missing API key gives a clear message. The gold CSVs and source texts are byte-identical to the frozen ones (same SHA-256).
