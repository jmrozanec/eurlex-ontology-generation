#!/usr/bin/env bash
# Run an evaluation sample (whole acts, batch-aligned) through the pipeline or the extraction
# agent, then merge/refine/export and archive the outputs in one run folder.
#
# Usage: [MODE=agent] [SAMPLE=file.csv] [RUNS_DIR=dir] [FROM_ROUND=n] [SKIP_MERGE=1] \
#        scripts/run_sample.sh <project dir> <run name> [kedro env]
#   kedro env omitted -> conf/local (local Ollama); api_deepseek -> conf/api_deepseek (make_api_env.py).
#   MODE=agent        extraction agent instead of generate -> review -> revise.
#   SAMPLE            act list (default: evaluation/samples/t3_sample.csv, the 11-act scored sample).
#   RUNS_DIR          where run folders go (default: ../eurlex-runs next to the repository).
#   FROM_ROUND=1      resume every act at revision round 1, keeping candidates and round-0 reviews.
#   SKIP_MERGE=1      stop after the batches (chunk-level outputs are all the scorer needs).
#   BALANCE_FLOOR_USD with api_deepseek: stop before the next act when the balance is under it (default 0.75).
#   DEEPSEEK_ENV_FILE optional KEY=value file outside the repo with DEEPSEEK_API_KEY.
# Outputs are upserted into the project's data/04_feature folders, so use a clean checkout or worktree
# per run. Run a copy of this file: bash reads a script while it runs it, so editing it breaks a running driver.
# The sample's bmin/bmax are batch ids of data/03_primary/chunk_batch_manifest.csv as committed with the
# 2000/200 chunking; if the chunking changes, recompute them for each act.
set -u
PROJ="$1"; RUN="$2"; ENV_NAME="${3:-}"
cd "$PROJ" || exit 1
PROJ="$(pwd)"
SAMPLE="${SAMPLE:-$PROJ/evaluation/samples/t3_sample.csv}"
RUNS_DIR="${RUNS_DIR:-$PROJ/../../eurlex-runs}"
OUT="$RUNS_DIR/$RUN"
REVIEW_ROUNDS=2
FROM_ROUND="${FROM_ROUND:-0}"
MODE="${MODE:-pipeline}"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/driver.log") 2>&1

if [ -n "$ENV_NAME" ]; then
  export KEDRO_ENV="$ENV_NAME"
  # The key comes from the environment, or from a file outside the repo; it is never printed.
  if [ -z "${DEEPSEEK_API_KEY:-}" ] && [ -n "${DEEPSEEK_ENV_FILE:-}" ] && [ -f "$DEEPSEEK_ENV_FILE" ]; then
    set -a; . "$DEEPSEEK_ENV_FILE"; set +a
  fi
fi
echo "start $(date -Is) run=$RUN env=${KEDRO_ENV:-local} head=$(git rev-parse --short HEAD) from_round=$FROM_ROUND mode=$MODE sample=$SAMPLE"
if [ "$MODE" = "agent" ]; then
  RUNNER_ARGS=(--mode agent)
else
  RUNNER_ARGS=(--review-rounds "$REVIEW_ROUNDS" --from-round "$FROM_ROUND")
fi
git rev-parse HEAD > "$OUT/git_head.txt"

tail -n +2 "$SAMPLE" | while IFS=, read -r celex act_type date n chars bmin bmax rest; do
  nb=$((bmax - bmin + 1))
  if [ "$ENV_NAME" = "api_deepseek" ]; then
    bal=$(uv run --no-sync python scripts/deepseek_balance.py "${BALANCE_FLOOR_USD:-0.75}")
    if [ $? -ne 0 ]; then echo "[$(date -Is)] balance $bal USD under floor: stopping before $celex"; break; fi
    echo "[$(date -Is)] balance $bal USD"
  fi
  echo "[$(date -Is)] act $celex ($act_type, $n chunks) batches $bmin-$bmax"
  uv run --no-sync python scripts/run_ontology_batches.py \
    --start-batch "$bmin" --end-batch "$bmax" --max-batches "$nb" "${RUNNER_ARGS[@]}" \
    || echo "[$(date -Is)] act $celex: runner exit $? (see logs/batches)"
done

if [ -n "${SKIP_MERGE:-}" ]; then
  echo "[$(date -Is)] SKIP_MERGE set: no merge/refinement/export (chunk-level outputs only)"
else
  echo "[$(date -Is)] merge + refinement + export"
  uv run --no-sync python scripts/run_ontology_merge.py --force || echo "merge exit $?"
fi

# Archive outputs (the checkout keeps its copy too)
for d in data/04_feature data/05_model_input data/06_models data/07_model_output data/08_reporting logs; do
  [ -d "$d" ] && mkdir -p "$OUT/$(dirname "$d")" && cp -r "$d" "$OUT/$d"
done
cp data/03_primary/chunk_batch_manifest.csv "$OUT/"
cp -r "conf/${ENV_NAME:-local}" "$OUT/conf_env"
cp "$SAMPLE" "$OUT/"
echo "end $(date -Is)"
