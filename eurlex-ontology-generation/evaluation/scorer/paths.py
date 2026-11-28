"""Where the scorer finds the gold rules and the DeepSeek key.

Repo copy of the frozen scorer (frozen 2026-11-10). The only change from the original is that the
paths below are relative to this repository instead of hardcoded to one machine.
  EVAL_GOLD_DIR      optional: another gold folder (default: ../gold next to this folder)
  DEEPSEEK_API_KEY   needed only when the judge meets a pair that is not in judge_cache.jsonl
  DEEPSEEK_ENV_FILE  optional: a KEY=value file outside the repo to read DEEPSEEK_API_KEY from
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # evaluation/
GOLD = os.environ.get("EVAL_GOLD_DIR", str(ROOT / "gold")).replace("\\", "/")
SOURCE = GOLD + "/source"
SECRETS = Path(os.environ["DEEPSEEK_ENV_FILE"]) if os.environ.get("DEEPSEEK_ENV_FILE") else None
