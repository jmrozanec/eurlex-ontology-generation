"""Write an API Kedro env with scripts/make_api_env.py, then put the repair check on the same API.

make_api_env.py (unchanged) writes conf/<env>/ with the generation, review and revision steps
on an API model, and a globals.yml with only `llm_backends`. Kedro replaces globals per
top-level key, so `repair` (conf/base/globals.yml: the LLM check of utils/repair.py, gemma3:4b
on local Ollama) is still read from base: an API run calls local Ollama for every repair check,
and without Ollama each check fails softly (`llm_error`) and values it would have kept are
removed instead.

This script runs make_api_env.py with the same arguments and then appends to the env's
globals.yml the base `repair` block (and `removed_items_directory`) with the LLM check on the
API backend profile of make_api_env.py and on `--repair-model` (default: `--model`):

  uv run --no-sync python scripts/make_api_env_with_repair.py --env api_deepseek --backend deepseek --model deepseek-v4-pro
  (every other flag of make_api_env.py, e.g. --agent-skills-dir, is passed on)

No key is written: the backend profile names the environment variable (api_key_env).
"""
from __future__ import annotations

import argparse
import copy
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).parent
API_ENV_SCRIPT = HERE / "make_api_env.py"


def api_backends(globals_path: Path) -> dict:
    """The backend profiles make_api_env.py just wrote to the env's globals.yml, read, not copied.

    Read from the generated file rather than from make_api_env.py's BACKENDS text: that text is a
    template (filled per model, e.g. Claude's thinking line), so it is not YAML by itself."""
    return yaml.safe_load(globals_path.read_text(encoding="utf-8"))["llm_backends"]


def repair_globals(base_globals: dict, backend: dict, model: str) -> dict:
    """The base `repair` block (and `removed_items_directory`) with the LLM check on `backend`."""
    repair = copy.deepcopy(base_globals["repair"])
    llm = repair.setdefault("llm", {})
    llm["model"] = model
    llm["llm_backend"] = copy.deepcopy(backend)
    out = {"repair": repair}
    if "removed_items_directory" in base_globals:
        out["removed_items_directory"] = base_globals["removed_items_directory"]
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--env", required=True)
    ap.add_argument("--backend", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--repair-model", default="", help="model of the repair check (default: --model)")
    args, rest = ap.parse_known_args(argv)

    passed = ["--env", args.env, "--backend", args.backend, "--model", args.model, *rest]
    subprocess.run([sys.executable, str(API_ENV_SCRIPT), *passed], check=True)

    base = yaml.safe_load(Path("conf/base/globals.yml").read_text(encoding="utf-8"))
    globals_path = Path("conf") / args.env / "globals.yml"
    block = repair_globals(base, api_backends(globals_path)[args.backend], args.repair_model or args.model)
    with globals_path.open("a", encoding="utf-8") as f:
        f.write(f"\n# Added by make_api_env_with_repair.py: repair check on {args.backend} / "
                f"{block['repair']['llm']['model']} (base: local Ollama).\n")
        f.write(yaml.safe_dump(block, sort_keys=False, allow_unicode=True))
    print(f"added repair to {globals_path}: {args.backend} / {block['repair']['llm']['model']}")  # noqa: T201


if __name__ == "__main__":
    main()
