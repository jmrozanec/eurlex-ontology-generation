"""T21 rung 1: what approving a card changes, measured where we can ($0, no LLM).

    uv run python -m eurlex_ontology_generation.nonfit.impact <cards dir> --run <dev run data dir> \
        --credit <m3_credit.json> --credit-run <name in it> [--out <cards dir>/impact.json]

Per construct of the catalog (nonfit/catalog.py CONSTRUCTS): how many `eo_statements` the extraction agent wrote
with it in a scored dev run, and how many gold rows those statements were credited for in M3 (nonfit/m3_credit.py).
A construct that was off in that run has no measurement. Per card: the gold rows behind its own cases (rules.json).
The dashboard reads impact.json from the cards folder; without it the impact line says only what the card
switches on.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

from .catalog import CONSTRUCTS, Catalog

_GOLD_ID = re.compile(r"^\d{5}[A-Z]\d{4}-\d{3}$")


def construct_of(card_id: str) -> str:
    return next((k for k, v in CONSTRUCTS.items() if card_id in v["cards"]), "")


def measure(run_dir: str, credit_json: str, credit_run: str) -> dict:
    from .m3_credit import statements_of
    stmts = collections.Counter(s.get("construct", "") for s in statements_of(run_dir))
    credited = collections.Counter()
    for c in json.loads(Path(credit_json).read_text(encoding="utf-8"))["credited"]:
        if c["run"] == credit_run and not c["note"].startswith("covered but"):
            credited[c["note"].split("/", 1)[0]] += 1
    return {"run": str(run_dir), "credit_run": credit_run,
            "constructs": {k: {"statements": stmts.get(k, 0), "gold_rows_credited": credited.get(k, 0)}
                           for k in CONSTRUCTS}}


def card_gold_rows(case_ids: list[str], rules: dict) -> list[str]:
    return sorted({g["gold_id"] for cid in case_ids for g in rules.get(cid, {}).get("gold", [])})


def effect(card_id: str, case_ids: list[str], catalog: Catalog, impact: dict | None, rules: dict) -> dict:
    """One card's effect, for the dashboard's one-line preview."""
    key = construct_of(card_id)
    on_by_other = bool(key) and catalog.enabled(key) and card_id not in {a.card_id for a in catalog.approved}
    # seed cards cite gold rows directly as their cases ("32014R0833-042"); others reach gold through rules.json
    gold = sorted(set(card_gold_rows(case_ids, rules)) | {c for c in case_ids if _GOLD_ID.match(c)})
    m = ((impact or {}).get("constructs") or {}).get(key) if key else None
    if not key:
        what = "records the term; no extraction change yet (no construct is defined for it in the agent's catalog)"
    elif catalog.enabled(key) and not on_by_other:
        what = f"keeps construct '{key}' on for the extraction agent (approved already)"
    elif on_by_other:
        what = f"adds evidence to construct '{key}', already on for the extraction agent"
    else:
        what = f"switches on construct '{key}' for the extraction agent"
    measured = ""
    if m and (m["statements"] or m["gold_rows_credited"]):
        measured = (f"in the 12-act dev run the agent wrote {m['statements']} '{key}' statements, credited for "
                    f"{m['gold_rows_credited']} gold rows (M3)")
    elif key:
        measured = f"not measured: '{key}' was off in the dev run" if not catalog.enabled(key) else ""
    return {"construct": key, "what": what, "measured": measured, "gold_rows": gold}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cards_dir")
    ap.add_argument("--run", required=True)
    ap.add_argument("--credit", required=True)
    ap.add_argument("--credit-run", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else Path(a.cards_dir) / "impact.json"
    data = measure(a.run, a.credit, a.credit_run)
    out.write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(json.dumps(data, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
