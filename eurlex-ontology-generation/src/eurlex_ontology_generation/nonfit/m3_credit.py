"""M3 with statement credit (Jernej 2026-12-01): a gold row that is not a rule (rule_type `none`: entry into
force, amending instruction, ...) counts as found when a correct ``eo_statements`` entry covers it.

    uv run python -m eurlex_ontology_generation.nonfit.m3_credit NAME=<gold_status.csv>=<run dir> [...] \
        [--gold-graph <T17 l1_gold.ttl>] [--out <file.md>]

An add-on next to the frozen scorer, which stays untouched: it reads score_run_v2's
``<name>_<gold>_gold_status.csv`` (gold rows with in_input / found) and the run's statements. A `none` row in the
input that the rules did not find is credited when a statement
- has the construct of one of the row's flags (validity → validity, amendment → amendment, exception → exception),
- has a quote overlapping the row's quote (same matcher as the non-fit recall), and
- is correct: where T17's gold graph has the row's facts, kind and date (validity) or operation (amendment)
  agree; elsewhere (e.g. the T14 dev acts) the kind must match the drafting formula of its own quote and a
  calendar date must be written in it (construct_eval.wording_ok).
M3 keeps v2's definition (rows with an eo flag, in the input) and is reported with and without the credit,
also without rows hard only via amendment/sanction, as v2 does.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .catalog import FLAG_CONSTRUCT
from .construct_eval import KIND_IRI, OP_CODE, gold_facts, wording_ok
from .evaluate import quotes_overlap
from .record import norm
from .scan import load_run

EO = "exception|nested_condition|sanction|amendment|validity"     # = score_run.EO (frozen)


def _flags(s: str) -> set[str]:
    return {x.strip() for x in str(s or "").split(";") if x.strip()}


def statements_of(run: str) -> list[dict]:
    df = load_run(run)
    out = []
    for cid, celex, onto in zip(df.chunk_id, df.CELEX, df.ontology):
        for s in (onto or {}).get("eo_statements") or []:
            if isinstance(s, dict):
                out.append({**s, "chunk_id": cid, "CELEX": celex, "nq": norm(s.get("quote", ""))})
    return out


def correct(stmt: dict, fact: dict) -> bool:
    """Against T17's gold graph where it has the row's facts; otherwise the wording check must not fail."""
    if stmt.get("construct") == "validity" and fact.get("validity_kind"):
        return KIND_IRI.get(stmt.get("kind")) == fact["validity_kind"] and (
            not fact.get("date") or stmt.get("date") == fact["date"])
    if stmt.get("construct") == "amendment" and fact.get("operations"):
        return OP_CODE.get(stmt.get("kind")) in fact["operations"]
    return wording_ok(stmt) is not False


def credit(gs: pd.DataFrame, statements: list[dict], facts: dict[str, dict]) -> pd.DataFrame:
    """gold_status with columns `credited` (by a statement) and `found_m3` (rule found or credited)."""
    gs = gs.fillna("").copy()
    found = gs["found"].astype(str).str.lower().isin(["true", "1"])
    in_input = gs["in_input"].astype(str).str.lower().isin(["true", "1"])
    cred, how = [], []
    for _, r in gs.iterrows():
        ok, note = False, ""
        if r["rule_type"] == "none" and str(r["in_input"]).lower() in ("true", "1") \
                and str(r["found"]).lower() not in ("true", "1"):
            constructs = {FLAG_CONSTRUCT[f] for f in _flags(r["flags"]) if f in FLAG_CONSTRUCT}
            gq = norm(r["quote"])
            for s in statements:
                if s["CELEX"] == r["CELEX"] and s.get("construct") in constructs and quotes_overlap(gq, s["nq"]):
                    if correct(s, facts.get(r["gold_id"], {})):
                        ok, note = True, f"{s['construct']}/{s.get('kind')} in {s['chunk_id']}"
                        break
                    note = f"covered but fields differ from gold ({s.get('kind')} {s.get('date', '')})"
        cred.append(ok)
        how.append(note)
    gs["credited"], gs["credit_note"] = cred, how
    gs["found_m3"] = found | gs["credited"]
    gs["in_input_b"] = in_input
    return gs


def m3(gs: pd.DataFrame) -> dict:
    rec = gs[gs.in_input_b]
    hard = rec[rec["flags"].str.contains(EO)]
    core = hard[~hard["flags"].map(lambda f: _flags(f) <= {"amendment", "sanction"})]
    rule_found = lambda d: d["found"].astype(str).str.lower().isin(["true", "1"])  # noqa: E731
    frac = lambda k, d: f"{100 * k.mean():.1f}% ({int(k.sum())}/{len(d)})" if len(d) else "-"  # noqa: E731
    return {"M3 (v2, rules only)": frac(rule_found(hard), hard),
            "M3 with statement credit": frac(hard["found_m3"], hard),
            "M3 without amendment/sanction-only rows, rules only": frac(rule_found(core), core),
            "M3 without amendment/sanction-only rows, with credit": frac(core["found_m3"], core),
            "`none` rows credited by a statement": int(hard["credited"].sum())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="NAME=GOLD_STATUS_CSV=RUN_DIR")
    ap.add_argument("--gold-graph", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    facts = gold_facts(a.gold_graph)
    cols, credited = {}, []
    for spec in a.runs:
        name, status, run = spec.split("=", 2)
        gs = credit(pd.read_csv(status, dtype=str), statements_of(run), facts)
        cols[name] = m3(gs)
        credited += [{"run": name, "gold_id": r.gold_id, "note": r.credit_note}
                     for r in gs.itertuples() if r.credit_note]
    names = list(cols)
    rows = list(next(iter(cols.values()))) if cols else []
    table = "\n".join([f"| | {' | '.join(names)} |", "|---" * (len(names) + 1) + "|"]
                      + [f"| {k} | {' | '.join(str(cols[n][k]) for n in names)} |" for k in rows])
    lines = ["M3 with statement credit (nonfit/m3_credit.py; frozen scorer v2 gold_status + run statements).", "",
             table, "", "Credited / covered `none` rows:"] + [f"- {c['run']} {c['gold_id']}: {c['note']}" for c in credited]
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
        Path(a.out).with_suffix(".json").write_text(json.dumps({"metrics": cols, "credited": credited}, indent=1),
                                                    encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
