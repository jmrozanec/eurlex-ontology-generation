"""Score one or more pipeline runs against gold v3, lenient and strict.

Usage (from this folder, evaluation/scorer):
  uv run --no-project --with pandas --with scikit-learn --with tabulate python score_run.py \
      NAME=RUN_DIR [NAME=RUN_DIR ...] [--out scores/<file>.md] [--max-usd 0.5]
RUN_DIR is a project folder or a run archive with data/04_feature/ontology_{candidates,revisions,reviews}/part_*.csv.
Per-rule verdicts go to scores/<NAME>_chunk_judged.csv (input for paired_compare.py).

Pipeline (chunk level, gold v3): matcher v2 candidates (best gold row in the chunk, TF-IDF >= 0.20) -> LLM judge
(judge.py, cached) -> classes. A rule is matched iff the judge says same_rule = yes.
  lenient correct = type equal, actor same/partial/na (gold "unspecified" never checked), object yes/partial
  strict  correct = lenient correct AND object yes AND constraints yes/na
Metrics: M1 recall correct (lenient), M1s recall correct (strict), M2 precision (matched / model rules),
M3 recall of eo:-flagged gold (found). Targets: M1 >= 75%, M1s >= 50%, M2 >= 60%, M3 >= 70%.
The setup is frozen (freeze.py, FROZEN.json): the script stops if any scoring file changed. M4 (invented rules)
needs a blind labelled sample and is not computed here.
"""
import argparse
import os
import sys

os.environ["EVAL_MATCHER"] = "v2"  # must precede the match import

import pandas as pd

from extract import chunk_rules
from freeze import verify
from gold_rules import gold
from judge import judge_pairs
from locate import locate
from match import score

T_CAND = 0.20
EO = "exception|nested_condition|sanction|amendment|validity"
GF = ["article", "rule_type", "assignee", "action", "target", "constraints", "quote"]
MF = ["rule_type", "party", "action", "action_label", "action_object", "asset", "constraints"]
USD_PER_CALL = 0.0003  # 514 calls cost $0.08 off-peak on 2026-11-10; peak is ~2x


def judged(name, run_dir, g, max_usd):
    m, gs = score(chunk_rules(run_dir)[0].reset_index(drop=True), g, locate(run_dir), "chunk", t_match=T_CAND)
    m = m.fillna("")
    gi = g.set_index("gold_id")
    cand = m[m.gold_id != ""]
    pairs = [{"pid": f"run|{name}|{r.rid}|{r.gold_id}", "gold": {k: gi.at[r.gold_id, k] for k in GF},
              "model": {k: getattr(r, k) for k in MF}} for r in cand.itertuples()]
    if len(pairs) * USD_PER_CALL * 2 > max_usd:
        raise SystemExit(f"{name}: {len(pairs)} judge calls may exceed --max-usd {max_usd}")
    V = judge_pairs(pairs)
    cls, gid, obj, con, act, note = [], [], [], [], [], []
    for r in m.itertuples():
        v = V.get(f"run|{name}|{r.rid}|{r.gold_id}", {}) if r.gold_id else {}
        if "error" in v:
            raise SystemExit(f"{name}: judge failed for {r.rid}: {v['error']}")
        if not v or v["same_rule"] != "yes":
            cls.append("unmatched"); gid.append(""); obj.append(""); con.append(""); act.append(""); note.append(v.get("note", ""))
            continue
        unspec = gi.at[r.gold_id, "assignee"].strip().lower() in ("", "unspecified")
        bad = [n for n, b in (("type", gi.at[r.gold_id, "rule_type"] != r.rule_type),
                              ("actor", v["actor"] == "different" and not unspec), ("object", v["object"] == "no")) if b]
        cls.append("wrong_" + "+".join(bad) if bad else "correct"); gid.append(r.gold_id)
        obj.append(v["object"]); con.append(v["constraints"]); act.append(v["actor"]); note.append(v["note"])
    m["j_cls"], m["j_gold_id"], m["j_object"], m["j_constraints"], m["j_actor"], m["j_note"] = cls, gid, obj, con, act, note
    m["j_strict"] = (m.j_cls == "correct") & (m.j_object == "yes") & m.j_constraints.isin(["yes", "na"])
    return m, gs


def metrics(m, gs):
    rec = gs[gs.in_input]
    eo = rec[rec["flags"].str.contains(EO)]
    found = set(m.j_gold_id) - {""}
    ok = set(m.loc[m.j_cls == "correct", "j_gold_id"]); strict = set(m.loc[m.j_strict, "j_gold_id"])
    n = len(m); pct = lambda x: f"{100 * x:.0f}%"
    return {"M1 recall correct, lenient": pct(rec.gold_id.isin(ok).mean()),
            "M1s recall correct, strict": pct(rec.gold_id.isin(strict).mean()),
            "M2 precision (matched / model rules)": pct((m.j_gold_id != "").mean() if n else 0),
            "M3 hard-case recall (eo:-flagged, found)": pct(eo.gold_id.isin(found).mean()),
            "recall found": pct(rec.gold_id.isin(found).mean()),
            "precision correct, lenient / strict": f"{pct((m.j_cls == 'correct').mean() if n else 0)} / {pct(m.j_strict.mean() if n else 0)}",
            "model rules / matched / correct / strict": f"{n} / {int((m.j_gold_id != '').sum())} / {int((m.j_cls == 'correct').sum())} / {int(m.j_strict.sum())}",
            "wrong type / actor / object": f"{int(m.j_cls.str.contains('type').sum())} / {int(m.j_cls.str.contains('actor').sum())} / {int(m.j_cls.str.contains('object').sum())}",
            "recital rules (model's claim)": int((m.provision == "recital").sum()),
            "gold rules in model input": len(rec)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="NAME=RUN_DIR")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-usd", type=float, default=0.5)
    a = ap.parse_args()
    frozen = verify()  # stops if code, gold or acronym sources changed since the freeze
    g = gold()
    os.makedirs("scores", exist_ok=True)
    cols = {}
    for spec in a.runs:
        name, run_dir = spec.split("=", 1)
        m, gs = judged(name, run_dir, g, a.max_usd)
        m.to_csv(f"scores/{name}_chunk_judged.csv", index=False, encoding="utf-8")
        cols[name] = metrics(m, gs)
    df = pd.DataFrame(cols)
    txt = (f"Chunk level, gold v3, matcher v2 + judge (score_run.py, setup frozen {frozen['frozen']}). Runs: "
           + "; ".join(a.runs) + "\n\n" + df.to_markdown() + "\n")
    print(txt)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(txt)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
