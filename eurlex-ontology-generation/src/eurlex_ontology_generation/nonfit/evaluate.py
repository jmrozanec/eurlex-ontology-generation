"""How much of the known gap cases does the non-fit log catch?

    uv run python -m eurlex_ontology_generation.nonfit.evaluate <log_dir> --run <run_dir> --gold evaluation/gold --out <dir>

Gold "gap" rows are those with a flag (exception, nested_condition, sanction,
amendment, validity) or rule type ``none``. As in the scorer, only gold rows
whose quote lies in a processed chunk count. A record *matches* a gold row of
the same act when their quotes overlap: one contains the other, or at least
60% of the shorter quote's words (min. 6) are in the longer one.

Reported: recall (gap rows caught by any record), category recall (caught by
a record of one of the row's own flags; type ``none`` without flags counts as
amendment or validity), per detector family, and how many records land on no
gold row at all (false alarms or provisions gold does not hold; to be labelled
in a sample, not counted as errors here).
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import re
import sys
from pathlib import Path

import pandas as pd

from .record import NonFitRecord, norm, read_jsonl
from .scan import load_run

GAP_FLAGS = ("exception", "nested_condition", "sanction", "amendment", "validity")
OUTPUT_DETECTORS = ("action_other", "condition_cue", "legal_pattern", "amends_relation", "report_nonfit")


def load_gold(gold_dir: str) -> pd.DataFrame:
    fs = [f for f in sorted(glob.glob(f"{gold_dir}/3*.csv")) if re.search(r"3\d{4}[A-Z]\d{4}\.csv$", f)]
    g = pd.concat([pd.read_csv(f, dtype=str) for f in fs]).fillna("").reset_index(drop=True)
    g["flag_set"] = g["flags"].map(lambda s: {x.strip() for x in re.split(r"[;,|]", s) if x.strip()})
    g["gap"] = g.flag_set.map(bool) | (g.rule_type == "none")
    g["qn"] = g.quote.map(norm)
    return g


def expected_categories(row) -> set[str]:
    cats = {f for f in row.flag_set if f in GAP_FLAGS}
    if not cats and row.rule_type == "none":
        cats = {"amendment", "validity"}
    return cats


def quotes_overlap(a: str, b: str, min_words: int = 6, share: float = 0.6) -> bool:
    """a, b normalised quotes."""
    if not a or not b:
        return False
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    if len(short.split()) >= 4 and short in long_:
        return True
    sw = short.split()
    if len(sw) < min_words:
        return False
    lw = set(long_.split())
    return sum(w in lw for w in sw) / len(sw) >= share


def in_input(gold: pd.DataFrame, chunks: pd.DataFrame) -> pd.Series:
    texts = collections.defaultdict(list)
    for c, t in zip(chunks.CELEX, chunks.text):
        texts[c].append(norm(t))

    def hit(r):
        w = r.qn.split()
        if not w:
            return False
        a, b = " ".join(w[: max(6, len(w) // 2)]), " ".join(w[-max(6, len(w) // 2):])
        return any(r.qn in t or (len(w) >= 6 and (a in t or b in t)) for t in texts.get(r.CELEX, []))
    return gold.apply(hit, axis=1)


def evaluate(records: list[NonFitRecord], gold: pd.DataFrame, chunks: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    gold = gold.copy()
    gold["in_input"] = in_input(gold, chunks)
    recs = pd.DataFrame([{**r.__dict__, "qn": norm(r.quote)} for r in records])
    by_act = {c: g for c, g in gold.groupby("CELEX")}
    rec_hits, gold_hits = [], collections.defaultdict(list)
    for r in recs.itertuples():
        g = by_act.get(r.CELEX)
        ids = [] if g is None else [x.gold_id for x in g.itertuples() if quotes_overlap(r.qn, x.qn)]
        rec_hits.append(";".join(ids))
        for gid in ids:
            gold_hits[gid].append((r.category, r.detector))
    recs["gold_ids"] = rec_hits

    rows = []
    for x in gold[gold.gap & gold.in_input].itertuples():
        hits = gold_hits.get(x.gold_id, [])
        exp = expected_categories(x)
        rows.append({
            "gold_id": x.gold_id, "CELEX": x.CELEX, "article": x.article, "rule_type": x.rule_type,
            "flags": ";".join(sorted(x.flag_set)), "caught": bool(hits),
            "caught_right_category": any(c in exp for c, _ in hits),
            "caught_by_output": any(d in OUTPUT_DETECTORS for _, d in hits),
            "caught_by_text": any(d == "text_cue" for _, d in hits),
            "caught_by_tool": any(d == "report_nonfit" for _, d in hits),
            "caught_by_tool_right_category": any(d == "report_nonfit" and c in exp for c, d in hits),
            "categories": ";".join(sorted({c for c, _ in hits})), "detectors": ";".join(sorted({d for _, d in hits})),
        })
    per_gold = pd.DataFrame(rows)

    def pct(n, d):
        return round(100 * n / d, 1) if d else None
    n = len(per_gold)
    per_flag = {}
    for f in (*GAP_FLAGS, "none"):
        sub = per_gold[per_gold.rule_type == "none"] if f == "none" else per_gold[per_gold["flags"].str.contains(f)]
        per_flag[f] = {"rows": len(sub), "caught": int(sub.caught.sum()), "recall": pct(sub.caught.sum(), len(sub)),
                       "right_category": pct(sub.caught_right_category.sum(), len(sub))}
    plain_ids = set(gold[~gold.gap].gold_id)
    plain_in = set(gold[~gold.gap & gold.in_input].gold_id)
    summary = {
        # plain rules (no flag) that some record lands on: a false-alarm rate on rules that fit the schema
        "plain_rows_in_input": len(plain_in),
        "plain_rows_flagged": pct(len(plain_in & set(gold_hits)), len(plain_in)),
        "gap_rows_total": int(gold.gap.sum()), "gap_rows_in_input": n,
        "recall": pct(per_gold.caught.sum(), n),
        "recall_right_category": pct(per_gold.caught_right_category.sum(), n),
        "recall_output_detectors": pct(per_gold.caught_by_output.sum(), n),
        "recall_text_detector": pct(per_gold.caught_by_text.sum(), n),
        # the agent's report_nonfit tool (T16 P1): alone, together with the text detector, and what it adds
        "recall_report_nonfit": pct(per_gold.caught_by_tool.sum(), n),
        "recall_report_nonfit_right_category": pct(per_gold.caught_by_tool_right_category.sum(), n),
        "recall_text_or_report_nonfit": pct((per_gold.caught_by_text | per_gold.caught_by_tool).sum(), n),
        "gap_rows_report_nonfit_only_over_text": int((per_gold.caught_by_tool & ~per_gold.caught_by_text).sum()),
        "gap_rows_report_nonfit_only_over_all_others": int(
            (per_gold.caught_by_tool & per_gold.detectors.map(lambda s: s == "report_nonfit")).sum()),
        "per_flag": per_flag,
        "records": len(recs),
        "records_on_gap_rows": int(recs.gold_ids.map(lambda s: any(g and g not in plain_ids for g in s.split(";"))).sum()),
        "records_on_plain_rows_only": int(recs.gold_ids.map(lambda s: bool(s) and all(g in plain_ids for g in s.split(";"))).sum()),
        "records_on_no_gold_row": int((recs.gold_ids == "").sum()),
        "records_unanchored": int((~recs.anchored).sum()),
    }
    tool = recs[recs.detector == "report_nonfit"] if len(recs) else recs
    if len(tool):
        summary["report_nonfit_records"] = {
            "records": len(tool),
            "on_gap_rows": int(tool.gold_ids.map(lambda s: any(g and g not in plain_ids for g in s.split(";"))).sum()),
            "on_plain_rows_only": int(tool.gold_ids.map(lambda s: bool(s) and all(g in plain_ids for g in s.split(";"))).sum()),
            "on_no_gold_row": int((tool.gold_ids == "").sum()),
            "by_category": tool.category.value_counts().to_dict(),
        }
        tool_plain = {g for s in tool.gold_ids for g in s.split(";") if g in plain_in}
        summary["plain_rows_flagged_by_report_nonfit"] = pct(len(tool_plain), len(plain_in))
    return summary, per_gold, recs.drop(columns=["qn"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log_dir", help="folder with nonfit_log/<CELEX>.jsonl")
    ap.add_argument("--run", required=True, help="run folder the log was made from (for the chunk texts)")
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    recs = [r for f in sorted(Path(a.log_dir, "nonfit_log").glob("*.jsonl")) for r in read_jsonl(f)]
    gold = load_gold(a.gold)
    chunks = load_run(a.run)
    gold = gold[gold.CELEX.isin(set(chunks.CELEX))]
    summary, per_gold, per_rec = evaluate(recs, gold, chunks)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per_gold.to_csv(out / "recall_per_gold_row.csv", index=False, encoding="utf-8")
    per_rec.to_csv(out / "records_with_gold.csv", index=False, encoding="utf-8")
    (out / "recall.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
