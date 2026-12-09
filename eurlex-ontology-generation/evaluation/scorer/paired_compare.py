r"""Paired per-gold-rule comparison of two scored runs.

Why: two percentages on ~273 gold rules differ by up to ~±6 points from noise alone (same config, seed 42 vs 43).
Comparing the same gold rules one by one (found by both / only A / only B) and testing the flips with an exact
sign test separates smaller real changes. Reads score_run.py's per-rule verdicts; does not rescore.

Usage (from this folder, evaluation/scorer):
  uv run --no-project --with pandas python paired_compare.py \
      A=scores/A_chunk_judged.csv B=scores/B_chunk_judged.csv \
      --run-a <run dir of A> --run-b <run dir of B> [--out <file.md>] [--list <file.csv>]

Gold rules counted (the M1 denominator, as in score_run.py): gold v3 rows whose quote is located in a chunk.
Chunks = those processed by both runs (data/04_feature/ontology_reviews); model rows outside the common chunks
are dropped, and a gold rule counts if it is located in at least one common chunk. So a run on part of the
sample is compared with a full run on the same chunks only.
Measures (per gold rule):
  lenient = some model rule judged correct for it (j_cls == correct, by j_gold_id)  -> M1
  strict  = some model rule with j_strict True for it                                -> M1s
  found   = some model rule matched to it at all (j_gold_id)                        -> M3 on hard-case rows
Sign test: exact two-sided binomial on the discordant rules (only A vs only B), p = 0.5.
"""
import argparse, math, sys
import pandas as pd

from gold_rules import gold
from locate import locate, load_chunks

HARD = ["exception", "nested_condition", "sanction", "amendment", "validity"]


def sign_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def hits(j, measure):
    if measure == "lenient":
        s = j.loc[j.j_cls == "correct", "j_gold_id"]
    elif measure == "strict":
        s = j.loc[j.j_strict.astype(str).str.lower() == "true", "j_gold_id"]
    else:
        s = j.loc[j.j_gold_id != "", "j_gold_id"]
    return set(s) - {""}


def row(label, ids, a, b):
    ids = set(ids)
    both, oa, ob = len(ids & a & b), len((ids & a) - b), len((ids & b) - a)
    n = len(ids)
    pa = 100 * len(ids & a) / n if n else 0
    pb = 100 * len(ids & b) / n if n else 0
    return {"group": label, "gold": n, "A %": f"{pa:.1f}", "B %": f"{pb:.1f}", "both": both,
            "only A": oa, "only B": ob, "neither": n - both - oa - ob, "sign p": f"{sign_p(oa, ob):.3f}"}


def md(rows):
    cols = list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pair", nargs=2, help="NAME_A=<judged.csv> NAME_B=<judged.csv>")
    ap.add_argument("--run-a", required=True, help="run folder of A (for its chunk list)")
    ap.add_argument("--run-b", required=True, help="run folder of B")
    ap.add_argument("--chunks", default="", help="optional CSV with a chunk_id column: compare on these chunks only")
    ap.add_argument("--out", default=""); ap.add_argument("--list", default="")
    a = ap.parse_args()
    (na, fa), (nb, fb) = [p.split("=", 1) for p in a.pair]
    ja = pd.read_csv(fa, dtype=str).fillna(""); jb = pd.read_csv(fb, dtype=str).fillna("")
    g = gold()
    ca, cb = load_chunks(a.run_a), load_chunks(a.run_b)
    common = set(ca.chunk_id) & set(cb.chunk_id)
    how = f"chunks processed by both runs ({len(common)} of {len(ca)} / {len(cb)})"
    if a.chunks:
        common &= set(pd.read_csv(a.chunks, dtype=str).chunk_id)
        how += f", restricted to {len(common)} chunks of {a.chunks}"
    ja, jb = ja[ja.chunk_id.isin(common)], jb[jb.chunk_id.isin(common)]
    loc = locate(a.run_a if len(ca) <= len(cb) else a.run_b)  # quotes located in the smaller run's chunks
    loc = loc[loc.match != "none"]
    elig = {r.gold_id for r in loc.itertuples() if set(r.chunks.split(";")) & common}
    g = g[g.gold_id.isin(elig)].copy()
    lines = [f"Paired comparison A = {na} ({fa}) vs B = {nb} ({fb}); {how}; {len(g)} gold rules.", ""]
    lists = []
    for measure in ("lenient", "strict", "found"):
        ha, hb = hits(ja, measure) & elig, hits(jb, measure) & elig
        fl = g["flags"].str  # g.flags is a pandas attribute, so index the column by name
        rows = [row("all", g.gold_id, ha, hb)]
        rows.append(row("plain (no hard-case flag)", g[~fl.contains("|".join(HARD))].gold_id, ha, hb))
        rows.append(row("hard (any flag)", g[fl.contains("|".join(HARD))].gold_id, ha, hb))
        rows += [row(f"flag {f}", g[fl.contains(f)].gold_id, ha, hb) for f in HARD if fl.contains(f).any()]
        rows += [row(c, d.gold_id, ha, hb) for c, d in g.groupby("CELEX")]
        lines += [f"### {measure}" + {"lenient": " (M1: right type, actor, object at least partial)",
                                       "strict": " (M1s: object complete, conditions present)",
                                       "found": " (any match; M3 on the hard rows)"}[measure], "", md(rows), ""]
        for gid in sorted((ha ^ hb)):
            lists.append({"measure": measure, "gold_id": gid, "who": "only A" if gid in ha else "only B"})
    lines.append("Sign p: exact two-sided binomial on only A vs only B. Per-act and per-flag p values are not "
                 "corrected for multiple tests; read them as pointers, not as evidence.")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(txt + "\n")
    if a.list:
        pd.DataFrame(lists).to_csv(a.list, index=False, encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
