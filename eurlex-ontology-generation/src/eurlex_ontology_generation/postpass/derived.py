"""Derived-run driver for the T19 post-passes: apply a pass to a finished run, write the report and the derived run
folder(s) the frozen scorer reads. No extraction call is made; only the pass's own LLM calls, cached and logged.

  uv run --no-sync python -m eurlex_ontology_generation.postpass.derived verify \
      --base E:/EurLex/runs/<base run> --report E:/EurLex/runs/<report folder> \
      --out-u E:/EurLex/runs/<derived, unsupported dropped> [--out-ua <derived, unsupported + absent dropped>] \
      [--only <chunk ids file>] --cap 3 --env-file E:/EurLex/.secrets/anthropic.env
  ... derived repair --base <run> --checks <verify report>/verify_rules.csv --report <folder> --out <derived> --cap 2

Every call goes into <report>/llm_usage.jsonl and is refused once its cost reaches --cap (LLM_SPEND_CAP_USD).
Answers are cached in <report>/cache.jsonl (or --cache), so a spot test's calls are reused by the full run.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from .common import JsonCache, claude_backend, load_env_file, load_run, write_derived


def _setup(a) -> tuple[dict, str, JsonCache]:
    load_env_file(a.env_file or os.environ.get("ANTHROPIC_ENV_FILE"))
    report = Path(a.report)
    report.mkdir(parents=True, exist_ok=True)
    os.environ["LLM_USAGE_LOG"] = str(report / "llm_usage.jsonl")
    os.environ["LLM_SPEND_CAP_USD"] = str(a.cap)
    backend = claude_backend(a.backend_run or a.base)
    if a.workers:
        backend["max_workers"] = a.workers
    return backend, a.model, JsonCache(a.cache or report / "cache.jsonl")


def _chunks(a):
    chunks = load_run(a.base)
    if a.only:
        keep = {line.strip() for line in Path(a.only).read_text(encoding="utf-8").splitlines() if line.strip()}
        chunks = [c for c in chunks if c.chunk_id in keep]
    return chunks


def _head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        return ""


def cmd_verify(a) -> None:
    from . import verify_rules as V
    backend, model, cache = _setup(a)
    chunks = _chunks(a)
    checks = V.verify_run(chunks, backend, model, cache)
    rows = pd.DataFrame(V.as_rows(checks))
    rows.to_csv(Path(a.report) / "verify_rules.csv", index=False, encoding="utf-8")
    counts = rows.verdict.value_counts().to_dict() if len(rows) else {}
    print(json.dumps({"chunks": len(chunks), "rules": len(rows), "verdicts": counts}, ensure_ascii=False))
    meta = {"pass": "verify_rules", "prompt": V.PROMPT_VERSION, "model": model, "commit": _head(),
            "chunks": len(chunks), "verdicts": counts}
    for out, drop in ((a.out_u, ("unsupported",)), (a.out_ua, ("unsupported", "absent"))):
        if out:
            new = V.apply(chunks, checks, drop)
            write_derived(a.base, out, new, {**meta, "dropped": list(drop), "chunks_changed": len(new)})
            print(f"derived run {out}: {len(new)} chunks changed (dropped {', '.join(drop)})")
    if a.out_om:
        new = V.apply_omits(chunks, checks)
        write_derived(a.base, a.out_om, new, {**meta, "added": "omits as condition constraint", "chunks_changed": len(new)})
        print(f"derived run {a.out_om}: {len(new)} chunks changed (omits added as constraints)")


def cmd_repair(a) -> None:
    """Structured repair of the verify pass's omitted conditions (reads its verify_rules.csv; no verify call)."""
    from . import repair_rules as R
    backend, model, cache = _setup(a)
    chunks = _chunks(a)
    checks = pd.read_csv(a.checks, dtype=str).fillna("").to_dict("records")
    new, reports = R.repair_run(chunks, checks, backend, model, cache)
    rows = pd.DataFrame(R.as_rows(reports))
    rows.to_csv(Path(a.report) / "repair_rules.csv", index=False, encoding="utf-8")
    counts = rows.status.value_counts().to_dict() if len(rows) else {}
    summary = {"chunks_called": len({r.chunk_id for r in reports}), "rules_flagged": len(rows), "status": counts,
               "constraints_added": int(sum(len(r.added) for r in reports)),
               "objects_widened": int(sum(1 for r in reports if r.new_object)),
               "rejected": int(sum(len(r.rejected) for r in reports)), "chunks_changed": len(new)}
    print(json.dumps(summary, ensure_ascii=False))
    if a.out:
        write_derived(a.base, a.out, new, {"pass": "repair_rules", "prompt": R.PROMPT_VERSION, "model": model,
                                          "commit": _head(), "checks": str(a.checks), **summary})
        print(f"derived run {a.out}: {len(new)} chunks changed")


def cmd_actors(a) -> None:
    from . import actors as A
    backend, model, cache = _setup(a)
    chunks = _chunks(a)
    changes = A.resolve_run(chunks, backend, model, cache)
    rows = pd.DataFrame(A.as_rows(changes))
    rows.to_csv(Path(a.report) / "actors.csv", index=False, encoding="utf-8")
    counts = rows.step.value_counts().to_dict() if len(rows) else {}
    print(json.dumps({"chunks": len(chunks), "rules_touched": len(rows), "steps": counts}, ensure_ascii=False))
    if a.out:
        new = A.apply(chunks, changes)
        write_derived(a.base, a.out, new, {"pass": "actors", "prompt": A.PROMPT_VERSION, "model": model,
                                          "commit": _head(), "steps": counts, "chunks_changed": len(new)})
        print(f"derived run {a.out}: {len(new)} chunks changed")


def cmd_relations(a) -> None:
    """Links only (rules unchanged, so M1-M3 cannot move): report links.csv, SHACL summary and the link metric."""
    import glob

    from . import relations as L
    backend, model, cache = _setup(a)
    chunks = _chunks(a)
    embed = {"provider": "ollama", "base_url": a.ollama} if a.ollama else {}
    rep = L.link_run(chunks, backend, model, cache, embed, use_llm=not a.no_llm)
    report = Path(a.report)
    tag = "derive" if a.no_llm else "full"
    pd.DataFrame([vars(lk) for lk in rep.links]).to_csv(report / f"links_{tag}.csv", index=False, encoding="utf-8")
    pd.DataFrame([{k: v for k, v in vars(x).items() if k != "rule"} for x in rep.located]).to_csv(
        report / f"located_{tag}.csv", index=False, encoding="utf-8")
    out = {"rules": len(rep.located), "exception_candidates": len(rep.candidates), "links": len(rep.links),
           "by_how": pd.Series([lk.how for lk in rep.links]).value_counts().to_dict() if rep.links else {},
           "unrelated_verdicts": rep.unrelated, "external_derogations": len(rep.external), "dropped": len(rep.dropped)}
    if rep.links:
        out["shacl"] = L.shacl_check(rep)
    if a.judged:
        judged = pd.read_csv(a.judged, dtype=str).fillna("")
        gold = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(f"{a.gold_dir}/3*.csv"))]).fillna("")
        out["metric"] = L.link_metric(rep.links, judged, gold)
    txt = json.dumps(out, indent=2, ensure_ascii=False)
    print(txt)
    (report / f"relations_{tag}.json").write_text(txt, encoding="utf-8")


def cmd_eval_verify(a) -> None:
    """Verdict buckets against gold: join verify_rules.csv with the base run's scored rules (chunk_judged.csv)."""
    v = pd.read_csv(a.checks, dtype=str).fillna("")
    j = pd.read_csv(a.judged, dtype=str).fillna("")
    m = v.merge(j[["rid", "j_cls", "j_gold_id", "j_object", "j_constraints", "j_strict"]], on="rid", how="left")
    if m.j_cls.isna().any() or (m.j_cls == "").any():
        print(f"warning: {int((m.j_cls.fillna('') == '').sum())} rules not found in {a.judged}", file=sys.stderr)
    m["matched"] = m.j_gold_id != ""
    m["correct"] = m.j_cls == "correct"
    m["strict"] = m.j_strict.astype(str).str.lower() == "true"
    lines = ["| verdict | rules | matched to gold | correct | strict | unmatched |", "|---|---|---|---|---|---|"]
    for verdict, g in m.groupby("verdict"):
        lines.append(f"| {verdict} | {len(g)} | {int(g.matched.sum())} | {int(g.correct.sum())} | "
                     f"{int(g.strict.sum())} | {int((~g.matched).sum())} |")
    # omitted condition flag vs the judge's view of completeness, on rules the judge calls correct
    c = m[m.correct]
    flag = c.omits.str.strip() != ""
    lines += ["", "Omitted-condition flag on judge-correct rules (judge: strict = object yes and constraints yes/na):",
              "| omits flag | rules | strict | not strict |", "|---|---|---|---|"]
    for name, g in (("set", c[flag]), ("empty", c[~flag])):
        lines.append(f"| {name} | {len(g)} | {int(g.strict.sum())} | {int((~g.strict).sum())} |")
    slot_lines = ["", "Slot verdicts 'unsupported' by judge class:", "| slot | " + " | ".join(sorted(m.j_cls.unique())) + " |",
                  "|---|" + "---|" * m.j_cls.nunique()]
    for s in ("type", "assignee", "action", "target", "constraints"):
        col = f"slot_{s}"
        cells = [str(int(((m[col] == "unsupported") & (m.j_cls == k)).sum())) for k in sorted(m.j_cls.unique())]
        slot_lines.append(f"| {s} | " + " | ".join(cells) + " |")
    txt = "\n".join(lines + slot_lines) + "\n"
    print(txt)
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")
    if a.list:
        m.to_csv(a.list, index=False, encoding="utf-8")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="postpass.derived")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--base", required=True)
        p.add_argument("--report", required=True, help="folder for the report, cache and usage ledger")
        p.add_argument("--cache", default="")
        p.add_argument("--cap", type=float, required=True, help="spend cap in USD for this pass")
        p.add_argument("--env-file", default="")
        p.add_argument("--model", default="claude-sonnet-5-5")
        p.add_argument("--workers", type=int, default=0)
        p.add_argument("--only", default="", help="file with one chunk id per line (spot test)")
        p.add_argument("--backend-run", default="", help="take the Claude backend block from this run's conf_env "
                                                          "(for a base run made with another provider)")

    p = sub.add_parser("verify")
    common(p)
    p.add_argument("--out-u", default="", help="derived run: unsupported rules dropped")
    p.add_argument("--out-ua", default="", help="derived run: unsupported and absent rules dropped")
    p.add_argument("--out-om", default="", help="derived run: omitted conditions added as constraints (no LLM)")
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("repair")
    common(p)
    p.add_argument("--checks", required=True, help="the verify pass's verify_rules.csv for the same base run")
    p.add_argument("--out", default="", help="derived run with the omitted conditions repaired")
    p.set_defaults(fn=cmd_repair)

    p = sub.add_parser("actors")
    common(p)
    p.add_argument("--out", default="", help="derived run with renamed / chosen holders")
    p.set_defaults(fn=cmd_actors)

    p = sub.add_parser("relations")
    common(p)
    p.add_argument("--no-llm", action="store_true", help="derive step only (cross-references), no LLM, no embeddings")
    p.add_argument("--ollama", default="http://localhost:11435", help="Ollama base URL for all-minilm ('' = none)")
    p.add_argument("--judged", default="", help="the run's scores_v3/<name>_dev_chunk_judged.csv (link metric)")
    p.add_argument("--gold-dir", default="E:/EurLex/Claude/results/eval/gold_dev")
    p.set_defaults(fn=cmd_relations)

    p = sub.add_parser("eval-verify")
    p.add_argument("--checks", required=True)
    p.add_argument("--judged", required=True, help="the base run's scores_v3/<name>_dev_chunk_judged.csv")
    p.add_argument("--out", default="")
    p.add_argument("--list", default="")
    p.set_defaults(fn=cmd_eval_verify)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
