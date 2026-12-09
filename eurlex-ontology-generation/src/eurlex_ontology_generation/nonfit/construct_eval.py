"""P4: did the agent use the approved constructs, and correctly?

    uv run python -m eurlex_ontology_generation.nonfit.construct_eval <run> --gold evaluation/gold \
        [--gold-graph <T17 l1_gold.ttl>] [--detector-log <P0 nonfit_log dir>] --out <dir>

The frozen scorer reads only permission / prohibition / duty rules, so it cannot see eo_statements; it is used
for the harm check (rules lost), this module for the benefit:
- **construct recall**: gold rows flagged validity / amendment / exception whose quote lies in a processed
  chunk, found by an eo_statement of the matching construct with an overlapping quote. The bar to beat is the
  $0 text detector on the same rows (``--detector-log``): it finds the provision but says nothing structured.
- **field accuracy** (``--gold-graph``): for found validity rows, kind and date against T17's gold graph; for
  amendment rows, the operation (fd_375) against it.
- **statement precision**: share of statements whose quote lands on a gold row with the matching flag, on a
  gold row with another flag, or on no gold row.
- rule fields: rules with ``constraint_logic`` or ``parties``, listed for reading.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

from .catalog import FLAG_CONSTRUCT
from .evaluate import quotes_overlap
from .record import norm, read_jsonl
from .scan import load_run

KIND_IRI = {"entry_into_force": "entryIntoForce", "application": "application", "end_of_validity": "endOfValidity"}
OP_CODE = {"addition": "J", "replacement": "R", "repeal": "A", "deletion": "DEL", "amendment": "M"}
# Wording check (acts without a gold graph, e.g. the T14 dev acts): the kind must match the drafting formula
# in the statement's own quote, and a calendar date must be written in it.
KIND_WORDS = {
    "entry_into_force": r"enter(?:s|ed)? into force|entry into force", "application": r"\bappl(?:y|ies|icable|ication)\b",
    "end_of_validity": r"\bexpire|\buntil\b|\bcease|valid (?:until|for)|no longer", "replacement": r"replaced|substituted",
    "addition": r"inserted|added", "deletion": r"deleted", "repeal": r"repealed", "amendment": r"amended|amending",
}
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]


def wording_ok(stmt: dict) -> bool | None:
    """True / False when the statement's kind (and date) can be checked against its own quote, else None."""
    import re
    q = (stmt.get("quote") or "").lower()
    rx = KIND_WORDS.get(stmt.get("kind") or "")
    if rx is None or stmt.get("construct") not in ("validity", "amendment"):
        return None
    ok = bool(re.search(rx, q))
    d = stmt.get("date") or ""
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", d)
    if ok and m:
        y, mo, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        ok = (d in q) or (f"{day} {MONTHS[mo - 1]} {y}" in q)
    return ok


def gold_rows(gold_dir: str | Path, acts: set[str]) -> list[dict]:
    rows = []
    for celex in sorted(acts):
        p = Path(gold_dir) / f"{celex}.csv"
        if p.exists():
            with open(p, encoding="utf-8") as fh:
                rows += [dict(r, CELEX=celex) for r in csv.DictReader(fh)]
    return rows


def flags(row: dict) -> set[str]:
    out = {f.strip() for f in (row.get("flags") or "").split(";") if f.strip()}
    if (row.get("exception_of") or "").strip():
        out.add("exception")
    return out


def gold_facts(graph_path: str | Path | None) -> dict[str, dict]:
    """goldId -> {validity_kind, date, operation} from the T17 gold graph."""
    if not graph_path:
        return {}
    from rdflib import Graph, URIRef
    eo = "https://w3id.org/eurlex-odrl/ontology#"
    g = Graph().parse(graph_path)
    out: dict[str, dict] = collections.defaultdict(dict)
    for s, gid in g.subject_objects(URIRef(eo + "goldId")):
        k = g.value(s, URIRef(eo + "validityKind"))
        if k is not None:
            out[str(gid)]["validity_kind"] = str(k).rsplit("#", 1)[-1]
            d = g.value(s, URIRef(eo + "onDate"))
            out[str(gid)]["date"] = str(d) if d is not None else ""
        op = g.value(s, URIRef(eo + "amendmentOperation"))
        if op is not None:
            out[str(gid)].setdefault("operations", []).append(str(op).rstrip("/").rsplit("/", 1)[-1])
    return dict(out)


def evaluate(run: str, gold_dir: str, graph: str | None = None, detector_log: str | None = None) -> dict:
    df = load_run(run)
    df = df[df.ontology.notna()]
    texts = {cid: norm(t) for cid, t in zip(df.chunk_id, df.text)}
    statements, rules_ext = [], []
    for cid, celex, onto in zip(df.chunk_id, df.CELEX, df.ontology):
        for s in (onto or {}).get("eo_statements") or []:
            if isinstance(s, dict):
                statements.append({**s, "chunk_id": cid, "CELEX": celex, "nq": norm(s.get("quote", ""))})
        for kind, rules in ((onto or {}).get("rights_model") or {}).items():
            for r in rules or []:
                if isinstance(r, dict) and (r.get("constraint_logic") in ("or", "xone") or len(r.get("parties") or []) >= 2):
                    rules_ext.append({"chunk_id": cid, "kind": kind, "action_label": r.get("action_label"),
                                      "constraint_logic": r.get("constraint_logic", ""), "parties": r.get("parties", []),
                                      "constraints": r.get("constraints", [])})
    acts = set(df.CELEX)
    rows = [r for r in gold_rows(gold_dir, acts)
            if any(norm(r["quote"])[:120] in texts[c] for c in df.chunk_id[df.CELEX == r["CELEX"]])]
    facts = gold_facts(graph)
    det = []
    if detector_log:
        for f in Path(detector_log).glob("*.jsonl"):
            det += [x for x in read_jsonl(f) if x.chunk_id in texts]

    out: dict = {"chunks": len(df), "statements": len(statements),
                 "statements_by_construct": dict(collections.Counter(s.get("construct") for s in statements)),
                 "constructs": {}, "rule_fields": rules_ext}
    for flag, construct in FLAG_CONSTRUCT.items():
        frows = [r for r in rows if flag in flags(r)]
        found, det_found, field_ok, field_n, details = 0, 0, 0, 0, []
        for r in frows:
            gq = norm(r["quote"])
            hits = [s for s in statements if s.get("construct") == construct and s["CELEX"] == r["CELEX"]
                    and quotes_overlap(gq, s["nq"])]
            d_hit = any(x.CELEX == r["CELEX"] and x.category == flag and quotes_overlap(gq, norm(x.quote)) for x in det)
            found += bool(hits)
            det_found += d_hit
            fact, ok = facts.get(r["gold_id"], {}), None
            if hits and construct == "validity" and fact.get("validity_kind"):
                ok = any(KIND_IRI.get(h.get("kind")) == fact["validity_kind"]
                         and (not fact.get("date") or h.get("date") == fact["date"]) for h in hits)
            if hits and construct == "amendment" and fact.get("operations"):
                ok = any(OP_CODE.get(h.get("kind")) in fact["operations"] for h in hits)
            if ok is not None:
                field_n += 1
                field_ok += ok
            details.append({"gold_id": r["gold_id"], "found": bool(hits), "detector": d_hit, "fields_ok": ok,
                            "kinds": [h.get("kind") for h in hits], "dates": [h.get("date") for h in hits],
                            "gold": fact})
        out["constructs"][construct] = {
            "gold_rows": len(frows), "found": found, "detector_found": det_found,
            "field_checked": field_n, "field_ok": field_ok, "rows": details}
    # precision of statements
    cls = collections.Counter()
    for s in statements:
        flag = next((f for f, c in FLAG_CONSTRUCT.items() if c == s.get("construct")), None)
        on = [r for r in rows if r["CELEX"] == s["CELEX"] and quotes_overlap(norm(r["quote"]), s["nq"])]
        if flag and any(flag in flags(r) for r in on):
            cls["on a gold row with the matching flag"] += 1
        elif on:
            cls["on a gold row without that flag"] += 1
        else:
            cls["on no gold row"] += 1
    out["statement_landing"] = dict(cls)
    checks = [(s.get("construct"), wording_ok(s)) for s in statements]
    out["wording_check"] = {c: {"ok": sum(1 for k, v in checks if k == c and v), "checked": sum(1 for k, v in checks if k == c and v is not None)}
                            for c in ("validity", "amendment")}
    out["wording_failures"] = [{"chunk_id": s["chunk_id"], "construct": s.get("construct"), "kind": s.get("kind"),
                                "date": s.get("date"), "quote": s.get("quote", "")[:200]}
                               for s in statements if wording_ok(s) is False]
    return out


def to_markdown(res: dict) -> str:
    lines = [f"Chunks: {res['chunks']} · statements: {res['statements']} {res['statements_by_construct']}", "",
             "| Construct | Gold rows | Found by statement | Found by text detector ($0) | Fields right (checked) |",
             "|---|---|---|---|---|"]
    for k, v in res["constructs"].items():
        lines.append(f"| {k} | {v['gold_rows']} | {v['found']} | {v['detector_found']} | {v['field_ok']} ({v['field_checked']}) |")
    lines += ["", "Statement landing: " + json.dumps(res["statement_landing"], ensure_ascii=False),
              "Wording check (kind / date in the statement's own quote): " + json.dumps(res.get("wording_check", {})),
              f"Rules with constraint_logic or parties: {len(res['rule_fields'])}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--gold", default="evaluation/gold")
    ap.add_argument("--gold-graph", default=None)
    ap.add_argument("--detector-log", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = evaluate(a.run, a.gold, a.gold_graph, a.detector_log)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "constructs.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "constructs.md").write_text(to_markdown(res), encoding="utf-8")
    print(to_markdown(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
