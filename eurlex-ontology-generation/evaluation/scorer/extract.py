"""Extract model rules from a run: chunk level (final per-chunk ontology) and act level (refined merged ontology)."""
import glob, json
import pandas as pd
KINDS = {"permissions": "permission", "prohibitions": "prohibition", "duties": "duty", "obligations": "duty"}
def _rules(onto):
    rm = (onto or {}).get("rights_model") or {}
    for k, t in KINDS.items():
        for r in rm.get(k) or []:
            if isinstance(r, dict):
                yield t, r
def _cons(r):
    out = []
    for c in r.get("constraints") or []:
        if isinstance(c, dict):
            out.append(" ".join(str(c.get(x, "") or "") for x in ("left_operand", "operator", "right_operand", "unit")).strip())
    return " ; ".join(out)
def _row(t, r):
    return {"rule_type": t, "party": str(r.get("party", "") or ""), "action": str(r.get("action", "") or ""),
            "action_label": str(r.get("action_label", "") or ""), "action_object": str(r.get("action_object", "") or ""),
            "asset": str(r.get("asset", "") or ""), "constraints": _cons(r), "provision": str(r.get("provision", "") or "")}
def _load(run, d):
    fs = glob.glob(f"{run}/data/04_feature/{d}/part_*.csv")
    return pd.concat([pd.read_csv(f, dtype=str) for f in fs]).fillna("") if fs else pd.DataFrame()
def chunk_rules(run):
    cand = _load(run, "ontology_candidates").drop_duplicates("chunk_id", keep="last").set_index("chunk_id")
    rev = _load(run, "ontology_revisions")
    rev = rev.drop_duplicates("chunk_id", keep="last").set_index("chunk_id") if len(rev) else rev
    rows, status = [], {}
    for cid, c in cand.iterrows():
        src, onto = "candidate", None
        if len(rev) and cid in rev.index and rev.loc[cid, "revision_status"] == "revised":
            src = "revision"; txt = rev.loc[cid, "ontology"]
        else:
            txt = c.ontology
        try:
            onto = json.loads(txt) if txt else None
        except json.JSONDecodeError:
            onto = None
        status[cid] = src if onto else "invalid"
        for i, (t, r) in enumerate(_rules(onto)):
            rows.append({"run_level": "chunk", "chunk_id": cid, "CELEX": c.CELEX, "rid": f"{cid}#{i}", **_row(t, r)})
    return pd.DataFrame(rows), status
def act_rules(run):
    onto = json.load(open(f"{run}/data/07_model_output/eurlex_odrl_ontology_refined.json", encoding="utf-8"))
    rows = []
    for i, (t, r) in enumerate(_rules(onto)):
        for celex in r.get("sources") or [""]:
            rows.append({"run_level": "act", "chunk_id": "", "CELEX": celex, "rid": f"act#{i}#{celex}", **_row(t, r)})
    return pd.DataFrame(rows)
