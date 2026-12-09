"""Review layers: what passed review (core) and what did not (unreviewed).

The merge takes every chunk, approved or not, so a concept has one name in both
layers and the coverage check sees everything. Each class, rule and constraint
carries `support.approved_chunks`: how many review-approved chunks it comes from.
The refinement gives every element a `review_status`

    {"status": approved | human_approved | referenced_by_core_rule
               | unreviewed | rejected,
     "layer":  core | unreviewed,
     "chunks": [{"chunk_id", "approved", "round", "status", "blocking", ...}]}

and the export writes the two layers to two files: the core ontology, and an
unreviewed layer that imports it. Elements leave the unreviewed layer only by a
person's decision (`promote_rule`, `approve_chunk`); `reject_rule` keeps a rule
out with the reason recorded.

  approved                 supported by at least one chunk approved by a re-review
  human_approved           promoted by an accepted curation decision
  referenced_by_core_rule  concept with no approved support, used by a core rule
                           (kept in the core so that the rule is complete)
  unreviewed               only from chunks that never passed review
  rejected                 kept out of the core by an accepted decision
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .changelog import change, class_target

RULE_KINDS = ("permissions", "prohibitions", "duties")
CORE, UNREVIEWED = "core", "unreviewed"
LAYER_MODES = ("split", "all")
CORE_STATUSES = {"approved", "human_approved", "referenced_by_core_rule"}


def _dicts(value: Any) -> list[dict]:
    return [i for i in value if isinstance(i, dict)] if isinstance(value, list) else []


def _approved(obj: dict) -> bool:
    s = obj.get("support")
    return isinstance(s, dict) and bool(s.get("approved_chunks"))


def _chunks(obj: dict) -> list[str]:
    return list(dict.fromkeys(p["chunk_id"] for p in _dicts(obj.get("provenance")) if p.get("chunk_id")))


# ------------------------------------------------------------ review verdicts
def chunk_verdict(review_row: dict, approved: bool) -> dict:
    """What the latest review of a chunk said: enough to show a person why the chunk
    is not in the core (blocking codes, scores, warnings, verified weaknesses)."""
    try:
        review = json.loads(review_row.get("review") or "{}")
    except (TypeError, ValueError):
        review = {}
    try:
        findings = json.loads(review_row.get("automatic_checks") or "[]")
    except (TypeError, ValueError):
        findings = []
    rnd = int(review_row.get("round") or 0)
    out = {"approved": bool(approved), "round": rnd, "status": str(review_row.get("status") or "")}
    if approved:
        return out
    codes: dict[str, int] = {}
    for f in findings if isinstance(findings, list) else []:
        if isinstance(f, dict) and f.get("severity") != "info":
            codes[f.get("code", "?")] = codes.get(f.get("code", "?"), 0) + 1
    out.update(
        blocking=list(review.get("blocking_findings") or []),
        findings=codes,
        overall_score=review.get("overall_score"),
        odrl_compliance=review.get("odrl_compliance"),
        verified_weaknesses=len(review.get("weaknesses") or []),
    )
    if rnd < 1:
        out["note"] = "only the first draft was reviewed (round 0)"
    return {k: v for k, v in out.items() if v not in (None, [], {})}


def verdict_text(verdict: dict) -> str:
    """One line for a person: '32016D2371_9 (round 2): blocking modal_without_rule; score 3/5 ...'."""
    parts = []
    if verdict.get("blocking"):
        parts.append("blocking " + ", ".join(verdict["blocking"]))
    if verdict.get("overall_score") is not None:
        parts.append(f"score {verdict['overall_score']}/5, ODRL {verdict.get('odrl_compliance')}/5")
    if verdict.get("verified_weaknesses"):
        parts.append(f"{verdict['verified_weaknesses']} verified weakness(es)")
    if verdict.get("findings"):
        parts.append("warnings " + ", ".join(f"{c} x{n}" for c, n in verdict["findings"].items()))
    if verdict.get("note"):
        parts.append(verdict["note"])
    return f"{verdict.get('chunk_id', '?')} (round {verdict.get('round')}): " + ("; ".join(parts) or "not approved")


def load_chunk_reviews(directory: str | None) -> dict[str, dict]:
    """chunk_id -> verdict, from the partition merge provenance files (`chunk_reviews`)."""
    out: dict[str, dict] = {}
    if not directory or not Path(directory).exists():
        return out
    for path in sorted(Path(directory).glob("part_*.json")):
        out.update(json.loads(path.read_text(encoding="utf-8")).get("chunk_reviews") or {})
    return out


# ------------------------------------------------------------ status per element
def _decisions(curation: list[dict], kind: str, field: str) -> set[str]:
    return {d[field] for d in curation if d.get("type") == kind and d.get(field)}


def assign_review_status(refined: dict, chunk_reviews: dict[str, dict] | None = None,  # noqa: PLR0912
                         curation: list[dict] | None = None, mode: str = "split") -> list[dict]:
    """Set `review_status` on every class, individual, rule, relationship, pattern and
    example of a refined ontology (in place). Returns change events (actor human for
    the decisions applied). With mode 'all' every element is in the core layer."""
    if mode not in LAYER_MODES:
        raise ValueError(f"layers must be one of {LAYER_MODES}, not {mode!r}")
    chunk_reviews = chunk_reviews or {}
    curation = curation or []
    promoted = _decisions(curation, "promote_rule", "rule_id")
    rejected = _decisions(curation, "reject_rule", "rule_id")
    approved_chunks = _decisions(curation, "approve_chunk", "chunk_id")
    events: list[dict] = []

    def status_of(obj: dict, chunks: list[str]) -> dict:
        reasons = [{"chunk_id": c, **chunk_reviews[c]} for c in chunks
                   if c in chunk_reviews and not chunk_reviews[c].get("approved")]
        return {"chunks": reasons} if reasons else {}

    # rules first: a core rule pulls its party and asset into the core
    core_names: set[str] = set()
    for kind in RULE_KINDS:
        for r in _dicts((refined.get("rights_model") or {}).get(kind)):
            chunks = _chunks(r)
            rid = r.get("id")
            if rid in rejected:
                status = "rejected"
                events.append(change("curated_rule_rejected", rid, actor="human",
                                     target=f"rights_model.{kind}[{rid}]", after="rejected"))
            elif _approved(r):
                status = "approved"
            elif rid in promoted or approved_chunks & set(chunks):
                status = "human_approved"
                why = rid if rid in promoted else ", ".join(sorted(approved_chunks & set(chunks)))
                events.append(change("curated_rule_promoted", why, actor="human",
                                     target=f"rights_model.{kind}[{rid}]", before="unreviewed",
                                     after="human_approved"))
            else:
                status = "unreviewed"
            layer = CORE if mode == "all" or status in CORE_STATUSES else UNREVIEWED
            r["review_status"] = {"status": status, "layer": layer,
                                  **(status_of(r, chunks) if layer == UNREVIEWED else {})}
            if layer == CORE:
                core_names.update(x for x in (r.get("party"), r.get("asset")) if x)

    for section in ("classes", "individuals"):
        for e in _dicts(refined.get(section)):
            chunks = _chunks(e)
            if _approved(e):
                status = "approved"
            elif approved_chunks & set(chunks):
                status = "human_approved"
                events.append(change("curated_concept_promoted", ", ".join(sorted(approved_chunks & set(chunks))),
                                     actor="human", target=class_target(e["name"]), before="unreviewed",
                                     after="human_approved"))
            elif e["name"] in core_names:
                status = "referenced_by_core_rule"
            else:
                status = "unreviewed"
            layer = CORE if mode == "all" or status in CORE_STATUSES else UNREVIEWED
            e["review_status"] = {"status": status, "layer": layer,
                                  **(status_of(e, chunks) if layer == UNREVIEWED else {})}

    core = {e["name"] for s in ("classes", "individuals") for e in _dicts(refined.get(s))
            if e["review_status"]["layer"] == CORE}

    def tag(obj: dict, names: list[str]) -> None:
        derived = obj.get("derived") and not obj.get("support")
        ok = (_approved(obj) or derived) and all(n in core for n in names)
        obj["review_status"] = {"status": "approved" if ok else "unreviewed",
                                "layer": CORE if mode == "all" or ok else UNREVIEWED}

    for rel in _dicts(refined.get("relationships")):
        tag(rel, [rel.get("source"), rel.get("target")])
    for p in _dicts(refined.get("legal_patterns")):
        tag(p, list(p.get("entities_involved") or []))
    for x in _dicts(refined.get("example_instances")):
        tag(x, [x.get("entity")])
    return events


# ------------------------------------------------------------ split / combine
def layer_of(obj: dict) -> str:
    """core or unreviewed; elements without a review_status count by their support."""
    status = obj.get("review_status")
    if isinstance(status, dict) and status.get("layer"):
        return status["layer"]
    return CORE if _approved(obj) else UNREVIEWED


def split_layers(refined: dict) -> tuple[dict, dict]:
    """(core, unreviewed): the same ontology twice, each with the elements of its layer."""
    def pick(layer: str) -> dict:
        out = {k: v for k, v in refined.items()
               if k not in ("classes", "individuals", "relationships", "rights_model",
                            "legal_patterns", "example_instances")}
        for k in ("classes", "individuals", "relationships", "legal_patterns", "example_instances"):
            out[k] = [x for x in _dicts(refined.get(k)) if layer_of(x) == layer]
        out["rights_model"] = {k: [r for r in _dicts((refined.get("rights_model") or {}).get(k))
                                   if layer_of(r) == layer] for k in RULE_KINDS}
        if layer == UNREVIEWED:
            out["ontology_name"] = f"{refined.get('ontology_name', 'EurLex ODRL Ontology')} - unreviewed layer"
            out["description"] = ("Elements extracted only from chunks that did not pass review. "
                                  "They are not part of the core ontology until a person promotes them.")
        ext = (refined.get("odrl_alignment") or {}).get("extensions")
        if ext is not None:
            names = {c["name"] for c in out["classes"]}
            out["odrl_alignment"] = {**refined["odrl_alignment"], "extensions": [n for n in ext if n in names]}
        return out
    return pick(CORE), pick(UNREVIEWED)


def combine_layers(core: dict, unreviewed: dict | None) -> dict:
    """The two layers in one ontology again (reports, linking, curation)."""
    if not unreviewed:
        return core
    out = dict(core)
    for k in ("classes", "individuals", "relationships", "legal_patterns", "example_instances"):
        out[k] = _dicts(core.get(k)) + _dicts(unreviewed.get(k))
    out["rights_model"] = {k: _dicts((core.get("rights_model") or {}).get(k))
                           + _dicts((unreviewed.get("rights_model") or {}).get(k)) for k in RULE_KINDS}
    return out


def layer_counts(refined: dict) -> dict:
    """Elements per layer and status (refinement report, batch_report)."""
    out: dict[str, dict] = {}
    for layer in (CORE, UNREVIEWED):
        rules = {k: [r for r in _dicts((refined.get("rights_model") or {}).get(k)) if layer_of(r) == layer]
                 for k in RULE_KINDS}
        status: dict[str, int] = {}
        for x in [*sum(rules.values(), []),
                  *(e for s in ("classes", "individuals") for e in _dicts(refined.get(s)))]:
            if layer_of(x) == layer:
                s = (x.get("review_status") or {}).get("status", "?")
                status[s] = status.get(s, 0) + 1
        out[layer] = {
            "rules": sum(len(v) for v in rules.values()), **{k: len(v) for k, v in rules.items()},
            "classes": sum(1 for e in _dicts(refined.get("classes")) if layer_of(e) == layer),
            "individuals": sum(1 for e in _dicts(refined.get("individuals")) if layer_of(e) == layer),
            "relationships": sum(1 for e in _dicts(refined.get("relationships")) if layer_of(e) == layer),
            "status": status,
        }
    return out
