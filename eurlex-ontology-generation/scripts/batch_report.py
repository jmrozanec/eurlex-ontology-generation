"""Summarise one batch run (generation -> review -> revision -> merge/refinement).

The numbers are the baseline the pipeline changes are measured against:
rules per type, what the cleanup/normaliser changed or deleted, which reviewer
weaknesses were discarded and why, missing concepts, chunks re-reviewed
although their ontology did not change, and source concepts that cannot be
found in the refined ontology. `layers`, `checks` and `identity` measure the
second supervisor feedback: what comes only from chunks that never passed review,
elements that contradict their own sentence (utils/rule_checks.py), and concepts
that share a Wikidata / EuroVoc identifier (with --refinement-report: the merges the
refinement made and the candidate clusters left for a person,
utils/entity_identity.py). `missing_items` counts the outcome the
reviser gave each item of the review's to_add list, per round
(pipelines/ontology_revision/missing_items.py).

Example (files copied from a Colab run, see data/09_baseline/):
  uv run python scripts/batch_report.py \
      --candidates data/09_baseline/batch_046/ontology_candidates/part_000.csv \
      --reviews    data/09_baseline/batch_046/ontology_reviews/part_000.csv \
      --revisions  data/09_baseline/batch_046/ontology_revisions/part_000.csv \
      --refined    data/09_baseline/batch_046/eurlex_odrl_ontology_refined.json \
      --batch-id 46 --out data/09_baseline/batch_046/report.json
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eurlex_ontology_generation.utils.concept_linking import link_stats  # noqa: E402
from eurlex_ontology_generation.utils.ontology_merge_common.entity_resolution import (  # noqa: E402
    group_key,
)
from eurlex_ontology_generation.utils.review_layers import (  # noqa: E402
    combine_layers,
    layer_of,
)
from eurlex_ontology_generation.utils.rule_checks import (  # noqa: E402
    class_issues,
    party_keys,
    rule_issues,
)

RULE_KINDS = ("permissions", "prohibitions", "duties")
MAX_CHECK_EXAMPLES = 40


def _load(value):
    if isinstance(value, dict | list):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def _read_csv(path, batch_id):
    if not path:
        return None
    df = pd.read_csv(path)
    if "round" not in df.columns:  # outputs older than the re-review loop
        df["round"] = 0
    if batch_id is not None and "batch_id" in df.columns:
        df = df[df["batch_id"] == batch_id]
    return df


def _rule_counts(ontologies) -> dict:
    counts = Counter()
    empty = 0
    for onto in ontologies:
        rm = (onto or {}).get("rights_model") or {}
        n = 0
        for k in RULE_KINDS:
            m = len(rm.get(k) or [])
            counts[k] += m
            n += m
        empty += n == 0
    return {**{k: counts[k] for k in RULE_KINDS}, "chunks_without_rules": empty}


def _note_codes(series) -> dict:
    codes = Counter()
    for value in series.dropna():
        for note in _load(value) or []:
            if isinstance(note, dict):
                codes[note.get("code", "?")] += 1
    return dict(codes.most_common())


def _provenance(ontologies) -> dict:
    """How the source of classes, rules and constraints was found (utils/provenance.py)."""
    out = {k: Counter() for k in ("classes", "rules", "constraints")}
    for onto in ontologies:
        for c in onto.get("classes") or []:
            out["classes"][(c.get("source") or {}).get("match", "missing")] += 1
        for k in RULE_KINDS:
            for r in (onto.get("rights_model") or {}).get(k) or []:
                out["rules"][(r.get("source") or {}).get("match", "missing")] += 1
                for c in r.get("constraints") or []:
                    out["constraints"][(c.get("source") or {}).get("match", "missing")] += 1
    return {k: dict(v.most_common()) for k, v in out.items()}


REMOVAL_CODES = {"rule_ungrounded_dropped", "constraint_ungrounded_dropped", "example_dropped",
                 "evidence_unverified"}


def _change_log(series) -> dict:
    by_actor, by_code = Counter(), Counter()
    repaired, removed, llm_step = Counter(), Counter(), Counter()
    for value in series.dropna():
        for e in _load(value) or []:
            if isinstance(e, dict):
                by_actor[e.get("actor", "?")] += 1
                by_code[f"{e.get('actor', '?')}:{e.get('code', '?')}"] += 1
                code = e.get("code", "")
                if code.endswith("_repaired"):
                    repaired[f"{code} ({'llm' if e.get('actor') == 'llm_reviewer' else 'code'})"] += 1
                elif code in REMOVAL_CODES:
                    removed[code] += 1
                    # outcome of the Repairer's LLM step, written by ontology_cleanup/normalize
                    m = _LLM_OUTCOME.search(str(e.get("detail", "")))
                    if m:
                        llm_step[m.group(1)] += 1
                if code.endswith("_repaired") and e.get("actor") == "llm_reviewer":
                    llm_step["llm_accepted"] += 1
    return {"by_actor": dict(by_actor.most_common()), "by_code": dict(by_code.most_common()),
            "repaired": dict(repaired.most_common()), "removed": dict(removed.most_common()),
            "repair_llm_step": dict(llm_step.most_common())}


_LLM_OUTCOME = re.compile(r"; (llm_off|llm_error:\w+|remove|correct|llm_correct_not_verified)\)?$")


def _canon(onto) -> str:
    return json.dumps(onto, sort_keys=True, ensure_ascii=False)


def candidates_report(df) -> dict:
    ontos = [_load(v) for v in df["ontology"]]
    return {
        "chunks": len(df),
        "invalid_json": sum(1 for o in ontos if not isinstance(o, dict) or "error" in o),
        "rules": _rule_counts(o for o in ontos if isinstance(o, dict)),
        "cleanup_notes": _note_codes(df["cleanup_notes"]) if "cleanup_notes" in df else {},
        "provenance": _provenance(o for o in ontos if isinstance(o, dict)),
        "change_log": _change_log(df["change_log"]) if "change_log" in df else {},
    }


def reviews_report(df) -> dict:
    out = {}
    for rnd, part in df.groupby("round"):
        findings, kept, discarded, reasons = Counter(), 0, 0, Counter()
        missing_total, chunks_with_missing, missing_examples = 0, 0, []
        for _, row in part.iterrows():
            for f in _load(row.get("automatic_checks")) or []:
                if isinstance(f, dict):
                    findings[f"{f.get('severity')}:{f.get('code')}"] += 1
            review = _load(row.get("review")) or {}
            kept += len(review.get("weaknesses") or [])
            for w in review.get("discarded_weaknesses") or []:
                discarded += 1
                for r in w.get("discard_reasons") or []:
                    # group "json_path not found in ontology: <path>" etc. by kind
                    reasons[re.sub(r"'[^']*'", "<path>", str(r).split(":")[0])] += 1
            missing = review.get("missing_concepts") or []
            missing_total += len(missing)
            chunks_with_missing += bool(missing)
            missing_examples.extend(missing[: max(0, 10 - len(missing_examples))])
        out[str(int(rnd))] = {
            "chunks": len(part),
            "approved": int(part["approved"].astype(str).str.lower().eq("true").sum()),
            "status": dict(Counter(part["status"].astype(str))) if "status" in part else {},
            "to_add_items": sum(len(_load(v) or []) for v in part.get("to_add", pd.Series(dtype=str)).dropna()),
            "automatic_findings": dict(findings.most_common()),
            "weaknesses_kept": kept,
            "weaknesses_discarded": discarded,
            "discard_reasons": dict(reasons.most_common()),
            "missing_concepts": missing_total,
            "chunks_with_missing_concepts": chunks_with_missing,
            "missing_concepts_examples": missing_examples,
        }
    return out


def _strip_prov(x):
    if isinstance(x, dict):
        return {k: _strip_prov(v) for k, v in x.items() if k not in ("source", "provenance")}
    if isinstance(x, list):
        return [_strip_prov(v) for v in x]
    return x


def unchanged_rereviews(df) -> dict:
    """Chunks whose ontology was identical in consecutive review rounds, and how
    many of those were sent to the LLM judge again (vs. review reused)."""
    by_chunk = defaultdict(dict)
    status = {}
    for _, row in df.iterrows():
        onto = _load(row.get("ontology"))
        by_chunk[row["chunk_id"]][int(row["round"])] = _canon(_strip_prov(onto)) if onto is not None else None
        status[(row["chunk_id"], int(row["round"]))] = str(row.get("status"))
    pairs, unchanged, judged_again, ids = 0, 0, 0, []
    for chunk_id, rounds in by_chunk.items():
        ordered = sorted(rounds)
        for a, b in zip(ordered, ordered[1:]):
            pairs += 1
            if rounds[a] is not None and rounds[a] == rounds[b]:
                unchanged += 1
                ids.append(f"{chunk_id}@{b}")
                judged_again += status.get((chunk_id, b)) not in ("reused_unchanged", "stalled")
    return {"round_pairs": pairs, "unchanged": unchanged, "unchanged_judged_again_by_llm": judged_again,
            "examples": ids[:20]}


def _latest_round(df):
    """Revisions are stored per (chunk, round): keep the latest round of each chunk."""
    if "round" not in df.columns:
        return df
    return (df.assign(_r=df["round"].fillna(0).astype(int)).sort_values("_r")
            .drop_duplicates("chunk_id", keep="last").drop(columns="_r"))


def revisions_report(all_rounds) -> dict:
    df = _latest_round(all_rounds)
    ontos = [_load(v) for v in df["ontology"]]
    return {
        "chunks": len(df),
        "rows_all_rounds": len(all_rounds),
        "status": dict(Counter(df.get("revision_status", pd.Series(dtype=str)).fillna("?"))),
        "rules": _rule_counts(o for o in ontos if isinstance(o, dict)),
        "normalization_changes": (_note_codes(df["normalization_changes"])
                                  if "normalization_changes" in df else {}),
        "provenance": _provenance(o for o in ontos if isinstance(o, dict)),
        "change_log": _change_log(df["change_log"]) if "change_log" in df else {},
    }


MAX_OPEN_EXAMPLES = 15


def missing_items_report(all_rounds) -> dict:
    """Per revision round: to_add items, their outcome (added / declined / open) per kind,
    who decided, decline reasons, LLM calls, items left without any outcome."""
    out = {}
    if "round" not in all_rounds.columns:
        return out
    for rnd, df in sorted(all_rounds.groupby(all_rounds["round"].fillna(0).astype(int))):
        outcomes, reasons, actors, open_examples = Counter(), Counter(), Counter(), []
        items = without = calls = 0
        for _, row in df.iterrows():
            to_add = _load(row.get("to_add")) or []
            resolution = _load(row.get("to_add_resolution")) or []
            ids = {r.get("id") for r in resolution if isinstance(r, dict)}
            items += len(to_add)
            without += sum(1 for i in to_add if isinstance(i, dict) and i.get("id") not in ids)
            for r in resolution:
                if not isinstance(r, dict):
                    continue
                outcomes[f"{r.get('kind')}:{r.get('outcome')}"] += 1
                actors[f"{r.get('outcome')}:{r.get('by') or r.get('actor')}"] += 1
                calls += int(r.get("attempts") or 0)
                if r.get("outcome") == "declined":
                    reasons[f"{r.get('kind')}:{r.get('reason_code')}"] += 1
                if r.get("outcome") == "open" and len(open_examples) < MAX_OPEN_EXAMPLES:
                    what = r.get("term") or (r.get("sentence") or "")[:120]
                    open_examples.append(f"{row['chunk_id']} {what}: {r.get('reason', '')[:160]}")
        out[str(rnd)] = {"to_add_items": items, "items_without_outcome": without,
                         "outcomes": dict(sorted(outcomes.items())), "decided_by": dict(sorted(actors.items())),
                         "decline_reasons": dict(reasons.most_common()), "llm_calls": calls,
                         "open_examples": open_examples}
    return out


def _entity_keys(onto) -> dict:
    keys = {}
    for section in ("classes", "individuals"):
        for c in onto.get(section) or []:
            if not isinstance(c, dict) or not isinstance(c.get("name"), str):
                continue
            etype = c.get("type") or ""
            keys[group_key(etype, c["name"])] = c["name"]
            for alias in c.get("merged_from") or []:
                if isinstance(alias, str):
                    keys[group_key(etype, alias)] = c["name"]
    return keys


def coverage_report(source_ontos, refined, merge_coverages=None) -> dict:
    """Source class names whose merge key is absent from the refined ontology.

    Names merged by embedding similarity under a different key show up here
    too, so this is an upper bound on what was lost. With the merge coverage
    files (data/08_reporting/merge_coverage/*.json) every such name is explained:
    dropped with a reason, or merged into a canonical name that is in the refined
    ontology; the rest are `unexplained`.
    """
    target = _entity_keys(refined)
    source = {}
    for onto in source_ontos:
        source.update(_entity_keys(onto))
    missing = sorted(name for key, name in source.items() if key not in target)
    rm = refined.get("rights_model") or {}
    out = {
        "source_concepts": len(source),
        "refined_concepts": len({v for v in target.values()}),
        "source_keys_not_found": len(missing),
        "not_found": missing,
        "refined_rules": {k: len(rm.get(k) or []) for k in RULE_KINDS},
    }
    if merge_coverages:
        # a name can have several entries (e.g. split as a class, kept whole as the asset
        # of a rule and split later by the refinement): any entry that explains it counts
        fate: dict[str, list[dict]] = defaultdict(list)
        for cov in merge_coverages:
            for m in cov.get("concept_mapping") or []:
                if isinstance(m.get("name"), str):
                    fate[m["name"]].append(m)
        explained, unexplained = {}, []
        for name in missing:
            for m in fate.get(name, []):
                canonical = m.get("canonical")
                targets = canonical if isinstance(canonical, list) else [canonical]
                if m["status"] == "dropped":
                    explained[name] = f"dropped: {m['reason']}"
                    break
                if targets and all(t and group_key("class", t) in target for t in targets):
                    explained[name] = f"{m['status']} into {', '.join(targets)}"
                    break
            else:
                unexplained.append(name)
        out["not_found_explained"] = explained
        out["not_found_unexplained"] = unexplained
        out["merge"] = [{k: cov.get(k) for k in ("source_label", "source_concepts", "mapped", "split",
                                                 "dropped", "coverage", "dropped_by_reason", "rules")}
                        | {"silent_losses": len(cov.get("silent_losses") or [])} for cov in merge_coverages]
    return out


def _approved_chunks(reviews) -> dict[str, bool]:
    """Verdict per chunk as the merge reads it: the latest review, if it judged a revision."""
    latest = _latest_round(reviews)
    ok = latest["approved"].astype(str).str.lower().eq("true") & (latest["round"].fillna(0).astype(int) >= 1)
    return dict(zip(latest["chunk_id"], ok.tolist()))


def _layer(element: dict) -> str:
    """review_status.layer (refinement with review layers), else approved support."""
    return layer_of(element)


def layers_report(refined: dict, reviews=None, blocking=()) -> dict:
    """Rules and concepts supported by at least one approved chunk (core) or by none."""
    rules = {layer: Counter() for layer in ("core", "unreviewed")}
    for k in RULE_KINDS:
        for r in (refined.get("rights_model") or {}).get(k) or []:
            rules[_layer(r)][k] += 1
    concepts = Counter(_layer(c) for s in ("classes", "individuals") for c in refined.get(s) or [])
    out: dict = {
        "rules": {layer: {"total": sum(c.values()), **{k: c[k] for k in RULE_KINDS}} for layer, c in rules.items()},
        "concepts": {layer: concepts[layer] for layer in ("core", "unreviewed")},
    }
    if reviews is not None:
        approved = _approved_chunks(reviews)
        n = sum(approved.values())
        out["chunks"] = {"approved": n, "unapproved": len(approved) - n}
        blocked = {}
        for _, row in _latest_round(reviews).iterrows():
            if approved[row["chunk_id"]]:
                continue
            codes = Counter(f.get("code") for f in _load(row.get("automatic_checks")) or []
                            if isinstance(f, dict) and f.get("severity") != "info")
            blocked[row["chunk_id"]] = {"section": str(row.get("text") or "").split("\n")[0].lstrip("§ "),
                                        "findings": dict(codes.most_common()),
                                        "blocking": sorted(c for c in codes if c in blocking)}
        out["unapproved_chunks"] = dict(sorted(blocked.items()))
    return out


def _tally(items) -> dict:
    """items: (layer, element kind, label, issues) -> elements per issue code and layer."""
    total, flagged, codes, examples = Counter(), Counter(), defaultdict(Counter), defaultdict(list)
    for layer, kind, label, issues in items:
        total[layer] += 1
        flagged[layer] += bool(issues)
        for code in {i["code"] for i in issues}:
            codes[code][layer] += 1
        for i in issues:
            examples[i["code"]].append(f"[{layer}] {kind} {label}: {i['detail'][:140]}")
    return {
        "elements": dict(total), "with_issues": dict(flagged),
        "by_code": {c: {"total": sum(n.values()), **n} for c, n in
                    sorted(codes.items(), key=lambda x: -sum(x[1].values()))},
        "examples": {c: v[:MAX_CHECK_EXAMPLES] for c, v in sorted(examples.items())},
    }


def checks_report(refined: dict, text_of: dict[str, str]) -> dict:
    """Refined rules and concepts that contradict the sentence they rest on."""
    parties = party_keys(refined)
    rules = [(_layer(r), k, str(r.get("action_label") or r.get("action")), rule_issues(k, r, text_of, parties))
             for k in RULE_KINDS for r in (refined.get("rights_model") or {}).get(k) or []]
    concepts = [(_layer(c), s, str(c.get("name")), class_issues(c, text_of))
                for s in ("classes", "individuals") for c in refined.get(s) or []]
    return {"rules": _tally(rules), "concepts": _tally(concepts)}


def revision_checks_report(revisions, approved: dict[str, bool]) -> dict:
    """The same checks on the rules of the chunk ontologies, before the merge (latest round)."""
    rules = []
    for _, row in _latest_round(revisions).iterrows():
        onto = _load(row["ontology"])
        if not isinstance(onto, dict):
            continue
        layer = "core" if approved.get(row["chunk_id"]) else "unreviewed"
        parties, text_of = party_keys(onto), {row["chunk_id"]: row["text"]}
        for k in RULE_KINDS:
            for r in (onto.get("rights_model") or {}).get(k) or []:
                rules.append((layer, k, f"{row['chunk_id']} {r.get('action_label') or r.get('action')}",
                              rule_issues(k, r, text_of, parties)))
    return _tally(rules)


def identity_resolution(report: dict) -> dict:
    """Merges made by the refinement and candidate clusters (refinement report)."""
    ident = report.get("identity") or {}
    return {
        "counts": ident.get("counts") or {},
        "merged": [f"{', '.join(m['members'])} -> {m['into']} ({', '.join(m['signals'])})"
                   for m in ident.get("merged") or []],
        "candidates": [f"{', '.join(x['name'] for x in c['members'])} (score {c['score']}, "
                       f"{'; '.join(sorted({s for p in c['pairs'] for s in p['signals']}))}"
                       f"{', ambiguous' if c.get('ambiguous') else ''})"
                       for c in ident.get("candidates") or []],
    }


def identity_report(refined: dict) -> dict:
    """Concepts that share an identifier, with type, relation and method of each link."""
    groups: dict[str, dict[str, str]] = defaultdict(dict)
    for section in ("classes", "individuals"):
        for c in refined.get(section) or []:
            method = c.get("link_method") or {}
            if c.get("wikidata"):
                groups[f"wikidata:{c['wikidata']}"][c["name"]] = (
                    f"{c.get('type')}, {c.get('wikidata_relation', 'exact')}, {method.get('wikidata', 'gazetteer')}")
            ev = c.get("eurovoc") or {}
            if ev.get("id"):
                groups[f"eurovoc:{ev['id']}"][c["name"]] = (
                    f"{c.get('type')}, {ev.get('relation')}, {method.get('eurovoc')}")
    shared = {k: v for k, v in groups.items() if len(v) > 1}
    return {"shared_identifiers": len(shared),
            "concepts_involved": len({name for v in shared.values() for name in v}), "groups": shared}


def _blocking_codes() -> set[str]:
    path = Path(__file__).resolve().parent.parent / "conf/base/parameters_ontology_review.yml"
    params = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return set(params["ontology_review"]["approval_thresholds"]["blocking_codes"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidates")
    p.add_argument("--reviews")
    p.add_argument("--revisions")
    p.add_argument("--refined", help="refined (or merged) ontology JSON")
    p.add_argument("--unreviewed", help="unreviewed layer JSON (eurlex_odrl_ontology_unreviewed.json): "
                                        "counted together with --refined")
    p.add_argument("--refinement-report", help="ontology_refinement_report.json: identity merges and candidates")
    p.add_argument("--merge-coverage", nargs="*", default=[],
                   help="merge coverage JSON files (data/08_reporting/merge_coverage/*.json)")
    p.add_argument("--batch-id", type=int, help="keep only rows of this batch")
    p.add_argument("--out", help="write the report as JSON here")
    args = p.parse_args()

    report: dict = {}
    candidates = _read_csv(args.candidates, args.batch_id)
    reviews = _read_csv(args.reviews, args.batch_id)
    revisions = _read_csv(args.revisions, args.batch_id)
    if candidates is not None:
        report["candidates"] = candidates_report(candidates)
    if reviews is not None:
        report["reviews"] = reviews_report(reviews)
        report["unchanged_rereviews"] = unchanged_rereviews(reviews)
    if revisions is not None:
        report["revisions"] = revisions_report(revisions)
        report["missing_items"] = missing_items_report(revisions)
    if args.refined:
        refined = json.loads(Path(args.refined).read_text(encoding="utf-8"))
        if args.unreviewed:
            refined = combine_layers(refined, json.loads(Path(args.unreviewed).read_text(encoding="utf-8")))
        source = _latest_round(revisions) if revisions is not None else candidates
        if source is not None:
            ontos = [o for o in (_load(v) for v in source["ontology"]) if isinstance(o, dict)]
            coverages = [json.loads(Path(f).read_text(encoding="utf-8")) for f in args.merge_coverage]
            report["merge_coverage"] = coverage_report(ontos, refined, coverages)
        report["concept_links"] = link_stats(refined)
        report["layers"] = layers_report(refined, reviews, _blocking_codes())
        texts: dict[str, str] = {}
        for df in (candidates, revisions):
            if df is not None and "text" in df:
                texts.update(df.dropna(subset=["text"]).set_index("chunk_id")["text"].to_dict())
        report["checks"] = checks_report(refined, texts)
        report["identity"] = identity_report(refined)
        if args.refinement_report:
            report["identity"]["resolution"] = identity_resolution(
                json.loads(Path(args.refinement_report).read_text(encoding="utf-8")))
    if revisions is not None and reviews is not None:
        report["revision_checks"] = revision_checks_report(revisions, _approved_chunks(reviews))

    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)  # noqa: T201


if __name__ == "__main__":
    main()
