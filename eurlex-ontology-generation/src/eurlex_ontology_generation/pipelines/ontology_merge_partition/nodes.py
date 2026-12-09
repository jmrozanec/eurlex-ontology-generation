import json
from pathlib import Path

import pandas as pd

from eurlex_ontology_generation.utils.changelog import change, class_target, stamp
from eurlex_ontology_generation.utils.ontology_merge_common.act_aliases import (
    apply_act_aliases,
)
from eurlex_ontology_generation.utils.ontology_merge_common.assembly import (
    assemble_merged_ontology,
    check_coverage,
    merge_coverage,
    validate_merged_ontology,
)
from eurlex_ontology_generation.utils.ontology_merge_common.entity_resolution import (
    canonicalize_clusters,
    cluster_entities,
    extract_entities,
)
from eurlex_ontology_generation.utils.ontology_merge_common.pair_judge import (
    hierarchy_from_report,
    judge_and_join,
)
from eurlex_ontology_generation.utils.review_layers import chunk_verdict


# Load one revisions partition file (data/04_feature/ontology_revisions/part_XXX.csv).
# Works even if the file is only partially filled (e.g. only a few
# batches processed so far out of the 1000 the partition can hold) -
# useful to test the merge on a small slice while the full dataset is
# still being processed in the background.
#
# When reviews_directory is given, each revision gets the verdict of its
# latest review round as an `approved` column. The merge then records, for
# every class and rule, how much of its support comes from approved chunks
# (support.approved_chunks): the refinement splits the ontology into a core and
# an unreviewed layer on it (utils/review_layers.py). `review_verdict` keeps what
# the latest review said (blocking codes, scores), to show why a chunk is out.
def load_partition_revisions(part_id: int, revisions_directory: str,
                             reviews_directory: str | None = None,
                             exclude_unapproved: bool = False) -> pd.DataFrame:
    path = Path(revisions_directory) / f"part_{part_id:03d}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Revisions partition not found: {path}")

    revisions = pd.read_csv(path, encoding="utf-8")
    if revisions.empty:
        raise ValueError(f"Revisions partition {path} is empty.")
    # revisions are kept per (chunk, round): merge the latest round of each chunk
    if "round" in revisions.columns:
        revisions = (revisions.assign(_r=revisions["round"].fillna(0).astype(int))
                     .sort_values("_r").drop_duplicates("chunk_id", keep="last")
                     .drop(columns="_r").reset_index(drop=True))

    revisions["approved"] = False
    revisions["review_verdict"] = json.dumps(chunk_verdict({}, False))
    review_path = Path(reviews_directory) / f"part_{part_id:03d}.csv" if reviews_directory else None
    if review_path and review_path.exists():
        reviews = pd.read_csv(review_path, encoding="utf-8")
        if "round" not in reviews.columns:
            reviews["round"] = 0
        reviews["round"] = reviews["round"].fillna(0).astype(int)
        latest = reviews.sort_values("round").drop_duplicates("chunk_id", keep="last")
        verdict = latest.set_index("chunk_id")["approved"].astype(str).str.lower().eq("true")
        # a verdict counts only if that review saw the ontology being merged:
        # round 0 reviewed the candidate, so only rounds >= 1 judge a revision
        reviewed_revision = latest.set_index("chunk_id")["round"] >= 1
        revisions["approved"] = revisions["chunk_id"].map(verdict & reviewed_revision).fillna(False)
        by_chunk = {r["chunk_id"]: r for r in latest.astype(object).where(latest.notna(), None).to_dict("records")}
        revisions["review_verdict"] = [
            json.dumps(chunk_verdict(by_chunk.get(cid) or {}, bool(ok)), ensure_ascii=False)
            for cid, ok in zip(revisions["chunk_id"], revisions["approved"])]
        if exclude_unapproved:
            revisions = revisions[revisions["approved"]].reset_index(drop=True)

    return revisions


# Merge every ontology in this partition into a single one: extract
# entities -> embed -> cluster -> canonicalize -> deterministic assembly.
def merge_partition(  # noqa: PLR0913
    revisions: pd.DataFrame,
    part_id: int,
    embedding_model: str,
    similarity_threshold: float,
    embedding_backend: dict | None = None,
    fail_on_silent_loss: bool = True,
    pair_judge: dict | None = None,
) -> tuple[dict, dict, pd.DataFrame]:
    # acronyms the act defines ("Crypto Approval Authority (CAA)") -> one name per entity, per act
    revisions, alias_report = apply_act_aliases(revisions)
    entities = extract_entities(revisions)
    entities_with_clusters = cluster_entities(entities, embedding_model, similarity_threshold, embedding_backend)
    # optional: an LLM decides, per act, which look-alike clusters are the same entity
    entities_with_clusters, judge_report = judge_and_join(entities_with_clusters, revisions, pair_judge)
    canonical_map, cluster_report = canonicalize_clusters(entities_with_clusters)
    # judge's narrower/broader verdicts -> `broader` on the narrower class (empty unless link_broader)
    hierarchy = hierarchy_from_report(judge_report, canonical_map)

    merged, provenance = assemble_merged_ontology(
        revisions, canonical_map, source_label=f"partition_{part_id:03d}", hierarchy=hierarchy
    )
    provenance["act_aliases"] = alias_report
    provenance["pair_judge"] = judge_report
    provenance["validation_issues"] = validate_merged_ontology(merged)
    attach_coverage(merged, provenance, fail_on_silent_loss)
    provenance["chunk_reviews"] = chunk_reviews(revisions)

    return merged, provenance, cluster_report


# Review verdict of every merged chunk (read by the refinement for the review layers)
def chunk_reviews(revisions: pd.DataFrame) -> dict[str, dict]:
    if "review_verdict" not in revisions.columns:
        return {}
    out = {}
    for cid, value in zip(revisions["chunk_id"], revisions["review_verdict"]):
        try:
            out[str(cid)] = json.loads(value)
        except (TypeError, ValueError):
            continue
    return out


# Coverage of the merge (every source concept -> canonical, or dropped with a reason).
# The full report, with the concept mapping, goes to its own file (see
# persist_coverage); the provenance keeps the summary.
def attach_coverage(merged: dict, provenance: dict, fail_on_silent_loss: bool) -> dict:
    record_act_aliases(provenance)
    coverage = merge_coverage(merged, provenance)
    coverage["concept_mapping"] = provenance.pop("concept_mapping", [])
    provenance["merge_coverage"] = coverage
    check_coverage(coverage, fail_on_silent_loss)
    return coverage


def record_act_aliases(provenance: dict) -> None:
    """apply_act_aliases renames names before the merge ({CELEX: {"old -> new": n}} in
    provenance["act_aliases"]): the concept mapping then holds only the new name, and the
    old spelling, still in the chunk ontologies, would look lost. Each old name gets the
    mapping rows of its new name in the same act, and each rename a change event."""
    mapping = provenance.setdefault("concept_mapping", [])
    events = provenance.setdefault("events", [])
    for celex, renames in (provenance.get("act_aliases") or {}).items():
        rows = [m for m in mapping if str(m.get("source_id", "")).startswith(f"{celex}_")]
        for pair, count in renames.items():
            old, _, new = pair.partition(" -> ")
            mapping.extend({**m, "name": old, "alias_of": new} for m in rows if m.get("name") == new)
            events.append(stamp([change("act_alias_renamed", f"{pair} ({count})", actor="merger",
                                        target=class_target(new), before=old, after=new)],
                                stage="merge", celex=celex)[0])


def persist_coverage(provenance: dict, path: Path) -> None:
    coverage = provenance.pop("merge_coverage", None)
    if coverage is None:
        return
    provenance["merge_coverage_summary"] = {
        k: coverage[k] for k in ("source_concepts", "mapped", "split", "dropped", "coverage",
                                 "dropped_by_reason", "rules")}
    provenance["merge_coverage_path"] = Path(path).as_posix()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(coverage, ensure_ascii=False, indent=2), encoding="utf-8")


# Persist the partition-level merged ontology, its provenance report and
# the cluster report (one row per canonical entity, useful to audit
# which chunk-level names were merged together and tune the similarity
# threshold).
def persist_partition_merge(  # noqa: PLR0913
    merged_ontology: dict,
    provenance: dict,
    cluster_report: pd.DataFrame,
    part_id: int,
    output_directory: str,
    provenance_directory: str,
    cluster_report_directory: str,
    coverage_directory: str | None = None,
) -> str:
    if coverage_directory:
        persist_coverage(provenance, Path(coverage_directory) / f"part_{part_id:03d}.json")
    onto_path = Path(output_directory) / f"part_{part_id:03d}.json"
    onto_path.parent.mkdir(parents=True, exist_ok=True)
    onto_path.write_text(
        json.dumps(merged_ontology, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    prov_path = Path(provenance_directory) / f"part_{part_id:03d}.json"
    prov_path.parent.mkdir(parents=True, exist_ok=True)
    prov_path.write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report_path = Path(cluster_report_directory) / f"part_{part_id:03d}.csv"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    cluster_report.to_csv(report_path, index=False, encoding="utf-8")

    return str(onto_path)
