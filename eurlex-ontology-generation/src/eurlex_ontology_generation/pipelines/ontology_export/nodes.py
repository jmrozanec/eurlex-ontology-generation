"""Export the refined ontology to Turtle and validate it with SHACL.

Two files: the core ontology, and the unreviewed layer (utils/review_layers.py),
which imports the core. SHACL on the core can fail the run; on the unreviewed
layer (validated together with the core it refers to) it is only reported."""
from __future__ import annotations

import json
from pathlib import Path

from ...utils.rdf_export import export_rdf
from ...utils.rdf_validate import (
    reasoner_check,
    round_trip_check,
    summarize_counts,
    validate_graph,
)


def load_act_metadata(path: str | None) -> dict:
    """CELEX -> {title, date} from the project's cleaned corpus (eurlex_ingestion
    output: CELEX, Act_name, Date_document). Optional: missing file -> {}."""
    if not path or not Path(path).exists():
        return {}
    import pandas as pd

    df = pd.read_csv(path, usecols=lambda c: c in ("CELEX", "Act_name", "Date_document"), encoding="utf-8")
    return {str(r["CELEX"]): {"title": r.get("Act_name"), "date": r.get("Date_document")}
            for _, r in df.dropna(subset=["CELEX"]).iterrows()}


def export_and_validate(refined: dict, base_iri: str, shapes_path: str | None,  # noqa: PLR0913
                        vocabulary_path: str | None, fail_on_violation: bool,
                        run_reasoner: bool = True, act_metadata_path: str | None = None,
                        unreviewed: dict | None = None):
    acts = load_act_metadata(act_metadata_path)
    graph, stats = export_rdf(refined, base_iri, vocabulary_path, acts)
    conforms, report, summary = validate_graph(graph, shapes_path, base_iri)
    reasoner = reasoner_check(graph) if run_reasoner else {"available": False, "reason": "disabled"}
    summary = {
        "fail_on_violation": bool(fail_on_violation),
        "export": {k: v for k, v in stats.items() if k != "skipped"},
        "export_skipped": stats["skipped"],
        "graph": summarize_counts(graph),
        "turtle_round_trip": round_trip_check(graph),
        "shacl": summary,
        "owl_reasoner": reasoner,
    }
    layer = None
    if unreviewed is not None:
        layer, layer_stats = export_rdf(unreviewed, base_iri, vocabulary_path, acts, imports=refined)
        _, _, layer_shacl = validate_graph(graph + layer, shapes_path, base_iri)
        summary["unreviewed_layer"] = {
            "export": {k: v for k, v in layer_stats.items() if k != "skipped"},
            "export_skipped": layer_stats["skipped"],
            "turtle_round_trip": round_trip_check(layer),
            # validated together with the core: shapes need the TBox and the core entities
            "shacl_with_core": layer_shacl,
        }
    return graph, report, summary, layer


def quality_gate(summary: dict, turtle_path: str) -> bool:
    """Runs after the files are written, so a failing run still leaves the report."""
    if not summary.get("fail_on_violation"):
        return True
    counts = summary["shacl"]["results_by_severity"]
    if counts.get("Violation", 0):
        raise ValueError("SHACL violations found (see data/08_reporting/ontology_export_summary.json): "
                         + json.dumps(counts))
    reasoner = summary.get("owl_reasoner", {})
    if reasoner.get("available") and (not reasoner["consistent"] or reasoner.get("unsatisfiable_classes")):
        raise ValueError("OWL reasoner found the ontology inconsistent: " + json.dumps(reasoner))
    return True


def persist_export(graph, report, summary: dict, turtle_path: str, report_path: str,  # noqa: PLR0913
                   summary_path: str, layer=None, unreviewed_turtle_path: str | None = None) -> str:
    for path in (turtle_path, report_path, summary_path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    graph.serialize(destination=turtle_path, format="turtle")
    if layer is not None and unreviewed_turtle_path:
        Path(unreviewed_turtle_path).parent.mkdir(parents=True, exist_ok=True)
        layer.serialize(destination=unreviewed_turtle_path, format="turtle")
    report.serialize(destination=report_path, format="turtle")
    Path(summary_path).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return turtle_path
