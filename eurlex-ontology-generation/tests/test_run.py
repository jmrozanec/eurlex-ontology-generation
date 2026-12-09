"""
The project's pipelines register with Kedro.

Replaces Kedro's template test (`test_kedro_run_no_pipeline`), which ran the default
pipeline and expected "Pipeline contains no nodes": true only for an empty template. With
the project's pipelines it ran the whole default pipeline and failed on the first node
needing data (on a fresh checkout: "No partition merges found in
data/05_model_input/ontology_merges_partition").
"""
from pathlib import Path

from kedro.framework.project import pipelines
from kedro.framework.startup import bootstrap_project

EXPECTED = {
    "__default__", "chunk_batching", "chunk_storage", "eurlex_chunking", "eurlex_ingestion",
    "ontology_agent", "ontology_export", "ontology_generation", "ontology_merge_global",
    "ontology_merge_partition", "ontology_refinement", "ontology_review", "ontology_revision",
}


class TestKedroRun:
    def test_project_pipelines_register(self):
        bootstrap_project(Path.cwd())
        assert EXPECTED <= set(pipelines)
        for name in EXPECTED - {"__default__"}:
            assert pipelines[name].nodes, f"pipeline {name} has no nodes"
