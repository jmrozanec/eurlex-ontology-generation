"""Post-passes over finished chunk outputs (T19, adapted from NVIDIA auto-ontology): verify rules against their
chunk, resolve actors per act from a closed list, link rules across chunks. All off by default and report-only
unless asked; measured as derived runs (``python -m eurlex_ontology_generation.postpass.derived``)."""
