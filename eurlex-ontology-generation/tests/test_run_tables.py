"""utils/run_tables.py: the final revision row of each chunk, as the scorer export reads it."""
import pandas as pd

from eurlex_ontology_generation.utils.run_tables import FINAL, final_revisions


def test_rounds_latest_round_is_final_whatever_its_status():
    rev = pd.DataFrame([
        {"chunk_id": "A_1", "round": "2", "revision_status": "skipped_not_required", "ontology": '{"r": 2}'},
        {"chunk_id": "A_1", "round": "1", "revision_status": "revised", "ontology": '{"r": 1}'},
        {"chunk_id": "A_2", "round": "1", "revision_status": "skipped_stalled", "ontology": ""},
        {"chunk_id": "A_3", "round": "1", "revision_status": "agent_accepted", "ontology": '{"a": 1}'},
    ])
    out = final_revisions(rev)
    assert out.loc["A_1", "ontology"] == '{"r": 2}' and bool(out.loc["A_1", FINAL])   # latest round, not the last row
    assert not out.loc["A_2", FINAL]                                                    # no ontology: candidate stays
    assert not out.loc["A_3", FINAL]                                                    # agent rows: scored on the candidate


def test_without_rounds_the_old_rule_holds():
    rev = pd.DataFrame([
        {"chunk_id": "A_1", "revision_status": "revised", "ontology": '{"r": 1}'},
        {"chunk_id": "A_1", "revision_status": "skipped_not_required", "ontology": '{"r": 2}'},
        {"chunk_id": "A_2", "revision_status": "revised", "ontology": '{"r": 3}'},
    ])
    out = final_revisions(rev)
    assert not out.loc["A_1", FINAL]          # last row, not revised: the scorer reads the candidate
    assert bool(out.loc["A_2", FINAL])


def test_empty():
    assert final_revisions(pd.DataFrame()).empty
