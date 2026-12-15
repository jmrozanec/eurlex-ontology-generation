"""Ontology viewer app (viewer/app.py): every page renders without errors, and the buttons that
open an entity from a rule (and back) work. Runs the Streamlit script headless with AppTest."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from tests.test_ontology_viewer import BASELINE, CORE, _write_flat
from tests.test_ontology_viewer_progress import _write as write_progress

APP = Path(__file__).resolve().parents[1] / "src" / "eurlex_ontology_generation" / "viewer" / "app.py"
PAGES = ["Overview", "Entities", "Relationships", "Rules", "Sources", "Progress"]


def _app(root: Path, monkeypatch) -> AppTest:
    monkeypatch.setenv("ONTOLOGY_VIEWER_ROOT", str(root))
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def _open(at: AppTest, page: str) -> AppTest:
    at.sidebar.radio(key="page").set_value(page).run()
    assert not at.exception, at.exception
    return at


@pytest.fixture
def app(tmp_path, monkeypatch):
    return _app(_write_flat(tmp_path / "run"), monkeypatch)


def test_every_page_renders(app):
    for page in PAGES:
        at = _open(app, page)
        assert at.header[0].value == page


def test_overview_counts(app):
    text = " ".join(m.value for m in app.markdown)
    assert "no violations" not in text  # no export summary in the fixture
    assert any("No export summary" in i.value for i in app.info)


def test_entity_detail_shows_why_and_waiting_notes(app):
    at = _open(app, "Entities")
    at.selectbox(key="entity_box").set_value("EU_Commission").run()
    text = " ".join(m.value for m in at.markdown)
    assert "Not confirmed" in text
    assert "only from chunks that did not pass review" in text
    assert any("possible duplicate of European_Commission" in w.value for w in at.warning)


def test_rule_detail_and_navigation_to_the_party(app):
    at = _open(app, "Rules")
    at.selectbox(key="rule_box").set_value("perm_1").run()
    text = " ".join(m.value for m in at.markdown)
    assert "blocking modal_without_rule" in text
    at.button(key="party_perm_1").click().run()
    assert not at.exception, at.exception
    assert at.session_state["page"] == "Entities"
    assert at.selectbox(key="entity_box").value == "European_Commission"
    at.button(key="rule_European_Commission_duty_1").click().run()
    assert at.session_state["page"] == "Rules"
    assert at.selectbox(key="rule_box").value == "duty_1"


def test_relationships_page_draws_the_graph(app):
    at = _open(app, "Relationships")
    at.selectbox(key="graph_entity_box").set_value("Loan").run()
    assert not at.exception, at.exception
    charts = at.get("graphviz_chart")
    assert charts and '"Loan" [label="Loan"' in charts[0].proto.spec
    at.radio(key="graph_mode").set_value("One act").run()
    assert '"Grant"' in at.get("graphviz_chart")[0].proto.spec
    at.radio(key="graph_mode").set_value("Everything").run()
    at.checkbox(key="graph_unconfirmed").uncheck().run()
    assert '"Grant"' not in at.get("graphviz_chart")[0].proto.spec


def test_graph_opens_an_entity(app):
    at = _open(app, "Relationships")
    at.selectbox(key="graph_entity_box").set_value("Loan").run()
    at.selectbox(key="graph_open").set_value("European_Commission").run()
    at.button(key="graph_open_btn").click().run()
    assert at.session_state["page"] == "Entities"
    assert at.selectbox(key="entity_box").value == "European_Commission"


def test_sources_page_highlights_the_chunk(app):
    at = _open(app, "Sources")
    at.selectbox(key="chunk_box").set_value("32016D2371_8").run()
    assert not at.exception, at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "<mark style='background:#c8efd2'>The Commission shall manage the loan.</mark>" in html
    assert "Approved by the review" in html
    assert any("The loan shall be granted." in c.value for c in at.caption)  # quote not in the text


def test_sources_page_without_chunk_text_lists_quotes(app):
    at = _open(app, "Sources")
    at.selectbox(key="src_review").set_value("Not reviewed").run()
    at.selectbox(key="chunk_box").set_value("32016D2371_11").run()
    assert any("chunk text is not in this run" in i.value for i in at.info)
    assert "No review found" in " ".join(m.value for m in at.markdown)


def test_rule_opens_its_chunk_and_the_chunk_opens_an_entity(app):
    at = _open(app, "Rules")
    at.selectbox(key="rule_box").set_value("duty_1").run()
    at.button(key="src_rule_duty_1_32016D2371_8").click().run()
    assert at.session_state["page"] == "Sources"
    assert at.selectbox(key="chunk_box").value == "32016D2371_8"
    at.button(key="chunk_32016D2371_8_entity_European_Commission").click().run()
    assert at.session_state["page"] == "Entities"
    assert at.selectbox(key="entity_box").value == "European_Commission"


def test_chunk_choice_survives_a_page_change(app):
    at = _open(app, "Sources")
    at.selectbox(key="chunk_box").set_value("32016D2371_9").run()
    _open(at, "Overview")
    _open(at, "Sources")
    assert at.selectbox(key="chunk_box").value == "32016D2371_9"


def test_progress_page(tmp_path, monkeypatch):
    root = write_progress(tmp_path / "run")  # pipeline tables, then the ontology in the same folder
    (root / "eurlex_odrl_ontology_refined.json").write_text(json.dumps(CORE), encoding="utf-8")
    at = _open(_app(root, monkeypatch), "Progress")
    assert "5 of 18 chunks completed" in at.get("progress")[0].proto.text
    assert any("failed or still running" in w.value for w in at.warning)
    assert any("not in the merge yet: C_0" in w.value for w in at.warning)
    assert "Curation decisions (read only)" in [h.value for h in at.subheader]


def test_progress_and_sources_work_before_the_merge(tmp_path, monkeypatch):
    root = write_progress(tmp_path / "run")  # pipeline tables, no ontology yet
    at = _app(root, monkeypatch)
    assert "the merge has not run yet" in at.warning[0].value
    at = _open(at, "Progress")
    assert "5 of 18 chunks completed" in at.get("progress")[0].proto.text
    _open(at, "Sources")
    _open(at, "Entities")
    assert "No ontology found" in at.warning[0].value


def test_follow_toggle_runs(app):
    app.sidebar.toggle(key="follow").set_value(True).run()
    assert not app.exception, app.exception


def test_filters_narrow_the_table(app):
    at = _open(app, "Rules")
    at.selectbox(key="rule_conf").set_value("Not confirmed").run()
    assert set(at.selectbox(key="rule_box").options) == {"perm_1 · European_Commission -grant-> Grant",
                                                         "proh_1 · Council -use-> Grant"}


def test_empty_folder_warns(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch)
    assert "No ontology found" in at.warning[0].value


@pytest.mark.skipif(not BASELINE.exists(), reason="baseline run not available")
def test_baseline_pages_render(monkeypatch):
    at = _app(BASELINE, monkeypatch)
    assert any("no violations" in m.value for m in at.markdown)
    for page in PAGES[1:]:
        _open(at, page)
