"""Ontology viewer app (viewer/app.py): every page renders without errors, and the buttons that
open an entity from a rule (and back) work. Runs the Streamlit script headless with AppTest."""
from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from tests.test_ontology_viewer import BASELINE, _write_flat

APP = Path(__file__).resolve().parents[1] / "src" / "eurlex_ontology_generation" / "viewer" / "app.py"
PAGES = ["Overview", "Entities", "Relationships", "Rules"]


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
