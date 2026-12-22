"""Combined app (app.py): both apps open behind one menu, switching keeps what was typed or chosen in
each, decisions are written as by the dashboard alone, and the viewer stays read-only."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest
from streamlit.proto.WidgetStates_pb2 import WidgetStates
from streamlit.testing.v1 import AppTest

from eurlex_ontology_generation.nonfit.cases import Case, write_cases
from eurlex_ontology_generation.nonfit.decisions import read
from tests.test_nonfit_cards import ACT, make_card
from tests.test_ontology_viewer import _write_flat

ROOT = Path(__file__).resolve().parents[1]
VIEWER = "src/eurlex_ontology_generation/viewer/app.py"
REVIEW = "dashboard/app.py"


def _cards(folder: Path) -> Path:
    folder.mkdir()
    cards = [make_card(card_id="S-validity", origin="seed", case_ids=["k1", "k2"], acts=[ACT], gate={"passed": True}),
             make_card(card_id="C-validity-02", case_ids=["k3"], acts=[ACT], gate={"passed": True}, examples=[])]
    (folder / "cards.json").write_text(json.dumps([asdict(c) for c in cards]), encoding="utf-8")
    write_cases([Case(case_id=k, CELEX=ACT, quote=q, category="validity", article="Art. 1") for k, q in (
        ("k1", "Operators shall register their vessels by 31 December 2020."),
        ("k2", "Member States may exempt vessels below 12 metres."),
        ("k3", "This Regulation shall enter into force on the twentieth day."))], folder / "cases.jsonl")
    return folder


def _run(script: Path) -> AppTest:
    at = AppTest.from_file(str(script), default_timeout=60).run()
    assert not at.exception, at.exception
    return at


def _switch(at: AppTest, page: str) -> AppTest:
    """Change page as the browser does. `at.run()` would send along the values of the widgets of the
    page being left; a click on the menu does not, and Streamlit drops them before the script runs."""
    at.switch_page(page)
    at._run(WidgetStates())
    assert not at.exception, at.exception
    return at


def _snapshot(folder: Path) -> dict:
    return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in folder.rglob("*") if p.is_file()}


@pytest.fixture
def folders(tmp_path, monkeypatch):
    run, cards = _write_flat(tmp_path / "run"), _cards(tmp_path / "cards")
    monkeypatch.setenv("ONTOLOGY_VIEWER_ROOT", str(run))
    monkeypatch.setenv("NONFIT_CARDS_DIR", str(cards))
    return run, cards


def test_switching_shows_each_app_as_its_own_script_does(folders):
    def shown(at):
        return ([h.value for h in at.header], [m.value for m in at.markdown], [c.value for c in at.caption],
                [b.label for b in at.button], [e.label for e in at.expander], [r.options for r in at.radio])

    alone = {page: shown(_run(ROOT / page)) for page in (VIEWER, REVIEW)}
    at = _run(ROOT / "app.py")
    assert shown(at) == alone[VIEWER]  # the viewer opens first
    for page in (REVIEW, VIEWER, REVIEW, VIEWER):
        assert shown(_switch(at, page)) == alone[page]


def test_viewer_choices_survive_a_visit_to_the_review(folders):
    at = _run(ROOT / "app.py")
    at.sidebar.radio(key="page").set_value("Entities").run()
    at.text_input(key="ent_text").set_value("commission").run()
    at.selectbox(key="ent_conf").set_value("Not confirmed").run()
    entity = at.selectbox(key="entity_box").value
    _switch(at, REVIEW).run()
    _switch(at, VIEWER)
    assert at.sidebar.radio(key="page").value == "Entities"
    assert at.text_input(key="ent_text").value == "commission"
    assert at.selectbox(key="ent_conf").value == "Not confirmed"
    assert at.selectbox(key="entity_box").value == entity


def test_review_choices_survive_a_visit_to_the_viewer(folders):
    at = _switch(_run(ROOT / "app.py"), REVIEW)
    at.sidebar.text_input(key="who").set_value("Ana").run()
    at.sidebar.radio(key="view").set_value("all").run()
    at.text_area(key="def-S-validity-v1").set_value("A draft not saved yet.").run()
    _switch(at, VIEWER).run()
    _switch(at, REVIEW)
    assert at.sidebar.text_input(key="who").value == "Ana"
    assert at.sidebar.radio(key="view").value == "all"
    assert at.text_area(key="def-S-validity-v1").value == "A draft not saved yet."
    at.sidebar.radio(key="screen").set_value("stats").run()
    _switch(at, VIEWER)
    assert _switch(at, REVIEW).sidebar.radio(key="screen").value == "stats"


def test_decision_after_switching_is_the_one_the_dashboard_writes(folders, tmp_path, monkeypatch):
    def decide(at):
        at.sidebar.text_input(key="who").set_value("Ana").run()
        return at

    def accept(at, folder):
        at.button(key="acc-S-validity-k1").click().run()
        assert not at.exception, at.exception
        lines = read(folder / "decisions.jsonl")
        return [{k: v for k, v in d.items() if k != "at"} for d in lines]

    at = decide(_switch(_run(ROOT / "app.py"), REVIEW))
    _switch(at, VIEWER)
    combined = accept(_switch(at, REVIEW), folders[1])
    other = _cards(tmp_path / "cards_alone")
    monkeypatch.setenv("NONFIT_CARDS_DIR", str(other))
    assert combined == accept(decide(_run(ROOT / REVIEW)), other)
    assert [d["who"] for d in combined] == ["Ana"]


def test_without_cards_the_dashboard_says_so_and_the_viewer_still_opens(folders, tmp_path, monkeypatch):
    monkeypatch.setenv("NONFIT_CARDS_DIR", str(tmp_path / "nothing"))
    at = _switch(_run(ROOT / "app.py"), REVIEW)
    assert any("No cards.json" in e.value for e in at.error)
    assert _switch(at, VIEWER).header[0].value == "Overview"


def test_looking_writes_nothing(folders, tmp_path):
    before = _snapshot(tmp_path)
    at = _run(ROOT / "app.py")
    for page in ("Entities", "Relationships", "Rules", "Sources", "Progress"):
        at.sidebar.radio(key="page").set_value(page).run()
    _switch(_switch(at, REVIEW), VIEWER)
    assert _snapshot(tmp_path) == before
