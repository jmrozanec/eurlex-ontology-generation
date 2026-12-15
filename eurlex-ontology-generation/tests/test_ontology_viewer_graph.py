"""Ontology viewer graph (viewer/graph.py): nodes, edges, filters, neighbourhood, act view, DOT."""
from __future__ import annotations

import pytest

from eurlex_ontology_generation.viewer.data import load_run
from eurlex_ontology_generation.viewer.graph import (
    act_graph,
    build_graph,
    neighbourhood,
    to_dot,
)
from tests.test_ontology_viewer import BASELINE, _write_flat


@pytest.fixture
def view(tmp_path):
    return load_run(_write_flat(tmp_path / "run"))


def _edges(g, kind):
    return {(u, v, d["label"]) for u, v, d in g.edges(data=True) if d["kind"] == kind}


def test_nodes_carry_kind_and_confirmation(view):
    g = build_graph(view)
    assert g.nodes["Loan"]["kind"] == "class" and g.nodes["Loan"]["confirmed"] is True
    assert g.nodes["Grant"]["confirmed"] is False
    assert g.nodes["EUInstitution"]["kind"] == "upper" and g.nodes["EUInstitution"]["confirmed"] is None
    assert g.nodes["FinancialInstrument"]["kind"] == "other"


def test_edges_of_the_three_kinds(view):
    g = build_graph(view)
    assert _edges(g, "relationship") == {("European_Commission", "Loan", "manages"),
                                         ("Grant", "European_Commission", "fundedBy")}
    assert ("Grant", "Loan", "is_a") in _edges(g, "hierarchy")
    assert ("European_Commission", "EUInstitution", "instance_of") in _edges(g, "hierarchy")
    rules = {d["rule_id"]: d for _, _, d in g.edges(data=True) if d["kind"] == "rule"}
    assert set(rules) == {"duty_1", "duty_2", "perm_1", "proh_1"}
    assert rules["perm_1"]["confirmed"] is False and rules["duty_1"]["rule_kind"] == "duty"


def test_filters(view):
    g = build_graph(view, rules=False, hierarchy=False, unconfirmed=False)
    assert "Grant" not in g and "EU_Commission" not in g
    assert not _edges(g, "rule") and not _edges(g, "hierarchy")
    assert _edges(g, "relationship") == {("European_Commission", "Loan", "manages")}


def test_neighbourhood(view):
    g = build_graph(view, rules=False, hierarchy=False)
    assert set(neighbourhood(g, "Loan", 1).nodes) == {"Loan", "European_Commission"}
    assert set(neighbourhood(g, "Loan", 2).nodes) == {"Loan", "European_Commission", "Grant"}
    assert neighbourhood(g, "absent").number_of_nodes() == 0


def test_act_graph(view):
    g = build_graph(view)
    sub = act_graph(g, "32016D2371")
    assert {"Loan", "European_Commission", "Jordan", "Grant", "FinancialInstrument"} <= set(sub.nodes)
    assert act_graph(g, "39999X0000").number_of_nodes() == 0


def test_dot_text(view):
    dot, truncated = to_dot(build_graph(view), center="Loan")
    assert not truncated
    assert dot.startswith("digraph ontology {") and dot.endswith("}")
    assert '"Loan" [label="Loan", shape=box, fillcolor="#d4f4dd", penwidth=3];' in dot
    assert '"Grant" [label="Grant", shape=box, fillcolor="#fbd9d3"];' in dot
    assert '"European_Commission" -> "Grant" [label="permission: grant"' in dot and "style=dashed" in dot


def test_dot_escapes_quotes(view):
    view.entities['say "hi"'] = {"name": 'say "hi"', "review_status": {"status": "approved", "layer": "core"}}
    view.entity_kind['say "hi"'] = "individual"
    dot, _ = to_dot(build_graph(view))
    assert '"say \\"hi\\""' in dot


def test_dot_truncates_and_keeps_the_center(view):
    g = build_graph(view)
    keep = 2
    dot, truncated = to_dot(g, center="Council", max_nodes=keep)
    assert truncated
    assert '"Council" [' in dot
    assert dot.count("[label=") - dot.count(" -> ") == keep  # node lines


@pytest.mark.skipif(not BASELINE.exists(), reason="baseline run not available")
def test_baseline_graph():
    v = load_run(BASELINE)
    g = build_graph(v)
    assert set(v.entities) <= set(g.nodes)
    assert sum(1 for _, _, d in g.edges(data=True) if d["kind"] == "rule") <= len(v.rules)
    assert neighbourhood(g, "European_Commission", 1).number_of_nodes() > 1
