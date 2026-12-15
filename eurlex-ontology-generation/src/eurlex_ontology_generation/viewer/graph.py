"""Graph of the ontology for the viewer: entities as nodes; relationships, hierarchy links and
rules (party -action-> asset) as edges; each node and edge knows whether it is confirmed.
Rendered as Graphviz DOT text (st.graphviz_chart draws it in the browser, no Graphviz install).
"""
from __future__ import annotations

import networkx as nx

from .data import OntologyView, source_chunks

HIERARCHY = ("is_a", "instance_of", "broader")
RULE_COLOR = {"duty": "#1f5fbf", "permission": "#2e8b57", "prohibition": "#c0392b"}
FILL = {True: "#d4f4dd", False: "#fbd9d3", None: "#eeeeee"}  # confirmed / not / outside the ontology
SHAPE = {"class": "box", "individual": "ellipse", "upper": "note", "other": "plaintext"}
MAX_NODES = 150


def build_graph(view: OntologyView, *, rules: bool = True, hierarchy: bool = True,
                unconfirmed: bool = True) -> nx.MultiDiGraph:
    """The whole ontology as a graph. `unconfirmed=False` keeps only confirmed elements."""
    g = nx.MultiDiGraph()
    for name, e in view.entities.items():
        conf = view.confirmation(e, entity=name).confirmed
        if conf or unconfirmed:
            g.add_node(name, kind=view.entity_kind[name], type=e.get("type"), confirmed=conf,
                       acts=set(e.get("sources") or []))

    def endpoint(name: str) -> bool:
        """Add a node for a name that is not an entity (upper class, unknown); False if filtered out."""
        if name in g:
            return True
        if name in view.entities:  # an entity filtered out (not confirmed)
            return False
        g.add_node(name, kind="upper" if name in view.upper else "other", type=None, confirmed=None, acts=set())
        return True

    for r in view.relationships:
        conf = view.confirmation(r).confirmed
        s, t = r.get("source"), r.get("target")
        if s and t and (conf or unconfirmed) and endpoint(s) and endpoint(t):
            g.add_edge(s, t, kind="relationship", label=r.get("relation") or "", confirmed=conf)
    if hierarchy:
        for name in list(g.nodes):
            e = view.entities.get(name) or {}
            for link in HIERARCHY:
                vals = e.get(link)
                for v in vals if isinstance(vals, list) else [vals]:
                    if v and v != name and endpoint(v):
                        g.add_edge(name, v, kind="hierarchy", label=link, confirmed=g.nodes[name]["confirmed"])
    if rules:
        for rid, r in view.rules.items():
            conf = view.confirmation(r, rule_id=rid).confirmed
            p, a = r.get("party"), r.get("asset")
            if p and a and (conf or unconfirmed) and endpoint(p) and endpoint(a):
                g.add_edge(p, a, kind="rule", rule_kind=view.rule_kind[rid], rule_id=rid,
                           label=r.get("action") or "", confirmed=conf, chunks=source_chunks(r),
                           acts=set(r.get("sources") or []))
    return g


def neighbourhood(g: nx.MultiDiGraph, center: str, depth: int = 1) -> nx.MultiDiGraph:
    """Nodes within `depth` steps of `center` (either direction) and the edges among them."""
    if center not in g:
        return nx.MultiDiGraph()
    nodes = nx.single_source_shortest_path_length(g.to_undirected(as_view=True), center, cutoff=depth)
    return g.subgraph(nodes).copy()


def act_graph(g: nx.MultiDiGraph, celex: str) -> nx.MultiDiGraph:
    """Entities extracted from one act, the rules of that act, and what they point to."""
    nodes = {n for n, d in g.nodes(data=True) if celex in d.get("acts", set())}
    for u, v, d in g.edges(data=True):
        if celex in d.get("acts", set()):
            nodes |= {u, v}
    for u, v, d in g.edges(data=True):  # keep the hierarchy targets of the act's entities
        if d["kind"] == "hierarchy" and u in nodes:
            nodes.add(v)
    return g.subgraph(nodes).copy()


def _q(text: str) -> str:
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"') + '"'


def to_dot(g: nx.MultiDiGraph, center: str | None = None, max_nodes: int = MAX_NODES) -> tuple[str, bool]:
    """(DOT text, truncated). Nodes: shape by kind, green = confirmed, red = not confirmed, grey =
    outside the ontology. Edges: rules coloured by kind, hierarchy dotted, unconfirmed dashed."""
    truncated = g.number_of_nodes() > max_nodes
    if truncated:  # keep the best connected nodes (and the center)
        keep = sorted(g.nodes, key=lambda n: (n != center, -g.degree(n), n))[:max_nodes]
        g = g.subgraph(keep)
    lines = ["digraph ontology {", "  graph [rankdir=LR, overlap=false, fontsize=10];",
             '  node [style="filled", fontname="Helvetica", fontsize=10];',
             '  edge [fontname="Helvetica", fontsize=9];']
    for n, d in sorted(g.nodes(data=True), key=lambda x: str(x[0])):
        attrs = [f"label={_q(n)}", f"shape={SHAPE.get(d.get('kind'), 'ellipse')}",
                 f"fillcolor={_q(FILL[d.get('confirmed')])}"]
        if n == center:
            attrs.append("penwidth=3")
        lines.append(f"  {_q(n)} [{', '.join(attrs)}];")
    for u, v, d in sorted(g.edges(data=True), key=lambda x: (str(x[0]), str(x[1]), x[2].get("label", ""))):
        if d["kind"] == "rule":
            attrs = [f"label={_q(d['rule_kind'] + ': ' + d['label'])}", f"color={_q(RULE_COLOR[d['rule_kind']])}",
                     f"fontcolor={_q(RULE_COLOR[d['rule_kind']])}"]
        elif d["kind"] == "hierarchy":
            attrs = [f"label={_q(d['label'])}", "style=dotted", "arrowhead=empty", 'color="#777777"']
        else:
            attrs = [f"label={_q(d['label'])}"]
        if d.get("confirmed") is False and d["kind"] != "hierarchy":
            attrs.append("style=dashed")
        lines.append(f"  {_q(u)} -> {_q(v)} [{', '.join(attrs)}];")
    lines.append("}")
    return "\n".join(lines), truncated
