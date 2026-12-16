"""Ontology viewer: a read-only view of the ontology being built.

    uv run streamlit run src/eurlex_ontology_generation/viewer/app.py -- --root <run folder>

<run folder> is the project root (default: the live outputs under data/) or a snapshot such as
data/09_baseline/<run>/; ONTOLOGY_VIEWER_ROOT sets the default too. The sidebar can switch to any
run under data/09_baseline/. The page reloads the files when the pipeline rewrites them.

It shows the entities, relationships and rules, where each one comes from in the source text, and
whether it is confirmed (core layer) or not (unreviewed layer, with the review's reasons). It never
writes: decisions are taken elsewhere (curation agent, scripts/curation.py).
"""
from __future__ import annotations

import argparse
import html
import importlib.util
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

if importlib.util.find_spec("eurlex_ontology_generation") is None:  # checkout without the package installed
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eurlex_ontology_generation.utils.review_layers import verdict_text  # noqa: E402
from eurlex_ontology_generation.viewer.data import (  # noqa: E402
    STATUS_LABEL,
    OntologyView,
    RunPaths,
    highlight,
    link_urls,
    load_run,
    location,
    rule_label,
    source_chunks,
)
from eurlex_ontology_generation.viewer.graph import (  # noqa: E402
    act_graph,
    build_graph,
    neighbourhood,
    to_dot,
)
from eurlex_ontology_generation.viewer.progress import (  # noqa: E402
    Progress,
    load_progress,
)

ALL, YES, NO = "All", "Confirmed", "Not confirmed"
STATUS_HELP = {
    "approved": "Supported by at least one chunk that a re-review approved.",
    "human_approved": "Promoted to the core by an accepted curation decision.",
    "referenced_by_core_rule": "No approved chunk, but a core rule uses it: kept so the rule is complete.",
    "unreviewed": "Only from chunks that never passed review: the reasons are the review's findings.",
    "rejected": "Kept out of the core by an accepted curation decision.",
}


# ------------------------------------------------------------------ loading
def cli_root() -> str:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ONTOLOGY_VIEWER_ROOT", "."))
    a, _ = ap.parse_known_args(sys.argv[1:])
    return a.root


@st.cache_resource(max_entries=4, show_spinner="Loading the ontology...")
def load(root: str, signature: tuple) -> OntologyView:  # noqa: ARG001 - signature is the cache key
    return load_run(root)


@st.cache_resource(max_entries=4, show_spinner="Reading the pipeline tables...")
def progress_of(root: str, signature: tuple) -> Progress:  # noqa: ARG001 - signature is the cache key
    return load_progress(root)


@st.fragment(run_every=30)
def watch(root: str, signature: tuple) -> None:
    """Every 30 s: reload the whole page if the pipeline wrote a file since the last load."""
    if RunPaths.discover(root).signature() != signature:
        st.rerun()


@st.cache_resource(max_entries=16, show_spinner=False)
def graph_of(root: str, signature: tuple, rules: bool, hierarchy: bool, unconfirmed: bool):
    return build_graph(load(root, signature), rules=rules, hierarchy=hierarchy, unconfirmed=unconfirmed)


def view_graph(view: OntologyView, *, rules: bool = True, hierarchy: bool = True, unconfirmed: bool = True):
    return graph_of(str(view.paths.root), view.paths.signature(), rules, hierarchy, unconfirmed)


def run_options(default: str) -> list[str]:
    """The default run, then the snapshots under data/09_baseline/ (newest first)."""
    base = Path("data") / "09_baseline"
    snaps = sorted((p for p in base.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime,
                   reverse=True) if base.is_dir() else []
    return list(dict.fromkeys([default, *(str(p) for p in snaps)]))


# ------------------------------------------------------------------ small helpers
def goto(page: str, entity: str | None = None, rule: str | None = None, chunk: str | None = None,
         act: str | None = None):
    """Button callback: open a page with an entity, a rule or a chunk (of an act) selected."""
    def cb() -> None:
        st.session_state.page = page
        if entity:
            st.session_state.sel_entity = st.session_state.entity_box = entity
        if rule:
            st.session_state.sel_rule = st.session_state.rule_box = rule
        if chunk:
            st.session_state.sel_act = st.session_state.act_box = act or chunk.rpartition("_")[0]
            st.session_state.sel_chunk = st.session_state.chunk_box = chunk
    return cb


def badge(confirmed: bool, label: str) -> str:
    return f":green-badge[Confirmed · {label}]" if confirmed else f":red-badge[Not confirmed · {label}]"


def text_box(inner_html: str) -> None:
    """Source text in a bordered box (already escaped HTML; `$` escaped so it is not LaTeX)."""
    st.markdown(
        "<div style='white-space:pre-wrap;border-left:3px solid #999;padding:0.4em 0.8em;"
        f"background:rgba(128,128,128,0.08)'>{inner_html.replace('$', '&#36;')}</div>",
        unsafe_allow_html=True)


def confirmation_block(view: OntologyView, element: dict, *, entity: str | None = None,
                       rule_id: str | None = None) -> None:
    conf = view.confirmation(element, entity=entity, rule_id=rule_id)
    st.markdown(badge(conf.confirmed, conf.label) + f" &nbsp; layer: `{conf.layer}`")
    st.caption(STATUS_HELP.get(conf.status, ""))
    for r in conf.reasons:
        st.markdown(f"- {html.escape(r)}")
    for n in conf.notes:
        st.warning(n, icon="⏳")


def sources_block(view: OntologyView, element: dict, key: str) -> None:
    """Every quoted source of an element: act, article / recital, offsets, the sentence; a button
    per chunk opens it in Sources (the whole chunk text with every passage taken from it)."""
    provs = [p for p in element.get("provenance") or [] if isinstance(p, dict)]
    if not provs:
        st.info("No quoted source: the element has no provenance (e.g. derived by a rule).")
        return
    for cid in dict.fromkeys(p.get("chunk_id") for p in provs if p.get("chunk_id")):
        act = (view.chunk_texts.get(cid) or {}).get("celex") or None
        st.button(f"Open chunk {cid} in Sources", key=f"src_{key}_{cid}",
                  on_click=goto("Sources", chunk=cid, act=act))
    for p in provs:
        verdict = view.verdicts.get(p.get("chunk_id") or "")
        state = ("" if not verdict else " · chunk approved" if verdict.get("approved")
                 else " · chunk not approved")
        st.markdown(f"**{html.escape(location(p))}** · chunk `{p.get('chunk_id')}` · "
                    f"chars {p.get('start')}–{p.get('end')} · match `{p.get('match', '?')}`{state}")
        text_box(html.escape(p.get("quote") or p.get("fragment") or ""))


def apply_confirmed(df: pd.DataFrame, choice: str) -> pd.DataFrame:
    if choice == YES:
        return df[df["confirmed"]]
    if choice == NO:
        return df[~df["confirmed"]]
    return df


def pick(label: str, options: list[str], sel_key: str, box_key: str, fmt=None) -> str | None:
    """Selectbox that keeps its choice across pages (sel_key) and follows goto() callbacks."""
    if not options:
        st.info("Nothing matches the filters.")
        return None
    current = st.session_state.get(sel_key)
    if current and current not in options:
        options = [current, *options]
    if st.session_state.get(box_key) in options:  # set by the widget itself or by goto()
        choice = st.selectbox(label, options, key=box_key, format_func=fmt or str)
    else:
        st.session_state.pop(box_key, None)
        choice = st.selectbox(label, options, index=options.index(current) if current in options else 0,
                              key=box_key, format_func=fmt or str)
    st.session_state[sel_key] = choice
    return choice


# ------------------------------------------------------------------ pages
def overview_page(view: OntologyView) -> None:
    st.header("Overview")
    st.caption(f"Run folder: `{view.paths.root}`")
    counts = view.counts()["confirmed"]
    ent = [counts["classes"], counts["individuals"]]
    rules = [counts[k] for k in ("permission", "prohibition", "duty")]
    c1, c2, c3 = st.columns(3)
    for col, name, parts in ((c1, "Entities", ent), (c2, "Rules", rules),
                             (c3, "Relationships", [counts["relationships"]])):
        yes = sum(p["confirmed"] for p in parts)
        total = yes + sum(p["not_confirmed"] for p in parts)
        col.metric(name, total, f"{yes} confirmed, {total - yes} not", delta_color="off")

    st.subheader("Confirmed and not confirmed, by type")
    st.dataframe(pd.DataFrame([{"type": k, **v, "total": v["confirmed"] + v["not_confirmed"]}
                               for k, v in counts.items()]), hide_index=True)

    st.subheader("By act")
    rows = []
    for kind, table in (("entities", pd.DataFrame(view.entity_rows())), ("rules", pd.DataFrame(view.rule_rows()))):
        if table.empty:
            continue
        for act, g in table.assign(act=table["acts"].str.split(", ")).explode("act").groupby("act"):
            rows.append({"act": act, "what": kind, "confirmed": int(g["confirmed"].sum()),
                         "not_confirmed": int((~g["confirmed"]).sum())})
    if rows:
        table = pd.DataFrame(rows).pivot_table(index="act", columns="what",
                                               values=["confirmed", "not_confirmed"], fill_value=0)
        table.columns = [f"{what} {state}" for state, what in table.columns]
        st.dataframe(table)

    st.subheader("Validation (SHACL)")
    summary = view.export_summary
    if not summary:
        st.info("No export summary in this run (ontology_export_summary.json).")
    else:
        for name, shacl in (("Core", summary.get("shacl") or {}),
                            ("Unreviewed layer (with the core)",
                             (summary.get("unreviewed_layer") or {}).get("shacl_with_core") or {})):
            ok = shacl.get("conforms_without_violations")
            sev = ", ".join(f"{k}: {v}" for k, v in (shacl.get("results_by_severity") or {}).items())
            st.markdown(f"**{name}:** " + (":green[no violations]" if ok else ":red[violations]")
                        + (f" · {sev}" if sev else ""))
            if shacl.get("results"):
                with st.expander(f"{name}: SHACL messages"):
                    st.dataframe(pd.DataFrame([{"severity": r.get("severity"), "message": r.get("message"),
                                                "count": r.get("count"),
                                                "examples": ", ".join(map(str, r.get("examples") or []))}
                                               for r in shacl["results"]]), hide_index=True)

    st.subheader("What the states mean")
    st.dataframe(pd.DataFrame([{"status": s, "shown as": STATUS_LABEL[s],
                                "confirmed": s in ("approved", "human_approved", "referenced_by_core_rule"),
                                "meaning": STATUS_HELP[s]} for s in STATUS_LABEL]), hide_index=True)
    st.caption("Notes (⏳) mark what still waits for a person: links chosen by a model, possible "
               "duplicates, pending curation decisions. They do not change the state.")
    missing = view.missing_files()
    if missing:
        st.caption("Not in this run: " + ", ".join(missing))


def entities_page(view: OntologyView) -> None:
    st.header("Entities")
    df = pd.DataFrame(view.entity_rows())
    c1, c2, c3, c4, c5 = st.columns([3, 2, 2, 2, 2])
    text = c1.text_input("Search name or description", key="ent_text")
    kinds = c2.multiselect("Kind", sorted(df["kind"].unique()), key="ent_kind")
    types = c3.multiselect("Type", sorted(df["type"].dropna().unique()), key="ent_type")
    conf = c4.selectbox("State", [ALL, YES, NO], key="ent_conf")
    act = c5.selectbox("Act", [ALL, *view.acts()], key="ent_act")
    if text:
        df = df[df["name"].str.contains(text, case=False, regex=False)
                | df["description"].str.contains(text, case=False, regex=False)]
    if kinds:
        df = df[df["kind"].isin(kinds)]
    if types:
        df = df[df["type"].isin(types)]
    if act != ALL:
        df = df[df["acts"].str.contains(act, regex=False)]
    df = apply_confirmed(df, conf)
    st.caption(f"{len(df)} entities")
    st.dataframe(df.drop(columns=["description"]), hide_index=True, height=300,
                 column_config={"confirmed": st.column_config.CheckboxColumn(),
                                "pending": st.column_config.CheckboxColumn("waits for a person")})
    name = pick("Entity", df["name"].tolist(), "sel_entity", "entity_box")
    if name:
        entity_detail(view, name)


def entity_detail(view: OntologyView, name: str) -> None:
    e = view.entity(name) or {}
    st.divider()
    st.subheader(name)
    up = e.get("is_a") or e.get("instance_of")
    st.markdown(f"{view.entity_kind.get(name, '?')} · type `{e.get('type')}`"
                + (f" · {'is a' if e.get('is_a') else 'instance of'} `{up}`" if up else "")
                + f" · from {', '.join(e.get('sources') or []) or '?'}")
    if e.get("description"):
        st.write(e["description"])
    confirmation_block(view, e, entity=name)

    left, right = st.columns(2)
    with left:
        st.markdown("**Identifiers**")
        links = link_urls(e)
        for src, label, url in links:
            status = (e.get("link_status") or {}).get(src.lower(), "")
            st.markdown(f"- {src}: [{label}]({url})" + (f" · {status}" if status else ""))
        if not links:
            st.caption("No identifier applied.")
        if e.get("merged_from"):
            st.markdown("**Merged from:** " + ", ".join(f"`{m}`" for m in e["merged_from"]))
    with right:
        relations_block(view, name)

    st.markdown("**Rules that use it**")
    used = view.rules_of_entity(name)
    if not used:
        st.caption("No rule uses this entity.")
    for rid, role in used:
        r = view.rules[rid]
        conf = view.confirmation(r, rule_id=rid)
        st.button(f"{'✅' if conf.confirmed else '❌'} {view.rule_kind[rid]} · {role} · {rule_label(r)}",
                  key=f"rule_{name}_{rid}", on_click=goto("Rules", rule=rid))

    with st.expander("Graph around this entity"):
        graph_block(neighbourhood(view_graph(view), name, 1), center=name)

    st.markdown("**Where it comes from**")
    sources_block(view, e, key=f"ent_{name}")
    examples = view.examples_of(name)
    patterns = view.patterns_of(name)
    if examples or patterns:
        with st.expander(f"Examples ({len(examples)}) and legal patterns ({len(patterns)})"):
            for x in examples:
                st.markdown(f"- example `{x.get('example_value')}`: {html.escape(x.get('source_context') or '')}")
            for p in patterns:
                st.markdown(f"- pattern **{p.get('pattern_name')}**: {', '.join(p.get('entities_involved') or [])}")


def relations_block(view: OntologyView, name: str) -> None:
    """Relationships in and out of an entity and the entities below it; a click opens the other end."""
    rel = view.relations_of(name)
    st.markdown("**Relationships**")
    edges = ([(f"{name} → {r.get('relation')} → {r.get('target')}", r.get("target")) for r in rel["out"]]
             + [(f"{r.get('source')} → {r.get('relation')} → {name}", r.get("source")) for r in rel["in"]]
             + [(f"{h['source']} → {h['relation']} → {name}", h["source"]) for h in rel["down"]])
    for i, (label, other) in enumerate(edges):
        st.button(label, key=f"edge_{name}_{i}", on_click=goto("Entities", entity=other),
                  disabled=other not in view.entities)
    if not edges:
        st.caption("No relationship with other entities.")


GRAPH_LEGEND = ("Nodes: box = class, ellipse = individual, note = upper-ontology class, "
                "green = confirmed, red = not confirmed, grey = outside the ontology. "
                "Edges: blue = duty, green = permission, red = prohibition (party → asset), "
                "black = relationship, dotted = hierarchy, dashed = not confirmed.")


def graph_block(g, center: str | None = None) -> None:
    if g.number_of_nodes() == 0:
        st.info("Nothing to draw.")
        return
    dot, truncated = to_dot(g, center=center)
    st.graphviz_chart(dot, width="stretch")
    st.caption(f"{g.number_of_nodes()} nodes, {g.number_of_edges()} edges. " + GRAPH_LEGEND)
    if truncated:
        st.warning("Too many nodes: only the best connected ones are drawn. Narrow the view.")


def relationships_page(view: OntologyView) -> None:
    st.header("Relationships")
    st.caption("A relationship has no quoted source of its own: its evidence is the source of the "
               "entities it links (open them in Entities).")
    df = pd.DataFrame(view.relationship_rows())
    if df.empty:
        st.info("No relationships in this run.")
    else:
        c1, c2, c3 = st.columns([3, 2, 2])
        text = c1.text_input("Search source or target", key="rel_text")
        relations = c2.multiselect("Relation", sorted(df["relation"].dropna().unique()), key="rel_relation")
        conf = c3.selectbox("State", [ALL, YES, NO], key="rel_conf")
        if text:
            hay = df[["source", "target"]].fillna("").agg(" ".join, axis=1)
            df = df[hay.str.contains(text, case=False, regex=False)]
        if relations:
            df = df[df["relation"].isin(relations)]
        df = apply_confirmed(df, conf)
        st.caption(f"{len(df)} relationships")
        st.dataframe(df, hide_index=True, column_config={"confirmed": st.column_config.CheckboxColumn(),
                                                          "controlled": st.column_config.CheckboxColumn()})

    st.subheader("Graph")
    c1, c2, c3, c4 = st.columns(4)
    mode = c1.radio("Show", ["Around an entity", "One act", "Everything"], key="graph_mode")
    rules = c2.checkbox("Rules", value=True, key="graph_rules")
    hierarchy = c3.checkbox("Hierarchy", value=True, key="graph_hierarchy")
    unconfirmed = c4.checkbox("Not confirmed elements", value=True, key="graph_unconfirmed")
    g = view_graph(view, rules=rules, hierarchy=hierarchy, unconfirmed=unconfirmed)
    center = None
    if mode == "Around an entity":
        left, right = st.columns([3, 1])
        with left:
            center = pick("Entity", sorted(n for n in g.nodes if n in view.entities), "sel_entity",
                          "graph_entity_box")
        depth = right.slider("Steps", 1, 3, 1, key="graph_depth")
        sub = neighbourhood(g, center, depth) if center else g.subgraph([])
    elif mode == "One act":
        acts = view.acts()
        act = st.selectbox("Act", acts, key="graph_act") if acts else None
        sub = act_graph(g, act) if act else g.subgraph([])
    else:
        sub = g
    graph_block(sub, center=center)
    entities = sorted(n for n in sub.nodes if n in view.entities)
    if entities:
        left, right = st.columns([3, 1])
        target = left.selectbox("Open an entity of the graph", entities, key="graph_open")
        right.button("Open in Entities", key="graph_open_btn", on_click=goto("Entities", entity=target))


def rules_page(view: OntologyView) -> None:
    st.header("Rules")
    df = pd.DataFrame(view.rule_rows())
    if df.empty:
        st.info("No rules in this run.")
        return
    c1, c2, c3, c4 = st.columns([3, 2, 2, 2])
    text = c1.text_input("Search party, action or asset", key="rule_text")
    kinds = c2.multiselect("Kind", ["permission", "prohibition", "duty"], key="rule_kind")
    conf = c3.selectbox("State", [ALL, YES, NO], key="rule_conf")
    act = c4.selectbox("Act", [ALL, *view.acts()], key="rule_act")
    if text:
        hay = df[["party", "action", "asset"]].fillna("").agg(" ".join, axis=1)
        df = df[hay.str.contains(text, case=False, regex=False)]
    if kinds:
        df = df[df["kind"].isin(kinds)]
    if act != ALL:
        df = df[df["acts"].str.contains(act, regex=False)]
    df = apply_confirmed(df, conf)
    st.caption(f"{len(df)} rules")
    st.dataframe(df, hide_index=True, height=300,
                 column_config={"confirmed": st.column_config.CheckboxColumn()})
    rid = pick("Rule", df["id"].tolist(), "sel_rule", "rule_box",
               fmt=lambda i: f"{i} · {rule_label(view.rules[i])}" if i in view.rules else i)
    if rid:
        rule_detail(view, rid)


def rule_detail(view: OntologyView, rid: str) -> None:
    r = view.rule(rid) or {}
    st.divider()
    st.subheader(f"{view.rule_kind.get(rid, 'rule')}: {rule_label(r)}")
    confirmation_block(view, r, rule_id=rid)
    c1, c2, c3 = st.columns(3)
    for col, role in ((c1, "party"), (c3, "asset")):
        val = r.get(role)
        col.markdown(f"**{role}**")
        col.button(val or "?", key=f"{role}_{rid}", on_click=goto("Entities", entity=val),
                   disabled=val not in view.entities)
    c2.markdown("**action**")
    c2.markdown(f"`{r.get('action')}`" + (f" (ODRL `{r['odrl_parent_action']}`)" if r.get("odrl_parent_action") else ""))
    details = {k: r.get(k) for k in ("action_object", "action_label", "provision", "id") if r.get(k)}
    st.dataframe(pd.DataFrame([{"field": k, "value": str(v)} for k, v in details.items()]), hide_index=True)
    constraints = [c for c in r.get("constraints") or [] if isinstance(c, dict)]
    if constraints:
        st.markdown("**Constraints**")
        st.dataframe(pd.DataFrame([{k: c.get(k) for k in ("left_operand", "operator", "right_operand", "unit")}
                                   for c in constraints]), hide_index=True)

    st.markdown("**Where it comes from**")
    sources_block(view, r, key=f"rule_{rid}")
    for cid in source_chunks(r):
        chunk = view.chunk_texts.get(cid)
        verdict = view.verdicts.get(cid)
        title = f"Chunk {cid}: " + ("approved" if verdict and verdict.get("approved") else
                                    verdict_text(verdict) if verdict else "no review found")
        with st.expander(title):
            if not chunk:
                st.caption("The chunk text is not in this run (no review CSV).")
                continue
            quotes = [p.get("quote") or "" for p in r.get("provenance") or [] if p.get("chunk_id") == cid]
            marked, missing = highlight(chunk["text"], quotes)
            text_box(marked)
            for q in missing:
                st.caption(f"Quote not found verbatim in the chunk text: {q[:120]}")


MARKS = {"yes": "<mark style='background:#c8efd2'>", "no": "<mark style='background:#f9c9c0'>"}


def sources_page(view: OntologyView) -> None:
    st.header("Sources")
    st.caption("From an act to its chunks, and in each chunk the passages the entities and rules were "
               "extracted from: green = confirmed, red = not confirmed.")
    rows = pd.DataFrame(view.chunk_rows())
    if rows.empty:
        st.info("No chunk in this run (no review or revision CSV, no provenance).")
        return
    c1, c2 = st.columns([3, 2])
    with c1:
        act = pick("Act", sorted(rows["act"].unique()), "sel_act", "act_box")
    review = c2.selectbox("Review of the chunk", [ALL, "Approved", "Not approved", "Not reviewed"],
                          key="src_review")
    table = rows[rows["act"] == act]
    if review == "Approved":
        table = table[table["approved"]]
    elif review == "Not approved":
        table = table[table["reviewed"] & ~table["approved"]]
    elif review == "Not reviewed":
        table = table[~table["reviewed"]]
    st.dataframe(table.drop(columns=["act", "has_text"]), hide_index=True,
                 column_config={k: st.column_config.CheckboxColumn() for k in ("reviewed", "approved")})
    ids = table["chunk_id"].tolist()
    if st.session_state.get("sel_chunk") not in ids:  # a chunk of another act or filtered out
        st.session_state.pop("sel_chunk", None)
        st.session_state.pop("chunk_box", None)
    sections = dict(zip(rows["chunk_id"], rows["section"], strict=True))
    cid = pick("Chunk", ids, "sel_chunk", "chunk_box",
               fmt=lambda c: f"{c} · {sections.get(c) or '?'}")
    if cid:
        chunk_detail(view, cid)


def chunk_detail(view: OntologyView, cid: str) -> None:
    st.divider()
    chunk = view.chunk_texts.get(cid) or {}
    verdict = view.verdicts.get(cid)
    st.subheader(cid)
    if not verdict:
        st.markdown(":gray-badge[No review found]")
    elif verdict.get("approved"):
        st.markdown(f":green-badge[Approved by the review · round {verdict.get('round')}]")
    else:
        st.markdown(f":red-badge[Not approved · round {verdict.get('round')}]")
        st.markdown(f"- {html.escape(verdict_text(verdict))}")
    history = view.history.get(cid) or []
    if history:
        with st.expander(f"Review rounds ({len(history)})"):
            st.dataframe(pd.DataFrame([{
                "round": h.get("round"), "approved": h.get("approved"),
                "blocking": ", ".join(h.get("blocking") or []),
                "score": h.get("overall_score"), "ODRL": h.get("odrl_compliance"),
                "warnings": ", ".join(f"{c} x{n}" for c, n in (h.get("findings") or {}).items()),
                "weaknesses": h.get("verified_weaknesses"), "note": h.get("note", "")} for h in history]),
                hide_index=True, column_config={"approved": st.column_config.CheckboxColumn()})
    quotes = view.chunk_quotes(cid)
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Chunk text**")
        if chunk.get("text"):
            marked, missing = highlight(chunk["text"], [(q["quote"], "yes" if q["confirmed"] else "no")
                                                        for q in quotes], MARKS)
            text_box(marked)
            for q in missing:
                st.caption(f"Quote not found verbatim in the chunk text: {q[:160]}")
        else:
            st.info("The chunk text is not in this run: only the quotes are shown on the right.")
    with right:
        st.markdown("**Extracted from this chunk**")
        if not quotes:
            st.caption("Nothing in the ontology quotes this chunk.")
        seen = set()
        for q in quotes:
            mark = "✅" if q["confirmed"] else "❌"
            if (q["what"], q["ref"]) not in seen:
                seen.add((q["what"], q["ref"]))
                page, kw = ("Entities", {"entity": q["ref"]}) if q["what"] == "entity" else ("Rules", {"rule": q["ref"]})
                st.button(f"{mark} {q['what']} · {q['label']}", key=f"chunk_{cid}_{q['what']}_{q['ref']}",
                          on_click=goto(page, **kw))
            if not chunk.get("text"):
                text_box(html.escape(q["quote"]))


def progress_page(view: OntologyView) -> None:  # noqa: PLR0912, PLR0915 - one section after the other
    st.header("Progress")
    prog = progress_of(str(view.paths.root), view.paths.signature())
    last = prog.last_update()
    st.caption(f"Run folder: `{view.paths.root}`" + (f" · last change {last:%Y-%m-%d %H:%M}" if last else ""))

    st.subheader("Batches")
    b = prog.batches()
    if not b:
        st.info("No batch manifest in this run (data/03_primary/chunk_batch_manifest.csv).")
    else:
        st.progress(b["done"], text=f"{b['chunks']['completed']:,} of {b['total_chunks']:,} chunks completed "
                                    f"({b['done']:.2%}), {b['batches']['completed']:,} of {b['total_batches']:,} batches")
        cols = st.columns(len(b["batches"]))
        for col, (status, n) in zip(cols, b["batches"].items(), strict=True):
            col.metric(f"Batches {status}", f"{n:,}", f"{b['chunks'][status]:,} chunks", delta_color="off")
        problems = prog.problem_batches()
        if not problems.empty:
            st.warning(f"{len(problems)} batch(es) failed or still running.")
            st.dataframe(problems, hide_index=True)

    st.subheader("Chunks through the pipeline")
    steps = prog.steps()
    for col, (name, n) in zip(st.columns(len(steps)), steps.items(), strict=True):
        col.metric(name.replace("_", " ").capitalize(), n)
    st.caption("Approved = approved by its latest review (in agent runs: by the agent's own check). Final "
               "ontology = chunks whose latest revision holds the ontology that goes to the merge (in agent "
               "runs: the agent's `agent_final` row).")
    rounds = prog.rounds()
    if not rounds.empty:
        st.dataframe(rounds, hide_index=True)
        st.caption("Review N reads revision N (round 0 = first draft); revision N reads review N-1.")
    if not prog.issues.empty:
        with st.expander(f"Logged chunk problems ({len(prog.issues)}, logs/chunk_issues.csv)"):
            st.dataframe(prog.issues.iloc[::-1], hide_index=True)

    st.subheader("Merge")
    parts = prog.partitions()
    if parts.empty:
        st.info("No part CSV and no merge output in this run.")
    else:
        st.dataframe(parts, hide_index=True, column_config={
            "merged": st.column_config.CheckboxColumn(),
            "coverage": st.column_config.NumberColumn(format="percent")})
    if prog.merged_chunks is None:
        st.caption("No merge output yet: the chunks waiting for the merge cannot be told apart.")
    else:
        waiting = prog.waiting_for_merge()
        if waiting:
            st.warning(f"{len(waiting)} chunk(s) have a final revision but are not in the merge yet: "
                       + ", ".join(waiting[:30]) + (" ..." if len(waiting) > 30 else ""))  # noqa: PLR2004
        else:
            st.success("Every chunk with a final revision is in the merge.")
    dropped = prog.dropped_concepts()
    if not dropped.empty:
        with st.expander(f"Concepts dropped by the merge, with the reason ({len(dropped)})"):
            st.dataframe(dropped, hide_index=True)

    st.subheader("Removed by the cleanup")
    if prog.removed.empty:
        st.info("No removed_items CSV in this run.")
    else:
        st.dataframe(prog.removed_by_code(), hide_index=True)
        with st.expander(f"Every removed item ({len(prog.removed)})"):
            codes = st.multiselect("Code", sorted(prog.removed["code"].unique()), key="removed_code")
            table = prog.removed[prog.removed["code"].isin(codes)] if codes else prog.removed
            st.dataframe(table, hide_index=True)

    st.subheader("Curation decisions (read only)")
    st.caption("Proposed by the curation agent or a person and accepted with scripts/curation.py; only "
               "accepted decisions change the ontology, at the next refinement.")
    if not prog.decisions:
        st.info("No curation decision in this run (data/05_model_input/curation/decisions.jsonl).")
    else:
        st.dataframe(prog.decision_counts(), hide_index=True)
        with st.expander(f"Every decision ({len(prog.decisions)})"):
            st.dataframe(pd.DataFrame([{k: d.get(k) for k in ("id", "type", "status", "entity", "into", "rule_id",
                                                              "chunk_id", "proposer", "reviewer", "created",
                                                              "rationale")} for d in prog.decisions]),
                         hide_index=True)


PAGES = {"Overview": overview_page, "Entities": entities_page, "Relationships": relationships_page,
         "Rules": rules_page, "Sources": sources_page, "Progress": progress_page}
WITHOUT_ONTOLOGY = ("Sources", "Progress")  # pages that work before the merge has produced an ontology


def main() -> None:
    st.set_page_config(page_title="EurLex ontology viewer", layout="wide")
    with st.sidebar:
        st.header("Ontology viewer")
        st.caption("Read-only: nothing here changes the ontology.")
        options = run_options(cli_root())
        root = st.selectbox("Run", options, key="run_root")
        other = st.text_input("…or another folder", key="run_other").strip()
        root = other or root
        if st.button("Reload files"):
            load.clear()
            progress_of.clear()
        follow = st.toggle("Follow the pipeline (check every 30 s)", key="follow")
        page = st.radio("Page", list(PAGES), key="page")
    signature = RunPaths.discover(root).signature()
    view = load(root, signature)
    if follow:
        watch(root, signature)
    if view.empty and page not in WITHOUT_ONTOLOGY:
        st.warning(f"No ontology found under `{root}`. Expected eurlex_odrl_ontology_refined.json "
                   "(flat) or data/07_model_output/ (project root): the merge has not run yet. "
                   "Progress (and Sources, if the chunk texts are there) still show the pipeline.")
        st.stop()
    PAGES[page](view)


main()
