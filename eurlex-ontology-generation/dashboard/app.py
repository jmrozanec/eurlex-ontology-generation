"""Review dashboard (T16 cards, T21 v2 UI): proposal cards for provisions that do not fit the ODRL rule schema.

    uv run streamlit run dashboard/app.py -- --cards-dir <P2 output folder>

(or set NONFIT_CARDS_DIR). Reads cards.json, cases.jsonl and rules.json from that folder; every click
appends one line to decisions.jsonl there (append-only; the card's state is replayed from it).

Three screens: Review (one card: name and definition editable in place, its cases grouped by the agent's
pre-judgement, the card decision), Merge (rank candidate targets by three criteria, see the records a merge
moves) and Stats (how often the agent agrees with the reviewer, rejections by reason and detector, speed).
The agent's pre-judgement (triage.jsonl, nonfit/triage.py) only groups cases; a group is collapsed or applied
by default only once its agreement with the reviewer's own verdicts is measured (review.trusted_tiers).
"""
from __future__ import annotations

import argparse
import html
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eurlex_ontology_generation.nonfit.catalog import build_catalog  # noqa: E402
from eurlex_ontology_generation.nonfit.context import article_context  # noqa: E402
from eurlex_ontology_generation.nonfit.decisions import (  # noqa: E402
    REJECT_REASONS, DecisionError, append, make_decision)
from eurlex_ontology_generation.nonfit.impact import effect  # noqa: E402
from eurlex_ontology_generation.nonfit.review import (  # noqa: E402
    MAPPING_LABEL, TIER_LABEL, TRUST_MIN_LABELS, TRUST_MIN_RATE, VERDICT_ICON, agent_cases, agreement, badges,
    card_tier, case_rows, counts, decision_summary, draw_sample, duplicate_check, load_bundle, merge_candidates,
    merge_effect, queue, rejections, review_speed, sample_pool, sample_result, trusted_tiers)

CATEGORIES = ["exception", "nested_condition", "sanction", "amendment", "validity", "other"]
STATUS_ICON = {"proposed": "⚪", "approved": "🟢", "rejected": "🔴", "merged": "🔀", "one-off": "🟡", "orphaned": "⚫"}
CARD_TIER_LABEL = {"needs_you": "Needs your judgement", "agent_approve": "The agent would approve",
                   "agent_reject": "The agent would reject",
                   "merge": "Belongs to an approved card: merge?"}


def args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards-dir", default=os.environ.get("NONFIT_CARDS_DIR", "data/08_reporting/nonfit_cards"))
    ap.add_argument("--source", default=os.environ.get(
        "NONFIT_SOURCE_DIR", str(Path(__file__).resolve().parents[1] / "evaluation" / "gold" / "source")))
    a, _ = ap.parse_known_args(sys.argv[1:])
    return a


st.set_page_config(page_title="Non-fit review", layout="wide")
A = args()
folder = Path(A.cards_dir)
if not (folder / "cards.json").exists():
    st.error(f"No cards.json in {folder}. Run `python -m eurlex_ontology_generation.nonfit.propose` first.")
    st.stop()
bundle = load_bundle(folder)
states = bundle.states()
merged = bundle.merged(states)
known = {c.card_id for c in bundle.cards}
agr = agreement(bundle, states)
trusted = trusted_tiers(agr)
catalog = build_catalog(bundle.cards, bundle.decisions(), bundle.cases)


def open_merge(source: str, target: str = "") -> None:
    """Button callback: switch to the merge screen with a pair preselected."""
    st.session_state.screen = "merge"
    st.session_state.merge_source = source
    if target:
        st.session_state.merge_target = target


def record(card, action: str, **kw) -> bool:
    """Validate and append one decision line; show the error instead of writing on a bad click."""
    s = states[card.card_id]
    try:
        d = make_decision(card, action, who=st.session_state.get("who", ""), version=s.version,
                          known_cards=known, **kw)
    except DecisionError as exc:
        st.error(str(exc))
        return False
    append(bundle.decisions_path, d)
    st.toast(f"Recorded: {action} {card.card_id}" + (f" · {kw.get('case_id')} {kw.get('verdict')}" if action == "case" else ""))
    return True


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Non-fit review")
    st.text_input("Reviewer", value=st.session_state.get("who", "Jernej"), key="who")
    screen = st.radio("Screen", ["review", "check", "merge", "stats"], key="screen",
                      format_func={"review": "Review", "check": "Check a sample", "merge": "Merge",
                                   "stats": "Stats"}.get, horizontal=True)
    view = st.radio("View", ["queue", "rework", "decided", "all"], key="view",
                    format_func={"queue": "Queue (gate passed, open)", "rework": "Needs rework (gate failed)",
                                 "decided": "Decided", "all": "All cards"}.get)
    cats = st.multiselect("Category", CATEGORIES, default=[])
    st.caption(" · ".join(f"{k}: {v}" for k, v in counts(bundle).items()))
    with st.expander("About this data"):
        st.caption(f"Folder: {folder}")
        st.caption(f"Decisions log: {bundle.decisions_path.name} ({len(bundle.decisions())} lines)")


# ------------------------------------------------------------------ merge screen
def merge_screen() -> None:
    st.subheader("Merge cards")
    st.caption("A merge moves the source card's cases onto the target card as cases to review there. They count "
               "in the catalog only after you accept them on the target. The source card is marked merged; "
               "Reopen on the source undoes it.")
    pool = [c for c in bundle.cards if states[c.card_id].status != "merged"]
    if len(pool) < 2:
        st.info("Fewer than two cards can be merged.")
        return
    ids = [c.card_id for c in pool]
    default_src = st.session_state.get("merge_source") or next(
        (c.card_id for c in pool if c.gate.get("merge_suggestion")), ids[0])
    src_id = st.selectbox("Card to merge away (source)", ids, index=ids.index(default_src) if default_src in ids else 0,
                          format_func=lambda i: f"{i} — {states[i].name or bundle.card(i).name}", key="merge_src_box")
    cands = merge_candidates(bundle, states, src_id)
    st.markdown("**Candidate targets**, ranked by score = text similarity of name + definition + shared mapping "
                "terms + 0.5 × shared acts (each 0–1)")
    st.dataframe(
        [{"target": r["card_id"], "name": r["name"], "text": r["text"], "terms": r["terms"], "acts": r["acts"],
          "score": r["score"], "status": r["status"], "gate suggests": "yes" if r["suggested"] else ""}
         for r in cands[:10]],
        hide_index=True, use_container_width=True)
    tids = [r["card_id"] for r in cands]
    pre = st.session_state.get("merge_target")
    if pre not in tids:
        pre = next((r["card_id"] for r in cands if r["suggested"]), tids[0])
    tgt_id = st.selectbox("Merge into (target)", tids, index=tids.index(pre), key="merge_tgt_box",
                          format_func=lambda i: f"{i} — {states[i].name or bundle.card(i).name}")
    src, tgt = bundle.card(src_id), bundle.card(tgt_id)
    a, b = st.columns(2)
    for col, c, role in ((a, src, "Source"), (b, tgt, "Target")):
        s = states[c.card_id]
        with col:
            st.markdown(f"**{role}: {s.name or c.name}**  \n`{c.card_id}` · {STATUS_ICON.get(s.status, '')} "
                        f"{s.status} · {c.support_acts} acts · {c.support_cases} cases")
            st.markdown(s.definition or c.definition)
            m = c.mapping
            st.caption(f"{MAPPING_LABEL.get(m.get('decision'), m.get('decision'))}: "
                       + ", ".join(f"`{t}`" for t in m.get("terms", [])))
    eff = merge_effect(bundle, states, src_id, tgt_id)
    st.markdown(f"**Records this merge touches:** {len(eff['moving'])} case(s) join `{tgt_id}` as cases to review"
                + (f"; {len(eff['already_on_target'])} already there" if eff["already_on_target"] else "")
                + f". Target status: {eff['target_status']}.")
    if eff["source_status"] == "approved":
        st.warning("The source card is approved; merging it takes its cases out of the catalog until you accept "
                   "them on the target.")
    for r in eff["moving"]:
        with st.expander(f"{r['act']} {r['article']} — {r['quote'][:90]}"):
            st.markdown(f"> {r['quote']}")
            st.markdown(f"[EUR-Lex {r['act']}]({r['link']})")
            for x in r["lines"] + r["weak_lines"]:
                st.caption(f"Extracted now: {x['line']} — {', '.join(x['runs'])}, {x['how']}")
            for g in r["gold_lines"]:
                st.caption(g)
    rename = st.checkbox("Also edit the target's name / definition", key="merge_rename")
    new_name = new_def = None
    if rename:
        new_name = st.text_input("Target name", value=states[tgt_id].name or tgt.name, key=f"mname-{tgt_id}")
        new_def = st.text_area("Target definition", value=states[tgt_id].definition or tgt.definition,
                               key=f"mdef-{tgt_id}", height=90)
    reason = st.text_input("Reason (optional)", key="merge_reason")
    if st.button(f"Merge {src_id} into {tgt_id}", type="primary", key="do_merge"):
        if record(src, "merge", merge_into=tgt_id, reason=reason):
            if rename:
                ts = states[tgt_id]
                record(tgt, "edit", name=new_name, definition=new_def,
                       current_name=ts.name or tgt.name, current_definition=ts.definition or tgt.definition)
            st.session_state.merge_source = ""
            st.rerun()


# ------------------------------------------------------------------ review screen
def review_screen() -> None:
    rows = queue(bundle, view, cats)

    def group_of(c) -> str:
        if c.gate.get("rework", {}).get("action") == "merge" and not c.gate.get("passed"):
            return "merge"
        return card_tier(c, bundle.agent(c))

    order = {"needs_you": 0, "merge": 1, "agent_approve": 2, "agent_reject": 3}
    rows.sort(key=lambda cs: order[group_of(cs[0])])                            # stable: keeps the queue order
    if "card" not in st.session_state or st.session_state.card not in {c.card_id for c, _ in rows}:
        st.session_state.card = rows[0][0].card_id if rows else None
    left, right = st.columns([1, 2.4], gap="large")

    with left:
        st.subheader(f"{len(rows)} cards")
        # cards where the agent is unsure come first: that is where the reviewer's judgement is needed
        groups: dict[str, list] = {}
        for c, s in rows:
            groups.setdefault(group_of(c), []).append((c, s))
        for tier in ("needs_you", "merge", "agent_approve", "agent_reject"):
            if not groups.get(tier):
                continue
            st.caption(f"**{CARD_TIER_LABEL[tier]}** ({len(groups[tier])})")
            for c, s in groups[tier]:
                label = (f"{STATUS_ICON.get(s.status, '')} {s.name or c.name}  \n"
                         f"{c.support_acts} acts · {c.support_cases} cases · {' · '.join(badges(c)[:2])}")
                if st.button(label, key=f"open-{c.card_id}", use_container_width=True,
                             type="primary" if c.card_id == st.session_state.card else "secondary"):
                    st.session_state.card = c.card_id
                    st.rerun()

    with right:
        card = bundle.card(st.session_state.card) if st.session_state.card else None
        if card is None:
            st.info("No cards in this view.")
            return
        card_panel(card)


def card_panel(card) -> None:
    cid = card.card_id
    s = states[cid]
    mine = merged.get(cid, [])
    st.caption(f"{cid} · version {s.version} · {STATUS_ICON.get(s.status, '')} **{s.status}** · "
               + " · ".join(badges(card)))
    if s.status in ("rejected", "merged") and (s.reason or s.merge_into):
        st.caption(f"Reason: {s.reason} {('→ merged into ' + s.merge_into) if s.merge_into else ''}")
    agent = bundle.agent(card)

    # name and definition, editable in place (T21 §2.3)
    saved_name, saved_def = s.name or card.name, s.definition or card.definition
    name = st.text_input("Name", value=saved_name, key=f"name-{cid}-v{s.version}")
    definition = st.text_area("Definition", value=saved_def, key=f"def-{cid}-v{s.version}", height=80)
    changed = (name.strip(), definition.strip()) != (saved_name, saved_def)
    if changed or s.version > 1:
        dups = duplicate_check(bundle, states, cid, name, definition)
        for oid, oname, sim in dups[:3]:
            w1, w2 = st.columns([0.75, 0.25])
            w1.warning(f"Near-duplicate of {oid} '{oname}' (similarity {sim:.2f}, the gate's limit is 0.50).")
            w2.button("Compare in merge screen", key=f"dup-{cid}-{oid}", on_click=open_merge, args=(cid, oid))
    if changed and st.button("Save name / definition", key=f"save-{cid}", type="primary"):
        if record(card, "edit", name=name, definition=definition, current_name=saved_name, current_definition=saved_def):
            st.rerun()

    # what an approval changes (T21 rung 1) and what the agent thinks of the card
    eff = effect(cid, card.case_ids, catalog, bundle.impact, bundle.rules)
    st.markdown(f"**If you approve:** it {eff['what']}" + (f"; {eff['measured']}" if eff["measured"] else "")
                + f". Gold rows behind its cases: {len(eff['gold_rows'])}.")
    if agent:
        st.markdown(f"**Agent:** {'approve' if agent.get('approve') else 'reject'} "
                    f"({'sure' if agent.get('sure') == 'high' else 'not sure'}) — {agent.get('reason', '')}")
    sugg = card.gate.get("merge_suggestion")
    rw = card.gate.get("rework", {})
    if rw.get("action") == "merge" and s.status == "proposed":
        st.markdown(f"**Rework:** the agent says these cases are instances of the approved card {sugg} — "
                    f"{rw.get('reason', '')}")
    if sugg and s.status == "proposed":
        who_says = "The agent suggests" if rw.get("action") == "merge" else "The gate suggests"
        st.button(f"{who_says} merging into {sugg} — open the merge screen", key=f"sugg-{cid}",
                  on_click=open_merge, args=(cid, sugg))
    if rw.get("action") == "redraft":
        st.caption("Redrafted by the agent after failing the automatic check: "
                   + "; ".join(rw.get("previous_reasons", []))[:300])

    gate = card.gate or {}
    if not gate.get("passed"):
        with st.expander("❌ Needs rework — automatic checks", expanded=True):
            gate_checks(gate)
    # Jernej 2026-12-07: a focused default view; mapping, reasons, notes, Turtle and checks are one switch away
    technical = st.toggle("Technical details (mapping, Turtle, checks)", key=f"tech-{cid}")
    if technical:
        m = card.mapping
        st.markdown(f"**Mapping: {MAPPING_LABEL.get(m.get('decision'), m.get('decision'))}** — "
                    + ", ".join(f"`{t}`" for t in m.get("terms", []))
                    + (f" ({m.get('relation')})" if m.get("relation") else ""))
        if m.get("reason"):
            st.markdown(f"*Why this mapping:* {m['reason']}")
        if card.note:
            st.info(card.note)
        if card.tbox_ttl and m.get("decision") in ("new", "align"):
            st.markdown("**New declarations this card adds**")
            st.code(card.tbox_ttl, language="turtle")
        st.markdown("**SHACL shape**")
        st.code(card.shape_ttl or "(none)", language="turtle")
        if gate.get("passed"):
            st.markdown("**Automatic checks: ✅ passed**")
            gate_checks(gate)

    # cases (T21 §2.1), grouped by the agent's pre-judgement: only what it is unsure about is asked
    summ = decision_summary(card, s, mine, agent, trusted)
    st.markdown(f"**Cases** — {summ['accepted']} accepted · {summ['rejected']} rejected · "
                f"{summ['unreviewed']} unreviewed"
                + (f" · merged in: {summ['merged_accepted']} accepted, {summ['merged_rejected']} rejected, "
                   f"{summ['merged_open']} to review" if mine else ""))
    rows = case_rows(bundle, card, s, mine, agent)
    collapsed = [r for r in rows if r["verdict"] is None and r["tier"] == "sure_fit" and "sure_fit" in trusted]
    asked = [r for r in rows if r not in collapsed]
    first_open = next((r["case_id"] for r in asked if r["verdict"] is None), None)
    for r in asked:
        case_card(card, r, expanded=r["case_id"] == first_open, technical=technical)
    if collapsed:
        sure_group(card, collapsed)
    if card.misfits:
        st.markdown("**Cases it does not fit** (the drafter's own list)")
        for mf in card.misfits:
            st.markdown(f"- `{mf.get('case_id')}`: {mf.get('why')}")

    # card decision
    st.divider()
    st.markdown("**Card decision**")
    if summ["stale_by_agent"]:
        st.info("The agent rejects cases your approval on record kept; approve again only if you agree.")
    elif summ["stale"]:
        st.warning("The approval on record excludes other cases than the ones now rejected: approve again to apply.")
    st.caption(f"Approve writes: {summ['label']}" if summ["possible"]
               else "All cases are rejected: reject the card or mark it one-off.")
    reason = st.text_input("Reason (required to reject the card)", key=f"reason-{cid}")
    b1, b2, b3, b4 = st.columns(4)
    if b1.button("Approve" if summ["action"] == "approve" else "Approve without rejected",
                 type="primary", use_container_width=True, disabled=not summ["possible"], key=f"approve-{cid}"):
        kw = {"cases_out": summ["cases_out"]} if summ["action"] == "approve_partial" else {}
        if record(card, summ["action"], reason=reason, **kw):
            st.rerun()
    if b2.button("Reject card", use_container_width=True, key=f"reject-{cid}"):
        if record(card, "reject", reason=reason):
            st.rerun()
    if b3.button("Mark one-off", use_container_width=True, key=f"oneoff-{cid}"):
        if record(card, "one_off", reason=reason):
            st.rerun()
    if s.status != "proposed" and b4.button("Reopen", use_container_width=True, key=f"reopen-{cid}"):
        if record(card, "reopen", reason=reason):
            st.rerun()
    st.button("Merge this card into another…", key=f"tomerge-{cid}", on_click=open_merge, args=(cid,))

    if s.history:
        with st.expander(f"History ({len(s.history)})"):
            for d in s.history:
                what = (f"case {d.get('case_id')} {d.get('verdict')}" if d["action"] == "case" else d["action"])
                extra = []
                if d.get("cases_out"):
                    extra.append("out: " + ", ".join(d["cases_out"]))
                if d.get("merge_into"):
                    extra.append("into " + d["merge_into"])
                if d.get("edits"):
                    extra.append("; ".join(f"{k} → {v}" for k, v in d["edits"].items()))
                st.caption(f"{d['at']} · {d['who']} · {what} · v{d['card_version']}"
                           + (f" · {d['reason']}" if d.get("reason") else "")
                           + (" · " + " · ".join(extra) if extra else ""))


def gate_checks(gate: dict) -> None:
    for gname, chk in gate.get("checks", {}).items():
        icon = {True: "✅", False: "❌", None: "➖"}[chk["ok"]]
        st.markdown(f"{icon} **{gname}** {chk.get('detail', '')}")


def quote_in_article(r: dict) -> None:
    """The quote highlighted inside its article; the bare quote when it cannot be located."""
    ctx = article_context(A.source, r["act"], r["quote"]) if r["quote"] else None
    if ctx is None:
        if r["quote"]:
            st.markdown(f"> {r['quote']}")
        return
    body = (html.escape(ctx.before) + f"<mark><b>{html.escape(ctx.match)}</b></mark>" + html.escape(ctx.after))
    body = body.replace("\n", "<br>")
    st.markdown(f"<div style='font-size:0.92em;line-height:1.45'><b>{html.escape(ctx.heading)}</b><br>{body}</div>",
                unsafe_allow_html=True)


def agent_line(r: dict) -> None:
    v = r["agent"]
    if not v:
        return
    what = "fits" if v.get("fits") else "does not fit"
    sure = "sure" if v.get("sure") == "high" else "not sure"
    code = f" · {REJECT_REASONS[v['reason_code']]}" if v.get("reason_code") in REJECT_REASONS else ""
    st.markdown(f"🤖 **Agent: {what}** ({sure}){code} — {v.get('reason', '')}")


def sure_group(card, rows: list[dict]) -> None:
    """Cases the agent is sure fit, in a tier the reviewer's verdicts have confirmed: one line each, not asked."""
    cid = card.card_id
    with st.expander(f"✅ {TIER_LABEL['sure_fit']} ({len(rows)}) — they count as accepted when you approve; "
                     f"open to check or reject one", expanded=False):
        for r in rows:
            c1, c2 = st.columns([0.85, 0.15])
            c1.markdown(f"**{(r['act'] + ' ' + r['article']).strip()}** — {r['agent'].get('reason', '')}")
            if c2.button("Reject", key=f"grej-{cid}-{r['case_id']}", use_container_width=True):
                if record(card, "case", case_id=r["case_id"], verdict="reject", reason_code="other",
                          reason="overrode the agent's 'sure: fits'", extra_cases=[x for x, _ in merged.get(cid, [])]):
                    st.rerun()
        if st.button(f"Confirm all {len(rows)} as accepted", key=f"gacc-{cid}"):
            for r in rows:
                record(card, "case", case_id=r["case_id"], verdict="accept", via="group",
                       reason="confirmed the agent's 'sure: fits' as a group")
            st.rerun()


def case_card(card, r: dict, expanded: bool, technical: bool = False) -> None:
    cid, case_id = card.card_id, r["case_id"]
    tier_icon = {"unsure": "🤖❔ ", "sure_misfit": "🤖✗ ", "sure_fit": "🤖✓ "}.get(r["tier"], "")
    with st.expander(tier_icon + r["header"], expanded=expanded):
        meta = [f"`{case_id}`"]
        if r["from_card"]:
            meta.append(f"merged in from {r['from_card']}")
        if r["flagged_by"]:
            meta.append(f"flagged by: {r['flagged_by']}")
        meta.append(f"[EUR-Lex {r['act']}]({r['link']})")
        st.caption(" · ".join(meta))
        agent_line(r)
        quote_in_article(r)
        if r["why"]:
            st.caption(f"Why it did not fit: {r['why']}")
        if r["lines"]:
            st.markdown("**What our extractors make of it today**")
            for x in r["lines"]:
                st.markdown(f"- {x['line']}  \n  <small>{', '.join(x['runs'])} · {x['how']}</small>",
                            unsafe_allow_html=True)
        elif r["extracted"] or r["why"].startswith("gold row"):
            pass
        elif r["quote"]:
            st.caption("Extracted now: no rule found for this provision.")
        if r["weak_lines"] and st.checkbox(f"weak matches ({len(r['weak_lines'])})", key=f"weak-{cid}-{case_id}"):
            for x in r["weak_lines"]:
                st.caption(f"{x['line']} — {', '.join(x['runs'])}, {x['how']}")
        for g in r["gold_lines"]:
            st.caption(g)
        for e in (r["examples"] if technical else []):
            st.markdown("**How this card encodes it**" + (f" — {e.get('note')}" if e.get("note") else ""))
            st.code(e.get("turtle", ""), language="turtle")
        if r["verdict"]:
            src = " (from the earlier partial approval)" if r["verdict_source"] == "approve_partial" else ""
            st.caption(f"Verdict: {VERDICT_ICON[r['verdict']]} {r['verdict']}{src}"
                       + (f" — {r['verdict_reason']}" if r["verdict_reason"] else ""))
        # a rejection takes one of the fixed reasons (preselected from the agent when it says "does not fit")
        pre = r["agent"].get("reason_code") if r["agent"] and not r["agent"].get("fits") else None
        code = st.segmented_control("Reason if you reject", list(REJECT_REASONS), key=f"rc-{cid}-{case_id}",
                                    format_func=REJECT_REASONS.get,
                                    default=pre if pre in REJECT_REASONS else None)
        why = ""
        if code == "other":
            why = st.text_input("Say why", key=f"cr-{cid}-{case_id}")
        c2, c3, c4 = st.columns(3)
        extra = [x for x, _ in merged.get(cid, [])]
        if c2.button("Accept", key=f"acc-{cid}-{case_id}", use_container_width=True):
            if record(card, "case", case_id=case_id, verdict="accept", extra_cases=extra):
                st.rerun()
        if c3.button("Reject", key=f"rej-{cid}-{case_id}", use_container_width=True):
            if record(card, "case", case_id=case_id, verdict="reject", reason=why, reason_code=code or "other",
                      extra_cases=extra):
                st.rerun()
        if r["verdict_source"] == "case" and c4.button("Clear", key=f"clr-{cid}-{case_id}", use_container_width=True):
            if record(card, "case", case_id=case_id, verdict="clear", extra_cases=extra):
                st.rerun()


SAMPLES = folder / "samples.jsonl"         # one line per drawn sample (tier, seed, case ids): what a bulk step relied on


def last_sample(tier: str) -> dict | None:
    import json
    if not SAMPLES.exists():
        return None
    lines = [json.loads(x) for x in SAMPLES.read_text(encoding="utf-8").splitlines() if x.strip()]
    return next((d for d in reversed(lines) if d["tier"] == tier), None)


def check_screen() -> None:
    """Rung 2: judge a random sample of one agent group; with no error in enough checks, apply the agent's
    verdict to the rest of the group on open cards. Every sample verdict also counts towards the trust table."""
    import datetime as dt
    import json
    st.subheader("Check a random sample of the agent's verdicts")
    tier = st.segmented_control("Agent group", ["sure_misfit", "sure_fit"], format_func=TIER_LABEL.get,
                                default="sure_misfit", key="chk_tier") or "sure_misfit"
    pool = sample_pool(bundle, tier, states)
    open_rest = sample_pool(bundle, tier, states, open_only=True)
    st.caption(f"{len(pool)} cases in this group have no verdict of yours yet ({len(open_rest)} on open cards). "
               f"A sample from all of them measures the agent; applying its verdict touches only open cards.")
    cur = last_sample(tier)
    c1, c2 = st.columns([0.3, 0.7])
    n = c1.number_input("Sample size", min_value=1, max_value=max(1, len(pool)), value=min(20, max(1, len(pool))),
                        key="chk_n")
    if c2.button("Draw a new sample", key="chk_draw", disabled=not pool):
        seed = int(dt.datetime.now().timestamp())
        ids = draw_sample(pool, int(n), seed)
        with SAMPLES.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                 "who": st.session_state.get("who", ""), "tier": tier, "seed": seed,
                                 "pool": len(pool), "cases": ids}) + "\n")
        st.rerun()
    if not cur:
        st.info("Draw a sample to start.")
        return
    sample = [tuple(x) for x in cur["cases"]]
    res = sample_result(bundle, sample, states)
    st.markdown(f"**Sample of {res['size']}** (drawn {cur['at'][:16]}): {res['checked']} checked, "
                f"{res['wrong']} where the agent was wrong"
                + (f" → its error rate in this group is below **{res['bound']:.0%}** (95% confidence)"
                   if res["checked"] else ""))
    todo = [(cid_, k) for cid_, k in sample if states[cid_].case_verdicts.get(k, {}).get("via") != "sample"
            and k not in states[cid_].case_verdicts]
    if todo:
        card_id, case_id = todo[0]
        card = bundle.card(card_id)
        r = next(x for x in case_rows(bundle, card, states[card_id], agent=bundle.agent(card)) if x["case_id"] == case_id)
        st.divider()
        st.markdown(f"**{states[card_id].name or card.name}** — {states[card_id].definition or card.definition}")
        st.caption(f"{card_id} · case {case_id} · {len(todo)} left in this sample")
        quote_in_article(r)
        agent_line(r)
        fits = bool(r["agent"].get("fits"))
        code = None
        if fits:
            code = st.segmented_control("Why it does not fit (if the agent is wrong)", list(REJECT_REASONS),
                                        format_func=REJECT_REASONS.get, key=f"chk-rc-{case_id}")
        b1, b2 = st.columns(2)
        if b1.button("The agent is right", type="primary", use_container_width=True, key=f"chk-ok-{case_id}"):
            kw = ({"verdict": "accept"} if fits else
                  {"verdict": "reject", "reason_code": r["agent"].get("reason_code") or "other"})
            if record(card, "case", case_id=case_id, via="sample", reason="sample check: agent right", **kw):
                st.rerun()
        if b2.button("The agent is wrong", use_container_width=True, key=f"chk-no-{case_id}"):
            kw = {"verdict": "reject", "reason_code": code or "other"} if fits else {"verdict": "accept"}
            if record(card, "case", case_id=case_id, via="sample", reason="sample check: agent wrong", **kw):
                st.rerun()
        return
    st.divider()
    if res["wrong"] == 0 and res["checked"] >= TRUST_MIN_LABELS and open_rest:
        verdict = "accept" if tier == "sure_fit" else "reject"
        if st.button(f"Apply the agent's verdict ({verdict}) to the {len(open_rest)} remaining cases on open cards",
                     type="primary", key="chk_apply"):
            by_card = {c.card_id: c for c in bundle.cards}
            for card_id, case_id in open_rest:
                card = by_card[card_id]
                code = agent_cases(bundle.agent(card)).get(case_id, {}).get("reason_code") or "other"
                record(card, "case", case_id=case_id, verdict=verdict, via="group",
                       reason_code=code if verdict == "reject" else "",
                       reason=f"agent group applied after a sample of {res['checked']} with 0 errors "
                              f"(error below {res['bound']:.0%}, 95%)")
            st.rerun()
    elif res["wrong"]:
        st.warning(f"The agent was wrong {res['wrong']} time(s): its verdicts in this group stay suggestions; "
                   "judge these cases on their cards.")
    elif res["checked"] < TRUST_MIN_LABELS:
        st.info(f"At least {TRUST_MIN_LABELS} checks are needed before the group can be applied.")
    else:
        st.success("Sample done; no open cases left in this group.")


def stats_screen() -> None:
    st.subheader("How the review goes")
    sp = review_speed(bundle.decisions())
    st.markdown(f"**Your pace:** {sp['lines']} decisions logged; median "
                + (f"{sp['median_s']:.0f} s" if sp["median_s"] is not None else "–")
                + " between consecutive decisions of one sitting (breaks over 10 min left out).")
    st.markdown(f"**Can the agent be trusted?** A group is collapsed or applied by default only when at least "
                f"{TRUST_MIN_LABELS} of your verdicts back it and the agent agreed with ≥ {TRUST_MIN_RATE:.0%} of "
                f"them. Trusted now: {', '.join(sorted(trusted)) or 'none'}.")
    rows = []
    for t, v in list(agr["tiers"].items()) + [("cards (approve / reject)", agr["cards"])]:
        n = v["agree"] + v["disagree"]
        rows.append({"agent group": TIER_LABEL.get(t, t), "your verdicts": n, "agent agreed": v["agree"],
                     "rate": f"{v['agree'] / n:.0%}" if n else "–",
                     "trusted": "yes" if t in trusted or (t.startswith("cards") and "cards" in trusted) else ""})
    st.dataframe(rows, hide_index=True, use_container_width=True)
    st.caption("Your verdicts = cases you judged one by one, cases you excluded, and the other cases of cards you "
               "approved (weaker evidence: approved without a per-case look). One-click group confirmations do not "
               "count.")
    rej = rejections(bundle, states)
    a, b, c = st.columns(3)
    a.markdown("**Rejections by reason**")
    a.dataframe([{"reason": REJECT_REASONS.get(k, k), "n": n} for k, n in rej["reason"].items()], hide_index=True)
    b.markdown("**Rejections by category**")
    b.dataframe([{"category": k, "n": n} for k, n in rej["category"].items()], hide_index=True)
    c.markdown("**Detectors: how often their cases are kept**")
    c.dataframe([{"detector": k, "kept": v["accept"], "rejected": v["reject"], "precision": v["precision"]}
                 for k, v in rej["detector_precision"].items()], hide_index=True)


if screen == "merge":
    merge_screen()
elif screen == "stats":
    stats_screen()
elif screen == "check":
    check_screen()
else:
    review_screen()
