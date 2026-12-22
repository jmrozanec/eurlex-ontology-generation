"""One interface for the two Streamlit apps of the project; the menu at the top switches between them.

    uv run streamlit run app.py -- --root <run folder> --cards-dir <cards folder>

- Ontology viewer (src/eurlex_ontology_generation/viewer/app.py, read-only): options --root.
- Non-fit review (dashboard/app.py, writes the reviewer's decisions in the cards folder): options
  --cards-dir, --source.

Each app runs exactly as its own script, reads its own options and still starts on its own. The only
thing added here: Streamlit forgets the widgets of the app that is not on screen, so their values are
kept (otherwise, e.g., the reviewer's name would go back to the default after a visit to the viewer).
"""
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent

# Widget keys to keep while the other app is on screen. No buttons: Streamlit refuses to set them.
VIEWER_KEYS = (
    "run_root", "run_other", "follow", "page",
    "ent_text", "ent_kind", "ent_type", "ent_conf", "ent_act", "entity_box",
    "rel_text", "rel_relation", "rel_conf", "graph_mode", "graph_rules", "graph_hierarchy",
    "graph_unconfirmed", "graph_entity_box", "graph_depth", "graph_act", "graph_open",
    "rule_text", "rule_kind", "rule_conf", "rule_act", "rule_box",
    "act_box", "src_review", "chunk_box", "removed_code",
)
REVIEW_KEYS = (
    "who", "screen", "view", "merge_src_box", "merge_tgt_box", "merge_rename", "merge_reason",
    "chk_tier", "chk_n",
)
# Fields of one card or case: prefix + id.
REVIEW_PREFIXES = ("name-", "def-", "reason-", "tech-", "rc-", "cr-", "weak-", "mname-", "mdef-", "chk-rc-")


def remember(app: str, keys: tuple[str, ...], prefixes: tuple[str, ...] = ()) -> None:
    """Save the values of the app on screen at every run; put them back when the user returns to it.

    Streamlit drops them before this script runs on a page change, so saving them then is too late.
    The copy holds only what is on screen now, so nothing older comes back later."""
    state = st.session_state
    if state.get("_app_on_screen") != app:
        state["_app_on_screen"] = app
        for key, value in state.get(f"_kept_{app}", {}).items():
            state[key] = value
    state[f"_kept_{app}"] = {key: state[key] for key in list(state)
                             if key in keys or (prefixes and str(key).startswith(prefixes))}


viewer = st.Page(HERE / "src" / "eurlex_ontology_generation" / "viewer" / "app.py",
                 title="Ontology viewer", url_path="viewer", default=True)
review = st.Page(HERE / "dashboard" / "app.py", title="Non-fit review", url_path="nonfit-review")

current = st.navigation([viewer, review], position="top")
if current == viewer:
    remember("viewer", VIEWER_KEYS)
else:
    remember("review", REVIEW_KEYS, REVIEW_PREFIXES)
current.run()
