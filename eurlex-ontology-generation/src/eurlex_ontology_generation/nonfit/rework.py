"""T21 rung 2: rework the cards that failed the automatic gate, so their cases reach the reviewer.

    uv run python -m eurlex_ontology_generation.nonfit.rework <cards dir> [--cards C-x ...] \
        --env-file E:\\EurLex\\.secrets\\anthropic.env [--max-cost 1.5] [--cdm-props <cdm_props.csv>] [--dry-run]

One Claude call per failed card (Sonnet 5.5, thinking off). The model sees the original drafting prompt (the
cluster's provisions, the term lists), its earlier draft, every reason the gate gave, and the approved cards with
their terms and SHACL shapes. It answers one of two ways:
- ``merge``: the provisions are instances of an approved card (most failed "reuse" cards misused an approved
  term's shape); the card keeps its cases and gets that card as its merge suggestion, so the reviewer merges it
  on the merge screen and accepts the cases on the target (T21 §2.4);
- ``redraft``: a corrected draft, which runs through the unchanged gate (nonfit/gate.py); it reaches the queue
  only if it passes.
Nothing is decided here. cards.json is backed up once (cards.before-t21-rework.json) and rewritten with the
reworked cards; each call is logged in rework_llm.jsonl (a rerun pays only for cards not yet reworked).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .cards import SYSTEM as DRAFT_SYSTEM
from .cards import Card, CardDraft, build_prompt, card_from_draft, read_cards, term_digest, write_cards
from .cases import ActTexts, read_cases
from .cluster import read_clusters
from .decisions import card_states, read

MODEL = "claude-sonnet-5-5"
BACKEND = {"provider": "anthropic", "api_key_env": "ANTHROPIC_API_KEY", "thinking": {"type": "between_tools"},
           "effort": "medium", "max_retries": 4}
PRICE = (2.0, 10.0)                                    # Sonnet 5.5 $ per million tokens in / out (T18 doc)


class ReworkAnswer(BaseModel):
    action: Literal["merge", "redraft"]
    merge_into: str = Field(default="", description="for merge: the id of the approved card these provisions belong to")
    reason: str = Field(description="one or two sentences: why merge, or what the redraft fixes")
    draft: CardDraft | None = Field(default=None, description="for redraft: the corrected card")


SYSTEM = DRAFT_SYSTEM + """

REWORK: your earlier draft for this cluster failed the automatic check. Either
(a) answer action "merge" with merge_into = the id of an APPROVED card when these provisions are simply instances
    of that card's construct (do this whenever an approved card's terms already encode them; do not re-propose its
    terms), or
(b) answer action "redraft" with a corrected draft that fixes every failure listed: examples must conform to the
    SHACL shapes shown for the terms they use, use only listed terms, and quote the provisions verbatim.
Answer with one JSON object {action, merge_into, reason, draft}."""


def approved_block(cards: list[Card], states) -> str:
    out = []
    for c in cards:
        if states[c.card_id].status != "approved":
            continue
        out.append(f"- {c.card_id}: {states[c.card_id].name or c.name} — terms: {', '.join(c.mapping.get('terms', []))}")
        if c.shape_ttl:
            out.append("  shape:\n" + "\n".join("    " + x for x in c.shape_ttl.splitlines()[:60]))
    return "\n".join(out)


def rework_prompt(card: Card, base_prompt: str, approved: str) -> str:
    prev = {k: getattr(card, k) for k in ("name", "definition", "mapping", "tbox_ttl", "shape_ttl", "examples", "misfits")}
    return "\n".join([base_prompt, "", "YOUR EARLIER DRAFT:", json.dumps(prev, ensure_ascii=False, indent=1)[:9000],
                      "", "WHY IT FAILED (automatic check):"] + [f"- {r}" for r in card.gate.get("reasons", [])]
                     + ["", "APPROVED CARDS (merge into one of these when it fits):", approved or "- none"])


def load_env(path: str | None) -> None:
    if path:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cards_dir")
    ap.add_argument("--cards", nargs="*", default=None)
    ap.add_argument("--source", default=str(Path(__file__).resolve().parents[3] / "evaluation" / "gold" / "source"))
    ap.add_argument("--cdm-props", default=r"E:\EurLex\runs\2026-11-24_t6-cdm\cdm_props.csv")
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--max-cost", type=float, default=1.5)
    ap.add_argument("--no-reasoner", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    from rdflib import Graph

    from ..ontology_build.schema import EXTENSION_SHAPES_PATH, schema_graph
    from ..utils.rdf_validate import load_shapes
    from .gate import GateContext, run_gate
    from .terms import TermRegistry

    folder = Path(a.cards_dir)
    cards = read_cards(folder / "cards.json")
    cases = {c.case_id: c for c in read_cases(folder / "cases.jsonl")}
    clusters = {k.cluster_id: k for k in read_clusters(folder / "clusters.json")}
    states = card_states(cards, read(folder / "decisions.jsonl"))
    schema = schema_graph()
    registry = TermRegistry.load(schema, a.cdm_props if Path(a.cdm_props).exists() else None)
    digest, odrl, lrml = term_digest(schema), sorted(registry.odrl), sorted(registry.lrml)
    approved = approved_block(cards, states)
    approved_ids = {c.card_id for c in cards if states[c.card_id].status == "approved"}
    log = folder / "rework_llm.jsonl"
    done = {json.loads(x)["key"] for x in log.read_text(encoding="utf-8").splitlines() if x.strip()} if log.exists() else set()
    todo = [c for c in cards if not c.gate.get("passed") and c.cluster_id in clusters
            and (not a.cards or c.card_id in a.cards) and states[c.card_id].status == "proposed"
            and f"{c.card_id}:{c.content_hash()}" not in done]
    if a.dry_run:
        k = todo[0]
        print(SYSTEM, "\n\n", rework_prompt(k, build_prompt(clusters[k.cluster_id], cases, digest, odrl, lrml), approved))
        return 0
    load_env(a.env_file)
    os.environ.setdefault("LLM_USAGE_LOG", str(folder / "llm_usage_rework.jsonl"))
    from ..utils.llm_client import llm_chat
    ctx = GateContext(schema=schema, project_shapes=load_shapes(), extension_shapes=Graph().parse(EXTENSION_SHAPES_PATH),
                      registry=registry, texts=ActTexts(a.source), cases=cases, reasoner=not a.no_reasoner)
    backup = folder / "cards.before-t21-rework.json"
    if todo and not backup.exists():
        import shutil
        shutil.copyfile(folder / "cards.json", backup)          # byte copy: the backup is the file as it was
    spent, changed = 0.0, False
    for old in todo:
        if spent >= a.max_cost:
            print(f"stop: spent ${spent:.3f} >= max-cost ${a.max_cost}", file=sys.stderr)
            break
        k = clusters[old.cluster_id]
        prompt = rework_prompt(old, build_prompt(k, cases, digest, odrl, lrml), approved)
        res = llm_chat(BACKEND, MODEL, SYSTEM, prompt, 0.0, schema_model=ReworkAnswer, max_tokens=6000)
        cost = (res.prompt_tokens * PRICE[0] + res.output_tokens * PRICE[1]) / 1e6
        spent += cost
        line = {"key": f"{old.card_id}:{old.content_hash()}", "card_id": old.card_id, "model": MODEL,
                "prompt_tokens": res.prompt_tokens, "output_tokens": res.output_tokens, "cost_usd": round(cost, 5)}
        try:
            ans = ReworkAnswer.model_validate_json(res.content[res.content.find("{"): res.content.rfind("}") + 1])
        except Exception as exc:  # noqa: BLE001
            line.update(outcome="unparsed", error=f"{type(exc).__name__}: {str(exc)[:200]}")
            ans = None
        new = None
        if ans and ans.action == "merge" and ans.merge_into in approved_ids:
            old.gate = {**old.gate, "merge_suggestion": ans.merge_into,
                        "rework": {"action": "merge", "into": ans.merge_into, "reason": ans.reason, "model": MODEL}}
            line.update(outcome="merge", into=ans.merge_into, reason=ans.reason)
        elif ans and ans.action == "redraft" and ans.draft is not None:
            try:                                              # a paid answer is always logged, even if the gate fails
                new = card_from_draft(ans.draft, k, {"model": MODEL, "prompt_tokens": res.prompt_tokens,
                                                     "output_tokens": res.output_tokens})
                earlier = [c for c in cards if c.card_id != old.card_id]
                new.gate = run_gate(new, ctx, earlier)
                new.gate["rework"] = {"action": "redraft", "reason": ans.reason, "previous_hash": old.content_hash(),
                                      "previous_reasons": old.gate.get("reasons", []), "model": MODEL}
                line.update(outcome="redraft", passed=new.gate["passed"], reasons=new.gate["reasons"], reason=ans.reason)
            except Exception as exc:  # noqa: BLE001
                new = None
                line.update(outcome="gate_error", error=f"{type(exc).__name__}: {str(exc)[:300]}",
                            draft=ans.draft.model_dump())
        elif ans:
            line.update(outcome="invalid", error=f"{ans.action} into {ans.merge_into!r} (not an approved card)")
        if new is not None:
            cards[[c.card_id for c in cards].index(old.card_id)] = new
        changed = changed or ans is not None
        with log.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
        print(f"{old.card_id}: {line.get('outcome')} {line.get('into', '')}"
              f"{'' if new is None else (' PASSED' if new.gate['passed'] else ' still fails: ' + '; '.join(new.gate['reasons'])[:160])}"
              f" (${cost:.4f}; total ${spent:.3f})", flush=True)
        write_cards(cards, folder / "cards.json")            # after every card: an interrupted run keeps its work
    print(f"spent ${spent:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
