"""T21 / T25: the agent pre-judges every case of a card, so the reviewer is asked only where it is unsure.

    uv run python -m eurlex_ontology_generation.nonfit.triage <cards dir> [--cards C-x ...] [--gate-passed] \
        --env-file E:\\EurLex\\.secrets\\anthropic.env [--max-cost 1.0] [--dry-run]

One Claude call per card (Sonnet 5.5, thinking off, as T18): the card (name, definition, mapping) and its cases
(quote inside its article, what the extractors made of it, the gold rows), plus the names of the cards already
approved. Per case it answers fits / does not fit, how sure it is (high / medium / low), a one-line reason and,
for a misfit, a reason code; per card approve / reject with the same. Results go to ``triage.jsonl`` in the
cards folder (one line per call, keyed by the card's content hash and case set, so a re-run pays only for
changed cards). Nothing here writes a decision: the dashboard groups cases by the agent's verdict, and only
the reviewer's clicks reach decisions.jsonl.

How far the agent's "high" can be trusted is measured, not assumed: ``agreement`` compares its verdicts with
the reviewer's own (individual `case` clicks, and the cases of cards the reviewer approved or excluded).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .cards import Card
from .context import article_context
from .decisions import REJECT_REASONS
from .review import Bundle, case_rows, load_bundle

MODEL = "claude-sonnet-5-5"
BACKEND = {"provider": "anthropic", "api_key_env": "ANTHROPIC_API_KEY", "thinking": {"type": "between_tools"},
           "effort": "medium", "max_retries": 4}
PRICE = {"claude-sonnet-5-5": (2.0, 10.0)}           # $ per million tokens in / out (T18 doc, 2026-12-03)
Sure = Literal["high", "medium", "low"]
Code = Literal["fits_schema", "wrong_card", "not_normative", "quote_wrong", "other", ""]


class CaseVerdict(BaseModel):
    case_id: str
    fits: bool = Field(description="true when the card's construct applies to this provision's text")
    sure: Sure = Field(description="high only when the text settles it and a lawyer would agree")
    reason: str = Field(description="one sentence, at most 25 words, citing the words of the quote that decide it")
    reason_code: Code = Field(default="", description="for fits=false: why; empty when it fits")


class CardVerdict(BaseModel):
    approve: bool = Field(description="true when the card is a sound, reusable way to encode these provisions")
    sure: Sure
    reason: str = Field(description="one or two sentences")
    cases: list[CaseVerdict]


SYSTEM = f"""You review proposals for an ontology of EU legal acts. Acts are encoded as ODRL 2.2 rules (duty,
permission, prohibition of a party, with conditions); an extension namespace eo: holds what such rules cannot
(validity dates, amending instructions, exceptions and derogations, scope, nested conditions ...).
A *card* proposes one eo: construct (or the reuse of a standard term) for a pattern of provisions; its *cases*
are the provisions that were flagged as not fitting the rule schema.

Judge each case: does the card's construct, as its definition states it, apply to this provision's text? A
provision can be a rule AND hold the construct (a duty with a transposition deadline holds a deadline): judge
only whether the construct applies. Then judge the card: approve when its definition is sound, it encodes its
cases, it does not duplicate an approved card, and a standard ODRL rule could not already hold it.

Be calibrated: "high" only when the quoted text settles it beyond doubt; "medium" when you lean one way;
"low" when the text is ambiguous or you lack context. A human reviews only what you are not sure about, so a
wrong "high" costs more than an honest "medium".
Reason codes for a case that does not fit: {", ".join(f"{k} = {v}" for k, v in REJECT_REASONS.items())}.
Answer with one JSON object only."""


def card_key(card: Card, case_ids: list[str]) -> str:
    return card.card_id + ":" + card.content_hash() + ":" + hashlib.sha1("|".join(case_ids).encode()).hexdigest()[:8]


def build_prompt(bundle: Bundle, card: Card, source_dir: str | Path, approved: list[tuple[str, str]],
                 max_quote: int = 900) -> str:
    st = bundle.states()
    s = st.get(card.card_id)
    m = card.mapping
    out = [f"CARD {card.card_id} ({card.category})",
           f"Name: {(s.name if s else '') or card.name}",
           f"Definition: {(s.definition if s else '') or card.definition}",
           f"Mapping: {m.get('decision')} — {', '.join(m.get('terms', []))}",
           "", "Cards already approved (do not duplicate):"]
    out += [f"- {cid}: {name}" for cid, name in approved if cid != card.card_id] or ["- none"]
    out.append("\nCASES")
    for r in case_rows(bundle, card):
        ctx = article_context(source_dir, r["act"], r["quote"]) if r["quote"] else None
        out.append(f"\n[{r['case_id']}] act {r['act']} {r['article'] or ''}".rstrip())
        if ctx:
            out.append(f"In {ctx.heading}: ...{ctx.before[-300:]} >>>{ctx.match[:max_quote]}<<< {ctx.after[:200]}...")
        else:
            out.append(f"Quote: {r['quote'][:max_quote]}")
        for x in (r["lines"] + r["weak_lines"])[:3]:
            out.append(f"Extracted today: {x['line'][:300]}")
        for g in r["gold_lines"][:2]:
            out.append(g[:300])
    out.append("\nReturn JSON: {approve, sure, reason, cases: [{case_id, fits, sure, reason, reason_code}]} with one "
               "entry per case above, in the same order.")
    return "\n".join(out)


def load_env(path: str | None) -> None:
    if not path:
        return
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"'))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cards_dir")
    ap.add_argument("--cards", nargs="*", default=None, help="card ids (default: all)")
    ap.add_argument("--gate-passed", action="store_true", help="only cards that passed the gate")
    ap.add_argument("--source", default=str(Path(__file__).resolve().parents[3] / "evaluation" / "gold" / "source"))
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-cost", type=float, default=1.0)
    ap.add_argument("--dry-run", action="store_true", help="print the first prompt and stop (no call)")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    folder = Path(a.cards_dir)
    bundle = load_bundle(folder)
    st = bundle.states()
    approved = [(c.card_id, st[c.card_id].name or c.name) for c in bundle.cards if st[c.card_id].status == "approved"]
    todo = [c for c in bundle.cards if (not a.cards or c.card_id in a.cards)
            and (not a.gate_passed or c.gate.get("passed")) and st[c.card_id].status != "merged"]
    done = {d["key"] for d in (json.loads(x) for x in (folder / "triage.jsonl").read_text(encoding="utf-8").splitlines()
                                if x.strip())} if (folder / "triage.jsonl").exists() else set()
    if a.dry_run:
        print(SYSTEM, "\n\n", build_prompt(bundle, todo[0], a.source, approved))
        return 0
    load_env(a.env_file)
    os.environ.setdefault("LLM_USAGE_LOG", str(folder / "llm_usage_triage.jsonl"))
    from ..utils.llm_client import llm_chat
    pin, pout = PRICE.get(a.model, PRICE[MODEL])
    spent = 0.0
    for card in todo:
        key = card_key(card, card.case_ids)
        if key in done:
            continue
        if spent >= a.max_cost:
            print(f"stop: spent ${spent:.3f} >= max-cost ${a.max_cost}", file=sys.stderr)
            break
        prompt = build_prompt(bundle, card, a.source, approved)
        res = llm_chat(BACKEND, a.model, SYSTEM, prompt, 0.0, schema_model=CardVerdict, max_tokens=3000)
        cost = (res.prompt_tokens * pin + res.output_tokens * pout) / 1e6
        spent += cost
        try:
            v = CardVerdict.model_validate_json(res.content[res.content.find("{"): res.content.rfind("}") + 1])
            verdict, err = v.model_dump(), ""
            missing = set(card.case_ids) - {c.case_id for c in v.cases}
            if missing:
                err = f"no verdict for {sorted(missing)}"
        except Exception as exc:  # noqa: BLE001
            verdict, err = None, f"{type(exc).__name__}: {str(exc)[:200]}"
        line = {"key": key, "card_id": card.card_id, "model": a.model, "verdict": verdict, "error": err,
                "prompt_tokens": res.prompt_tokens, "output_tokens": res.output_tokens, "cost_usd": round(cost, 5)}
        with (folder / "triage.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
        print(f"{card.card_id}: {'ok' if verdict else 'FAILED'} {err} "
              f"({res.prompt_tokens}+{res.output_tokens} tok, ${cost:.4f}; total ${spent:.3f})", flush=True)
    print(f"spent ${spent:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
