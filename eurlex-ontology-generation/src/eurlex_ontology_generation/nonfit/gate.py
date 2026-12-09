"""P2 auto-gate: checks a card must pass before Jernej sees it in the queue (plan §2.3).

1. ``parse``: tbox, shape and every example parse as Turtle (the fixed prefixes are added).
2. ``terms``: every ODRL / LegalRuleML / CDM / eo: name used exists (``terms.TermRegistry``); a card that says
   "reuse" declares no new eo: term; a "new" term comes with a reason.
3. ``quotes``: every example cites a case of the card and carries eo:quote spans that are verbatim in the
   official text of that act; misfits cite cases of the card.
4. ``shacl``: schema + card declarations + examples, validated with the project shapes, the eo: extension
   shapes and the card's own shape: no Violation. The card's shape must target at least one example node
   (a shape that checks nothing passes trivially). The examples are fragments, not whole policies, so two
   project messages about context (action outside the vocabulary, rule without its policy) are not counted
   (``CONTEXT_MESSAGES``); they are reported in the detail.
5. ``hermit``: the same graph is consistent under HermiT and has no unsatisfiable class.
6. ``duplicate``: a card that declares new terms is not a near-duplicate (name + definition) of an earlier
   card or of an existing eo: term; a reuse card whose terms are all in a seed card gets a merge suggestion
   (not a failure: it is evidence for that seed).
A failed card goes to the "needs rework" list with the reasons; nothing is dropped silently.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from rdflib import Graph, URIRef
from rdflib.namespace import RDF, RDFS

from .cards import EO, PREFIXES, Card
from .cases import ActTexts, Case
from .cluster import similarity_matrix, tokens
from .record import norm
from .terms import TermRegistry

SH = "http://www.w3.org/ns/shacl#"
EO_QUOTE = URIRef(EO + "quote")
CONTEXT_MESSAGES = ("A rule needs exactly one odrl:action that is an odrl:Action.",   # action outside the vocabulary
                    "Rule is not attached to any odrl:Policy.")                     # example without its policy
DUPLICATE_SIM = 0.5
_PREFIX_MAP = dict(re.findall(r"@prefix (\w+): <([^>]+)>", PREFIXES))


def expand(name: str) -> str:
    if ":" in name and not name.startswith("http"):
        p, local = name.split(":", 1)
        if p in _PREFIX_MAP:
            return _PREFIX_MAP[p] + local
    return name


def parse(ttl: str) -> Graph:
    return Graph().parse(data=PREFIXES + "\n" + (ttl or ""), format="turtle")


def shacl_results(data: Graph, shapes: Graph) -> list[tuple[str, str, str]]:
    """(severity, message, focus node) for every result."""
    from pyshacl import validate
    _, report, _ = validate(data_graph=data, shacl_graph=shapes, inference="none", abort_on_first=False,
                            allow_warnings=True, meta_shacl=False, advanced=True, debug=False)
    shn = lambda x: URIRef(SH + x)  # noqa: E731
    out = []
    for r in report.subjects(shn("resultSeverity"), None):
        sev = str(report.value(r, shn("resultSeverity"))).rsplit("#", 1)[-1]
        msg = str(report.value(r, shn("resultMessage")) or report.value(r, shn("sourceConstraintComponent")))
        out.append((sev, msg, str(report.value(r, shn("focusNode")))))
    return out


def shape_targets(shapes: Graph, data: Graph, nodes: set) -> set:
    """Nodes among ``nodes`` that some NodeShape of ``shapes`` targets."""
    shn = lambda x: URIRef(SH + x)  # noqa: E731
    hit = set()
    for s in shapes.subjects(RDF.type, shn("NodeShape")):
        for c in shapes.objects(s, shn("targetClass")):
            classes = {c} | set(data.transitive_subjects(RDFS.subClassOf, c))
            hit |= {n for n in nodes if any((n, RDF.type, k) in data for k in classes)}
        for p in shapes.objects(s, shn("targetSubjectsOf")):
            hit |= {n for n in nodes if (n, p, None) in data}
        for p in shapes.objects(s, shn("targetObjectsOf")):
            hit |= {n for n in nodes if (None, p, n) in data}
        for n in shapes.objects(s, shn("targetNode")):
            if n in nodes:
                hit.add(n)
    return hit


@dataclass
class GateContext:
    schema: Graph                    # exporter TBox + eo_extension.ttl
    project_shapes: Graph
    extension_shapes: Graph
    registry: TermRegistry
    texts: ActTexts
    cases: dict[str, Case]
    reasoner: bool = True


def _check(ok: bool | None, detail: str = "") -> dict:
    return {"ok": ok, "detail": detail}


def run_gate(card: Card, ctx: GateContext, earlier: list[Card]) -> dict:
    checks: dict[str, dict] = {}
    # 1. parse
    graphs, errors = {}, []
    for key, ttl in [("tbox", card.tbox_ttl), ("shape", card.shape_ttl)] + \
                    [(f"example {i + 1}", e.get("turtle", "")) for i, e in enumerate(card.examples)]:
        try:
            graphs[key] = parse(ttl)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{key}: {str(exc).splitlines()[0][:200]}")
    if not card.shape_ttl.strip():
        errors.append("no SHACL shape")
    checks["parse"] = _check(not errors, "; ".join(errors))
    examples = Graph()
    for k, g in graphs.items():
        if k.startswith("example"):
            examples += g
    tbox = graphs.get("tbox", Graph())
    shape = graphs.get("shape", Graph())

    # 2. terms
    declared = {str(s)[len(EO):] for s in tbox.subjects(RDF.type, None) if str(s).startswith(EO)}
    new_terms = declared - set(ctx.registry.eo)
    iris = {str(x) for g in graphs.values() for t in g for x in t if isinstance(x, URIRef)}
    iris |= {expand(t) for t in card.mapping.get("terms", [])}
    problems = sorted({p for p in (ctx.registry.check(i, declared) for i in iris) if p})
    decision = card.mapping.get("decision")
    if decision == "reuse" and new_terms:
        problems.append(f"says reuse but declares new eo: terms {sorted(new_terms)}")
    if decision == "new" and not card.mapping.get("reason", "").strip():
        problems.append("new term without a reason")
    if decision in ("align", "new") and card.origin == "llm" and not new_terms:
        problems.append(f"says {decision} but declares no new eo: term")
    checks["terms"] = _check(not problems, "; ".join(problems))

    # 3. quotes
    qp = []
    want = min(3, card.support_cases)
    if len(card.examples) < want:
        qp.append(f"{len(card.examples)} examples for {card.support_cases} cases (want {want})")
    for i, e in enumerate(card.examples):
        cid = e.get("case_id", "")
        if cid not in card.case_ids:
            qp.append(f"example {i + 1} cites {cid!r}, not a case of this card")
            continue
        celex = ctx.cases[cid].CELEX if cid in ctx.cases else cid.split("-")[0]
        g = graphs.get(f"example {i + 1}")
        quotes = [str(o) for o in g.objects(None, EO_QUOTE)] if g is not None else []
        if not quotes:
            qp.append(f"example {i + 1} has no eo:quote")
        for q in quotes:
            if len(norm(q).split()) < 3 or not ctx.texts.contains(celex, q):
                qp.append(f"example {i + 1}: quote not verbatim in {celex}: {q[:80]!r}")
    for m in card.misfits:
        if m.get("case_id") not in card.case_ids:
            qp.append(f"misfit cites {m.get('case_id')!r}, not a case of this card")
    checks["quotes"] = _check(not qp, "; ".join(qp))

    # 4. SHACL (+ non-vacuous shape) and 5. HermiT
    data = Graph()
    data += ctx.schema
    data += tbox
    data += examples
    if checks["parse"]["ok"] is False and not examples:
        checks["shacl"] = _check(False, "nothing to validate")
        checks["hermit"] = _check(None, "skipped: parse failed")
    else:
        shapes = Graph()
        shapes += ctx.project_shapes
        shapes += ctx.extension_shapes
        shapes += shape
        try:
            res = shacl_results(data, shapes)
        except Exception as exc:  # noqa: BLE001 - a malformed card shape (pySHACL refuses to load it)
            res = [("Violation", f"SHACL could not run the shapes: {type(exc).__name__}: {str(exc)[:200]}", "")]
        viol = [r for r in res if r[0] == "Violation" and r[1] not in CONTEXT_MESSAGES]
        ignored = [r for r in res if r[0] == "Violation" and r[1] in CONTEXT_MESSAGES]
        nodes = {s for s in examples.subjects() if (s, None, None) in examples}
        targeted = shape_targets(shape, data, nodes)
        sp = [f"{m} ({f.rsplit('/', 1)[-1][:40]})" for _, m, f in viol[:6]]
        if len(viol) > 6:
            sp.append(f"+{len(viol) - 6} more")
        if not targeted:
            sp.append("the card's shape targets none of its examples")
        detail = "; ".join(sp) or f"0 violations; card shape checks {len(targeted)} example node(s)"
        if ignored:
            detail += f" [{len(ignored)} context violation(s) not counted: {ignored[0][1]}]"
        warn = sum(1 for r in res if r[0] == "Warning")
        detail += f" [{warn} warning(s)]" if warn else ""
        checks["shacl"] = _check(not viol and bool(targeted), detail)
        if ctx.reasoner:
            from ..utils.rdf_validate import reasoner_check
            h = reasoner_check(data)
            if not h.get("available"):
                checks["hermit"] = _check(False, f"HermiT not available: {h.get('reason')}")
            else:
                ok = bool(h.get("consistent")) and not h.get("unsatisfiable_classes")
                checks["hermit"] = _check(ok, "consistent" if ok else (h.get("error") or f"unsatisfiable: {h.get('unsatisfiable_classes')}")[:300])
        else:
            checks["hermit"] = _check(None, "skipped (reasoner off)")

    # 6. duplicates
    dp, merge_into = [], ""
    if new_terms:
        lower_existing = {t.lower(): t for t in ctx.registry.eo}
        for t in sorted(new_terms):
            if t.lower() in lower_existing:
                dp.append(f"eo:{t} differs only in case from existing eo:{lower_existing[t.lower()]}")
        for other in earlier:
            other_new = {str(s)[len(EO):] for s in _safe_parse(other.tbox_ttl).subjects(RDF.type, None) if str(s).startswith(EO)}
            if new_terms & other_new and other.origin == "llm":
                dp.append(f"declares the same term(s) {sorted(new_terms & other_new)} as {other.card_id}")
        docs = [tokens(card.name + " " + card.definition)] + [tokens(o.name + " " + o.definition) for o in earlier]
        if len(docs) > 1:
            sims = similarity_matrix(docs)[0, 1:]
            for o, s in zip(earlier, sims):
                if s >= DUPLICATE_SIM:
                    dp.append(f"near-duplicate of {o.card_id} '{o.name}' (similarity {s:.2f}): merge into it")
    elif decision == "reuse" and card.origin == "llm":
        used = {expand(t) for t in card.mapping.get("terms", [])}
        for o in earlier:
            if o.origin == "seed" and used and used <= {expand(t) for t in o.mapping.get("terms", [])}:
                merge_into = o.card_id
                break
    checks["duplicate"] = _check(not dp, "; ".join(dp) or (f"reuses only terms of {merge_into}: suggest merging into it" if merge_into else ""))

    # None = skipped by configuration (reasoner off); an unavailable reasoner is a failure, not a skip.
    passed = all(c["ok"] is not False for c in checks.values()) and checks["parse"]["ok"] is True
    reasons = [f"{k}: {c['detail']}" for k, c in checks.items() if c["ok"] is False]
    return {"passed": passed, "checks": checks, "reasons": reasons, "merge_suggestion": merge_into}


def _safe_parse(ttl: str) -> Graph:
    try:
        return parse(ttl)
    except Exception:  # noqa: BLE001
        return Graph()


def gate_all(cards: list[Card], ctx: GateContext) -> list[Card]:
    """Gate cards in order (seeds first, then by support); a card is compared with the earlier ones that passed."""
    passed: list[Card] = []
    for c in cards:
        c.gate = run_gate(c, ctx, passed)
        if c.gate["passed"]:
            passed.append(c)
    return cards
