"""Answer each missing item of a review one at a time (second supervisor feedback, b).

The review's `to_add` list holds the terms the judge found missing (kind `concept`)
and the article sentences that state a rule no rule covers (kind `rule`). The whole-
ontology revision gets the list in its prompt, but a small model rewriting a whole
ontology skips items and nobody knows which. This step runs after it and gives
every item an outcome, recorded per item in `to_add_resolution`:

  added        the revision added it, or one small LLM call per item added it
  declined     the item is not a rule / not a concept, with a reason code the code
               accepts (see below)
  open         neither: the answer failed the checks after `max_attempts` calls
  not_revised  the chunk was not revised (approved, or stalled): nobody was asked

One call per item asks a narrow question (schema in utils/ontology_schema.py):
`add_rule` with the rule the sentence states, or `not_a_rule` with a reason code
(`already_covered`, `no_addressee`, `procedural_reference`, `definition`,
`formal_clause`, `descriptive_statement`); for a term, `add_class` or
`not_a_concept`. The answer is checked in code before it is used:

  - an added rule goes to the list its modal states, quotes the item's sentence
    and must pass the sentence checks of utils/rule_checks.py on that sentence
    (party named in it, modal and deadline operator consistent); an asset that the
    sentence does not name is cleared rather than refusing the rule;
  - `already_covered` must name an existing rule of that list;
  - any other decline of a sentence that names who acts ("The Commission shall
    ...", "... shall be borne by Jordan") is refused: that sentence is a rule;
  - a sentence that names nobody who acts, whose proposed rules were all refused,
    is declined in code (`no_addressee`): an ODRL rule needs an assignee the text
    names (a small model tends to invent one rather than decline);
  - an added class must be named in the sentence the term comes from;
  - terms that cannot be classes (dates, amounts, provision references, modal
    verbs, words the text uses only as verbs, whole sentences) are declined in
    code, without an LLM call.

A refused answer is sent back once with the reason (`max_attempts`). The step runs
on the normalised and located ontology, so "covered by the revision" is final; when
it adds something, the caller normalises and locates again. Declined items are
carried to the next rounds, so a sentence answered once is not asked again.
The next review reads the outcomes (ontology_checks.check_to_add,
apply_declined_rules): declined items become info findings (`missing_declined`),
open items still block approval (`modal_without_rule`, `missing_not_addressed`).

Events: missing_item_added, missing_item_declined (actor llm_reviser, or normalizer
for the code decisions), missing_item_open (normalizer, with the reason).
"""
from __future__ import annotations

import copy
import json
import re

from ...utils.changelog import change, class_target, rule_target
from ...utils.deontic import covered, modal_sentences
from ...utils.entity_linking import load_gazetteer
from ...utils.eurlex_structure import PROVISION_OF_SECTION, section_of
from ...utils.llm_client import llm_chat
from ...utils.ontology_merge_common.entity_resolution import DROP, class_disposition
from ...utils.ontology_schema import (
    CONCEPT_DECLINE_CODES,
    RULE_DECLINE_CODES,
    RULE_KINDS,
    build_missing_concept_model,
    build_missing_rule_model,
)
from ...utils.provenance import attach_provenance
from ...utils.rule_checks import name_in_quote, named_actor, sentence_rule_issues
from ...utils.vocabulary import load_vocabulary, render_prompt, split_identifier
from ..ontology_generation.rules_pass import _key, define_rule_entities
from ..ontology_review.ontology_checks import (
    _is_modelled,
    _norm,
    _sentence_with,
    to_add_id,
)

# Issues of an added rule against its own sentence that refuse the answer.
REFUSING_ISSUES = ("entity_not_in_quote", "modal_mismatch", "operator_mismatch", "party_is_asset",
                   "passive_agent")
# A "term" longer than this is a sentence, not a concept.
MAX_TERM_WORDS = 10
_MODAL_WORDS = {"shall", "may", "must", "should", "can", "will", "not"}
_DETERMINERS = r"the|a|an|its|their|this|that|such|each|any|every|his|her"
DISPOSITION_CODE = {"date_value": "value_or_date", "amount_value": "value_or_date",
                    "provision_reference": "provision_reference"}


# ------------------------------------------------------------------ helpers
def _load(content: str | None) -> dict:
    text = re.sub(r"^```(?:json)?\s*|```$", "", (content or "").strip(), flags=re.M)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        try:
            data = json.loads(m.group()) if m else {}
        except json.JSONDecodeError:
            data = {}
    return data if isinstance(data, dict) else {}


def _rules(onto: dict) -> list[tuple[str, dict]]:
    rm = onto.get("rights_model") if isinstance(onto.get("rights_model"), dict) else {}
    return [(k, r) for k in RULE_KINDS for r in rm.get(k) or [] if isinstance(r, dict)]


def _sentence_entry(sentence: str, text: str) -> dict | None:
    """The modal sentence of `text` the item quotes ({start, end, sentence, kind(s)})."""
    for s in modal_sentences(text):
        if _norm(s["sentence"]) == _norm(sentence):
            return s
    i = text.find(sentence)
    return {"start": i, "end": i + len(sentence), "sentence": sentence, "kind": None, "kinds": []} if i >= 0 else None


def is_covered(item: dict, onto: dict, text: str, located: dict) -> bool:
    """A rule of the item's list rests on its sentence (sources located on a copy)."""
    entry = _sentence_entry(item.get("sentence", ""), text)
    if entry is None:
        return False
    probe = copy.deepcopy(onto)
    attach_provenance(probe, text, **located)
    return covered(entry, _rules(probe))


def party_names(onto: dict, gazetteer) -> set[str]:
    names = {c.get("name") for c in onto.get("classes") or []
             if isinstance(c, dict) and c.get("type") == "Party" and c.get("name")}
    return names | {e.name for e in gazetteer.entries.values() if e.core_type == "Party"}


def used_only_as_verb(word: str, text: str) -> bool:
    """The text has `word` after a modal or 'to' ('shall monitor') and never after a
    determiner ('the report'): a verb, not the name of a thing."""
    w = re.escape(word)
    verb = re.search(rf"\b(?:shall|may|must|should|will|to)\s+(?:not\s+)?(?:\w+ly\s+)?{w}\b", text, re.I)
    noun = re.search(rf"\b(?:{_DETERMINERS})\s+(?:[\w-]+\s+)?{w}\b", text, re.I)
    return bool(verb) and not noun


def code_decline(term: str, text: str = "") -> tuple[str, str] | None:
    """(reason code, reason) for a term that cannot be a class, decided without the LLM."""
    words = term.split() if " " in term.strip() else split_identifier(term)
    if words and all(w.lower() in _MODAL_WORDS for w in words):    # before dates: 'may' is no month
        return "not_an_entity", "a modal verb"
    verdict, why = class_disposition(term)
    if verdict == DROP and why in DISPOSITION_CODE:
        return DISPOSITION_CODE[why], why.replace("_", " ")
    if len(words) > MAX_TERM_WORDS:
        return "not_an_entity", "a sentence, not a term"
    # 'monitor' in 'shall monitor'; 'report' can also be 'the report': the LLM decides those
    if len(words) == 1 and term.islower() and used_only_as_verb(term, text):
        return "not_an_entity", "a verb: the text uses it only as an action"
    return None


def not_revised(to_add: list[dict], previous: list[dict] | None, why: str) -> list[dict]:
    """Resolution of a chunk that is not revised: the earlier outcomes, and
    `not_revised` for the items nobody was asked about."""
    done = {r.get("id") for r in previous or [] if isinstance(r, dict)}
    out = list(previous or [])
    for raw in to_add or []:
        if not isinstance(raw, dict) or raw.get("kind") not in ("rule", "concept"):
            continue
        item = {**raw, "id": raw.get("id") or to_add_id(raw["kind"], raw.get("term") or raw.get("sentence", ""))}
        if item["id"] not in done:
            done.add(item["id"])
            out.append(_entry(item, "not_revised", "normalizer", reason=why))
    return out


def _entry(item: dict, outcome: str, actor: str, *, attempts: int = 0, **extra) -> dict:
    what = {"term": item.get("term")} if item.get("kind") == "concept" else {
        "sentence": item.get("sentence") or "", "list": item.get("list")}
    return {"id": item.get("id") or to_add_id(item.get("kind", "concept"), item.get("term") or item.get("sentence", "")),
            "kind": item.get("kind"), **what, "outcome": outcome, "actor": actor,
            "attempts": attempts, **{k: v for k, v in extra.items() if v not in (None, "")}}


# ------------------------------------------------------------------- checks
def check_rule_answer(item: dict, answer: dict, onto: dict, text: str,  # noqa: PLR0911
                      names: set[str]) -> tuple[str, dict | str]:
    """('add', rule) | ('decline', (code, reason, covered_by)) | ('refuse', why)."""
    kind, sentence = item.get("list"), item.get("sentence", "")
    if answer.get("decision") == "add_rule":
        rule = answer.get("rule") if isinstance(answer.get("rule"), dict) else None
        if not rule or not rule.get("party") or not (rule.get("action_label") or rule.get("action")):
            return "refuse", "add_rule needs a rule with party and action"
        rule = {**rule, "evidence": sentence, "provision": PROVISION_OF_SECTION.get(section_of(text), "article"),
                "constraints": [c for c in rule.get("constraints") or [] if isinstance(c, dict)]}
        issues = [i for i in sentence_rule_issues(kind, rule, sentence, text, None)
                  if i["code"] in REFUSING_ISSUES]
        # an asset the sentence does not name is dropped, not a reason to lose the rule
        unnamed_asset = [i for i in issues if i["code"] == "entity_not_in_quote" and i["detail"].startswith("asset ")]
        issues = [i for i in issues if i not in unnamed_asset]
        if issues:
            return "refuse", "; ".join(f"{i['code']}: {i['detail']}" for i in issues)
        if unnamed_asset:
            return "add", ({**rule, "asset": ""}, f"asset {rule.get('asset')} not named in the sentence: cleared")
        return "add", (rule, "")
    if answer.get("decision") == "not_a_rule":
        code, reason = answer.get("reason_code"), str(answer.get("reason") or "")
        if code not in RULE_DECLINE_CODES:
            return "refuse", "not_a_rule needs a reason_code"
        if code == "already_covered":
            label = str(answer.get("covered_by") or "")
            if not any(k == kind and label and label == (r.get("action_label") or r.get("action"))
                       for k, r in _rules(onto)):
                return "refuse", f"already_covered: no rule '{label}' in {kind}"
            return "decline", (code, reason, label)
        actor = named_actor(sentence, names)
        if actor:
            return "refuse", f"the sentence names who acts ({actor}): it states a rule of {kind}"
        return "decline", (code, reason, None)
    return "refuse", "decision must be add_rule or not_a_rule"


def check_concept_answer(item: dict, answer: dict, onto: dict,  # noqa: PLR0911
                         sentence: str) -> tuple[str, dict | str]:
    if answer.get("decision") == "add_class":
        cls = answer.get("class") or answer.get("cls")
        if not isinstance(cls, dict) or not cls.get("name"):
            return "refuse", "add_class needs a class with a name"
        if not name_in_quote(cls["name"], sentence or item.get("term")):
            return "refuse", f"class {cls['name']} is not named in its sentence"
        return "add", {**cls, "evidence": sentence}
    if answer.get("decision") == "not_a_concept":
        code, reason = answer.get("reason_code"), str(answer.get("reason") or "")
        if code not in CONCEPT_DECLINE_CODES:
            return "refuse", "not_a_concept needs a reason_code"
        if code == "already_modelled":
            name = str(answer.get("covered_by") or "")
            if name not in {c.get("name") for c in onto.get("classes") or [] if isinstance(c, dict)}:
                return "refuse", f"already_modelled: no class '{name}'"
            return "decline", (code, reason, name)
        return "decline", (code, reason, None)
    return "refuse", "decision must be add_class or not_a_concept"


# --------------------------------------------------------------------- main
class _Resolver:
    """The context of one chunk: the ontology answers are added to, its text, the
    LLM settings. One method per item kind; each returns the item's resolution."""

    def __init__(self, onto: dict, text: str, config: dict, *, llm_backend: dict, model: str,  # noqa: PLR0913
                 temperature: float, vocabulary_path: str | None, structured_output: bool,
                 num_ctx: int | None, located: dict, seed: int | None = None):
        self.onto, self.text, self.config, self.located = onto, text, config, located
        self.llm = (llm_backend, model, temperature, structured_output, num_ctx)
        self.seed = seed
        self.vocabulary_path = vocabulary_path
        self.vocab = load_vocabulary(vocabulary_path)
        self.gazetteer = load_gazetteer(None, vocabulary_path)
        self.names = party_names(onto, self.gazetteer)
        self.defined = {c.get("name") for c in onto.get("classes") or [] if isinstance(c, dict)}
        self.enabled = config.get("enabled", True)
        self.max_attempts = int(config.get("max_attempts", 2))
        self.events: list[dict] = []

    def _ask(self, prefix: str, schema, attempt: int, **values) -> dict:
        backend, model, temperature, structured, num_ctx = self.llm
        system = render_prompt(self.config[f"{prefix}_system_prompt"], self.vocabulary_path)
        user = render_prompt(self.config[f"{prefix}_user_prompt_template"], self.vocabulary_path, **values)
        warm = temperature if attempt == 0 else min(temperature + 0.3 * attempt, 0.9)   # as the revision
        response = llm_chat(backend, model, system, user, warm, schema_model=schema if structured else None,
                            json_mode=True, seed=self.seed, num_ctx=num_ctx,
                            max_tokens=int(self.config.get("num_predict", 1024)))
        return _load(response.content)

    def _answer(self, prefix: str, schema, check, hint: str = "", **values) -> tuple[tuple, int]:
        """Ask until an answer passes `check` or the attempts run out: (verdict, attempts).
        A refusal is sent back with its reason and `hint`."""
        feedback, verdict, attempts = "", ("refuse", "no answer"), 0
        while attempts < self.max_attempts:
            verdict = check(self._ask(prefix, schema, attempts, feedback=feedback, **values))
            attempts += 1
            if verdict[0] != "refuse":
                break
            feedback = f"Your previous answer was not accepted: {verdict[1]}. {hint}Answer again."
        return verdict, attempts

    def _not_added(self, item: dict, verdict: tuple, attempts: int) -> dict:
        """Resolution of a declined or refused answer, with its event."""
        target = f"to_add[{item['id']}]"
        if verdict[0] == "decline":
            code, reason, by = verdict[1]
            self.events.append(change("missing_item_declined", f"{item['id']} {code}: {reason}"[:300],
                                      actor="llm_reviser", target=target))
            return _entry(item, "declined", "llm_reviser", attempts=attempts, reason_code=code, reason=reason,
                          covered_by=by)
        self.events.append(change("missing_item_open", f"{item['id']}: {verdict[1]}"[:300], target=target))
        return _entry(item, "open", "normalizer", attempts=attempts, reason=verdict[1])

    def rule(self, item: dict) -> dict:
        if is_covered(item, self.onto, self.text, self.located):
            return _entry(item, "added", "llm_reviser", by="revision")
        if not self.enabled:
            return _entry(item, "open", "normalizer", reason="per-item revision disabled")
        rules = json.dumps([{"list": k, "action_label": r.get("action_label"), "party": r.get("party"),
                             "asset": r.get("asset")} for k, r in _rules(self.onto)], ensure_ascii=False)
        actor = named_actor(item["sentence"], self.names)
        hint = "" if actor else ("This sentence names nobody who acts: if nobody acts, answer not_a_rule with "
                                 "reason_code no_addressee. ")
        verdict, attempts = self._answer(
            "rule", build_missing_rule_model(self.vocabulary_path),
            lambda answer: check_rule_answer(item, answer, self.onto, self.text, self.names), hint=hint,
            text=self.text, sentence=item["sentence"], list=item["list"],
            classes=", ".join(sorted(n for n in self.defined if n)), rules=rules)
        if verdict[0] == "refuse" and not actor:
            # nobody named acts and every proposed rule was refused: the code declines
            reason = f"the sentence names nobody who acts; refused rule: {verdict[1]}"[:300]
            self.events.append(change("missing_item_declined", f"{item['id']} no_addressee: {reason}",
                                      target=f"to_add[{item['id']}]"))
            return _entry(item, "declined", "normalizer", attempts=attempts, reason_code="no_addressee",
                          reason=reason)
        if verdict[0] != "add":
            return self._not_added(item, verdict, attempts)
        (rule, note), kind = verdict[1], item["list"]
        if any(k == kind and _key(r) == _key(rule) for k, r in _rules(self.onto)):
            self.events.append(change("missing_item_declined", f"{item['id']} already_covered (same rule)",
                                      target=rule_target(kind, rule)))
            return _entry(item, "declined", "normalizer", attempts=attempts, reason_code="already_covered",
                          covered_by=rule.get("action_label"), reason="the same rule is already in the list")
        self.onto.setdefault("rights_model", {}).setdefault(kind, []).append(rule)
        self.events.append(change("missing_item_added", item["id"], actor="llm_reviser",
                                  target=rule_target(kind, rule), after=rule))
        self.events += define_rule_entities(self.onto, rule, self.vocab, self.gazetteer, self.defined,
                                            why="of a rule added for a missing sentence")
        return _entry(item, "added", "llm_reviser", attempts=attempts,
                      added=rule.get("action_label") or rule.get("action"), rule_kind=kind, reason=note)

    def concept(self, item: dict) -> dict:
        term = str(item.get("term") or "")
        # before the coverage check: 'shall' is no concept even if a class name contains it
        decided = code_decline(term, self.text)
        if decided:
            self.events.append(change("missing_item_declined", f"{item['id']} {decided[0]}: {decided[1]}",
                                      target=f"to_add[{item['id']}]"))
            return _entry(item, "declined", "normalizer", reason_code=decided[0], reason=decided[1])
        if _is_modelled(term, self.onto):
            return _entry(item, "added", "llm_reviser", by="revision")
        if not self.enabled:
            return _entry(item, "open", "normalizer", reason="per-item revision disabled")
        sentence = item.get("evidence") or _sentence_with(term, self.text)
        verdict, attempts = self._answer(
            "concept", build_missing_concept_model(self.vocabulary_path),
            lambda answer: check_concept_answer(item, answer, self.onto, sentence),
            text=self.text, term=term, sentence=sentence, classes=", ".join(sorted(n for n in self.defined if n)))
        if verdict[0] != "add":
            return self._not_added(item, verdict, attempts)
        cls = verdict[1]
        if cls["name"] not in self.defined:
            self.onto.setdefault("classes", []).append(cls)
            self.defined.add(cls["name"])
        self.events.append(change("missing_item_added", item["id"], actor="llm_reviser",
                                  target=class_target(cls["name"]), after=cls))
        return _entry(item, "added", "llm_reviser", attempts=attempts, added=cls["name"])


def resolve_missing_items(  # noqa: PLR0913
    onto: dict, text: str, to_add: list[dict], config: dict | None, *, previous: list[dict] | None = None,
    llm_backend: dict, model: str, temperature: float, vocabulary_path: str | None = None,
    structured_output: bool = True, num_ctx: int | None = None, located: dict | None = None,
    seed: int | None = None,
) -> tuple[list[dict], list[dict]]:
    """Give every to_add item an outcome; add (in place) what the answers add.
    `previous`: the resolution of the earlier rounds (its declined items are kept and
    not asked again). Returns (to_add_resolution, change events)."""
    config = config or {}
    earlier = {r["id"]: r for r in previous or [] if isinstance(r, dict) and r.get("outcome") == "declined"}
    if not isinstance(onto, dict):
        return list(earlier.values()), []
    resolver = _Resolver(onto, text, config, llm_backend=llm_backend, model=model, temperature=temperature,
                         vocabulary_path=vocabulary_path, structured_output=structured_output,
                         num_ctx=num_ctx, located=located or {}, seed=seed)
    items = [i for i in to_add or [] if isinstance(i, dict) and i.get("kind") in ("rule", "concept")]
    resolution, seen = [], set()
    for raw in items[: int(config.get("max_items", 12))]:
        item = {**raw, "id": raw.get("id") or to_add_id(raw["kind"], raw.get("term") or raw.get("sentence", ""))}
        if item["id"] in seen:
            continue
        seen.add(item["id"])
        if item["id"] in earlier:                 # answered in an earlier round
            resolution.append(earlier.pop(item["id"]))
        else:
            resolution.append(resolver.rule(item) if item["kind"] == "rule" else resolver.concept(item))
    # declines of earlier rounds whose item is no longer asked stay on record
    return resolution + list(earlier.values()), resolver.events


def finalize_resolution(resolution: list[dict], onto: dict, text: str, located: dict | None = None
                        ) -> tuple[list[dict], list[dict]]:
    """After normalisation and repair: an item reported as added must still be there
    (a rule on its sentence, the class among the classes); otherwise it is open."""
    out, events = [], []
    classes = {c.get("name") for c in (onto or {}).get("classes") or [] if isinstance(c, dict)}
    for res in resolution:
        present = True
        if res.get("outcome") == "added":
            present = (is_covered(res, onto, text, located or {}) if res.get("kind") == "rule"
                       else res.get("added") in classes or _is_modelled(res.get("term") or "", onto))
        if present:
            out.append(res)
            continue
        reason = "added, then removed by the cleanup or not on its sentence"
        out.append({**res, "outcome": "open", "actor": "normalizer", "reason": reason})
        events.append(change("missing_item_open", f"{res['id']}: {reason}", target=f"to_add[{res['id']}]"))
    return out, events
