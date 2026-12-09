"""P2 input: merge the non-fit logs of several runs into one *case* per act + quote.

Several runs (agent, pipeline, the agent with ``report_nonfit``, the gold build) log the
same provision many times. A case is one provision of one act: records whose normalised
quotes are equal, or where one quote contains the other, become one case that keeps every
detector, run, category vote, model explanation (``why``) and suggested term.

Each case is then checked against the official act text (``<source_dir>/<CELEX>.txt``):
- ``verified``: the quote is a substring of the official text (normalised);
- ``position``: preamble (recitals), enacting terms or annex;
- ``excluded``: why the case does not go to clustering ("" = it does). Recitals,
  boilerplate, annex lists without a normative verb and provisions the agent itself called
  non-normative are left out: in P1 these were most of the false alarms. Acts without an
  official text in ``source_dir`` are left out too, so only the tuning acts can enter
  (held-out and locked acts have no text there).
"""
from __future__ import annotations

import collections
import glob
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from .detectors import CUES, PREAMBLE_END
from .record import CATEGORIES, NonFitRecord, norm

# Detectors whose `why` is a fixed template; only the model's own explanations are kept as text.
TEMPLATE_DETECTORS = {"text_cue", "condition_cue", "action_other", "amends_relation", "legal_patterns"}
CATEGORY_ORDER = ("amendment", "validity", "sanction", "exception", "nested_condition", "other")

_BOILERPLATE = re.compile(
    r"binding in its entirety|directly applicable in all member states|"
    r"\b(?:decision|directive) is addressed to\b|^done at brussels|^for the (?:council|commission)\b",
    re.IGNORECASE)
_DEONTIC = re.compile(r"\b(?:shall|may|must|is prohibited|are prohibited)\b", re.IGNORECASE)
_AGENT_NON_NORMATIVE = re.compile(
    r"not a normative|non-normative|boilerplate|informational|\brecital\b|non-binding|"
    r"interpretive note|contact (?:list|details|addresses)|addressee", re.IGNORECASE)
_MONTHS = re.compile(r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b")
_ANNEX_HEADING =re.compile(r"^\s*ANNEX(?:\s+[IVXLC0-9]+)?\s*$", re.MULTILINE)


@dataclass
class Case:
    case_id: str
    CELEX: str
    quote: str
    category: str
    article: str = ""
    category_votes: dict = field(default_factory=dict)
    detectors: list[str] = field(default_factory=list)
    runs: list[str] = field(default_factory=list)
    whys: list[str] = field(default_factory=list)          # model / gold explanations, not detector templates
    texts: list[str] = field(default_factory=list)         # the model's own wording (condition text, action label)
    suggested_terms: list[str] = field(default_factory=list)
    linked_rule_ids: list[str] = field(default_factory=list)
    linked_rules: list[str] = field(default_factory=list)   # "<run>|<rule id>", so the rule can be looked up
    chunk_ids: list[str] = field(default_factory=list)      # "<run>|<chunk id>"
    record_ids: list[str] = field(default_factory=list)
    cue: str = ""
    verified: bool = False
    position: str = "unknown"                              # preamble | enacting | annex | unknown
    excluded: str = ""
    nested: bool = False                                   # tagged: nested conditions wait on Jernej's decision

    @property
    def n_records(self) -> int:
        return len(self.record_ids)


def case_id(celex: str, quote: str) -> str:
    return hashlib.sha1(f"{celex}|{norm(quote)}".encode("utf-8")).hexdigest()[:10]


def read_records(paths: Iterable[str | Path]) -> list[NonFitRecord]:
    """Records from JSONL files or glob patterns; unknown keys are dropped, bad categories skipped."""
    fields = set(NonFitRecord.__dataclass_fields__)
    out = []
    for p in paths:
        for f in sorted(glob.glob(str(p))) or ([str(p)] if Path(p).is_file() else []):
            for line in Path(f).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                d = {k: v for k, v in json.loads(line).items() if k in fields}
                if d.get("category") not in CATEGORIES:
                    continue
                out.append(NonFitRecord(**d))
    return out


def cue_phrase(category: str, quote: str) -> str:
    """The drafting formula that put the quote in its category ("by way of derogation"), or ""."""
    from .detectors import _CUE_RX
    for rx in _CUE_RX.get(category, []):
        m = rx.search(quote or "")
        if m:
            cue = re.sub(r"\d+", "#", m.group(0).lower()).strip()
            return _MONTHS.sub("<month>", cue)
    return "nested" if category == "nested_condition" else ""


def _primary_category(votes: collections.Counter, model_votes: collections.Counter) -> str:
    pool = model_votes or votes
    best = max(pool.values())
    tied = [c for c, n in pool.items() if n == best]
    return min(tied, key=CATEGORY_ORDER.index)


def merge(records: list[NonFitRecord]) -> list[Case]:
    """One case per act + normalised quote; a quote contained in a longer one of the same act joins it."""
    by_key: dict[tuple[str, str], list[NonFitRecord]] = collections.defaultdict(list)
    for r in records:
        if r.quote and r.anchored:
            by_key[(r.CELEX, norm(r.quote))].append(r)
    # containment: attach shorter quotes (>= 30 chars) to the longest quote that contains them
    keys = sorted(by_key, key=lambda k: -len(k[1]))
    target: dict[tuple[str, str], tuple[str, str]] = {}
    for i, k in enumerate(keys):
        for longer in keys[:i]:
            if longer[0] == k[0] and len(k[1]) >= 30 and k[1] in longer[1]:
                target[k] = target.get(longer, longer)
                break
    groups: dict[tuple[str, str], list[NonFitRecord]] = collections.defaultdict(list)
    for k, recs in by_key.items():
        groups[target.get(k, k)].extend(recs)

    cases = []
    for (celex, _), recs in groups.items():
        quote = max((r.quote for r in recs), key=len)
        votes = collections.Counter(r.category for r in recs)
        model_votes = collections.Counter(r.category for r in recs if r.detector not in TEMPLATE_DETECTORS)
        cat = _primary_category(votes, model_votes)
        uniq = lambda xs: list(dict.fromkeys(x for x in xs if x))  # noqa: E731
        article = next((r.article for r in recs if r.detector.startswith("gold") and r.article), "") or \
            next((r.article for r in recs if r.article), "")
        cases.append(Case(
            case_id=case_id(celex, quote), CELEX=celex, quote=quote, category=cat, article=article,
            category_votes=dict(votes), detectors=sorted({r.detector for r in recs}),
            runs=sorted({r.run for r in recs}),
            whys=uniq(r.why for r in recs if r.detector not in TEMPLATE_DETECTORS),
            texts=uniq(r.text for r in recs),
            suggested_terms=uniq(r.suggested_term for r in recs if r.suggested_term not in ("", "new")),
            linked_rule_ids=uniq(i for r in recs for i in r.linked_rule_ids),
            linked_rules=uniq(f"{r.run}|{i}" for r in recs for i in r.linked_rule_ids),
            chunk_ids=uniq(f"{r.run}|{r.chunk_id}" for r in recs if r.chunk_id),
            record_ids=uniq(r.id for r in recs),
            cue=cue_phrase(cat, quote), nested=(cat == "nested_condition" or "nested_condition" in votes),
        ))
    return sorted(cases, key=lambda c: (c.CELEX, c.quote))


class ActTexts:
    """Official act texts, normalised, with the preamble end and the first annex heading."""

    def __init__(self, source_dir: str | Path):
        self.dir = Path(source_dir)
        self._cache: dict[str, dict | None] = {}

    def get(self, celex: str) -> dict | None:
        if celex not in self._cache:
            p = self.dir / f"{celex}.txt"
            if not p.exists():
                self._cache[celex] = None
            else:
                raw = p.read_text(encoding="utf-8")
                m = PREAMBLE_END.search(raw)
                a = _ANNEX_HEADING.search(raw, m.end() if m else 0)
                self._cache[celex] = {
                    "norm": norm(raw),
                    "preamble_end": len(norm(raw[: m.end()])) if m else 0,
                    "annex_start": len(norm(raw[: a.start()])) if a else None,
                }
        return self._cache[celex]

    def contains(self, celex: str, quote: str) -> bool:
        t = self.get(celex)
        q = norm(quote)
        return bool(t and q and q in t["norm"])


def classify(cases: list[Case], texts: ActTexts) -> list[Case]:
    """Set verified, position and excluded on each case (in place); returns the cases."""
    for c in cases:
        t = texts.get(c.CELEX)
        if t is None:
            c.excluded = "no official text for this act (only tuning acts enter)"
            continue
        q = norm(c.quote)
        pos = t["norm"].find(q) if q else -1
        c.verified = pos >= 0
        if pos >= 0:
            if pos < t["preamble_end"]:
                c.position = "preamble"
            elif t["annex_start"] is not None and pos >= t["annex_start"]:
                c.position = "annex"
            else:
                c.position = "enacting"
        if not c.verified:
            c.excluded = "quote not found in the official text"
        elif c.position == "preamble":
            c.excluded = "recital (preamble, not binding)"
        elif _BOILERPLATE.search(c.quote) and c.category != "validity":
            c.excluded = "boilerplate (binding force, addressees, signature)"
        elif c.position == "annex" and not _DEONTIC.search(c.quote) and c.category in ("other", "nested_condition"):
            c.excluded = "annex list or table without a normative verb"
        elif c.category == "other" and c.whys and set(c.detectors) <= {"report_nonfit"} and all(_AGENT_NON_NORMATIVE.search(w) for w in c.whys):
            c.excluded = "the agent itself called it non-normative"
    return cases


def build_cases(log_paths: Iterable[str | Path], source_dir: str | Path) -> list[Case]:
    return classify(merge(read_records(log_paths)), ActTexts(source_dir))


def write_cases(cases: list[Case], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(c), ensure_ascii=False) + "\n" for c in cases),
                    encoding="utf-8", newline="\n")


def read_cases(path: str | Path) -> list[Case]:
    return [Case(**json.loads(line)) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
