"""Data layer of the ontology viewer: finds the output files of a run, loads them and answers
the questions the pages ask (what an entity is, which rules use it, where it comes from, whether
it is confirmed). Pure Python, no Streamlit, never writes.

A run folder is either the project root (live layout: data/07_model_output/..., data/08_reporting/...)
or a flat snapshot such as data/09_baseline/<run>/ (every file at the top, CSV folders by name).

"Confirmed" follows the review layers (utils/review_layers.py): an element is confirmed when it is
in the core layer (approved by a re-review, promoted by a person, or used by a core rule); the
unreviewed layer and rejected elements are not confirmed. Pending links and pending curation
decisions are shown as notes: they do not change the layer.
"""
from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ..utils.review_layers import (
    CORE,
    CORE_STATUSES,
    RULE_KINDS,
    UNREVIEWED,
    chunk_verdict,
    combine_layers,
    layer_counts,
    layer_of,
    verdict_text,
)

RULE_KIND = {"permissions": "permission", "prohibitions": "prohibition", "duties": "duty"}
ENTITY_SECTIONS = {"classes": "class", "individuals": "individual"}

STATUS_LABEL = {
    "approved": "approved by review",
    "human_approved": "approved by a person",
    "referenced_by_core_rule": "used by a core rule",
    "unreviewed": "not reviewed / not approved",
    "rejected": "rejected by a person",
}

# Where each file lives: flat snapshot name first, then the live layout (conf/base).
FILES = {
    "refined": ["eurlex_odrl_ontology_refined.json", "data/07_model_output/eurlex_odrl_ontology_refined.json"],
    "unreviewed": ["eurlex_odrl_ontology_unreviewed.json",
                   "data/07_model_output/eurlex_odrl_ontology_unreviewed.json"],
    "refinement_report": ["ontology_refinement_report.json", "data/08_reporting/ontology_refinement_report.json"],
    "entity_candidates": ["entity_candidates.json", "data/08_reporting/entity_candidates.json"],
    "concept_links": ["concept_links.json", "data/05_model_input/concept_links.json"],
    "export_summary": ["ontology_export_summary.json", "data/08_reporting/ontology_export_summary.json"],
    "decisions": ["decisions.jsonl", "curation/decisions.jsonl", "data/05_model_input/curation/decisions.jsonl"],
    "batch_manifest": ["chunk_batch_manifest.csv", "data/03_primary/chunk_batch_manifest.csv"],
    "chunk_issues": ["chunk_issues.csv", "logs/chunk_issues.csv"],
}
DIRS = {
    "candidates": ["ontology_candidates", "data/04_feature/ontology_candidates"],
    "reviews": ["ontology_reviews", "data/04_feature/ontology_reviews"],
    "revisions": ["ontology_revisions", "data/04_feature/ontology_revisions"],
    "removed_items": ["removed_items", "data/08_reporting/removed_items"],
    "merge_coverage": ["merge_coverage", "data/08_reporting/merge_coverage"],
    "merge_provenance": ["ontology_merges_partition_provenance",
                         "data/05_model_input/ontology_merges_partition_provenance"],
}


@dataclass(frozen=True)
class RunPaths:
    """The files of one run that exist (None when missing)."""
    root: Path
    files: dict[str, Path | None]
    dirs: dict[str, Path | None]

    @classmethod
    def discover(cls, root: str | Path) -> RunPaths:
        root = Path(root)

        def first(options: list[str], want_dir: bool) -> Path | None:
            for rel in options:
                p = root / rel
                if (p.is_dir() if want_dir else p.is_file()):
                    return p
            return None

        return cls(root=root,
                   files={k: first(v, False) for k, v in FILES.items()},
                   dirs={k: first(v, True) for k, v in DIRS.items()})

    def parts(self, name: str) -> list[Path]:
        """part_*.csv files of a CSV folder (candidates, reviews, revisions, removed_items)."""
        d = self.dirs.get(name)
        return sorted(d.glob("part_*.csv")) if d else []

    def signature(self) -> tuple:
        """Paths and modification times of every input: changes when the pipeline writes."""
        paths = [p for p in self.files.values() if p]
        for d in self.dirs.values():
            if d:
                paths += sorted(d.glob("*.csv")) + sorted(d.glob("*.json"))
        return tuple((str(p), p.stat().st_mtime_ns) for p in paths)


@dataclass
class Confirmation:
    """Whether an element is confirmed, and why (for a person)."""
    confirmed: bool
    status: str
    layer: str
    reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return STATUS_LABEL.get(self.status, self.status or "unknown")


# ------------------------------------------------------------------ loading
def _json(path: Path | None, default: Any = None) -> Any:
    if not path:
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: Path | None) -> list[dict]:
    if not path:
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _dicts(value: Any) -> list[dict]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def read_parts(paths: list[Path], columns: list[str] | None = None) -> pd.DataFrame:
    """Concatenate part CSVs (only the columns that exist among `columns`)."""
    frames = []
    for p in paths:
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        if columns:
            df = df[[c for c in columns if c in df.columns]]
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns or [])


def latest_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    """The latest review round of each chunk (one row per chunk_id)."""
    if reviews.empty:
        return reviews
    rnd = pd.to_numeric(reviews.get("round", pd.Series(0, index=reviews.index)), errors="coerce").fillna(0)
    return (reviews.assign(_r=rnd).sort_values("_r", kind="stable")
            .drop_duplicates("chunk_id", keep="last").drop(columns="_r"))


def chunk_verdicts(reviews: pd.DataFrame) -> dict[str, dict]:
    """chunk_id -> verdict of its latest review (same shape as review_status.chunks items)."""
    out = {}
    for row in latest_reviews(reviews).to_dict("records"):
        approved = str(row.get("approved", "")).strip().lower() in ("true", "1", "yes")
        out[row["chunk_id"]] = {"chunk_id": row["chunk_id"], **chunk_verdict(row, approved)}
    return out


def load_run(root: str | Path) -> OntologyView:
    """Everything the viewer shows, from the files found under `root`."""
    paths = RunPaths.discover(root)
    core = _json(paths.files["refined"], {}) or {}
    unreviewed = _json(paths.files["unreviewed"], None)
    reviews = read_parts(paths.parts("reviews"),
                         ["batch_id", "chunk_id", "round", "CELEX", "text", "review", "status",
                          "automatic_checks", "approved"])
    revisions = read_parts(paths.parts("revisions"), ["chunk_id", "round", "CELEX", "text"])
    return OntologyView(
        paths=paths,
        ontology=combine_layers(core, unreviewed),
        report=_json(paths.files["refinement_report"], {}) or {},
        candidates=_json(paths.files["entity_candidates"], {}) or {},
        export_summary=_json(paths.files["export_summary"], {}) or {},
        decisions=_jsonl(paths.files["decisions"]),
        verdicts=chunk_verdicts(reviews),
        history=review_history(reviews),
        chunk_texts=_chunk_texts(reviews, revisions),
    )


def _chunk_texts(reviews: pd.DataFrame, revisions: pd.DataFrame | None = None) -> dict[str, dict]:
    """chunk_id -> {celex, text}: from the latest review, else from the latest revision."""
    out: dict[str, dict] = {}
    for table in (reviews, revisions if revisions is not None else pd.DataFrame()):
        if table.empty or "text" not in table.columns:
            continue
        for r in latest_reviews(table).to_dict("records"):
            if r["chunk_id"] not in out and r.get("text"):
                out[r["chunk_id"]] = {"celex": r.get("CELEX", ""), "text": r["text"]}
    return out


# ------------------------------------------------------------------ the view
def rule_label(rule: dict) -> str:
    """'European_Commission -manage-> EU_MacroFinancialAssistance'."""
    return f"{rule.get('party') or '?'} -{rule.get('action') or '?'}-> {rule.get('asset') or '?'}"


def relationship_key(rel: dict) -> str:
    return f"{rel.get('source')}|{rel.get('relation')}|{rel.get('target')}"


def source_chunks(element: dict) -> list[str]:
    """Chunk ids an element was extracted from (provenance, else review_status.chunks)."""
    seen: dict[str, None] = {}
    for p in _dicts(element.get("provenance")):
        if p.get("chunk_id"):
            seen[p["chunk_id"]] = None
    for c in _dicts((element.get("review_status") or {}).get("chunks")):
        if c.get("chunk_id"):
            seen[c["chunk_id"]] = None
    return list(seen)


def location(prov: dict) -> str:
    """'32016D2371, Article 1 par. 3' / '32016D2099, Recital 5' / section text."""
    where = prov.get("section") or ""
    if prov.get("article"):
        where = f"Article {prov['article']}" + (f" par. {prov['paragraph']}" if prov.get("paragraph") else "")
    elif prov.get("recital"):
        where = f"Recital {prov['recital']}"
    return ", ".join(x for x in (prov.get("celex"), where) if x)


def _loose_find(text: str, quote: str) -> tuple[int, int] | None:
    """Span of `quote` in `text`, exact or with any whitespace between the words."""
    i = text.find(quote)
    if i >= 0:
        return i, i + len(quote)
    words = quote.split()
    if not words:
        return None
    m = re.search(r"\s+".join(re.escape(w) for w in words), text)
    return (m.start(), m.end()) if m else None


def highlight(text: str, quotes: list, styles: dict[str, str] | None = None) -> tuple[str, list[str]]:
    """HTML of `text` (escaped) with each quote found in it marked, and the quotes that were not
    found (shown apart, so nothing is hidden).

    A quote is a string (plain <mark>) or (string, style); `styles` maps a style to its opening
    tag, e.g. {"no": "<mark style='background:#fbd9d3'>"}. Where quotes overlap, the style that
    comes later in `styles` wins (put the most important last)."""
    styles = {"": "<mark>", **(styles or {})}
    rank = {k: i + 1 for i, k in enumerate(styles)}
    level = [0] * len(text)
    missing = []
    for raw, style in dict.fromkeys((q, "") if isinstance(q, str) else tuple(q) for q in quotes):
        q = (raw or "").strip()
        if not q:
            continue
        span = _loose_find(text, q)
        if not span:
            missing.append(q)
            continue
        for i in range(*span):
            level[i] = max(level[i], rank.get(style, 1))
    by_rank = {v: styles[k] for k, v in rank.items()}
    out, pos = [], 0
    while pos < len(text):
        end = pos
        while end < len(text) and level[end] == level[pos]:
            end += 1
        piece = html.escape(text[pos:end])
        out.append(f"{by_rank[level[pos]]}{piece}</mark>" if level[pos] else piece)
        pos = end
    return "".join(out), list(dict.fromkeys(missing))


def chunk_header(text: str) -> str:
    """Section label from the chunk's first line ('§ Article 1(1)–(5)' -> 'Article 1(1)–(5)')."""
    first = (text or "").split("\n", 1)[0]
    return first[1:].strip() if first.startswith("§") else ""


def review_history(reviews: pd.DataFrame) -> dict[str, list[dict]]:
    """chunk_id -> the verdict of every review round, oldest first."""
    if reviews.empty:
        return {}
    out: dict[str, list[dict]] = {}
    rnd = pd.to_numeric(reviews.get("round", pd.Series(0, index=reviews.index)), errors="coerce").fillna(0)
    for row in reviews.assign(_r=rnd).sort_values("_r", kind="stable").to_dict("records"):
        approved = str(row.get("approved", "")).strip().lower() in ("true", "1", "yes")
        out.setdefault(row["chunk_id"], []).append({"chunk_id": row["chunk_id"], **chunk_verdict(row, approved)})
    return out


def link_urls(entity: dict) -> list[tuple[str, str, str]]:
    """(source, label, url) of the identifiers applied to an entity: Wikidata, EuroVoc, IRI."""
    out = []
    qid = entity.get("wikidata")
    if qid:
        out.append(("Wikidata", str(qid), f"https://www.wikidata.org/wiki/{qid}"))
    ev = entity.get("eurovoc") if isinstance(entity.get("eurovoc"), dict) else None
    if ev and ev.get("id"):
        out.append(("EuroVoc", f"{ev.get('label') or ev['id']} ({ev.get('relation', '?')})", ev["id"]))
    if entity.get("iri"):
        out.append(("IRI", str(entity["iri"]), str(entity["iri"])))
    return out


@dataclass
class OntologyView:
    paths: RunPaths
    ontology: dict
    report: dict = field(default_factory=dict)
    candidates: dict = field(default_factory=dict)
    export_summary: dict = field(default_factory=dict)
    decisions: list[dict] = field(default_factory=list)
    verdicts: dict[str, dict] = field(default_factory=dict)
    chunk_texts: dict[str, dict] = field(default_factory=dict)
    history: dict[str, list[dict]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.entities: dict[str, dict] = {}
        self.entity_kind: dict[str, str] = {}
        for section, kind in ENTITY_SECTIONS.items():
            for e in _dicts(self.ontology.get(section)):
                if e.get("name") and e["name"] not in self.entities:
                    self.entities[e["name"]] = e
                    self.entity_kind[e["name"]] = kind
        self.rules: dict[str, dict] = {}
        self.rule_kind: dict[str, str] = {}
        rm = self.ontology.get("rights_model") or {}
        for section in RULE_KINDS:
            for i, r in enumerate(_dicts(rm.get(section))):
                rid = r.get("id") or f"{RULE_KIND[section]}_{i}"
                self.rules[rid] = r
                self.rule_kind[rid] = RULE_KIND[section]
        self.relationships: list[dict] = _dicts(self.ontology.get("relationships"))
        self.upper = {u.get("name") if isinstance(u, dict) else u
                      for u in self.ontology.get("upper_ontology") or []}

    # ---------------------------------------------------------- state of the run
    @property
    def empty(self) -> bool:
        return not self.entities and not self.rules and not self.relationships

    def missing_files(self) -> list[str]:
        return [k for k, v in self.paths.files.items() if v is None] + \
               [k for k, v in self.paths.dirs.items() if v is None]

    def counts(self) -> dict:
        """layer_counts plus confirmed / not confirmed per element type."""
        out = {"layers": layer_counts(self.ontology), "confirmed": {}}
        groups = {"classes": [e for n, e in self.entities.items() if self.entity_kind[n] == "class"],
                  "individuals": [e for n, e in self.entities.items() if self.entity_kind[n] == "individual"],
                  "relationships": self.relationships,
                  **{RULE_KIND[k]: [r for rid, r in self.rules.items() if self.rule_kind[rid] == RULE_KIND[k]]
                     for k in RULE_KINDS}}
        for name, items in groups.items():
            yes = sum(1 for x in items if layer_of(x) == CORE)
            out["confirmed"][name] = {"confirmed": yes, "not_confirmed": len(items) - yes}
        return out

    def acts(self) -> list[str]:
        acts: dict[str, None] = {}
        for x in [*self.entities.values(), *self.rules.values()]:
            for c in x.get("sources") or []:
                acts[c] = None
        return sorted(acts)

    # ---------------------------------------------------------- lookups
    def entity(self, name: str) -> dict | None:
        return self.entities.get(name)

    def rule(self, rule_id: str) -> dict | None:
        return self.rules.get(rule_id)

    def rules_of_entity(self, name: str) -> list[tuple[str, str]]:
        """(rule_id, role) for each rule where the entity is party or asset."""
        out = []
        for rid, r in self.rules.items():
            for role in ("party", "asset"):
                if r.get(role) == name:
                    out.append((rid, role))
        return out

    def relations_of(self, name: str) -> dict[str, list[dict]]:
        """Edges touching an entity: `out` / `in` relationships and the hierarchy
        (`is_a` / `instance_of` / `broader` up, the entities below it down)."""
        out = [r for r in self.relationships if r.get("source") == name]
        inc = [r for r in self.relationships if r.get("target") == name]
        up = []
        e = self.entities.get(name) or {}
        for link in ("is_a", "instance_of", "broader"):
            vals = e.get(link)
            for v in (vals if isinstance(vals, list) else [vals]):
                if v:
                    up.append({"relation": link, "target": v,
                               "target_known": v in self.entities, "upper": v in self.upper})
        down = []
        for other, oe in self.entities.items():
            for link in ("is_a", "instance_of", "broader"):
                vals = oe.get(link)
                if name in (vals if isinstance(vals, list) else [vals]):
                    down.append({"relation": link, "source": other})
        return {"out": out, "in": inc, "up": up, "down": down}

    def examples_of(self, name: str) -> list[dict]:
        return [x for x in _dicts(self.ontology.get("example_instances")) if x.get("entity") == name]

    def patterns_of(self, name: str) -> list[dict]:
        return [p for p in _dicts(self.ontology.get("legal_patterns")) if name in (p.get("entities_involved") or [])]

    def elements_of_chunk(self, chunk_id: str) -> dict[str, list[str]]:
        """Names of the entities and ids of the rules extracted from a chunk."""
        return {"entities": [n for n, e in self.entities.items() if chunk_id in source_chunks(e)],
                "rules": [rid for rid, r in self.rules.items() if chunk_id in source_chunks(r)]}

    def chunk_quotes(self, chunk_id: str) -> list[dict]:
        """Every quote taken from a chunk: {what: entity|rule|constraint, ref, label, quote,
        confirmed}. Constraints are listed under their rule (ref = rule id)."""
        out = []

        def add(what: str, ref: str, label: str, element: dict, confirmed: bool) -> None:
            for p in _dicts(element.get("provenance")):
                if p.get("chunk_id") == chunk_id and (p.get("quote") or p.get("fragment")):
                    out.append({"what": what, "ref": ref, "label": label, "confirmed": confirmed,
                                "quote": p.get("quote") or p.get("fragment"), "location": location(p)})

        for name, e in self.entities.items():
            add("entity", name, name, e, self.confirmation(e, entity=name).confirmed)
        for rid, r in self.rules.items():
            conf = self.confirmation(r, rule_id=rid).confirmed
            add("rule", rid, f"{self.rule_kind[rid]}: {rule_label(r)}", r, conf)
            for c in _dicts(r.get("constraints")):
                add("constraint", rid, f"{c.get('left_operand')} {c.get('operator')} {c.get('right_operand')}",
                    c, conf)
        return out

    def chunk_ids(self) -> list[str]:
        """Chunks with a text in this run or quoted by an element, in act order."""
        ids = dict.fromkeys(self.chunk_texts)
        for x in [*self.entities.values(), *self.rules.values()]:
            ids.update(dict.fromkeys(source_chunks(x)))

        def order(cid: str) -> tuple:
            celex, _, n = cid.rpartition("_")
            return (celex, int(n)) if n.isdigit() else (cid, 0)
        return sorted(ids, key=order)

    def chunk_rows(self) -> list[dict]:
        """One row per chunk: act, section, latest review verdict, what was extracted from it."""
        rows = []
        for cid in self.chunk_ids():
            text = (self.chunk_texts.get(cid) or {}).get("text", "")
            verdict = self.verdicts.get(cid) or {}
            found = self.elements_of_chunk(cid)
            ents = [self.confirmation(self.entities[n], entity=n).confirmed for n in found["entities"]]
            rules = [self.confirmation(self.rules[r], rule_id=r).confirmed for r in found["rules"]]
            rows.append({"chunk_id": cid, "act": (self.chunk_texts.get(cid) or {}).get("celex")
                         or cid.rpartition("_")[0], "section": chunk_header(text),
                         "reviewed": bool(verdict), "approved": bool(verdict.get("approved")),
                         "round": verdict.get("round"), "blocking": ", ".join(verdict.get("blocking") or []),
                         "entities": len(ents), "entities_confirmed": sum(ents),
                         "rules": len(rules), "rules_confirmed": sum(rules), "has_text": bool(text)})
        return rows

    def possible_duplicates(self, name: str) -> list[str]:
        """Other members of the entity-candidate clusters that contain `name`."""
        out: list[str] = []
        for c in _dicts(self.candidates.get("candidates")):
            names = [m.get("name") for m in _dicts(c.get("members"))]
            if name in names:
                out += [n for n in names if n and n != name and n not in out]
        return out

    def decisions_about(self, *, entity: str | None = None, rule_id: str | None = None,
                        chunks: list[str] | None = None) -> list[dict]:
        """Curation decisions (any status) that name this entity, rule or one of its chunks."""
        out = []
        for d in self.decisions:
            if entity and (d.get("entity") == entity or d.get("into") == entity
                           or entity in (d.get("entities") or [])):
                out.append(d)
            elif rule_id and d.get("rule_id") == rule_id:
                out.append(d)
            elif chunks and d.get("chunk_id") in chunks:
                out.append(d)
        return out

    # ---------------------------------------------------------- confirmed or not
    def confirmation(self, element: dict, *, entity: str | None = None,
                     rule_id: str | None = None) -> Confirmation:
        """Confirmed or not, the reasons (from the review layers) and notes (pending links,
        pending decisions, possible duplicates)."""
        rs = element.get("review_status") if isinstance(element.get("review_status"), dict) else {}
        layer = layer_of(element)
        status = rs.get("status") or ("approved" if layer == CORE else "unreviewed")
        return Confirmation(confirmed=status in CORE_STATUSES and layer == CORE, status=status, layer=layer,
                            reasons=self._reasons(element, status, layer, entity),
                            notes=self._notes(element, entity, rule_id))

    def _reasons(self, element: dict, status: str, layer: str, entity: str | None) -> list[str]:
        """Why the element is (not) in the core, from its review status and chunk verdicts."""
        rs = element.get("review_status") if isinstance(element.get("review_status"), dict) else {}
        support = element.get("support") or {}
        chunks = source_chunks(element)
        reasons: list[str] = []
        if status == "approved":
            approved = [c for c in chunks if (self.verdicts.get(c) or {}).get("approved")]
            n = support.get("approved_chunks", len(approved))
            reasons.append(f"supported by {n} review-approved chunk(s)")
            if approved:
                reasons.append("approved chunks quoted here: " + ", ".join(approved))
        elif status == "human_approved":
            reasons.append("promoted to the core by an accepted curation decision")
        elif status == "referenced_by_core_rule":
            users = [rid for rid, role in self.rules_of_entity(entity or "")
                     if layer_of(self.rules[rid]) == CORE]
            reasons.append("no approved chunk; kept in the core because a core rule uses it"
                           + (f" ({', '.join(users)})" if users else ""))
        elif status == "rejected":
            reasons.append("kept out of the core by an accepted curation decision")
        if layer == UNREVIEWED and status != "rejected":
            verdicts = _dicts(rs.get("chunks")) or [self.verdicts[c] for c in chunks if c in self.verdicts]
            for v in verdicts:
                reasons.append(verdict_text(v) if not v.get("approved") else
                               f"{v.get('chunk_id')} (round {v.get('round')}): approved")
            if not verdicts:
                reasons.append(f"only from chunks that did not pass review "
                               f"(approved chunks: {support.get('approved_chunks', 0)} of {support.get('chunks', '?')})")
        return reasons

    def _notes(self, element: dict, entity: str | None, rule_id: str | None) -> list[str]:
        """What still waits for a person: pending links, pending decisions, possible duplicates."""
        notes: list[str] = []
        for target, link in (element.get("pending_links") or {}).items():
            if isinstance(link, dict):
                notes.append(f"{target} link '{link.get('label') or link.get('id')}' waits for confirmation "
                             f"({link.get('method', '?')}, confidence {link.get('confidence', '?')})")
        for d in self.decisions_about(entity=entity, rule_id=rule_id, chunks=source_chunks(element)):
            if d.get("status") not in ("accepted", "rejected"):
                notes.append(f"curation decision {d.get('id')} ({d.get('type')}) is {d.get('status')}")
        dups = self.possible_duplicates(entity) if entity else []
        if dups:
            notes.append("possible duplicate of " + ", ".join(dups) + " (waits for a person)")
        return notes

    # ---------------------------------------------------------- tables
    def entity_rows(self) -> list[dict]:
        rows = []
        for name, e in self.entities.items():
            conf = self.confirmation(e, entity=name)
            rows.append({"name": name, "kind": self.entity_kind[name], "type": e.get("type"),
                         "is_a": e.get("is_a") or e.get("instance_of"), "layer": conf.layer,
                         "status": conf.status, "confirmed": conf.confirmed,
                         "acts": ", ".join(e.get("sources") or []), "chunks": len(source_chunks(e)),
                         "rules": len(self.rules_of_entity(name)),
                         "wikidata": e.get("wikidata") or "", "eurovoc": (e.get("eurovoc") or {}).get("label", ""),
                         "pending": bool(conf.notes), "description": e.get("description") or ""})
        return rows

    def rule_rows(self) -> list[dict]:
        rows = []
        for rid, r in self.rules.items():
            conf = self.confirmation(r, rule_id=rid)
            rows.append({"id": rid, "kind": self.rule_kind[rid], "party": r.get("party"),
                         "action": r.get("action"), "asset": r.get("asset"),
                         "constraints": len(_dicts(r.get("constraints"))), "layer": conf.layer,
                         "status": conf.status, "confirmed": conf.confirmed,
                         "acts": ", ".join(r.get("sources") or []), "provision": r.get("provision") or ""})
        return rows

    def relationship_rows(self) -> list[dict]:
        return [{"source": r.get("source"), "relation": r.get("relation"), "target": r.get("target"),
                 "layer": layer_of(r), "confirmed": layer_of(r) == CORE,
                 "status": (r.get("review_status") or {}).get("status", ""),
                 "controlled": bool(r.get("relation_controlled")), "description": r.get("description") or ""}
                for r in self.relationships]
