"""L2: act-level validity dates and amending instructions from cached Cellar metadata -> eo: facts.

Input per act
  facts_<CELEX>.json   cached Cellar answer (runs/2026-11-24_t6-cdm, puller cellar_facts.py): direct properties,
                       incoming links and one owl:Axiom per annotated link or date ("axioms")
Outputs
  l2_cellar.ttl        eo:ValidityStatement and eo:Amendment nodes, each with eo:source "cellar", eo:status "accepted",
                       the Cellar property (rdfs:seeAlso), the date type or operation as Cellar gives it, and a note
                       that Cellar describes the act as of the day it was retrieved, not as enacted
  nonfit_l2.jsonl      T16-format records for Cellar facts no approved eo: term can hold (no new terms are minted)
  comparison.csv       every L2 fact against the matching L1 gold fact: agree / disagree / only Cellar / only gold

Only approved terms (eo_extension.ttl, DECISIONS 2026-11-28) are used. L1 is never read for writing: the L2 graph only
adds new nodes, plus `owl:NamedIndividual` typing of act IRIs (check_no_overwrite enforces it).

Usage (from the project folder):
  uv run python -m eurlex_ontology_generation.ontology_build.cellar --facts-dir DIR --l1-dir DIR --out DIR \
      [--match-labels CSV] [--gold-dir DIR] [--retrieved 2026-11-24] [--no-reasoner] CELEX ...
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
from pathlib import Path

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import DCTERMS, OWL, RDF, RDFS, XSD

from ..nonfit.record import NonFitRecord, is_anchored, norm, sentences, write_jsonl
from ..utils.rdf_export import DEFAULT_BASE_IRI, namespaces
from .schema import CELEX, FD375, bind_prefixes

RUN_NAME = "gold-ontology"
CDM = Namespace("http://publications.europa.eu/ontology/cdm#")
FD335 = Namespace("http://publications.europa.eu/resource/authority/fd_335/")
OPEN_END = "9999-12-31"
P_EIF = "cdm:resource_legal_date_entry-into-force"
P_END = "cdm:resource_legal_date_end-of-validity"
P_AMENDS = "cdm:resource_legal_amends_resource_legal"
P_REPEALS = "cdm:resource_legal_repeals_resource_legal"
# Newer Cellar axioms (cdm §2.1): one per amending instruction, with the modifying location; operation from the property.
P_DOES = {"cdm:resource_legal_does_insertion_of_resource_legal": "J",
          "cdm:resource_legal_does_replacement_of_resource_legal": "R",
          "cdm:resource_legal_does_deletion_of_resource_legal": "DEL"}
DATE_KIND = {"EV": "entryIntoForce", "MA": "application"}     # fd_335 type_of_date -> approved eo:ValidityKind
OPERATIONS = {"J", "R", "A", "DEL", "M"}
# Cellar facts that no approved term holds: (category, why, suggested existing term).
NO_TERM = {
    "cdm:resource_legal_implicitly_repeals_resource_legal": (
        "amendment", "Cellar records an implicit repeal: no amending instruction in the text, so eo:Amendment "
        "('one amending instruction') does not hold it.", "eo:Amendment"),
    "cdm:resource_legal_derogates_resource_legal": (
        "exception", "Act-to-act derogation; eo:derogatesFrom has domain odrl:Rule, so an act cannot carry it.",
        "eo:derogatesFrom"),
    "cdm:resource_legal_completes_resource_legal": (
        "other", "The act completes (supplements) another act; no approved term for 'completes'.", ""),
    "cdm:resource_legal_date_deadline": (
        "validity", "Intermediate deadline set by the act; eo:ValidityKind has no deadline value.", ""),
    "cdm:directive_date_transposition": (
        "validity", "Transposition deadline of a directive; eo:ValidityKind has no transposition value.", ""),
}
# Not logged at all (Jernej 2026-12-03): Cellar's in-force flag is a status it computes from the dates on the
# retrieval day, not a fact of the act, so it is noise in the non-fit queue.
SKIPPED = {"cdm:resource_legal_in-force"}
_CODE = re.compile(r"\{([^|}]+)\|([^}]*)\}")
_MONTHS = ("January February March April May June July August September October November December").split()


# ------------------------------------------------------------------------------------------------ parsing
def decode(s: str) -> str:
    """'{V|http://.../V} {ART|http://.../ART} 6' -> '{V} {ART} 6'."""
    return _CODE.sub(lambda m: "{" + m.group(1) + "}", s or "").strip()


def code_iri(s: str) -> tuple[str, str]:
    """'{MA|http://.../fd_335/MA}' -> ('MA', 'http://.../fd_335/MA'); a bare code -> (code, '')."""
    m = _CODE.search(s or "")
    return (m.group(1), m.group(2)) if m else ((s or "").strip(), "")


def iso(s: str) -> str:
    s = (s or "").strip().replace("/", "-")
    return s if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s) else ""


def article_of(comment: str) -> str:
    m = re.search(r"\{ART\}\s+(\S+)", decode(comment))
    return f"Art. {m.group(1)}" if m else ""


def location_key(loc: str) -> tuple[str, str]:
    """Top-level unit of an amended location, for matching Cellar with gold: ('Art', '22'), ('Annex', 'III'),
    ('Act', '') for the whole act, ('', '') when unreadable. Reads old Cellar style ('{AR} 22 {PA} 3a L1',
    '{AR} 3.4'), new style ('ART:18.A ALN:2', 'ANX:III') and gold wording ('Art. 4(1a)-(1c)', 'Annex I point I.H')."""
    s = decode(loc)
    if not s or s.lower() == "whole act":
        return ("Act", "")
    m = re.match(r"\{AR\}\s+(\d+[a-z]?)", s)
    if m:
        return ("Art", m.group(1))
    m = re.match(r"ART:(\d+)(?:\.([A-Z]))?", s)
    if m:
        return ("Art", m.group(1) + (m.group(2) or "").lower())
    m = re.match(r"\{AN\}\s+([IVXLC]+|\d+)", s) or re.match(r"ANX:([IVXLC]+|\d+)", s)
    if m:
        return ("Annex", m.group(1))
    m = re.match(r"Art(?:icle|\.)\s*(\d+[a-z]?)", s)
    if m:
        return ("Art", m.group(1))
    m = re.match(r"Annex\s+([IVXLC]+|\d+)", s)
    if m:
        return ("Annex", m.group(1))
    return ("", "")


def readable_location(loc: str) -> str:
    """Cellar location in the wording the gold uses: '{AR} 22 {PA} 3a L1' -> 'Art. 22(3a) first subparagraph'."""
    s = decode(loc)
    if not s:
        return ""
    if ":" in s and "{" not in s:                               # new style
        out = []
        for part in s.split(" AND ")[0].split():
            k, _, v = part.partition(":")
            if k == "ART":
                n, _, letter = v.partition(".")
                out.append(f"Art. {n}{letter.lower()}")
            elif k == "ANX":
                out.append(f"Annex {v}")
            elif k == "PAR":
                out.append(f"({v})")
            elif k == "PNT":
                out.append(f"point ({v})")
            elif k == "ALN":
                out.append(f"subparagraph {v}")
            else:
                out.append(part)
        return " ".join(out)
    out, ordinal = "", {"L1": "first subparagraph", "L2": "second subparagraph", "L3": "third subparagraph"}
    toks = s.split()
    i = 0
    while i < len(toks):
        t = toks[i]
        nxt = toks[i + 1] if i + 1 < len(toks) and not toks[i + 1].startswith("{") else ""
        if t == "{AR}":
            n, _, para = nxt.partition(".")
            out += f"Art. {n}" + (f"({para})" if para else "")
            i += 2 if nxt else 1
            continue
        if t == "{AN}":
            out += f"Annex {nxt}"
            i += 2 if nxt else 1
            continue
        if t == "{PA}":
            out += f"({nxt})"
            i += 2 if nxt else 1
            continue
        if t == "{PO}":
            out += nxt if nxt.startswith("(") else f" point {nxt}"
            i += 2 if nxt else 1
            continue
        if t == "{PTA}":
            out += f" point {nxt}"
            i += 2 if nxt else 1
            continue
        if t == "{ALN}":
            out += " subparagraphs"
        elif t in ordinal:
            out += " " + ordinal[t]
        elif t.startswith("BI."):
            out += f" indent {t[3:]}"
        elif t == "{TXT}":
            pass
        else:
            out += " " + t
        i += 1
    return out.strip()


def date_words(d: str) -> str:
    """'2016-11-27' -> '27 November 2016' (the way acts write dates)."""
    y, m, day = (int(x) for x in d.split("-"))
    return f"{day} {_MONTHS[m - 1]} {y}"


# --------------------------------------------------------------------------------------------- extraction
def extract(facts: dict) -> tuple[list[dict], list[dict]]:
    """Cellar facts of one act -> (mapped facts, facts without an approved term). Outgoing facts only: links that
    other acts hold on this one (amended by, repealed by, corrected by) are those acts' instructions."""
    celex = facts["celex"]
    mapped, unmapped = [], []
    axioms = [a for a in facts.get("axioms", []) if a.get("src") == celex]
    eif_axiom_dates = set()
    for a in axioms:
        prop, ann = a["prop"], a.get("ann", {})
        comment = "; ".join(decode(c) for c in ann.get("ann:comment_on_date", []))
        if prop == P_EIF:
            eif_axiom_dates.add(a["tgt"])
            codes = [code_iri(t) for t in ann.get("ann:type_of_date", [])] or [("", "")]
            for code, code_uri in codes:
                rec = {"celex": celex, "prop": prop, "date": iso(a["tgt"]), "date_type": code,
                       "date_type_iri": code_uri, "comment": comment, "article": article_of(comment)}
                if code in DATE_KIND:
                    mapped.append({**rec, "fact": "validity", "kind": DATE_KIND[code]})
                else:
                    unmapped.append({**rec, "category": "validity", "suggested": "eo:entryIntoForce" if code.startswith("PE") else "",
                                     "why": f"Date of type {code or 'unknown'} (fd_335"
                                            f"{': takes effect, e.g. on notification' if code.startswith('PE') else ''}); "
                                            "eo:ValidityKind has entry into force, application and end of validity only."})
        elif prop == P_END:
            d = iso(a["tgt"])
            if d and d != OPEN_END:
                mapped.append({"celex": celex, "prop": prop, "date": d, "date_type": "", "date_type_iri": "",
                               "comment": comment, "article": "", "fact": "validity", "kind": "endOfValidity"})
        elif prop in (P_AMENDS, P_REPEALS) or prop in P_DOES:
            op = (P_DOES.get(prop) or ("A" if prop == P_REPEALS else
                                       code_iri((ann.get("ann:role2") or [""])[0])[0]))
            locs = ann.get("ann:reference_to_modified_location") or [""]
            for loc in locs:
                mapped.append({"celex": celex, "prop": prop, "fact": "amendment", "target": a["tgt"], "op": op,
                               "raw_location": decode(loc),
                               "location": readable_location(loc) if loc else "whole act",
                               "key": location_key(loc) if loc else ("Act", ""),
                               "modifying": "; ".join(decode(x) for x in ann.get("ann:reference_to_modifying_location", [])),
                               "date": iso((ann.get("ann:start_of_validity") or [""])[0]),
                               "end": iso((ann.get("ann:end_of_validity") or [""])[0])})
        elif prop in NO_TERM:
            cat, why, sug = NO_TERM[prop]
            extra = [f"{k.split(':')[1]}={'; '.join(decode(x) for x in v)}" for k, v in ann.items()
                     if k not in ("ann:type_of_link_target", "ann:language_list", "ann:build_info")]
            unmapped.append({"celex": celex, "prop": prop, "value": a["tgt"], "date": iso(a["tgt"]),
                             "comment": "; ".join(extra), "article": article_of(comment),
                             "category": cat, "why": why, "suggested": sug})
    # Direct values that no axiom describes: an entry-into-force date without a date type. In-force flags
    # (SKIPPED) are left out.
    for d in facts.get("direct", []):
        if d["p"] == P_EIF and d["o"] not in eif_axiom_dates:
            unmapped.append({"celex": celex, "prop": P_EIF, "date": iso(d["o"]), "value": d["o"], "comment": "",
                             "article": "", "category": "validity", "suggested": "",
                             "why": "Entry-into-force value without a date type; kind unknown."})
    return _merge_amendments(mapped), unmapped


def _merge_amendments(facts: list[dict]) -> list[dict]:
    """One eo:Amendment per (amended act, top-level unit, operation). The newer does_* axioms repeat what the
    amends axioms say, with the modifying location added: fold them into the matching amends fact."""
    out, seen = [], {}
    order = sorted(facts, key=lambda f: f["fact"] != "amendment" or f["prop"] in P_DOES)  # amends/repeals first
    for f in order:
        if f["fact"] != "amendment":
            out.append(f)
            continue
        k = (f["target"], f["key"], f["op"])
        if f["prop"] in P_DOES and k in seen:
            prev = seen[k]
            mods = [x for x in (prev.get("modifying") or "").split("; ") + [f["modifying"]] if x]
            prev["modifying"] = "; ".join(dict.fromkeys(mods))
            prev.setdefault("also", []).append(f["prop"])
            prev["date"] = prev["date"] or f["date"]
            continue
        if k in seen and f["raw_location"] == seen[k]["raw_location"]:
            continue
        seen.setdefault(k, f)
        out.append(f)
    return out


# ----------------------------------------------------------------------------------------------- building
class CellarBuilder:
    def __init__(self, base_iri: str = DEFAULT_BASE_IRI, retrieved: str = "2026-11-24"):
        self.ns = namespaces(base_iri)
        self.eo, self.pol = self.ns["eo"], self.ns["pol"]
        self.retrieved = retrieved
        self.graph = bind_prefixes(Graph(), base_iri)
        self.graph.bind("cdm", CDM)
        self.graph.bind("fd335", FD335)
        for p in (DCTERMS.type, DCTERMS.source):        # standard annotation properties, declared for HermiT
            self.graph.add((p, RDF.type, OWL.AnnotationProperty))
        self.facts: dict[str, list[dict]] = {}
        self.nonfit: list[NonFitRecord] = []
        self.stats: dict[str, dict] = {}

    def _prov(self, node: URIRef, f: dict, work: str) -> None:
        g, eo = self.graph, self.eo
        g.add((node, eo.source, Literal("cellar")))
        g.add((node, eo.status, Literal("accepted")))
        g.add((node, RDFS.seeAlso, CDM[f["prop"].split(":", 1)[1]]))
        if work:
            g.add((node, DCTERMS.source, URIRef(work)))
        g.add((node, RDFS.comment, Literal(
            f"Cellar metadata retrieved {self.retrieved}: describes the act as of that day, not as enacted.")))

    def add_act(self, facts: dict, act_text: str = "") -> dict:
        g, eo = self.graph, self.eo
        celex, work = facts["celex"], facts.get("work", "")
        act = CELEX[celex]
        mapped, unmapped = extract(facts)
        n = {"entryIntoForce": 0, "application": 0, "endOfValidity": 0}
        n_am = 0
        for f in mapped:
            if f["fact"] == "validity":
                n[f["kind"]] += 1
                node = self.pol[f"fact/cellar/{celex}/{f['kind']}-{n[f['kind']]}"]
                g.add((node, RDF.type, eo.ValidityStatement))
                g.add((node, eo.validityKind, eo[f["kind"]]))
                g.add((node, eo.validityOf, act))
                g.add((node, eo.onDate, Literal(f["date"], datatype=XSD.date)))
                if f["date_type_iri"]:
                    g.add((node, DCTERMS.type, URIRef(f["date_type_iri"])))
                if f["comment"]:
                    g.add((node, RDFS.comment, Literal(f"Cellar comment_on_date: {f['comment']}")))
            else:
                if f["op"] not in OPERATIONS:
                    self._nonfit(celex, "amendment", f"Amendment of {f['target']} with operation {f['op']!r}, not in "
                                 "the fd_375 values the builder accepts.", f, act_text)
                    continue
                n_am += 1
                node = self.pol[f"fact/cellar/{celex}/amendment-{n_am}"]
                g.add((node, RDF.type, eo.Amendment))
                g.add((node, eo.amendingAct, act))
                g.add((node, eo.amendedAct, CELEX[f["target"]]))
                g.add((CELEX[f["target"]], RDF.type, OWL.NamedIndividual))
                g.add((node, eo.amendedLocation, Literal(f["location"])))
                g.add((node, eo.amendmentOperation, FD375[f["op"]]))
                if f["date"]:
                    g.add((node, eo.onDate, Literal(f["date"], datatype=XSD.date)))
                g.add((node, RDFS.comment, Literal(
                    f"Cellar location: {f['raw_location'] or 'none (whole act)'}"
                    + (f"; modifying location: {f['modifying']}" if f.get("modifying") else ""))))
            f["node"] = str(node)
            self._prov(node, f, work)
        g.add((act, RDF.type, OWL.NamedIndividual))
        for u in unmapped:
            self._nonfit(celex, u["category"], u["why"], u, act_text)
        self.facts[celex] = mapped
        st = {"validity": sum(n.values()), **{f"validity_{k}": v for k, v in n.items()}, "amendment": n_am,
              "nonfit": len(unmapped)}
        self.stats[celex] = st
        return st

    def _nonfit(self, celex: str, category: str, why: str, f: dict, act_text: str) -> None:
        value = f.get("value") or f.get("date") or f.get("target", "")
        text = f"{f['prop']} = {value}" + (f" ({f['comment']})" if f.get("comment") else "")
        quote = ""
        if f.get("date") and act_text:    # anchor on the one sentence that writes the date; none if several do
            n = norm(date_words(f["date"]))
            hits = [s for _, s in sentences(act_text) if n in norm(s)]
            quote = hits[0] if len(hits) == 1 else ""
        self.nonfit.append(NonFitRecord(run=RUN_NAME, CELEX=celex, chunk_id="", category=category,
                                        detector="cellar-l2:no-term", quote=quote,
                                        anchored=is_anchored(quote, act_text) if quote else False,
                                        article=f.get("article", ""), why=why, text=text,
                                        suggested_term=f.get("suggested", "")))


def check_no_overwrite(l1: Graph, l2: Graph) -> list[tuple]:
    """Triples of L2 whose subject L1 already describes, other than act IRIs typed owl:NamedIndividual. Must be []."""
    l1_subjects = set(l1.subjects())
    return [(s, p, o) for s, p, o in l2 if s in l1_subjects
            and not (p == RDF.type and o == OWL.NamedIndividual and str(s).startswith(str(CELEX)))]


# ---------------------------------------------------------------------------------------------- comparison
def gold_facts(l1: Graph, base_iri: str = DEFAULT_BASE_IRI) -> list[dict]:
    eo = namespaces(base_iri)["eo"]
    out = []
    for node in l1.subjects(RDF.type, eo.ValidityStatement):
        d = l1.value(node, eo.onDate)
        out.append({"fact": "validity", "celex": str(l1.value(node, eo.validityOf)).rsplit("/", 1)[1],
                    "kind": str(l1.value(node, eo.validityKind)).rsplit("#", 1)[1], "date": str(d) if d else "",
                    "expression": str(l1.value(node, eo.dateExpression) or ""), "gold_id": str(l1.value(node, eo.goldId)),
                    "node": str(node)})
    for node in l1.subjects(RDF.type, eo.Amendment):
        loc = str(l1.value(node, eo.amendedLocation) or "")
        out.append({"fact": "amendment", "celex": str(l1.value(node, eo.amendingAct)).rsplit("/", 1)[1],
                    "target": str(l1.value(node, eo.amendedAct)).rsplit("/", 1)[1],
                    "op": str(l1.value(node, eo.amendmentOperation)).rsplit("/", 1)[1], "location": loc,
                    "key": location_key(loc), "gold_id": str(l1.value(node, eo.goldId)), "node": str(node)})
    return sorted(out, key=lambda f: f["gold_id"])


def compare(cellar: dict[str, list[dict]], gold: list[dict]) -> list[dict]:
    """Every Cellar fact against the gold facts of the same act, and every gold fact Cellar has no fact for.
    Validity: same act and kind; dates equal = agree, gold without a date (wording only) = agree, Cellar adds the
    date; dates differ = disagree. Amendment: same amended act and top-level unit (article / annex / whole act);
    same operation = agree, else disagree."""
    rows, used = [], set()
    for celex, facts in cellar.items():
        g_act = [g for g in gold if g["celex"] == celex]
        for f in facts:
            if f["fact"] == "validity":
                hits = [g for g in g_act if g["fact"] == "validity" and g["kind"] == f["kind"]]
                what, cval = f["kind"], f["date"]
            else:
                hits = [g for g in g_act if g["fact"] == "amendment" and g["target"] == f["target"] and g["key"] == f["key"]]
                what, cval = f"{f['target']} {f['location']}", f"{f['op']}" + (f" from {f['date']}" if f["date"] else "")
            if not hits:
                rows.append({"CELEX": celex, "fact": f["fact"], "what": what, "cellar": cval, "gold_id": "", "gold": "",
                             "status": "only Cellar", "cellar_node": f["node"]})
            for g in hits:
                used.add(g["node"])
                if f["fact"] == "validity":
                    gval = g["date"] or g["expression"]
                    status = ("agree" if g["date"] == f["date"] else "disagree") if g["date"] else "agree, Cellar adds the date"
                else:
                    gval = f"{g['op']} {g['location']}"
                    status = "agree" if g["op"] == f["op"] else "disagree"
                rows.append({"CELEX": celex, "fact": f["fact"], "what": what, "cellar": cval, "gold_id": g["gold_id"],
                             "gold": gval, "status": status, "cellar_node": f["node"]})
    for g in gold:
        if g["node"] not in used and g["celex"] in cellar:
            what = g["kind"] if g["fact"] == "validity" else f"{g['target']} {g['location']}"
            gval = (g["date"] or g["expression"]) if g["fact"] == "validity" else g["op"]
            rows.append({"CELEX": g["celex"], "fact": g["fact"], "what": what, "cellar": "", "gold_id": g["gold_id"],
                         "gold": gval, "status": "only gold", "cellar_node": ""})
    return sorted(rows, key=lambda r: (r["CELEX"], r["fact"], r["what"], r["gold_id"]))


def a_rows(match_labels: Path, comparison: list[dict], nonfit: list[NonFitRecord]) -> list[dict]:
    """The gold rows T6 labelled A (the whole row follows from metadata): what L2 holds for each."""
    by_gold = {}
    for r in comparison:
        if r["gold_id"]:
            by_gold.setdefault(r["gold_id"], []).append(r)
    out = []
    with open(match_labels, encoding="utf-8", newline="") as fh:
        for lab in csv.DictReader(fh):
            if lab["fill"] != "A":
                continue
            hits = by_gold.get(lab["gold_id"], [])
            celex = lab["gold_id"].rsplit("-", 1)[0]
            nf = [n.text for n in nonfit if n.CELEX == celex]
            out.append({"gold_id": lab["gold_id"], "t6_fact": lab["cellar_fact"],
                        "l2_status": "; ".join(sorted({h["status"] for h in hits})) or "no L1 fact to compare",
                        "l2": "; ".join(f"{h['what']}: {h['cellar']}" for h in hits),
                        "cellar_nonfit_same_act": " | ".join(nf)})
    return out


# ---------------------------------------------------------------------------------------------------- CLI
def _write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        if not rows:
            return
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    from .schema import validate

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("celex", nargs="+")
    ap.add_argument("--facts-dir", required=True, help="folder with facts_<CELEX>.json (cached Cellar answers)")
    ap.add_argument("--l1-dir", required=True, help="L1 build folder (l0_schema.ttl, l1_gold.ttl); read only")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gold-dir", default=None, help="gold folder; its source/<CELEX>.txt anchors non-fit quotes")
    ap.add_argument("--match-labels", default=None, help="T6 match_labels.csv (A/B/C per hard gold row)")
    ap.add_argument("--retrieved", default=None, help="day the Cellar facts were pulled (default: file date)")
    ap.add_argument("--no-reasoner", action="store_true")
    a = ap.parse_args()
    out, facts_dir, l1_dir = Path(a.out), Path(a.facts_dir), Path(a.l1_dir)
    out.mkdir(parents=True, exist_ok=True)
    first = facts_dir / f"facts_{a.celex[0]}.json"
    retrieved = a.retrieved or dt.date.fromtimestamp(first.stat().st_mtime).isoformat()
    b = CellarBuilder(retrieved=retrieved)
    for celex in a.celex:
        facts = json.loads((facts_dir / f"facts_{celex}.json").read_text(encoding="utf-8"))
        src = Path(a.gold_dir) / "source" / f"{celex}.txt" if a.gold_dir else None
        b.add_act(facts, src.read_text(encoding="utf-8") if src and src.exists() else "")
    l0 = Graph().parse(l1_dir / "l0_schema.ttl")
    l1 = Graph().parse(l1_dir / "l1_gold.ttl")
    clash = check_no_overwrite(l1, b.graph)
    if clash:
        raise SystemExit(f"L2 would add {len(clash)} triples to L1 subjects, e.g. {clash[:3]}")
    b.graph.serialize(out / "l2_cellar.ttl", format="turtle")
    write_jsonl(b.nonfit, out / "nonfit_l2.jsonl")
    comp = compare(b.facts, gold_facts(l1))
    _write_csv(comp, out / "comparison.csv")
    arows = a_rows(Path(a.match_labels), comp, b.nonfit) if a.match_labels else []
    if arows:
        _write_csv(arows, out / "a_rows.csv")
    report = {"retrieved": retrieved, "stats": b.stats, "nonfit": len(b.nonfit),
              "nonfit_by_category": {c: sum(n.category == c for n in b.nonfit) for c in sorted({n.category for n in b.nonfit})},
              "comparison": {s: sum(r["status"] == s for r in comp) for s in sorted({r["status"] for r in comp})},
              "a_rows": {s: sum(r["l2_status"] == s for r in arows) for s in sorted({r["l2_status"] for r in arows})},
              "validation": {}}
    for name, parts in (("l0_l1", [l0, l1]), ("l0_l1_l2", [l0, l1, b.graph])):
        g = Graph()
        for p in parts:
            g += p
        v = validate(g, reasoner=not a.no_reasoner)
        report["validation"][name] = {"triples": len(g), "violations": v["violations"],
                                      "project": v["project_shapes"], "extension": v["extension_shapes"],
                                      "hermit": v.get("hermit")}
    (out / "report_l2.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("retrieved", "nonfit", "nonfit_by_category", "comparison", "a_rows")}
                     | {"violations": {k: v["violations"] for k, v in report["validation"].items()},
                        "hermit": {k: (v["hermit"] or {}).get("consistent") for k, v in report["validation"].items()}},
                     indent=1))


if __name__ == "__main__":
    main()
