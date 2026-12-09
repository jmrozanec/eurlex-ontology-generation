"""Which standard terms exist: the gate refuses a card that uses an ODRL, LegalRuleML, CDM or eo: name
that is not in these lists (P1's agent suggested odrl:repeal and odrl:exception, which are not ODRL 2.2 terms).

Sources:
- ODRL 2.2: rdflib's ``ODRL2`` namespace (generated from the W3C ODRL 2.2 vocabulary), offline.
- LegalRuleML: names read verbatim in the OASIS LegalRuleML Core Specification v1.0 (OS), sections 3.2,
  3.4 and the examples in 6.1/6.2, plus the names the T5 study read (results/research/legalruleml-2026-11-24.md).
  The list is partial: a real LegalRuleML name missing here makes the gate fail with "not in the checked list",
  which a human can overrule; it never lets an invented name through.
- CDM: the property list the T6 study read from the CDM ontology (``cdm_props.csv``), when its path is given;
  otherwise CDM names are not checked.
- eo: the exporter TBox plus eo_extension.ttl (``ontology_build.schema.schema_graph``).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from rdflib import Graph, URIRef

ODRL_NS = "http://www.w3.org/ns/odrl/2/"
LRML_NS = ("http://docs.oasis-open.org/legalruleml/ns/v1.0/metamodel#", "http://docs.oasis-open.org/legalruleml/ns/v1.0/")
CDM_NS = "http://publications.europa.eu/ontology/cdm#"
EO_NS = "https://w3id.org/eurlex-odrl/ontology#"

LRML_TERMS = frozenset("""
Agent Alternatives Association Authority AuxiliaryParty Bearer Comment Compliance ConstitutiveStatement Context
DefeasibleStrength Defeater FactualStatement Figure Jurisdiction LegalRuleML LegalSource LegalSources Obligation
Override OverrideStatement Paraphrase PenaltyStatement Permission Prohibition PrescriptiveStatement Reparation
ReparationStatement Statements Strength StrictStrength SuborderList
over under hasQualification hasStrength hasStatement key keyref sameAs iri closure appliesSource toTarget
appliesAssociations appliesAssociation appliesPenalty toPrescriptiveStatement hasAlternative appliesAlternatives inScope
""".split())


def odrl_terms() -> frozenset[str]:
    from rdflib.namespace import ODRL2
    return frozenset(set(ODRL2.__annotations__) | {t for t in getattr(ODRL2, "_extras", []) if not t.startswith("#")})


@dataclass
class TermRegistry:
    odrl: frozenset = field(default_factory=odrl_terms)
    lrml: frozenset = LRML_TERMS
    cdm: frozenset | None = None          # None = no CDM list loaded
    eo: frozenset = frozenset()

    @classmethod
    def load(cls, schema: Graph, cdm_props_csv: str | Path | None = None) -> "TermRegistry":
        eo = {str(s)[len(EO_NS):] for s in schema.subjects() if isinstance(s, URIRef) and str(s).startswith(EO_NS)}
        eo |= {str(o)[len(EO_NS):] for o in schema.objects() if isinstance(o, URIRef) and str(o).startswith(EO_NS)}
        cdm = None                         # without the CDM list, CDM names are not checked (reported as such)
        cited = {str(o)[len(CDM_NS):] for o in schema.objects() if isinstance(o, URIRef) and str(o).startswith(CDM_NS)}
        if cdm_props_csv and Path(cdm_props_csv).exists():
            with open(cdm_props_csv, encoding="utf-8") as fh:
                cdm = frozenset({r["p"][len(CDM_NS):] for r in csv.DictReader(fh) if r.get("p", "").startswith(CDM_NS)} | cited)
        return cls(eo=frozenset(eo - {""}), cdm=cdm)

    def check(self, iri: str, declared_eo: set[str] = frozenset()) -> str | None:
        """None if the term is known (or not in a checked namespace); else the reason it fails."""
        if iri.startswith(ODRL_NS):
            name = iri[len(ODRL_NS):]
            return None if name in self.odrl else f"odrl:{name} is not an ODRL 2.2 term"
        for ns in LRML_NS:
            if iri.startswith(ns):
                name = iri[len(ns):]
                return None if name in self.lrml else f"LegalRuleML {name} is not in the checked LegalRuleML list"
        if iri.startswith(CDM_NS):
            name = iri[len(CDM_NS):]
            if self.cdm is None:
                return None
            return None if name in self.cdm else f"cdm:{name} is not in the CDM property list"
        if iri.startswith(EO_NS):
            name = iri[len(EO_NS):]
            return None if (name in self.eo or name in declared_eo) else f"eo:{name} is neither an existing eo: term nor declared by the card"
        return None
