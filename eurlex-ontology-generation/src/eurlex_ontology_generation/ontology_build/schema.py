"""L0: the project TBox plus the approved eo: extension terms, and validation against both shape sets."""
from __future__ import annotations

from pathlib import Path

from rdflib import Graph, Namespace
from rdflib.namespace import DCTERMS, OWL, RDFS, SKOS, XSD

from ..utils.rdf_export import DEFAULT_BASE_IRI, ODRL, build_tbox, namespaces
from ..utils.rdf_validate import reasoner_check, validate_graph
from ..utils.vocabulary import RESOURCES_DIR, load_vocabulary

EXTENSION_PATH = RESOURCES_DIR / "eo_extension.ttl"
EXTENSION_SHAPES_PATH = RESOURCES_DIR / "shapes_eo_extension.ttl"
CELEX = Namespace("http://publications.europa.eu/resource/celex/")
FD375 = Namespace("http://publications.europa.eu/resource/authority/fd_375/")
QUDT_UNIT = Namespace("http://qudt.org/vocab/unit/")


def _turtle(path: Path, base_iri: str) -> str:
    """Read a Turtle file written for the default base IRI and move its eo: terms to `base_iri`."""
    text = Path(path).read_text(encoding="utf-8")
    default_eo, wanted_eo = str(namespaces(DEFAULT_BASE_IRI)["eo"]), str(namespaces(base_iri)["eo"])
    return text.replace(default_eo, wanted_eo) if wanted_eo != default_eo else text


def bind_prefixes(g: Graph, base_iri: str = DEFAULT_BASE_IRI) -> Graph:
    for prefix, ns in namespaces(base_iri).items():
        g.bind(prefix, ns)
    for prefix, ns in (("odrl", ODRL), ("owl", OWL), ("skos", SKOS), ("dct", DCTERMS), ("rdfs", RDFS),
                       ("xsd", XSD), ("celex", CELEX), ("fd375", FD375), ("unit", QUDT_UNIT)):
        g.bind(prefix, ns)
    return g


def schema_graph(base_iri: str = DEFAULT_BASE_IRI, vocabulary_path: str | None = None,
                 extension_path: str | Path | None = None) -> Graph:
    """Exporter TBox (core classes, upper ontology, actions, left operands) + the eo: extension (L0)."""
    g = bind_prefixes(Graph(), base_iri)
    build_tbox(g, namespaces(base_iri), load_vocabulary(vocabulary_path))
    g.parse(data=_turtle(Path(extension_path or EXTENSION_PATH), base_iri), format="turtle")
    return g


def validate(data: Graph, base_iri: str = DEFAULT_BASE_IRI, reasoner: bool = True) -> dict:
    """Project shapes + extension shapes (SHACL) and, optionally, HermiT. Violations are summed over both."""
    _, _, project = validate_graph(data, base_iri=base_iri)
    _, _, extension = validate_graph(data, shapes_path=str(EXTENSION_SHAPES_PATH), base_iri=base_iri)
    out = {
        "violations": project["results_by_severity"].get("Violation", 0)
        + extension["results_by_severity"].get("Violation", 0),
        "project_shapes": project,
        "extension_shapes": extension,
    }
    if reasoner:
        out["hermit"] = reasoner_check(data)
    return out
