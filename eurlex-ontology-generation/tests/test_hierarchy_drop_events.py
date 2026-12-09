"""Class-hierarchy links (`broader`) dropped by the merge or the refinement leave change events."""
import json

import pandas as pd

from eurlex_ontology_generation.pipelines.ontology_refinement.nodes import (
    refine_ontology,
)
from eurlex_ontology_generation.utils.ontology_merge_common.assembly import (
    assemble_merged_ontology,
)


def _dropped(events: list[dict], code: str) -> list[tuple]:
    return sorted((e["detail"], e["target"], e.get("before")) for e in events if e["code"] == code)


def test_merge_drops_are_events():
    part = {"classes": [
        {"name": "Bag", "type": "Asset", "description": "a bag"},
        {"name": "PlasticBag", "type": "Asset", "description": "a plastic bag",
         "broader": ["Bag", "PlasticBags", "Wrapping"]},
    ]}
    rows = pd.DataFrame([{"chunk_id": "part_000", "CELEX": "part_000", "ontology": json.dumps(part)}])
    # PlasticBags was joined into PlasticBag (self-loop); Wrapping maps to no class
    cmap = {"class": {"Bag": "Bag", "PlasticBag": "PlasticBag", "PlasticBags": "PlasticBag"}}
    merged, prov = assemble_merged_ontology(rows, cmap, "global")
    assert {c["name"]: c.get("broader") for c in merged["classes"]}["PlasticBag"] == ["Bag"]
    assert prov["dropped"]["broader_self_or_undefined"] == 1          # Jernej's counter, unchanged
    assert _dropped(prov["events"], "broader_dropped") == [
        ("self", "classes[PlasticBag]", "PlasticBag"),
        ("unresolved", "classes[PlasticBag]", "Wrapping"),
    ]
    assert all(e["actor"] == "merger" and e["stage"] == "merge"
               for e in prov["events"] if e["code"] == "broader_dropped")


def _merged(classes):
    return {"ontology_name": "M", "description": "", "classes": classes, "relationships": [],
            "rights_model": {"permissions": [], "duties": [], "prohibitions": []},
            "legal_patterns": [], "example_instances": []}


def test_refinement_drops_are_events():
    classes = [
        {"name": "CarrierBag", "type": "Asset", "description": "a carrier bag"},
        {"name": "LightCarrierBag", "type": "Asset", "description": "a light carrier bag",
         "broader": ["CarrierBag"]},
        {"name": "Packaging", "type": "Asset", "description": "packaging", "broader": ["PackagingWaste"]},
        {"name": "PackagingWaste", "type": "Asset", "description": "packaging waste", "broader": ["Packaging"]},
        {"name": "BagManufacturer", "type": "Party", "description": "a producer of bags",
         "broader": ["CarrierBag", "Asset"]},                       # Asset: a bare ODRL term, removed
    ]
    refined, report = refine_ontology(_merged(classes))
    events = _dropped(report["events"], "hierarchy_link_dropped")
    assert events == [
        ("cycle", "classes[PackagingWaste]", "Packaging"),
        ("cycle", "classes[Packaging]", "PackagingWaste"),
        ("removed", "classes[BagManufacturer]", "Asset"),
        ("type_mismatch", "classes[BagManufacturer]", "CarrierBag"),
    ]
    # one event per counted drop
    counted = sum(n for k, n in report["changes"].items() if k.startswith("hierarchy_dropped_"))
    assert counted == len(events)
    by = {c["name"]: c for c in refined["classes"]}
    assert by["LightCarrierBag"]["broader"] == ["CarrierBag"]       # kept links: no event
