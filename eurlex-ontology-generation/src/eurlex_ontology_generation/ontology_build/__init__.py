"""Layered ontology build (T17): L0 eo: schema, L1 gold rules, later Cellar facts, identity and model output.

Every statement carries eo:source (gold / cellar / gazetteer / pipeline / agent). Accepted statements and
candidates go to separate graphs, so the accepted ontology always loads alone. This package only calls the
exporter's TBox builder (utils/rdf_export.build_tbox); it does not change the merge or export nodes.
"""
