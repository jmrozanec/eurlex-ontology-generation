"""Pydantic schema for chunk-level ontologies, built from the controlled vocabulary.

Passed to Ollama as `format=<JSON schema>` so the model can only emit the
allowed class types, upper classes, actions, constraint operands, operators and
relations (grammar-constrained decoding). The same model validates revisions.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Literal, get_args

from pydantic import BaseModel, Field, StringConstraints, create_model

from .vocabulary import OTHER_ACTION, Vocabulary, load_vocabulary

PROVISIONS = ("article", "recital", "annex", "other")
KINDS = ("class", "individual")

# Upper bounds that make the grammar-constrained output finite. Without them a small
# model can stay inside one string (or one list) until num_predict runs out.
Name = Annotated[str, StringConstraints(max_length=100)]    # identifiers, labels
Text = Annotated[str, StringConstraints(max_length=300)]    # descriptions
Quote = Annotated[str, StringConstraints(max_length=600)]   # sentence copied from the text
Unit = Annotated[str, StringConstraints(max_length=30)]


# Verbatim span the element rests on; code locates it in the chunk and turns it
# into a `source` with act offsets (utils/provenance.py). Capped like a description.
EVIDENCE_HELP = "The sentence of the fragment this comes from, copied verbatim."


def _lit(values) -> object:
    return Literal[tuple(values)]  # type: ignore[valid-type]


class ODRLAlignment(BaseModel):
    core_entities: list[Name] = Field(max_length=10)
    extensions: list[Name] = Field(max_length=40)


class LegalPattern(BaseModel):
    pattern_name: Name
    description: Text
    entities_involved: list[Name] = Field(max_length=20)


class ExampleInstance(BaseModel):
    entity: Name
    example_value: Text = Field(description="Short value copied from the text.")
    source_context: Quote = Field(description="The sentence the value comes from, copied from the text.")


EO_KINDS = ("entry_into_force", "application", "end_of_validity", "addition", "replacement", "repeal", "deletion",
            "amendment", "overrides", "defeater", "derogates_from", "without_prejudice_to", "territorial", "personal",
            "material", "temporal", "circumvention")


def _eo_statement_model(constructs: tuple[str, ...]) -> type[BaseModel]:
    return create_model(
        "EoStatement",
        construct=(_lit(constructs), Field(description="Which approved extension construct this is.")),
        kind=(_lit(EO_KINDS), Field(description="Kind within the construct (see the construct list).")),
        quote=(str, Field(description="The provision's words copied exactly from the current chunk (>= 6 words).")),
        applies_to=(str, Field("", description="'act', the action_label of a rule of this chunk, or the act named in the text.")),
        date=(str, Field("", description="YYYY-MM-DD when the text gives a calendar date, else ''.")),
        date_expression=(str, Field("", description="Words that fix the date when there is no calendar date.")),
        location=(str, Field("", description="Provision cited: amended location, derogated or protected provision.")),
    )


@lru_cache(maxsize=8)
def build_ontology_model(vocabulary_path: str | None = None, constructs: tuple[str, ...] = ()) -> type[BaseModel]:
    """Return the OntologyExtraction model for the given vocabulary file.

    ``constructs`` (T16 P4): approved extension constructs to add. Statement constructs add a top-level
    ``eo_statements`` list; ``constraint_logic`` and ``parties`` add optional rule fields. Empty = the schema
    the pipeline and agent A2 use, unchanged.
    The verbatim sentence a rule rests on is its ``evidence`` (located into ``source`` by utils/provenance.py);
    the earlier opt-in ``quote`` field (T19 lever 3.1a, never switched on) was retired in its favour.
    """
    vocab: Vocabulary = load_vocabulary(vocabulary_path)
    statement_constructs = tuple(c for c in constructs if c not in ("constraint_logic", "parties"))

    OntologyClass = create_model(
        "OntologyClass",
        name=(Name, Field(description="CamelCase or snake_case name, no spaces.")),
        type=(_lit(vocab.core_types), ...),
        is_a=(_lit(vocab.upper_names), Field(description="Upper-ontology parent.")),
        kind=(_lit(KINDS), Field(description="'individual' for one named thing (a country, an institution, a named fund); 'class' for a kind of thing.")),
        description=(Text, ...),
        evidence=(Quote, Field("", description=EVIDENCE_HELP)),
    )
    Relationship = create_model(
        "Relationship",
        source=(Name, ...),
        relation=(_lit(vocab.relation_names), ...),
        target=(Name, ...),
        description=(Text, ""),
    )
    Constraint = create_model(
        "Constraint",
        left_operand=(_lit(vocab.left_operand_names), ...),
        operator=(_lit(vocab.operators), ...),
        right_operand=(Name, Field(description="Value copied from the text; dates as YYYY-MM-DD.")),
        unit=(Unit, ""),
    )
    rule_fields = dict(
        action=(_lit([*vocab.action_names, OTHER_ACTION]), Field(description="Canonical verb.")),
        action_label=(Name, Field(description="The action as worded in the text, snake_case verb plus object.")),
        party=(Name, Field(description="Class or individual name of the party that holds the permission, prohibition or duty (ODRL assignee).")),
        assigner=(Name, Field("", description="Party that grants the permission or imposes the duty, if stated.")),
        asset=(Name, Field("", description="Class or individual name the action applies to.")),
        action_object=(str, Field("", description="What the action applies to, copied word for word from the text with all its qualifiers (e.g. 'vehicles registered before 1 January 2010 with a maximum mass above 3.5 tonnes'); asset stays the short class name.")),
        provision=(_lit(PROVISIONS), Field("article", description="Where the rule is stated. Recitals are not binding.")),
        constraints=(list[Constraint], Field(default_factory=list, max_length=6)),
        evidence=(Quote, Field("", description=EVIDENCE_HELP)),
    )
    if "constraint_logic" in constructs:
        rule_fields["constraint_logic"] = (Literal["and", "or", "xone"], Field(
            "and", description="How the constraints combine: and = all, or = any one, xone = exactly one."))
    if "parties" in constructs:
        rule_fields["parties"] = (list[str], Field(
            default_factory=list, description="All parties that hold this duty jointly, when there are several."))
    Rule = create_model("Rule", **rule_fields)
    RightsModel = create_model(
        "RightsModel",
        permissions=(list[Rule], Field(default_factory=list, max_length=20)),
        prohibitions=(list[Rule], Field(default_factory=list, max_length=20)),
        duties=(list[Rule], Field(default_factory=list, max_length=20)),
    )
    top = dict(
        ontology_name=(Name, ...),
        description=(Text, ...),
        odrl_alignment=(ODRLAlignment, ...),
        classes=(list[OntologyClass], Field(..., max_length=40)),
        relationships=(list[Relationship], Field(default_factory=list, max_length=30)),
        rights_model=(RightsModel, ...),
        legal_patterns=(list[LegalPattern], Field(default_factory=list, max_length=10)),
        example_instances=(list[ExampleInstance], Field(default_factory=list, max_length=10)),
    )
    if statement_constructs:
        top["eo_statements"] = (list[_eo_statement_model(statement_constructs)], Field(default_factory=list))
    return create_model("OntologyExtraction", **top)


def build_rules_model(vocabulary_path: str | None = None) -> type[BaseModel]:
    """Schema of the rules-only pass: just the rights model (permissions,
    prohibitions, duties), same Rule fields as the full extraction."""
    return build_ontology_model(vocabulary_path).model_fields["rights_model"].annotation


# Why a sentence or term the review flagged as missing is not added (the reviser
# answers one item at a time, pipelines/ontology_revision/missing_items.py).
RULE_DECLINE_CODES = ("already_covered", "no_addressee", "procedural_reference", "definition",
                      "formal_clause", "descriptive_statement")
CONCEPT_DECLINE_CODES = ("already_modelled", "provision_reference", "value_or_date", "not_an_entity",
                         "too_generic")


def _rule_and_class(vocabulary_path: str | None):
    model = build_ontology_model(vocabulary_path)
    rights = model.model_fields["rights_model"].annotation
    rule = get_args(rights.model_fields["duties"].annotation)[0]
    cls = get_args(model.model_fields["classes"].annotation)[0]
    return rule, cls


@lru_cache(maxsize=4)
def build_missing_rule_model(vocabulary_path: str | None = None) -> type[BaseModel]:
    """Answer for one sentence the ontology misses: the rule it states, or why none."""
    rule, _ = _rule_and_class(vocabulary_path)
    return create_model(
        "MissingRuleAnswer",
        decision=(Literal["add_rule", "not_a_rule"], ...),
        rule=(rule | None, Field(None, description="The rule the sentence states (add_rule).")),
        reason_code=(Literal[(*RULE_DECLINE_CODES, "none")], Field("none", description="Why no rule (not_a_rule).")),
        covered_by=(Name, Field("", description="action_label of the existing rule (already_covered).")),
        reason=(Text, ""),
    )


@lru_cache(maxsize=4)
def build_missing_concept_model(vocabulary_path: str | None = None) -> type[BaseModel]:
    """Answer for one term the ontology misses: the class to add, or why none."""
    _, cls = _rule_and_class(vocabulary_path)
    return create_model(
        "MissingConceptAnswer",
        decision=(Literal["add_class", "not_a_concept"], ...),
        cls=(cls | None, Field(None, alias="class", description="The class or individual to add (add_class).")),
        reason_code=(Literal[(*CONCEPT_DECLINE_CODES, "none")], Field("none", description="Why no class.")),
        covered_by=(Name, Field("", description="Name of the existing class (already_modelled).")),
        reason=(Text, ""),
    )


EXPECTED_TOP_LEVEL_KEYS = [
    "ontology_name", "description", "odrl_alignment", "classes", "relationships",
    "rights_model", "legal_patterns", "example_instances",
]
RULE_KINDS = ("permissions", "prohibitions", "duties")