# Ontology quality harness

This branch adds a harness around the LLM steps so that typing, vocabulary and
review quality are enforced and measured in code, not left to the prompts.

## What changed, by issue

### 0. Structural chunking
`utils/eurlex_structure.py` parses the one-line corpus text of an act into
preamble (title + citations), recitals, articles and their numbered paragraphs,
signatures, annexes and footnotes. Numbered units count only when they follow
the expected numbering and start a sentence, so inline footnote markers
("Agreement (2) with") and cross-references ("Article 5 of Regulation ...") are
not boundaries. `eurlex_chunking` (`strategy: structural`) packs consecutive
units of one section up to `chunk_size` characters, splits long units at
sentence ends, never mixes recitals and articles, and leaves footnotes and
signatures out. Each chunk starts with a header line (`§ Article 3(2)–(4)`,
`§ Recitals (1)–(6)`), so review and revision, which only see the text, know the
section: `provision` comes from it instead of the old regex guess, and recital
or preamble chunks are asked for concepts only (`non_binding_note`). Chunks
carry `section_type`, `articles`, `paragraphs`, `recitals`, `char_start`,
`char_end`, `segments` (chunk position -> act offset, see
`chunk_to_act_offset`) and the `footnotes` they reference. On a 2,000-act
sample: no word cut, 2 of ~13,900 chunks with a footnote left, offsets exact.
The full corpus gives 1.04M chunks instead of 0.89M; annexes are a third of
them (`include_annexes: false` drops them). `strategy: window` keeps the old
fixed windows, now cut at word boundaries.

### 0b. Traceability: source provenance and change log
**Provenance** (`utils/provenance.py`). The schema asks the LLM for an
`evidence` quote on every class and rule. After generation and after every
revision, `attach_provenance` locates it in the chunk (exact, then
whitespace/quote/case-normalised, then fuzzy: the sentence sharing most words)
or, without a usable quote, infers the sentence from the element's own words.
Each class, rule and constraint gets a `source`: CELEX, chunk_id, section,
article, paragraph or recital, chunk offsets, act offsets (through the chunk
`segments`), the quote and `match` (exact / normalized / fuzzy / inferred /
relocated / none). The quote is always the full sentence the span lies in (list
points stay with the sentence that introduces them); the LLM's own words, when
shorter, are kept in `fragment`. A quote found only in the `§` header line does not
count. A quote not found in the text is logged as `evidence_unverified`.
Merge and refinement turn `source` into `provenance`, a list of up to 10 such
items per element. The Turtle links every class, individual, rule and
constraint with `prov:wasDerivedFrom` to `eo:TextEvidence` nodes carrying
`dct:source` (the CELLAR CELEX IRI), `oa:TextQuoteSelector` and
`oa:TextPositionSelector`; `eosh:EvidenceShape` warns about elements without
evidence. Class links to Wikidata / EU authority IRIs are exported as
`skos:exactMatch` (individuals keep `owl:sameAs`). `source` fields are removed
from the ontology shown to the LLM judge and reviser (`strip_provenance`).

**Change log** (`utils/changelog.py`). Every change is an event with `code`
(reason), `detail`, `actor` (auto_check, llm_reviewer, llm_reviser, normalizer,
merger, human), `target` (JSON path or element key), `before`, `after`, and,
once stored, `stage`, `round`, `chunk_id`, `celex`. Cleanup and normalisation
steps emit before/after events (previously silent ones too:
`provision_defaulted`, `extensions_synced`, duplicate relationships, examples of
removed entities). The revision step records what the LLM changed with respect
to the reviewed ontology (`diff_ontologies`: `llm_revision_added/removed/
modified`, element by element). Rows of candidates and revisions carry a
`change_log` column; the refinement report has `events`, with accepted curation
decisions under actor `human`. `scripts/batch_report.py` summarises both
(provenance match per element type, events per actor and code).

### 0c. Missing permissions and prohibitions
Batch 46 and the first structural run (batches 49–53) gave duties only, although
the articles contain "may" and "shall not" sentences. Causes: the prompt
template showed an example under `duties` only, a 3B model filling a whole
ontology at once leaves most rule lists empty, and labels the model invents
("approve_release") are dropped by the grounding check.
- `utils/deontic.py` finds the deontic sentences of a chunk and the list each
  belongs to (prohibitions: shall/may/must not, prohibited; permissions: may,
  entitled/authorised to; duties: shall, must, required to), skipping formal
  clauses (entry into force, application, "shall apply", addressees, binding
  effect), definitions and short list lead-ins.
- Review check `modal_without_rule` (warning, ODRL code): an article sentence of
  that kind that no rule rests on (rule `source` span, or its verb). The finding
  quotes the sentence and names the list; the revision prompt tells the model
  to add exactly that rule. `rights_model_empty` is no longer raised on recital
  and preamble chunks, and is only informational when the chunk states no rule.
- Rules-only pass (`ontology_generation.rules_pass`, on by default for article
  chunks): a second, narrow call sends the uncovered deontic sentences with
  their list and gets back only a rights model (constrained to its schema).
  New rules get `provision` from the section and stub classes for undefined
  parties/assets, are logged as `rule_added_by_rules_pass` (actor
  `llm_generator`), then go through the normal cleanup, grounding and
  provenance.
- Generation and revision templates show one example per list, the prompt maps
  modal verbs to lists, and `permission_duty_conflict` keeps both rules.

### 0d. Repair instead of delete
The cleanup and the normaliser removed a rule whose action is not in the text,
a constraint whose date / amount / currency is not in the text and an example
whose value is not in the text. `utils/repair.py` (`Repairer`, configured once
in `conf/base/globals.yml: repair`, used by generation and revision) now tries,
in order:
1. deterministic repair from the text: spelling variants of the label
   (fulfillment -> fulfilment, -ize/-ise, -or/-our), a vocabulary synonym of the
   verb used in the rule's sentence (whole words only), or the label rebuilt
   from an active deontic sentence (verb after "shall"/"may" + object); the only
   date / amount of the rule's sentence, the year, the currency the text names;
   the example value written differently in the text;
2. an LLM check (gemma3:4b, `repair.llm`): element + surrounding sentences ->
   `correct` with value and quote, or `remove`; kept only if both are found in
   the text and the repaired rule passes the grounding check;
3. removal, logged as before.
Repairs are events `rule_action_repaired`, `constraint_value_repaired`,
`example_value_repaired`, `evidence_repaired` (actor `normalizer`, or
`llm_reviewer` for the LLM step), with before/after. Removals that lose content
(`REVIEW_QUEUE_CODES`: ungrounded rules/constraints/examples, rules from
recitals, unverifiable evidence, LLM-reviser deletions, failed generations) are
also appended to `data/08_reporting/removed_items/part_XXX.csv` with status
`to_review`. On the 14 rules removed in the phase-3 run, the deterministic step
alone recovers 5 (e.g. monitor_fulfillment -> monitor_fulfilment, grant_disbursement
-> suspend_disbursement); the rest goes to the LLM step. `batch_report.py`
reports repaired vs removed.

### 0e. Review loop: missing content, blocking warnings, unchanged rounds
- Missing content. A reviewer weakness that says the ontology "lacks / does not
  capture / is missing" something is no longer discarded for having no
  `json_path`: it becomes a `kind: missing` weakness when the term is in the
  source text and not already a class (otherwise it is discarded with that
  reason). Weaknesses quoting the source text (3+ words) instead of the
  ontology value are kept; paths without `rights_model.` are completed. On the
  phase-4 reviews this keeps 86 of 169 weaknesses instead of 49.
- `to_add`: verified `missing_concepts`, missing-content weaknesses and the
  `modal_without_rule` sentences form one list in the review. The revision
  prompt gets a brief (`revision_brief`: verified weaknesses, amendments,
  `to_add`, hallucinations; no discarded claims, scores or strengths) and must
  add every item. The list travels with the revision row; the next review
  checks it (`missing_not_addressed` for concepts; rule sentences are re-checked
  by `modal_without_rule`). Every item has a stable `id`, and the reviser answers
  each one separately (section 0j). Deterministic amendments (undefined entities,
  gazetteer typing, leakage) are applied by the normaliser after the revision.
- `approval_thresholds.blocking_codes` (rule_from_recital, ungrounded_value,
  modal_without_rule, missing_not_addressed) block approval by themselves.
  Unapproved chunks are still merged (`exclude_unapproved: false`), counted in
  `support.chunks` but not in `support.approved_chunks`; the refinement then
  keeps them out of the core ontology (review layers, section 0i).
- Unchanged revisions: a revision with the same content as the ontology
  reviewed in the previous round (provenance aside) reuses that review instead
  of calling the judge (`status: reused_unchanged`); if it was not approved the
  chunk is `stalled`, is not revised again (`skipped_stalled`) and counts as
  settled for the batch runner's early stop.
- Revisions are stored per `(chunk_id, round)`; the re-review reads the round it
  judges, the merge and `batch_report.py` the latest round of each chunk.
- The judge's answer schema (`Review`, `Weakness`) bounds its lists (at most 10
  items, 5 strengths) and strings, and retries are warmer (+0.3 per attempt), as in
  the revision: at temperature 0 a runaway answer (`done_reason=length`) comes back
  identical with any seed, and one such chunk failed a whole batch.

### 0f. Merge coverage: no silent losses
- Every class mention of the merged ontologies gets a fate in a
  `concept_mapping` (`utils/ontology_merge_common/assembly.py`): `mapped` to a
  canonical name, `split` into known parts (composite names), or `dropped` with a
  reason. `class_disposition` (`entity_resolution.py`) gives the reason:
  values and references are not concepts (`date_value`, `amount_value`,
  `provision_reference`, `metamodel_leakage`, placeholders); acts, companies and
  other named things become **individuals** instead of being rejected
  (`legal_act_reference` → `is_a: LegalAct`, `organisation_name` → `is_a:
  Undertaking`, `instance_name`). Before, `Eesti Energia AS`, `Decision (EU)
  2016/2371`, `EGF/2016/003` were silently filtered out.
- Act titles share one key and short name (`DECISION (EU) 2016/1858 OF THE
  EUROPEAN PARLIAMENT ...` → `Decision (EU) 2016/1858`); named individuals merge
  by exact key only (embeddings would merge `Decision 2016/2371` and `2016/2099`).
- Fixes at the loss points: gazetteer/alias canonicals used as party or asset
  (`Commission` → `European_Commission`) and undeclared rule parties are defined
  by the merge (`defined_by_merge`); a rule whose asset does not resolve keeps
  `asset: None` (`rule_asset_cleared`) instead of being dropped; rules that
  collide keep every `action_label` and `provision` (`action_labels`,
  `provisions`, exported as repeated `eo:actionLabel` / `eo:provision`);
  dropped constraints, patterns, examples and relationships are counted and
  logged with a reason.
- Change-log events with actor `merger` (`concept_dropped`, `class_merged_into`,
  `class_defined_from_alias`, `class_defined_from_rule`, `individual_from_name`,
  `rule_merged`, `rule_asset_cleared`, `constraint_dropped`, ...) are in the
  merge provenance file (`events`).
- Report: `data/08_reporting/merge_coverage/part_XXX.json` and `global.json`
  (coverage, dropped concepts with reason, variants, individuals from names,
  rules in/out, full `concept_mapping`). A *silent loss* is a mapped concept
  whose canonical is missing from the merged ontology or a drop without a
  decision behind it; `fail_on_silent_loss: true` fails the run.
  `batch_report.py --merge-coverage <files>` explains each concept not found in
  the refined ontology (`not_found_explained` / `not_found_unexplained`).
- On the phase-5 revisions of batches 49–53: 85 concepts, 84 mapped, 1 dropped
  (`11 October 2016`, `date_value`), 0 silent losses; not found after
  refinement 9 → 1; rules unchanged (18 / 8 / 13).
- Repair LLM step: `Repairer.last_llm` records the outcome of its LLM step
  (`llm_off`, `llm_error:<type>`, `remove`, `llm_correct_not_verified`,
  `llm_accepted`); it is appended to the removal event detail and counted by
  `batch_report.py` (`repair_llm_step`), since errors were swallowed before.

### 0g. Concept linking: Wikidata and EuroVoc
`utils/concept_linking.py` + `scripts/link_concepts.py`, after the merge, on the
refined ontology; the refinement applies the links file
(`ontology_refinement.links_path`) and the export writes them.
- Wikidata: candidate items are searched on Wikidata for the concepts of each chunk
  (`WikidataSearch`: prefix then full-text search, enwiki titles, cached, retried on rate
  limits); ReLiK's reader (Orlando et al., 2024, `sapienzanlp/relik-reader-deberta-v3-large-aida`;
  CC BY-NC-SA 4.0, research use only) links the spans of the chunk to those titles. ReLiK's own
  Wikipedia index is not loaded (12 GB in memory). A span equal to the concept name or a merged
  variant is an exact link (`relik_exact`); spans sharing only the head noun go to the LLM
  (`relik_llm`). Without ReLiK: exact Wikidata label (`wikidata_label`).
- EuroVoc and EU corporate bodies (SKOS from the Publications Office SPARQL
  endpoint, or downloaded files): a dense index (`VocabularyIndex`, jsonl + npy)
  encoded zero-shot with ReLiK's retriever encoder (`GoldenRetrieverModel`, pooler output), or
  an embedding backend.
  Exact label/altLabel match → `label_exact`; otherwise the top-k candidates,
  re-ranked with the act's own EUROVOC descriptors (`prior_bonus`), go to
  gemma3:4b, which answers `exact` / `close` / `none` by candidate number
  (`retriever_llm`); an answer that names no candidate, or whose label shares no content word
  with the concept name (`shares_content_word`), is no link. All-caps labels (acronyms) match
  only with the same case. Corporate
  bodies are offered to `Party` concepts only.
- The gazetteer wins: its QIDs / EU IRIs are never overwritten (`gazetteer`).
- Status of a link (policy `concept_linking.policy`, section 0k): `applied` for
  `gazetteer`, `label_exact`, `relik_exact` with relation exact; `pending` for every
  LLM choice (`relik_llm`, `retriever_llm`), `wikidata_label` and every closeMatch.
  Only applied links and the ones a person confirmed reach `wikidata` / `eurovoc`;
  pending ones wait on the entity as `pending_links` and are not exported.
- A link applied in an earlier run is not read back as a fact: before phase 4 of the
  second feedback the linker turned every `wikidata` of the refined ontology into an
  `existing / high` link, so a wrong link of one run (`Cancellation` -> "unscheduling
  of an appointment") became "sure" in the next. Now only gazetteer identifiers are
  kept; identifiers that came from a link are linked again.
- Refined fields: `wikidata` (+ `wikidata_relation`), `eurovoc` {id, label,
  relation, source}, `link_method` and `link_status` per target, `link_confidence`
  (high: gazetteer or exact match; medium: LLM exact; low: LLM close),
  `pending_links`; events `concept_linked` (actor `human` for confirmed or manual
  links).
- Export: individuals `owl:sameAs` Wikidata only for an exact link, otherwise
  `skos:closeMatch`; classes `skos:exactMatch` / `skos:closeMatch`; EuroVoc
  `skos:exactMatch` / `skos:closeMatch`; `eo:linkMethod`, `eo:linkConfidence`.
  SHACL Info: classes without any link (individuals already had one).
- Evaluation: `make_annotation_sheet.py --links` samples the links made by the
  linker (gazetteer links excluded: they are the gazetteer's content) plus 25%
  unlinked concepts, without showing the method; annotators judge
  correct / close / wrong and give `better_iri` for missed links.
  `evaluate_ontology.py --link-gold` reports precision strict (correct) and
  lenient (correct + close) per method, target and status (applied / confirmed /
  pending: the sheet also samples pending links, without showing their status),
  missed links, and coverage (`link_stats`, also in `batch_report.py` as
  `concept_links`, with `status:*` counts).

### 0k. Identity of entities and links waiting for a person

Second supervisor feedback (d), (e): merge the entities that share an identifier,
and keep low-confidence links aside until someone confirms them.

- **Pending links** (`utils/concept_linking.py`, policy above). Curation decisions
  `accept_link` (a pending link becomes `confirmed`), `reject_link` (removed, applied
  or pending) and `set_link` (an identifier given by a person, `manual`) are applied
  by the refinement; `apply_links` also reads the links of every name merged into an
  entity (`merged_from`), so a merge or a rename does not lose a link.
- **Identity** (`utils/entity_identity.py`), in the refinement, after the gazetteer
  renames and before curated merges. Signals per pair: `strong_id` (same QID / IRI,
  exact, both links trusted: gazetteer, applied or confirmed), `gazetteer_variant` (a
  prefixed spelling of a gazetteer entity: `EU_Commission`, `EUParliament`,
  `ECourtOfAuditors`, `ECentralBank`; prefix dropped or read as "European" must give
  one and the same entity), `same_id` (same identifier, a link pending),
  `prefix_variant` (same name without the prefixes: `Union's_macro-financial_assistance`
  / `MacroFinancialAssistance`), `acronym` (`EC` = initials of European Commission;
  `ambiguous` when it fits several), `shared_quote` (score only). Blockers: different
  core type, different numbers, two gazetteer entities, `keep_distinct`.
- `strong_id` and `gazetteer_variant` merge at once (rename with event
  `entities_merged_by_id` / `entities_merged_by_variant`, actor `merger`; canonical:
  the gazetteer name, else the one with more support). An LLM link never merges: it
  is pending. The other pairs become candidate clusters with type, kind, links,
  quotes and number of rules of each member, the signals and a score
  (`report["identity"]`, dataset `entity_candidates` =
  data/08_reporting/entity_candidates.json); no canonical is proposed when a cluster
  holds two gazetteer entities (`ECouncil`: Council or European Council). A person
  resolves them with `merge_entities` or `keep_distinct` (`scripts/curation.py`,
  the curation app of phase 5).
- `batch_report.py --refinement-report` lists merges and candidates
  (`identity.resolution`).
- Not done: acronyms defined in the act ("(the 'Commission')") and embedding
  similarity in the grey zone are not signals yet; acronyms never merge by
  themselves.

### 0h. Checks of an element against its own sentence

`utils/rule_checks.py` compares every rule and concept with the sentence it rests on. The functions
are pure: they report issues and change nothing. `utils/rule_repair.py` fixes what the sentence
allows, right after the provenance step of generation and revision; the review reports what is
left; `scripts/batch_report.py` counts both.

| Code | Meaning |
|---|---|
| `quote_missing`, `quote_header`, `quote_not_in_text`, `quote_fragment` | the quote is not a full sentence of the chunk |
| `entity_not_in_quote` | party, asset or class is not named in the quote (aliases, or at least half of the content words) |
| `modal_mismatch` | the modal points to another rule kind (shall: duty, may: permission, shall not: prohibition) |
| `modal_ambiguous`, `no_modal` | several kinds of modal and no verb to tell them apart; no modal at all |
| `operator_mismatch` | the operator of a time constraint contradicts the wording ("not later than" with `gteq`) |
| `party_is_asset`, `asset_is_party`, `passive_agent` | swapped or wrong slots ("shall be borne by Jordan" with another party) |

A sentence ends at the full stop, so the points of a list stay with their introduction. When a
sentence has several modals, the one in front of the verb of the action counts. An element with
several quotes has an issue only if all of its quotes have it. A name counts as present if an alias
is in the sentence, or its head word (the last content word) and at least half of its content words;
a pronoun subject ("it shall") names the party of the sentence before.

**Repair** (events with actor `normalizer`, before and after):

| Event | When |
|---|---|
| `rule_kind_corrected` | the modal states another kind: the rule moves to that list (`rule_duplicate_removed` if it is already there). Not in recitals: a duty there is removed by `rule_from_recital` |
| `constraint_operator_corrected` | the operator of a time constraint contradicts the wording; a prohibition takes the complement ("shall not ... earlier than 3 months": `lt`) |
| `evidence_relocated` | the sentence lacks the action's verb or the asset (a class: its name) and exactly one other sentence has the verb and every name (`match: relocated`). An agentless passive keeps its sentence |
| `rule_party_corrected`, `rule_slots_swapped` | "shall be V-ed by X": X (a Party of the chunk or of the gazetteer) becomes the party, or swaps with the asset |

**Review.** What the repair could not fix becomes a finding of `ontology_checks.py` (not in
recitals): `modal_mismatch`, `entity_not_in_quote`, `operator_mismatch`, `party_is_asset`,
`passive_agent` are warnings, the first three also `blocking_codes`; `modal_ambiguous`, `no_modal`,
the `quote_*` codes and `class_not_in_quote` are info. A rule covers a deontic sentence only if it is
of a kind the full sentence states (`modal_without_rule`, rules pass).

The report has four more sections: `layers` (rules and concepts supported by at least one approved
chunk, or by none, and what stopped each unapproved chunk), `checks` (refined ontology),
`revision_checks` (chunk ontologies before the merge) and `identity` (concepts that share a Wikidata
or EuroVoc identifier).

### 0i. Review layers: core and unreviewed

Elements that come only from chunks that never passed review stay out of the core
ontology (`utils/review_layers.py`).

- **One merge, two layers.** The merge still takes every chunk, so a concept has
  one name in both layers and the coverage check (0f) sees everything. Every class,
  rule, relationship, pattern and example carries `support.approved_chunks`; a
  class the merge defines from a rule of an approved chunk counts as approved.
- **Why a chunk is out.** `load_partition_revisions` joins the latest review of
  each chunk; the partition provenance keeps it as `chunk_reviews` (blocking codes,
  warnings, scores, verified weaknesses, round). The refinement reads them
  (`chunk_reviews_directory`).
- **`review_status`** on every element: `approved` (approved support),
  `human_approved` (a decision), `referenced_by_core_rule` (a concept used by a
  core rule, kept so that the rule is complete), `unreviewed` or `rejected`, plus
  the layer and, for unreviewed elements, the verdict of each chunk.
- **Outputs.** The refinement writes the core (`refined_ontology`) and the
  unreviewed layer (`unreviewed_ontology`); `layers: all` puts everything in the
  core, as before. The export writes `eurlex_odrl_ontology_unreviewed.ttl`: it
  `owl:imports` the core, reuses the IRIs of the core entities, puts its rules in
  `pol:unreviewed/act/<CELEX>` and gives every element `eo:reviewStatus` and one
  `eo:reviewReason` per chunk. SHACL on the core can fail the run; the layer is
  validated together with the core and only reported (`unreviewed_layer` in the
  export summary).
- **Decisions.** `promote_rule` and `approve_chunk` move unreviewed elements into
  the core; `reject_rule` keeps a rule out with the decision recorded. Events
  `curated_rule_promoted`, `curated_concept_promoted`, `curated_rule_rejected`
  (actor `human`). The curation workbench validates decisions on both layers.
- `scripts/link_concepts.py` links the concepts of both layers;
  `scripts/batch_report.py --unreviewed` counts both.
- **Viewer.** `viewer/app.py` (README "View the ontology") shows both layers read-only:
  every element with its `review_status`, the chunk verdicts behind it and its quotes
  highlighted in the chunk text.

### 0j. One answer per missing item

A small model that rewrites a whole ontology skips items of `to_add`, and nobody
knew which. After the whole-ontology revision, `pipelines/ontology_revision/
missing_items.py` gives every item an outcome, stored per item in the revision
column `to_add_resolution` (`{id, kind, outcome, actor, attempts, reason_code,
reason, added, covered_by}`):

- **added**: the revision already covers it (`by: revision`: a rule of the item's
  list rests on its sentence, or the term is a class), or one small LLM call for
  that item added it;
- **declined**: the item is not a rule / not a concept, with a reason code;
- **open**: no answer passed the checks after `max_attempts` calls (default 2; the
  refusal is sent back with the second call);
- **not_revised**: the chunk was not revised (approved or stalled), so nobody was
  asked; earlier outcomes are kept.

The step runs after the normalisation, provenance and repair of the revised
ontology, so "covered by the revision" is checked on what will be stored; when a
call adds something, the ontology is normalised and located again (normalisation
is idempotent on the rest: 48 of 50 revisions identical on a second pass).

One call per item, constrained to a small schema (`build_missing_rule_model`,
`build_missing_concept_model` in `utils/ontology_schema.py`): `add_rule` with the
rule, or `not_a_rule` with `already_covered` (naming the rule), `no_addressee`,
`procedural_reference`, `definition`, `formal_clause`, `descriptive_statement`;
for a term, `add_class` or `not_a_concept` (`already_modelled`,
`provision_reference`, `value_or_date`, `not_an_entity`, `too_generic`). Code
checks every answer before using it:

- an added rule goes to the list the modal states, quotes the item's sentence and
  must pass the sentence checks of 0h on that sentence (party named, modal and
  deadline operator consistent, party is not the asset, passive agent); an asset
  the sentence does not name is cleared instead of refusing the rule; its party and
  asset are defined as classes (`define_rule_entities`, shared with the rules pass);
- `already_covered` must name a rule of that list;
- a sentence that names who acts cannot be declined (`rule_checks.named_actor`):
  the agent of a passive ("shall be borne by Jordan"), a subject pronoun, or a
  party that is the head of the subject of an active sentence ("The Commission
  shall ..."). Sentences without an actor can be declined: "The loans shall have a
  maximum average maturity of 15 years", "The Union's assistance shall be
  implemented in accordance with Regulation ..." (head: assistance), "The
  Commission shall be assisted by a committee" (the subject of a passive undergoes
  the action);
- a sentence without an actor whose proposed rules were all refused is declined in
  code (`no_addressee`, actor `normalizer`): on the first Colab run gemma3:4b never
  declined a rule sentence, it invented a party instead, and the refusal carries a
  hint that `no_addressee` is the answer when nobody acts;
- an added class must be named in the sentence of its term;
- terms that cannot be classes are declined in code, with no call: modal words
  ("may" is not the month here), dates, amounts, provision references
  (`class_disposition` of the merge), lower-case words the text uses only as verbs
  ("shall monitor", never "the monitor"), and "terms" longer than 10 words.

After normalisation and repair, an item reported as added must still be there,
otherwise it becomes open (`finalize_resolution`). Declined items are carried by
the review to the next revision, which does not ask them again. In the next review
a declined rule sentence becomes the info finding `missing_declined` instead of
`modal_without_rule`, and a declined concept `missing_declined` instead of
`missing_not_addressed`, so they no longer block approval; open items still do.
Events: `missing_item_added`, `missing_item_declined` (actor `llm_reviser`, or
`normalizer` for the code decisions), `missing_item_open`. Settings:
`ontology_revision.missing_items` (`enabled`, `max_items`, `max_attempts`, the two
pairs of prompts). `scripts/batch_report.py` counts the outcomes per round
(`missing_items`: outcomes per kind, who decided, decline reasons, LLM calls,
items without an outcome, open examples).

### 1. Inconsistent typing
| Layer | Where | What it does |
|---|---|---|
| Controlled vocabulary | `src/.../resources/vocabulary.yml` | One file defines class types (`Party`, `Asset`, `Legal_extension`), a 20-class upper ontology (`is_a`), canonical actions, ODRL constraint operands/operators, canonical relations and reserved ODRL terms. |
| Constrained decoding | `utils/ontology_schema.py`, `ontology_generation` | The JSON schema built from the vocabulary is passed to Ollama's `format`, so `type`, `is_a`, `kind`, `action`, `left_operand`, `operator` and `relation` are enums the model cannot leave (`structured_output: true`). |
| Prompt fix | `parameters_ontology_generation.yml` | The example no longer says `"type": "ODRL_core"` (the generator copied it; the reviewer then penalised it on almost every chunk). Prohibitions are in the schema again (the revision schema had dropped them). Recitals are flagged as non-binding. |
| Gazetteer | `src/.../resources/gazetteer.yml`, `utils/entity_linking.py` | Countries (with EU Vocabularies country IRIs), EU institutions and bodies, international organisations and named funds/programmes. A match fixes type, `is_a` and `kind` deterministically and force-merges aliases. |
| Deterministic typer | `utils/ontology_normalize.py` | Gazetteer > declared `is_a` > head-noun keyword (`...Fund` → `Fund`) > declared type. |
| Checks | `ontology_review/ontology_checks.py` | New findings: `invalid_class_type`, `gazetteer_type_mismatch`, `rule_slot_type` (party not a Party, asset is a Party). |
| Refinement | `pipelines/ontology_refinement` | Re-types the merged ontology globally and reports slot-typing conflicts that remain. |

### 2. Classes that should be individuals
`utils/entity_linking.detect_kind` decides class vs individual, in order:
gazetteer hit → name built on a known individual (`Cyprus_Government` is an
individual, `EGF_Mobilization` is a class of mobilisations of the EGF) →
all-caps acronym (low confidence) → declared `kind`. Optionally, low-confidence
decisions are checked on Wikidata (`P31` instance-of vs `P279` subclass-of,
exact label match only, cached; `ontology_refinement.wikidata.enabled`). EU
sources come first because EU-specific constructs are rarely in Wikidata.
The refined ontology has separate `classes` and `individuals` (with
`instance_of`), and low-confidence decisions go to `review_queue` in the report.

### 3. Meta-model leakage and uncontrolled vocabulary
- Leakage: class names built on ODRL structure (`AuditDuty`,
  `AuditPermissionTarget`, `Assignee`) are flagged by the review, removed by
  the normaliser and rejected by the merge. `ImportDuty`, `RuleOfLaw`,
  `NetworkOperator` are allowed (see `reserved_terms` in the vocabulary).
- Actions: free-text actions are split into a canonical verb plus an object
  (`mobilize_egf` → `mobilise` + `egf`), each verb mapped to its ODRL parent
  action. Unknown verbs are kept but marked `controlled: false`.
- Constraints: converted to `{left_operand, operator, right_operand, unit}`;
  dates become ISO, amounts become digits plus currency. Unmatched qualitative
  conditions fall back to the extension operand `condition` with
  `controlled: false`.
- Relations: closed set; inverse forms are flipped (`funded_by` → `funds`).

### 4. Review verdicts
- Scoring counts findings per distinct code (`approval_thresholds.count_by:
  code`): ten mistyped classes are one root cause, not ten. `finding`
  restores the old behaviour.
- `info` findings (vocabulary drift fixed in code) never affect approval.
- **Re-review loop**: `scripts/run_ontology_batches.py --review-rounds N`
  runs generate → review(0) → revise(1) → review(1) → … and stops when every
  chunk is approved. Reviews are stored per `(chunk_id, round)`; the revision
  reads the latest round.
- The merge joins the latest verdict and records `support.approved_chunks`
  for every class and rule; the refinement splits core and unreviewed layer on it
  (0i). `exclude_unapproved: true` merges only approved chunks (the others are then
  lost, not kept in the unreviewed layer).

## Evaluation harness
```bash
uv run python scripts/evaluate_ontology.py \
  data/06_models/eurlex_odrl_ontology_merged.json \
  data/07_model_output/eurlex_odrl_ontology_refined.json \
  --reviews-dir data/04_feature/ontology_reviews \
  --gold conf/base/evaluation/gold_entities.yml \
  --out data/08_reporting/ontology_evaluation.json
```
Reports typing, kind, leakage, action/constraint/relation control,
consistency, linking and review approval per round, plus gold-set accuracy.

### Avoiding circular numbers
The gazetteer, keyword typer and seed gold set were written together, so any
score that compares one of them with another proves nothing. The evaluation
therefore separates:

| Number | What it compares | Evidence? |
|---|---|---|
| `typing.pct_known_entities_correct_type` | entity types vs gazetteer facts, **excluding entities the gazetteer typed** | yes on raw generator output; not reported (`null`) on the refined ontology, where every known entity was typed by the lookup |
| Held-out typer test (`typer_ablation`) | the deterministic typer with the gazetteer **switched off**, on every gazetteer name and alias | yes: the gazetteer's labels are facts about the world, not typer output |
| Gold `held_out` | independent labels (blind annotation sheets or `source: expert`) on entities **not** typed by the gazetteer | yes, this is the headline accuracy |
| Gold `gazetteer_lookups` | independent labels on gazetteer-typed entities | checks the gazetteer's content only |
| Gold `seed_smoke_test` | `conf/base/evaluation/gold_entities.yml` (`source: seed`) | no: regression test only |

Held-out typer result on the current vocabulary, measured once and not tuned
afterwards: **19% of the 95 canonical gazetteer names get the right core type
from keywords alone** (6% of countries, 64% of funds). The refined ontology's
correct typing of known entities comes from the gazetteer, and unknown named
entities depend on the generator's declared type plus the keyword fallback,
which is weak. Only blind annotation can measure that path:

```bash
uv run python scripts/make_annotation_sheet.py --n 120 --annotator A   # same seed -> same sample
uv run python scripts/make_annotation_sheet.py --n 120 --annotator B
# two people fill type / is_a / kind from the text (the sheet hides our labels), then:
uv run python scripts/evaluate_ontology.py data/07_model_output/eurlex_odrl_ontology_refined.json \
  --gold data/08_reporting/annotation/annotation_sheet_A.csv \
  --agreement data/08_reporting/annotation/annotation_sheet_A.csv data/08_reporting/annotation/annotation_sheet_B.csv
```
Report held-out accuracy only together with inter-annotator kappa; adjudicate
disagreements into a third sheet with `source` = `adjudicated`.

## OWL/ODRL export and validation
`uv run kedro run --pipelines ontology_export` (also run by
`scripts/run_ontology_merge.py`) turns the refined JSON into
`data/07_model_output/eurlex_odrl_ontology.ttl` and checks it three ways:

| Check | Tool | Fails the run on |
|---|---|---|
| Turtle round trip | rdflib | any triple lost |
| SHACL (`resources/shapes.ttl`) | pySHACL | any `sh:Violation` (`fail_on_violation`) |
| OWL 2 consistency | HermiT via owlready2 (optional, needs Java) | inconsistency or unsatisfiable class |

Graph layout: `eo:Party ≡ odrl:Party`, `eo:Asset ≡ odrl:Asset` and
`eo:LegalExtension` are pairwise disjoint; the 20 upper classes sit under them;
domain classes are `owl:Class` + `rdfs:subClassOf` an upper class; individuals
are `owl:NamedIndividual` typed with an upper class, `owl:sameAs` their Wikidata
item and `skos:exactMatch` their EU Vocabularies IRI. Rules are
`odrl:Permission/Prohibition/Duty` with typed constraints (`xsd:date`,
`xsd:decimal`, `odrl:unit` = EU currency IRI), grouped in **one `odrl:Set` per
act** (`policy/act/<CELEX>`). Each act policy carries `eo:celex`, `eo:actType`
(Regulation / Directive / Decision / Recommendation, parsed from the CELEX
number), `eo:year`, `dct:title` and `dct:issued` (from `eurlex_corpus.csv`) and
`rdfs:seeAlso` the EUR-Lex page and the CELLAR CELEX IRI. A rule found in several
acts is attached to each of them; rules without a source go to
`policy/unattributed`. Provenance (`sources`, a list of CELEX numbers) is kept on
every class and rule through the partition and global merges.

**Class promotion.** A domain class is `eo:status "accepted"` when it occurs in
at least `min_documents_for_class` acts (default 3, in
`parameters_ontology_refinement.yml`), otherwise `"candidate"` (SHACL Info).
Candidates one act short of the threshold go to the review queue as
`class_promotion` items; a person can promote or demote any class by a curation
decision.

### Namespace
IRIs live under the persistent namespace `https://w3id.org/eurlex-odrl/`
(`ontology#` vocabulary, `entity/`, `action/`, `policy/`, `shapes#`). To make
them resolve:
1. merge this branch into `main` (the redirects point at files on `main`);
2. fork https://github.com/perma-id/w3id.org, copy `publish/w3id/eurlex-odrl/`
   (`.htaccess` + `README.md`) to the root of the fork as `eurlex-odrl/`, and
   open a pull request.
RDF clients are then redirected (303) to the Turtle files, browsers to this
document.

SHACL severities: **Violation** = structurally broken (rule without action or
assignee, non-ODRL operator, entity under two disjoint core classes, core type
contradicting its parent, meta-model term as a name, dangling reference);
**Warning** = modelling problem needing a human decision (assignee not a Party,
target is a Party, duty from a recital, free-text `condition` constraint,
undated `dateTime`, action outside the vocabulary, isolated entity);
**Info** = individual without an external identifier.
Results: `data/08_reporting/ontology_export_summary.json` and `shacl_report.ttl`.

## Identifiers
`resources/gazetteer.yml` now carries Wikidata QIDs for 91 entries (collected
from web-search results whose page title exactly matched the label; ambiguous
cases have a `wikidata_note`) and EU Vocabularies IRIs for all countries plus the
Commission's corporate-body IRI. On a machine with internet access:
```bash
uv run python scripts/link_identifiers.py --verify                       # label + P31 check of every QID
uv run python scripts/link_identifiers.py --corporate-body-rdf <file> --write   # fill corporate-body IRIs
```

## LLM backends
Each LLM step (`ontology_generation`, `ontology_review`, `ontology_revision`)
and the embedding step of both merges has its own `llm_backend` /
`embedding_backend`, chosen from the profiles in `conf/base/globals.yml`:

| Profile | Provider | Key (environment variable) |
|---|---|---|
| `local` (default) | Ollama on this machine | none |
| `ollama_remote` | Ollama on another host (`base_url`) | none |
| `vllm`, `lmstudio` | OpenAI-compatible server | none |
| `openrouter` | OpenAI-compatible | `OPENROUTER_API_KEY` |
| `openai` | OpenAI | `OPENAI_API_KEY` |
| `anthropic` | Anthropic Messages API | `ANTHROPIC_API_KEY` |

Example `conf/local/parameters_ontology_review.yml` (git-ignored):
```yaml
ontology_review:
  model: anthropic/claude-sonnet-4.5
  llm_backend: ${globals:llm_backends.openrouter}
```
Keys are read from the environment only, never from parameter files. Structured
output uses a JSON schema where the server supports it (falls back to JSON mode,
then plain prompting, once per server); Anthropic uses a forced tool call.
Rate limits (429) and server errors are retried with backoff. Cursor has no
public inference API, so it is used as an MCP *client* (below), not a backend.

## Agent-assisted curation (MCP)
The deterministic pipeline leaves a review queue
(`data/08_reporting/ontology_refinement_report.json`: `entity_kind`,
`type_conflict`, `class_promotion`, `rule_slot` items). An agent works through it
with the MCP server in `agent/mcp_server.py`:

```bash
uv sync --extra agent
uv run python -m eurlex_ontology_generation.agent.mcp_server --root .
```
Client configuration (Claude Desktop `claude_desktop_config.json`, Cursor
`.cursor/mcp.json`, Claude Code `.mcp.json`):
```json
{"mcpServers": {"eurlex-curation": {
  "command": "uv",
  "args": ["run", "--directory", "/path/to/eurlex-ontology-generation",
           "python", "-m", "eurlex_ontology_generation.agent.mcp_server", "--root", "."],
  "env": {"CURATION_PROPOSER": "cursor-jane"}}}}
```
Tools: `review_queue`, `get_entity`, `get_rule`, `get_chunk`, `search_text`,
`act_metadata` (optionally CELLAR), `gazetteer_lookup`, `wikidata_lookup`,
`extract_chunk` (runs the generation step with the configured backend),
`check_ontology`, `validate_decision`, `propose_decision`, `list_decisions`.

Guard rails:
- the agent never edits the ontology; `propose_decision` appends to
  `data/05_model_input/curation/decisions.jsonl`;
- every proposal is validated first (re-refine, export, SHACL; HermiT with
  `reasoner=true`); one that adds violations or breaks consistency is stored as
  `rejected_by_validation`;
- only people accept proposals:
  ```bash
  uv run python scripts/curation.py list
  uv run python scripts/curation.py show <id>
  uv run python scripts/curation.py accept <id> --reviewer "Name"
  uv run kedro run --pipelines ontology_refinement,ontology_export
  ```
  The refinement pipeline applies accepted decisions only (`set_typing`,
  `merge_entities`, `remove_rule`, `promote_class`, `demote_class`).

## Running
```bash
uv run python scripts/run_ontology_batches.py --max-batches 10 --review-rounds 2
uv run python scripts/run_ontology_merge.py          # partitions, global, refinement
uv run kedro run --pipelines ontology_refinement     # refinement only (no LLM)
uv run kedro run --pipelines ontology_export          # Turtle + SHACL + HermiT
uv sync --extra reasoner                              # owlready2 for the HermiT check
uv run pytest tests/test_quality_harness.py tests/test_rdf_export.py tests/test_llm_backends.py tests/test_agent_workbench.py
```

## Not done here
- Corporate-body IRIs other than the Commission's (run `link_identifiers.py`
  with the downloaded authority table).
- The data outputs committed under `data/05`-`data/08` predate provenance
  tracking, so they have no per-act policies yet. Rerun
  `scripts/run_ontology_merge.py --force` with Ollama running (embedding-based
  merging) to regenerate them. A test run without Ollama (exact-key merging) gave
  224 merged classes and 505 rules, all with sources; after refinement 179 classes
  (12 accepted, 167 candidate), 45 individuals, 502 rules in 42 act policies;
  HermiT consistent, 0 SHACL violations.
- The new prompts and schema have not been run against Ollama in this branch;
  run a few batches and compare with `evaluate_ontology.py`.
