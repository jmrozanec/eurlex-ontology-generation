# EurLex Ontology Generation

[![Powered by Kedro](https://img.shields.io/badge/powered_by-kedro-ffc900?logo=kedro)](https://kedro.org)

Extracts an ODRL-aligned ontology (parties, assets, permissions, prohibitions, duties,
constraints) from EU legislation (EUR-Lex) with small local LLMs, merges the per-chunk
ontologies, refines them deterministically, links the concepts to Wikidata and EuroVoc, and
exports OWL 2 / ODRL Turtle validated with SHACL. Every class, rule and constraint keeps its
source (act, article, character offsets, quote) and every change is logged.

`QUALITY_HARNESS.md` explains the design (vocabulary, typing, provenance, repair, review loop,
merge coverage, linking, evaluation, export).

## Requirements

| What | Why | How |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | dependencies and virtual environment (`uv.lock`) | `pip install uv` or the uv installer |
| Python 3.10–3.14 (3.10–3.12 for concept linking) | runtime | uv downloads it if missing |
| [Ollama](https://ollama.com) | local LLMs and embeddings | install, then `ollama serve` |
| Ollama models | generation, review/revision/repair/linking choice, merge embeddings | `ollama pull qwen2.5:3b`, `ollama pull gemma3:4b`, `ollama pull all-minilm` |
| `data/01_raw/EurLex_all.csv` | the corpus (not in the repository) | the CEPS EurLex dataset (Harvard Dataverse); put the CSV in `data/01_raw/` |
| A GPU (optional, recommended) | the LLM loop and ReLiK are slow on CPU | any CUDA machine; Ollama and torch use it automatically |
| Internet (concept linking only) | Wikipedia API, Publications Office SPARQL endpoint, Hugging Face models | — |
| DeepSeek API key (optional) | extraction agent, API runs, merge pair judge, scorer judge for new pairs | `export DEEPSEEK_API_KEY=...` (see `RUNNING_DEEPSEEK_AND_AGENT.md`) |

Other LLM providers (any OpenAI-compatible server, Anthropic) can replace Ollama: see the
backend profiles in `conf/base/globals.yml`. API keys are read only from environment variables.

## Install

Run every command from this directory (the Kedro project; the git root is its parent).

```
uv sync                        # runtime dependencies
uv sync --extra dev            # + pytest, ruff
```

Optional extras: `reasoner` (owlready2 for the HermiT check, needs Java), `agent` (MCP
curation server), `linking` (ReLiK + torch for concept linking; Python <= 3.12, best on a GPU).
Extras are installed on demand by `uv run --extra <name> ...` as well.

`requirements.txt` lists the same direct dependencies for pip users, but `uv.lock` is the
reference: `pip install -r requirements.txt && pip install -e .` gives unpinned versions.

## Run

Always name the pipeline: a bare `kedro run` runs every pipeline, including all LLM steps.

1. **Setup** (once, or when the chunking changes; no LLM):
   ```
   uv run kedro run --pipelines eurlex_ingestion
   uv run kedro run --pipelines eurlex_chunking
   uv run kedro run --pipelines chunk_batching
   uv run kedro run --pipelines chunk_storage
   ```
   Structural chunks (one article / recital block / annex per chunk) and the batch manifest go
   to `data/02_intermediate/` and `data/03_primary/`.
2. **Generation → review → revision** per batch (LLM; checkpointed, resumable):
   ```
   uv run python scripts/run_ontology_batches.py --start-batch 0 --end-batch 9 --max-batches 10
   ```
   Flags: `--parallel`, `--review-rounds` (default 2), `--from-round N` (rerun completed
   batches from revision round N). State in `data/03_primary/chunk_batch_manifest.csv`;
   outputs in `data/04_feature/`.

   **Extraction agent** (alternative to the three LLM steps, DeepSeek only): `--mode agent`
   runs `pipelines/ontology_agent`, an LLM tool loop per chunk that can read the whole act
   (config `conf/base/parameters_ontology_agent.yml`, skills in `agent_skills*/`). It writes
   the same three tables, so merge, export and the scorer work, but its output skips part of
   the pipeline: no `source` / provenance on classes and rules (so no `prov:wasDerivedFrom`
   in the Turtle), no rule repair (`repair_rules`), no rules-only pass, no `to_add` items, no
   `change_log` column (so nothing goes to `removed_items`). Its `approved` is the agent's own
   check accepting the submission, not an independent review, so the review layers do not mean
   the same as in a pipeline run. Setup, API env and commands:
   `RUNNING_DEEPSEEK_AND_AGENT.md`.

   **API env for pipeline runs**: create it with `scripts/make_api_env_with_repair.py` (same
   flags as `make_api_env.py`, which it runs unchanged; `--repair-model` optional). It also puts
   the repair check (`repair` in `conf/base/globals.yml`) on the API model. With
   `make_api_env.py` alone that check stays on local Ollama, and without Ollama the values it
   would have repaired are removed.
3. **Merge → refinement → export**:
   ```
   uv run python scripts/run_ontology_merge.py                     # partitions not merged yet + global merge
   uv run python scripts/run_ontology_merge.py --force             # merge every partition again
   uv run python scripts/run_ontology_merge.py --skip-global       # partitions only, no global merge
   uv run python scripts/run_ontology_merge.py --max-partitions 1  # at most N partitions in this run
   ```
   Refined ontology `data/07_model_output/eurlex_odrl_ontology_refined.json`, Turtle
   `data/07_model_output/eurlex_odrl_ontology.ttl`, reports in `data/08_reporting/`
   (SHACL, merge coverage, refinement review queue, removed items). These hold only what
   passed review; the rest is in the unreviewed layer
   (`eurlex_odrl_ontology_unreviewed.json` / `.ttl`, which imports the core), with the
   reason of each chunk, until a person promotes it.
4. **Concept linking** (Wikidata + EuroVoc / EU corporate bodies; ReLiK, CC BY-NC-SA 4.0):
   ```
   uv run --extra linking python scripts/link_concepts.py index        # once
   uv run --extra linking python scripts/link_concepts.py link --apply # after every merge
   ```
   `--apply` re-runs refinement and export, so the links reach the refined JSON and the Turtle.
   Only links that compare names (gazetteer, exact label, ReLiK span equal to the name) are
   applied; links an LLM chose stay pending until a person accepts them (`accept_link`). With
   the links, the refinement merges spellings of one entity and lists the uncertain ones in
   `data/08_reporting/entity_candidates.json`.
   Without ReLiK: `link --no-relik --apply` (exact Wikidata labels). Settings:
   `conf/base/parameters_concept_linking.yml`.

Parameters live in `conf/base/parameters_<pipeline>.yml` (namespaced:
`--params ontology_generation.batch_id=5`); local overrides go in `conf/local/` (git-ignored).

## Evaluate

```
uv run python scripts/batch_report.py --candidates ... --reviews ... --revisions ... --refined ... --unreviewed ... \
    --refinement-report ... --merge-coverage ... --out report.json
uv run python scripts/make_annotation_sheet.py --n 120 --annotator A          # typing gold set
uv run python scripts/make_annotation_sheet.py --links --n 60 --annotator A   # link gold set
uv run python scripts/evaluate_ontology.py data/07_model_output/eurlex_odrl_ontology_refined.json \
    --gold data/08_reporting/annotation/annotation_sheet_A.csv \
    --link-gold data/08_reporting/annotation/link_sheet_A.csv
```

`batch_report.py` gives per-run metrics (rules per type, repairs and removals, review loop,
merge coverage, linked concepts). The annotation sheets are filled by people; scores avoid
comparing the gazetteer with itself (see `QUALITY_HARNESS.md`).

**Rule-level scores against the gold** (`evaluation/`: gold rules of 11 acts, frozen scorer,
paired comparison; details in `evaluation/README.md`, runs in `RUNNING_DEEPSEEK_AND_AGENT.md`).
Two steps of this project's own come before the scorer, which is never changed:

```
uv run python scripts/sample_batches.py          # batch range of each sample act for this chunking
SAMPLE=data/03_primary/eval_sample_batches.csv bash /tmp/run_sample.sh . <run> [kedro env]
uv run python scripts/export_scorer_run.py --source <run folder> --out <run folder>-scored
cd evaluation/scorer
uv run --no-project --with pandas --with scikit-learn --with tabulate python score_run.py \
    <name>=<run folder>-scored --out scores/<name>.md
```

- `sample_batches.py`: `evaluation/samples/t3_sample.csv` gives batch ids of the 2000/200
  window chunking; with the structural chunking the same ids hold other acts.
- `export_scorer_run.py`: the scorer reads a chunk's revision only when its last row is
  `revised`, otherwise the candidate; here a chunk has one revision row per round and the
  latest is the final one (`skipped_not_required` after an approved revision, for example).
  The export keeps the latest round per chunk, marked so that the scorer reads it; agent rows
  are copied unchanged (agent runs are scored on their candidate).
- The judge (DeepSeek) is called only for pairs not in `evaluation/scorer/judge_cache.jsonl`;
  it needs `DEEPSEEK_API_KEY`.

## Human curation

`scripts/curation.py list|show|accept` reviews proposals written by the curation agent
(`uv run --extra agent python -m eurlex_ontology_generation.agent.mcp_server --root .`). The
agent never edits the ontology; only accepted decisions are applied by the refinement.
Decisions on the review layers: `promote_rule` / `reject_rule` (one rule of the unreviewed layer)
and `approve_chunk` (every element of a chunk goes to the core). Decisions on identity and
links: `merge_entities` / `keep_distinct` (the candidates in
`data/08_reporting/entity_candidates.json`), `accept_link` / `reject_link` / `set_link` (the
pending links of an entity). Typing and classes: `set_typing`, `promote_class`, `demote_class`,
`remove_rule`.

## View the ontology

A read-only Streamlit app shows the ontology being built: the entities, the relationships and
the rules, where each one comes from in the act, and whether it is confirmed (core layer) or not
(unreviewed layer, with the review's reasons).

```
uv run streamlit run src/eurlex_ontology_generation/viewer/app.py
uv run streamlit run src/eurlex_ontology_generation/viewer/app.py -- --root data/09_baseline/<run>
```

Without `--root` it reads the live outputs under `data/` (`ONTOLOGY_VIEWER_ROOT` sets the
default too). `--root` can also be a flat snapshot of a run: the refined and unreviewed JSON, the
refinement report, `entity_candidates.json`, the export summary, and the folders
`ontology_candidates/`, `ontology_reviews/`, `ontology_revisions/`, `removed_items/`,
`merge_coverage/` side by side. The sidebar switches between the live run and the snapshots in
`data/09_baseline/`. The run can come from any backend (Ollama on Colab, DeepSeek, Claude): the
view reads only the output files. A folder archived by `scripts/run_sample.sh` opens as it is
(`--root <runs dir>/<run>`). In agent runs (`--mode agent`) "approved" is the agent's own check,
not a review, and the `agent_final` row is the chunk's final ontology.

| Page | Shows |
|---|---|
| Overview | elements confirmed / not confirmed per type and per act, SHACL results, what each state means |
| Entities | classes and individuals with filters; per entity: state and reasons, Wikidata / EuroVoc links, quotes, rules and relationships |
| Relationships | relationships with filters and a graph (around an entity, one act, everything) |
| Rules | permissions, prohibitions and duties; per rule: party, action, asset, constraints, the source sentence in its chunk |
| Sources | per act and chunk: the chunk text with the extracted passages marked (green confirmed, red not), the review of each round |
| Progress | batches, chunks per step and review round, chunks not yet merged, items removed by the cleanup, curation decisions |

"Confirmed" means in the core layer: approved by a re-review (`approved`), promoted by a person
(`human_approved`) or used by a core rule (`referenced_by_core_rule`). Links chosen by a model,
possible duplicates and pending curation decisions are shown as notes; they do not change the
state. The app never writes: decisions are taken with the curation tools above. "Follow the
pipeline" in the sidebar reloads the page when a run writes new files; before the first merge
only Progress and Sources have something to show.

## One interface for the viewer and the review dashboard

`app.py` opens the ontology viewer and the non-fit review dashboard (`dashboard/app.py`) in one
app; the menu at the top switches between them.

```
uv run streamlit run app.py -- --root <run folder> --cards-dir <cards folder>
```

| Menu | App | Options | Writes |
|---|---|---|---|
| Ontology viewer | the read-only view described above (opens first) | `--root` | nothing |
| Non-fit review | a person reviews proposal cards for provisions the ODRL rule schema cannot hold | `--cards-dir`, `--source` | `decisions.jsonl` and `samples.jsonl` in the cards folder |

All options are optional and have the same defaults and environment variables as in the two apps
(`ONTOLOGY_VIEWER_ROOT`, `NONFIT_CARDS_DIR`, `NONFIT_SOURCE_DIR`). The cards folder is the output of
`python -m eurlex_ontology_generation.nonfit.propose`; without one, the dashboard says so and the
viewer still works. Each app runs unchanged and still starts on its own:

```
uv run streamlit run src/eurlex_ontology_generation/viewer/app.py -- --root <run folder>
uv run streamlit run dashboard/app.py -- --cards-dir <cards folder>
```

Switching keeps the page, the filters, the reviewer's name and unsaved text; the dashboard's
Category filter starts empty again. Reloading the browser page resets both apps, so check the
Reviewer field before deciding. If one of the apps gets a new input widget, add its key to the lists
in `app.py` to keep its value too.

## Tests

```
uv run pytest tests/ --ignore=tests/test_run.py --ignore=tests/pipelines --no-cov
uv run ruff check .
```

`tests/pipelines/*` are empty Kedro stubs and `tests/test_run.py` is template code. Exclude
them by path: a `-k "not test_run"` filter also deselects tests whose name contains `test_run`
(e.g. `test_run_act_keeps_order_and_carries_memory`).

## Layout

| Path | Content |
|---|---|
| `conf/base/` | parameters per pipeline, data catalog, LLM backend profiles (`globals.yml`) |
| `src/eurlex_ontology_generation/pipelines/` | Kedro pipelines (setup, generation, review, revision, merge, refinement, export) |
| `src/eurlex_ontology_generation/utils/` | shared code: chunking, LLM client, provenance, change log, repair, merge, linking, export |
| `src/eurlex_ontology_generation/resources/` | controlled vocabulary, gazetteer, SHACL shapes |
| `src/eurlex_ontology_generation/agent/` | curation agent (MCP server) and extraction agent (`extraction/`) |
| `src/eurlex_ontology_generation/viewer/` | read-only ontology viewer (Streamlit app, data layer, graph, progress) |
| `app.py` | one interface for the ontology viewer and the review dashboard |
| `dashboard/` | review dashboard for non-fit proposal cards (Streamlit app) |
| `scripts/` | orchestration, reports, evaluation, curation, linking, API envs (`make_api_env.py`, `make_api_env_with_repair.py`), sample runs (`run_sample.sh`) |
| `evaluation/` | gold rules, frozen scorer, paired comparison |
| `agent_skills/`, `agent_skills_lib002/` | skills of the extraction agent (default library; frozen library of its scored run) |
| `data/` | numbered Kedro data layers (mostly git-ignored) |
| `publish/w3id/` | redirects for the `https://w3id.org/eurlex-odrl/` namespace |
