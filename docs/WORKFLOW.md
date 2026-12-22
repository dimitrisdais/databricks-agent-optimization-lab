# Workflow: how it works and how to adapt it

This guide follows the data through the lab:
- the notebooks in run order;
- the GEPA metric and the proposer hook;
- where each result lands.

For setup and commands, see [SETUP.md](SETUP.md). For the story and findings, see the [README](../README.md).

**Terms.** The initial run, configurations, run 1 and run 2 and the campaign are defined in the [README](../README.md#terms), which also lists the short labels used in the code and MLflow (`Run 0`, `c0`, `c3`, `M_s2`).

## Data

```text
Hugging Face (pinned revision)
  → scripts/download_dataset.py        local copy, SHA-256 checked
  → UC Volume  /Volumes/<catalog>/<schema>/raw/reviewed-v1/{train,validation}.jsonl
  → notebooks/02_ingest_dataset.py     hashes checked again
  → Delta  mh_questions   uid, question, paragraphs, tables (raw HTML), original_split   → solver
           mh_references  published answer and evidence, review_status, reviewed answer,
                          unit, alternatives, review reasoning                           → scorer only
           mh_manifest    repo, revision, file hashes, record counts                     → provenance
```

**The solver never sees a reference.** [src/lab/data.py](../src/lab/data.py) joins the questions with their review status only to select records. `to_example` in [src/lab/program.py](../src/lab/program.py) passes the solver just `question`, `paragraphs` and `tables`. References are read by the scorer, and for Train questions by GEPA's metric feedback.

**Splits and review statuses.** The original MultiHiertt splits are kept as they are: 60 Train and 60 Validation.

| Status | Train | Validation | Used for |
|---|---:|---:|---|
| verified | 52 | 54 | GEPA's training and selection set (Train); headline score |
| open | 4 | 3 | Reported separately; scored against alternatives only |
| mechanical_only | 4 | 3 | Reported separately; scored against the published answer |

Full-set scores are out of 60 and include all three statuses. Which statuses GEPA uses is set by `evaluation.primary_statuses` in [config/lab.yml](../config/lab.yml). The [dataset card](https://huggingface.co/datasets/dimitrisdais/multihiertt-reviewed-subset) explains the review policy.

**Scoring.** `scoring-v1` ([src/lab/scoring.py](../src/lab/scoring.py), [src/lab/numerical_match.py](../src/lab/numerical_match.py)) is ported unchanged from the Financial Agent Harness Lab. It is deterministic: numerical matching with rounding, unit and format tolerance. An answer of `UNRESOLVED` counts as an abstention, and an answer that cannot be parsed as one number counts as invalid. Both are scored as not correct.

## The solver and the GEPA metric

The solver is `dspy.ChainOfThought(FinancialQA)`, one model call without tools:
- `FinancialQA` takes question, paragraphs and tables, and returns the answer.
- The starting instruction is `STARTING_INSTRUCTIONS`: the harness lab's solver prompt, minus its tool and sandbox lines. This is the 1,017-character starting prompt.

GEPA optimizes the instruction text only.

`make_gepa_metric` returns a score of 1 or 0 and a feedback text:
- **Correct:** `Correct (scoring-v1 match: ...)`.
- **Incorrect:** the reason, the given answer, the accepted reference(s) and the reviewer's explanation of the reference.

The reflection model sees this feedback for each question in the minibatch. It is the route by which question-specific facts reach the solver prompt: the reflection model can copy them in.

## Notebooks in run order

| # | Notebook | Job / task | What it does |
|---|---|---|---|
| 00 | `00_preflight.py` | (interactive) | Workspace capability checks |
| 01 | `01_phase0_smoke.py` | `phase0_smoke` | Synthetic end-to-end test, including a small GEPA run |
| 02 | `02_ingest_dataset.py` | `ingest_dataset` | Volume → Delta |
| 03 | `03_optimise.py` | `optimise` / `optimise` | Initial run: GEPA, then the Train table |
| 04 | `04_evaluate.py` | `optimise` / `evaluate` | Starting and selected prompt on Validation |
| 05 | `05_campaign_prepare.py` | `campaign` / `prepare` | Research-memory snapshot from the initial run |
| 06 | `06_campaign_arm.py` | `campaign` / `A_s1` … `M_s2` | One optimization run of one configuration |
| 07 | `07_campaign_evaluate.py` | `campaign` / `evaluate_core`, `evaluate_extra` | Frozen prompts on Validation |
| 08 | `08_register_prompts.py` | `campaign` / `register`; `register_prompts` | Prompt Registry |

Notebooks read shared settings with `load_config` ([src/lab/config.py](../src/lab/config.py)). Job parameters such as `campaign_id`, `arm`, `seed` and `limit` override the run-settings cell at the top of each notebook. Each notebook installs [requirements.txt](../requirements.txt) in its first cell.

### 03: the initial run (default GEPA)

- `dspy.GEPA` runs with:
  - the 52 verified Train questions as both `trainset` and `valset`;
  - `max_metric_calls: 500`;
  - `reflection_minibatch_size: 10`;
  - `seed: 0`, one thread.

  The solver and reflection models are both `databricks-gpt-oss-120b` at temperature 0, wrapped in `PatientLM` ([src/lab/lm.py](../src/lab/lm.py)).
- After the run, each candidate GEPA kept is also run once on the 8 open and mechanical-only Train questions. Together with GEPA's own scores on the 52 verified questions, this gives every candidate a score out of 60. That is the **Train table**.
- **Validity:** if any model call failed after all retries, the run is tagged `valid=false` and stops. GEPA would otherwise have scored that question as wrong.

### 04: Validation

Only two prompts are run on the 60 Validation questions: the starting prompt and GEPA's selected prompt. So Validation cannot be used to choose between candidates.

### 05–08: the campaign

1. **`prepare` (05)**
   - Finds the initial run (see [SETUP, "Which initial run"](SETUP.md#7-the-campaign)) and checks the hash of the initial GEPA prompt.
   - Parses the initial run's GEPA log into one memory record per proposal. Each record holds the parent, the sample scores, the outcome and the full Train score.
   - Adds a one-sentence summary of each change, made from the diff in a few batched model calls (`memory_summary_batch: 6`).
   - Writes the snapshot to Delta `research_memory` (`source = run0`) and logs it to MLflow, along with each configuration's reflection template.
2. **Optimization runs (06)**
   - Each run continues from the initial GEPA prompt with GEPA's normal settings and its own seed. Only the proposer differs between configurations ([below](#proposer-hook-guidance-and-memory)).
   - The reflection cap is `campaign.reflection_max_tokens: 16384`.
   - Each run logs every reflection prompt and output, all proposals with their outcomes, and all candidates. Each candidate gets a Train table, as in the initial run, and a short label for the registry.
3. **Evaluate (07)**
   - Collects the starting prompt, the initial GEPA prompt and each valid run's selected prompt, removes duplicates by hash, and skips any prompt already evaluated in this campaign.
   - Runs the rest on all 60 Validation questions, interleaved per question.
   - Reports scores by status, and fixed/broken questions against the starting and initial GEPA prompts.
   - Nothing here feeds back into any optimization run.
4. **Register (08)**
   - Registers every distinct prompt of the initial run and the campaign runs as versions of `<catalog>.<schema>.mh_solver` ([below](#prompt-registry)).

## Proposer hook: guidance and memory

DSPy 3.0.4's `dspy.GEPA(instruction_proposer=...)` lets you replace the step that writes a new instruction. `GuidedProposer` ([src/lab/proposer.py](../src/lab/proposer.py)) keeps GEPA 0.0.17's own `InstructionProposalSignature`, which provides the template, the rendering of the minibatch with its feedback, and the extraction of the new instruction from the output. It calls the reflection model the same way DSPy's default path does.

The proposer changes only the reflection template:

| Configuration (letter) | Template change |
|---|---|
| Default GEPA (`A`) | None. With no guidance the template is byte-identical to GEPA's default (`parity_check`, run at the start of every campaign run and in `tests/test_campaign.py`) |
| Generalization guidance (`G`) | Replaces this default paragraph with [reflection_generalisation.md](../prompts/reflection_generalisation.md): *"Identify all niche and domain specific factual information about the task and include it in the instruction…"* |
| Generalization + length guidance (`L`) | Generalization guidance, followed by [reflection_compactness.md](../prompts/reflection_compactness.md) |
| Generalization + memory (`M`) | Generalization guidance, plus a memory block inserted before *"Your task is to write a new instruction for the assistant."* |

`build_template` raises an error if the default paragraph or that anchor sentence is not found exactly once. With another GEPA version, guidance therefore fails loudly instead of silently changing nothing.

**Kept unchanged in every configuration:**
- GEPA's candidate selection, minibatch sampling and acceptance test, which checks a proposal beats its parent on the same 10 questions;
- full evaluation of accepted proposals, the Pareto frontier and the budget;
- the metric.

**One reliability rule applies to every configuration in the campaign, including default GEPA.** A reflection output cut off at the token cap, or an instruction shorter than `min_proposal_chars: 200`, raises `ProposalFailed`. GEPA logs the error and skips the iteration, so no metric calls are spent on a broken proposal.

### Research memory

GEPA already keeps a candidate pool with scores and parents. What it does not give the reflection model is a history of past attempts: what earlier proposals changed and how they did when tested. Memory supplies that history, as extra context for the reflection model only. The solver never sees it.

**What a record holds** ([src/lab/research_memory.py](../src/lab/research_memory.py), Delta table `research_memory`):
- **Facts parsed from GEPA's log:**
  - parent index, hash, length and full Train score;
  - proposal hash and length;
  - parent and proposal scores on the 10-question sample;
  - the outcome: `accepted`, `rejected_sample`, `proposal_failed`, `passed_sample` (full evaluation not finished) or unknown;
  - the full Train score if measured.
- **Written by the model:** `change_summary`, one sentence describing the diff. It describes what changed, not why it worked.

**What the reflection model sees.** Up to `memory_max_records: 10` records, chosen by `select`:
- first, records about the current instruction, most recent first;
- then the most recent others;
- shown in chronological order.

Each record says whether it produced the current instruction or was tried on it. The header ([reflection_memory.md](../prompts/reflection_memory.md)) says that a sample result is weak evidence and that records describe experiments, not facts.

A real record, as the generalization + memory runs saw it:

```text
- [run0-it8] Change to 5,297-character instructions (43/52 on full Train): Introduced a markdown header and renamed
  the document, expanded the description of the question and paragraph inputs, and changed the answer-format rule
  to allow comma-separated lists while removing unit instructions. [...] This change produced the current instructions.
  Result: passed the sample (8 vs 6 correct on the sample); full Train 45/52 vs parent 43/52; resulting prompt
  7,427 characters.
```

The [results examples](../results/campaign_2026-12/examples.md) show the full record and a proposal that won its sample but lost on full Train.

**Scope.**
- Each generalization + memory run starts from the campaign's frozen snapshot of the initial run (`campaign_id`, `snapshot_id`). It adds its own proposals as they happen, and their outcomes fill in as GEPA's log reports them.
- Runs never see each other's records, and Validation never enters memory.
- Every run, not only the memory runs, records its proposals to Delta and MLflow, so the history is complete. Only the memory runs show the records to the reflection model.
- If a summary call fails, the record is kept with "(no summary)" and the error is logged.

**What memory is not.** It is not a store of lessons the optimizer has learned. It holds observed outcomes and short descriptions of changes. Distilling those into general principles is a possible next step; the lab does not do it.

## Where results go

**MLflow experiment** `<project folder>/experiments/financial-agent-lab`. Tags tie the runs of one job together: `campaign_id` (the job run id), `role` (`prepare`, `arm`, `evaluate`, `register`), `arm` (configuration letter), `seed`, `label` and `valid`.

| Run name | Contents |
|---|---|
| `<batch>-gepa` | Parameters, `gepa_candidates.json` (all candidates, parents, scores, `best_idx`), candidate texts, GEPA log, `model_call_stats.json` |
| `<batch>-train-table` | `train_table.json`: every candidate on all 60 Train questions |
| `<batch>-<baseline\|selected>-validation` | Validation scores of one prompt |
| `<campaign>-prepare` | `memory_snapshot.json`, original and per-configuration reflection templates |
| `<campaign>-<arm>_s<seed>` | All of the above for that optimization run, plus `reflection/iter_NNN_prompt.md` and `_output.txt`, `proposal_records.json`, `candidate_labels.json`, token and retry metrics |
| `<campaign>-validation-<stage>` | Validation of the frozen prompts, paired comparisons |
| `<campaign>-register` | What was registered |

**Traces.** `mlflow.dspy.autolog()` records a trace of each solver and reflection call in this experiment. They were not stored in Unity Catalog trace tables. The preflight tests whether a workspace supports that; the runs here used the experiment.

**Delta.**
- **`mh_eval_results`:** one row per question per evaluation. Columns include `batch_id` (the initial run's batch or `campaign_id`), `candidate`, and `eval_set` (`train_gepa`, `train_other`, `validation`). Each row also holds the answer, `correct`, `match`, `latency_ms`, `error`, `trace_id` and `instructions_sha256`.
- **`research_memory`:** the memory records.

Join the two on `instructions_sha256` and the run ids.

**Hashes.** Every prompt is identified by the SHA-256 of its text (`instructions_sha256`, the registry tag `sha256`). The campaign checks the initial GEPA prompt's hash before every optimization run, and the [results package](../results/campaign_2026-12/) keeps the first 12 characters.

### Prompt registry

`register` ([src/lab/prompt_registry.py](../src/lab/prompt_registry.py)) registers each distinct prompt text once, as a version of `<catalog>.<schema>.mh_solver`:
- **Description:** a short model-written label of what changed against its parent, plus its scores, for example `Preserve all shown digits when converting numbers to float · Train 51/60 (85%) · Val 38/60 (63%)`.
- **Tags:** `sha256`, `source` (run:candidate), parent, `arm` (configuration letter), seed, chars, `train`, `val`, campaign and MLflow run id. A Validation score measured later is added to an existing version.
- **Aliases:**
  - `start` (the starting prompt);
  - `run0` (the initial GEPA prompt);
  - one per campaign run, for its selected prompt, e.g. `g_s1` for generalization guidance, run 1.
- **Experiment link:** the prompt is linked to the experiment, so it appears on the experiment's **Prompts** tab.

Load a version in code with `mlflow.genai.load_prompt("prompts:/<catalog>.<schema>.mh_solver@g_s1")`. Compare versions side by side in the registry UI.

## Adapting

| Change | Where | Notes |
|---|---|---|
| Dataset | `download_dataset.py`, `02_ingest_dataset.py`, `dataset.py` (`SOLVER_FIELDS`, checks) | Keep solver inputs and references in separate tables |
| Solver inputs and output | `FinancialQA`, `to_example` in `program.py` | Any DSPy signature; GEPA optimizes its instructions |
| Starting instruction | `STARTING_INSTRUCTIONS` in `program.py` | |
| Scorer and feedback | `scoring.py`, `make_gepa_metric` | Feedback is what reflection learns from; put in it only what may end up in the prompt |
| Which questions GEPA uses | `evaluation.primary_statuses` | |
| Models | `solver_endpoint`, `reflection_endpoint`; `solver_max_tokens`, `campaign.reflection_max_tokens` | Reasoning models count hidden reasoning as output tokens |
| Budget and pacing | `optimisation.max_metric_calls`, `reflection_minibatch_size`, `min_call_interval_s`, retry settings | Check your endpoint's limits before raising concurrency |
| Guidance | Texts in [prompts/](../prompts/); configurations in `campaign.arms` | Set `generalisation`, `compactness`, `memory` per configuration |
| Memory size | `campaign.memory_max_records`, `memory_summary_batch` | |
| Configurations and runs | Tasks in [resources/campaign.job.yml](../resources/campaign.job.yml) | Each task passes `arm` (configuration letter) and `seed` |
| Campaign start | `config/lab.local.yml` `campaign.start_*`, or automatic | |

The reflection templates are tied to GEPA 0.0.17. If you upgrade GEPA, run `tests/test_campaign.py`. If the parity check fails, update `DEFAULT_PARAGRAPH` and `TASK_ANCHOR` in `proposer.py` to match the new template.
