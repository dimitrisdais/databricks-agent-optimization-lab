# Databricks Agent Optimization Lab

[![Hugging Face dataset](https://img.shields.io/badge/Hugging%20Face-dataset-FFD21E)](https://huggingface.co/datasets/dimitrisdais/multihiertt-reviewed-subset)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Medium article](https://img.shields.io/badge/Medium-article-000000?logo=medium)](https://medium.com/@dimitrisdais/optimizing-ai-agents-on-databricks-what-gepa-learns-and-how-to-guide-it-2ef79dd6ae40)

This project explores how to build a reproducible agent optimization workflow on **Databricks Free Edition**. It uses a real financial reasoning task and combines:

- Unity Catalog;
- Databricks-hosted foundation models;
- DSPy/GEPA;
- MLflow, including its Prompt Registry.

Together they evaluate, improve and version an agent's instructions.

The earlier [Financial Agent Harness Lab](https://github.com/dimitrisdais/financial-agent-harness-lab) improved a financial agent with a custom, evidence-driven optimizer. This lab takes the complementary route. Databricks provides execution, data, tracking and versioning, and open-source DSPy/GEPA does the optimizing. The lab then extends GEPA with two lightweight ideas from the earlier work: guidance for the reflection model, and a persistent memory of earlier optimization attempts.

The financial task makes the workflow concrete. The goal is not the best financial reasoning score. It is a workflow you can rerun and adapt to your own dataset, scorer, models and task. Everything here was built and run on Free Edition: serverless compute and hosted model endpoints, with no paid resources.

## How the workflow operates

![Agent optimization workflow on Databricks Free Edition: data from Hugging Face into Unity Catalog, a DSPy solver on hosted models, deterministic scoring, GEPA optimization, MLflow tracking and the Prompt Registry](assets/databricks_optimization_workflow.png)

*A reproducible agent optimization workflow combining DSPy and GEPA with Databricks-native data management, job orchestration, experiment tracking and prompt versioning.*

**The task.** Each question comes from the [reviewed MultiHiertt subset](https://huggingface.co/datasets/dimitrisdais/multihiertt-reviewed-subset), 120 questions in the original Train and Validation splits. A question gives the solver financial report paragraphs and several hierarchical tables. The solver must find the right numbers and compute one answer. A deterministic numerical scorer, ported unchanged from the harness lab, checks the answer against the reviewed reference. It is never asked whether an answer looks right.

**The workflow**, run as Lakeflow Jobs:

1. **Ingest.** The pinned dataset files are uploaded to a Unity Catalog Volume and checked against their hashes. They are then written to Delta tables. Solver inputs and references are in separate tables, so the solver never sees a reference.
2. **Optimize.** The solver is a DSPy program on a hosted `gpt-oss-120b` endpoint. GEPA optimizes its instructions on the 52 verified Train questions. The scorer's verdict is GEPA's metric and feedback.
3. **Evaluate.** The starting prompt and GEPA's selected prompt are each run once on all 60 Validation questions. Validation sits outside the optimization loop.
4. **Register.** Every distinct prompt becomes a version in the MLflow Prompt Registry, with its scores and a short description of what changed.

MLflow records the configuration, metrics, every candidate prompt, GEPA's logs, token counts and traces of the solver and reflection calls. Per-question verdicts go to Delta.

## Databricks components used

| Component                                    | Purpose here                                                                                                                                                        |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Unity Catalog: Volume and Delta tables       | The raw dataset files (Volume), and in Delta: questions, references, dataset manifest, per-question results, research memory                                        |
| Foundation Model APIs                        | Solver and reflection calls to a hosted endpoint (`databricks-gpt-oss-120b`), with settings logged per run                                                          |
| Serverless notebooks and Lakeflow Jobs       | Unattended execution of ingestion, optimization, evaluation and registration; the full campaign ran as one job of about 7.5 hours                                   |
| MLflow experiments and tracing               | Parameters, metrics, candidate prompts, GEPA logs, token use, retries and failed calls; traces of every solver and reflection call, stored in the MLflow experiment |
| MLflow Prompt Registry (in Unity Catalog)    | One versioned prompt holding every solver instruction, with scores, lineage tags, aliases and a version diff view                                                   |
| Declarative Automation Bundles, CLI, VS Code | The deployable project: job definitions, a `dev` and a `test` target, local development with one-way sync                                                         |
| DSPy and GEPA (open source)                  | The solver program and the optimizer                                                                                                                                |

**Prompt versioning.** The lab uses the MLflow Prompt Registry for versioning, lineage and governance of the solver instructions. Every prompt it produces is registered as a version of one prompt in Unity Catalog:

- the version description records what changed and how the prompt scored, for example "Preserve all shown digits when converting numbers to float · Train 51/60 (85%) · Val 38/60 (63%)";
- tags link each version to its parent prompt, MLflow run and hash;
- aliases mark the starting prompt and the prompt each optimization run selected.

Versions can be compared side by side:

![MLflow Prompt Registry comparing two versions of the solver prompt, with the text diff, version metadata and scores](assets/mlflow_prompt_registry_compare_versions.png)

*The MLflow Prompt Registry makes evolving solver instructions inspectable through version comparison, experiment metadata and associated evaluation results.*

## From default GEPA to two extensions

**What GEPA does.** GEPA runs the prompt on a sample of training questions and shows a reflection model the answers together with the scorer's feedback. It then asks the reflection model to write an improved prompt, and keeps the new prompt only if it scores better. "Default GEPA" here means GEPA as shipped in DSPy (`dspy.GEPA`), with its default reflection prompt.

### Terms

- **Step:** one GEPA cycle. The current prompt answers a sample of 10 Train questions; the reflection model proposes an improved prompt; the proposal is kept if it does better on the same sample, and is then scored on all 52 verified Train questions.
- **Candidate:** a prompt GEPA kept during a run.
- **Optimization run:** one GEPA session from a starting prompt, with a budget of 500 scored solver answers. At the end GEPA selects its best candidate.
- **Initial run:** the first optimization run, from the starting prompt. Its selected prompt is called the *initial GEPA prompt* below.
- **Configuration:** how the reflection model is instructed: default GEPA, or one of the three extended versions described below.
- **Run 1, run 2:** the same configuration run again with a different random seed. The seed decides which questions each step samples and which candidate GEPA tries to improve next, so two runs of one configuration explore differently.
- **Campaign:** one job that ran six optimization runs continuing from the initial GEPA prompt, then scored the selected prompts on Validation and registered them.

The results files and MLflow use short labels for the same things:

- `Run 0` is the initial run;
- `c0` and `c3` are the starting and initial GEPA prompts;
- each campaign run is a letter plus the seed, for example `M_s2`. The letters are A (default GEPA), G (generalization guidance), L (generalization + length guidance) and M (generalization + memory), so `M_s2` is generalization + memory, run 2.

### What default GEPA did

The initial run started from a 1,017-character prompt. Each prompt was scored once on all 60 questions of each split:

| Prompt              | Characters | Train | Validation |
| ------------------- | ---------: | ----: | ---------: |
| Starting prompt     |      1,017 | 39/60 |      34/60 |
| Initial GEPA prompt |      7,427 | 50/60 |      37/60 |

The Validation scores come from the campaign's evaluation, where all compared prompts were scored together. The initial run's own earlier evaluation scored the same two prompts 32/60 and 34/60. These are results from one completed experiment, not a leaderboard. The Train gain carried over to Validation only in part, and the prompt grew more than sevenfold.

Much of that growth was rules written around individual Train questions. For example, the initial GEPA prompt says to use a stated percent "(e.g., 'Fuel surcharge in 2014 increased 6%')". It also refers to an "Example 1" that the prompt does not contain.

Two other observations from the initial run:

- 3 of the 12 reflection outputs were cut off at the output-token limit (8,192 tokens). The campaign raised the limit to 16,384 and rejects a cut-off output before spending any scoring on it.
- A proposal could win its 10-question sample and then lose on the full Train set ([examples](results/campaign_2026-12/examples.md)).

This is a known pattern:

- [DSPy issue #10484](https://github.com/stanfordnlp/dspy/issues/10484) requests a way to give the reflection model guidance, citing prompt growth, example-specific rules and weaker generalization.
- The [GEPA FAQ](https://gepa.dev/guides/faq/) discusses example-specific learning, and notes that brevity is not an optimization objective by default.
- [Decagon](https://webflow2.decagon.ai/blog/optimizing-gepa-for-production) and [Dropbox](https://dropbox.tech/machine-learning/optimizing-dropbox-dash-relevance-judge-with-dspy) describe related production experience.

These are other teams' experiences; they do not show that the same change helps on this task.

### Guidance and memory for the reflection step

Three texts are involved:

- **Solver prompt:** the instruction being optimized.
- **Metric feedback:** what the scorer reports on each answer.
- **Reflection prompt:** the instruction GEPA gives its reflection model when asking it to propose a better solver prompt.

The extensions change only the reflection prompt. They plug into DSPy's `instruction_proposer` hook ([src/lab/proposer.py](src/lab/proposer.py)), which reuses GEPA's own reflection template and output parsing.

GEPA's algorithm is unchanged: its sample-based acceptance, candidate pool, Pareto selection and budget all work as before, and so does the task metric. Before each campaign run starts, the code verifies that with guidance switched off it produces exactly GEPA's default reflection prompt (a parity check). A local test checks the same.

![Extending GEPA with guidance and memory: reflection guidance and research memory feed the reflection model, while GEPA's evaluation and selection stay unchanged](assets/gepa_guidance_and_memory.png)

*Reflection guidance and persistent research memory enrich the context available to GEPA when proposing prompt improvements, while preserving its underlying evaluation and candidate selection mechanisms.*

The campaign compared four configurations. All continued from the initial GEPA prompt with the same budget:

| Configuration                    | Reflection prompt                                                                                                                                                    | Question                                        | Runs |
| -------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- | ---: |
| Default GEPA                     | Unchanged                                                                                                                                                            | What does another default run achieve?          |    1 |
| Generalization guidance          | One paragraph of the default replaced by guidance toward transferable reasoning and away from question-specific rules ([text](prompts/reflection_generalisation.md)) | Does guidance reduce question-specific growth?  |    2 |
| Generalization + length guidance | Generalization guidance plus soft compactness guidance ([text](prompts/reflection_compactness.md))                                                                   | Can the optimizer keep instructions shorter?    |    1 |
| Generalization + memory          | Generalization guidance plus a research memory of earlier proposals and their measured outcomes ([header](prompts/reflection_memory.md))                             | Does reusing earlier experimental results help? |    2 |

**Research memory** is extra context for the reflection model, not retrieval for the solver. GEPA already keeps its own candidate history. Memory adds what that history does not say: what each earlier proposal changed, and what happened when it was tested. Each record has two parts:

- **Parsed from GEPA's log:** the parent's full Train score, the sample scores, and whether the proposal was accepted, rejected or failed.
- **Written by the model:** a one-sentence summary of the change.

Records are stored in a Delta table and kept separate per campaign and per run. Each memory run starts from the initial run's records and adds its own as it goes. It never sees another run's records or anything from Validation. The [workflow guide](docs/WORKFLOW.md) shows a real record.

## Findings

The campaign ran unattended as one job of about 7.5 hours, with no failed model calls. The endpoint returned rate limits 117 times; each was retried after a wait and succeeded. The pacing and retry setup that keeps a long job within Free Edition limits is described in [Setup, section 9](docs/SETUP.md#9-free-edition-limits-and-how-the-lab-handles-them). Every prompt was then scored once on all 60 Validation questions:

| Prompt                                  | Characters | vs initial GEPA prompt | Train | Validation |
| --------------------------------------- | ---------: | ---------------------: | ----: | ---------: |
| Starting prompt                         |      1,017 |                        | 39/60 |      34/60 |
| Initial GEPA prompt                     |      7,427 |                        | 50/60 |      37/60 |
| Default GEPA, run 1                     |      9,829 |                   +32% | 46/60 |      37/60 |
| Generalization guidance, run 1          |      7,744 |                    +4% | 51/60 |      38/60 |
| Generalization guidance, run 2          |      6,800 |                    −8% | 47/60 |      36/60 |
| Generalization + length guidance, run 1 |      5,135 |                   −31% | 44/60 |      38/60 |
| Generalization + memory, run 1          |      7,045 |                    −5% | 45/60 |      37/60 |
| Generalization + memory, run 2          |      6,279 |                   −15% | 50/60 |      40/60 |

What the evidence supports:

- **Transfer is partial.** Every optimized prompt scored 36–40/60 on Validation versus 34/60 for the starting prompt. That is a smaller gain than on Train, and the runs cannot be reliably ranked.
- **Guidance affected length.** Four of the five guided runs ended shorter than the initial GEPA prompt, by 5–31%, while the default GEPA run grew by 32%. The difference in length between runs with and without guidance is the clearest result. The experiments do not show that length caused any accuracy difference, or that a guided configuration is more accurate.
- **Memory gave the best Validation score, but not consistently.** The highest Validation score, 40/60, came from a memory run. The other memory run scored 37/60, and the two generalization-only runs 38/60 and 36/60. With two runs per configuration, this is promising rather than conclusive.
- **Single runs vary.** The initial GEPA prompt scored 50/60 on Train in the initial run, but 42–46/60 when each campaign run re-scored it at its start. Differences of a few questions between prompts are within that range.
- **Guidance can turn an example-specific rule into a general one.** The initial GEPA prompt contains a rule written for one Train question: use the percent the text states (e.g. "Fuel surcharge … increased 6%"). The default GEPA run and both memory runs kept that rule. Generalization guidance, run 1, reversed it but still tied it to an example. The generalization + length run rewrote it as a general rule without any example: compute from the exact numbers when they are present. Which version a run ends up with depends on which Train questions the reflection model sees ([examples](results/campaign_2026-12/examples.md)).

**Results package.** [results/campaign_2026-12/](results/campaign_2026-12/) holds:

- the eight prompts;
- per-prompt scores;
- every candidate and every reflection proposal;
- the run manifest: dataset hashes, endpoints, package versions, settings, seeds, times and call counts;
- worked examples.

It was exported from saved MLflow records, with no new model calls.

**Possible next steps (not implemented):**

- repeat evaluations before promoting a prompt;
- consolidate memory records into reusable principles;
- treat prompt length as a second optimization objective.

## Quickstart

You need a Databricks workspace (Free Edition works), the [Databricks CLI](https://docs.databricks.com/dev-tools/cli/install) and Python 3 with `pyyaml` locally for the dataset download.

```bash
git clone https://github.com/dimitrisdais/databricks-agent-optimization-lab.git
cd databricks-agent-optimization-lab
databricks auth login --host <your-workspace-url>
databricks bundle validate
databricks bundle deploy
```

1. **Check the workspace.**
   - Run [notebooks/00_preflight.py](notebooks/00_preflight.py) on serverless compute.
   - Then run the synthetic end-to-end smoke test, which covers baseline, MLflow, Delta and a small GEPA run: `databricks bundle run phase0_smoke`.
2. **Load the data.**
   - Run `python scripts/download_dataset.py` to download the pinned files and check their hashes.
   - Upload them to a Volume, then run `databricks bundle run ingest_dataset`.
3. **Initial run.** `databricks bundle run optimise` runs default GEPA on Train, then evaluates on Validation.
4. **Campaign.** `databricks bundle run campaign` runs the six optimization runs, the Validation evaluation and the prompt registration. It finds the latest valid initial run automatically.

[docs/SETUP.md](docs/SETUP.md) has the full commands, settings, permissions, test runs and Free Edition limits. [docs/WORKFLOW.md](docs/WORKFLOW.md) explains each step and where its results go.

## Adapting to your own task

The Databricks part is reusable as it is: jobs, Delta, MLflow tracking, registry and bundle. To use it on another task, replace:

| What                                       | Where                                                                                                                                                                                                                      |
| ------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Dataset and solver inputs                  | [scripts/download_dataset.py](scripts/download_dataset.py), [notebooks/02_ingest_dataset.py](notebooks/02_ingest_dataset.py), [src/lab/data.py](src/lab/data.py), `to_example` in [src/lab/program.py](src/lab/program.py) |
| Solver signature and starting instructions | `FinancialQA` and `STARTING_INSTRUCTIONS` in [src/lab/program.py](src/lab/program.py)                                                                                                                                      |
| References, scorer and feedback text       | [src/lab/scoring.py](src/lab/scoring.py), [src/lab/numerical_match.py](src/lab/numerical_match.py), `make_gepa_metric` in [src/lab/program.py](src/lab/program.py)                                                         |
| Models, budget, pacing and retries         | [config/lab.yml](config/lab.yml) (endpoints, `optimisation`, `campaign`)                                                                                                                                                   |
| Reflection guidance and memory             | [prompts/](prompts/) texts and `campaign.arms` in [config/lab.yml](config/lab.yml)                                                                                                                                         |
| Catalog, schema, profile, initial run      | `config/lab.local.yml` (personal overrides, not committed), [databricks.yml](databricks.yml)                                                                                                                               |

## Repository layout

```text
databricks.yml        bundle: targets, sync, variables
config/lab.yml        project settings (overlaid by your config/lab.local.yml)
resources/            Lakeflow job definitions
notebooks/            00 preflight, 01 smoke test, 02 ingest, 03 optimize, 04 evaluate,
                      05-07 campaign, 08 register prompts
src/lab/              data, solver, scorer, LM pacing, proposer, research memory, registry
prompts/              reflection guidance and memory texts
scripts/              dataset download, results export
tests/                local tests
data/                 12 synthetic smoke-test questions
results/              exported campaign results
assets/               figures
```

## References and credits

- **Article on this project:** [Optimizing AI agents on Databricks: what GEPA learns and how to guide it](https://medium.com/@dimitrisdais/optimizing-ai-agents-on-databricks-what-gepa-learns-and-how-to-guide-it-2ef79dd6ae40).
- **Previous work:** [Financial Agent Harness Lab](https://github.com/dimitrisdais/financial-agent-harness-lab), with the [article](https://medium.com/@dimitrisdais/can-ai-agents-improve-their-own-harness-lessons-from-financial-reasoning-0a07f773dbd4) on it. It is the source of the task, the reviewed references, the scorer and the research-memory idea.
- **Dataset:** [MultiHiertt reviewed subset](https://huggingface.co/datasets/dimitrisdais/multihiertt-reviewed-subset), derived from [MultiHiertt](https://github.com/psunlpgroup/MultiHiertt) (Zhao et al., ACL 2022). See the dataset card for license and review policy.
- **Optimizer:** [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://arxiv.org/abs/2507.19457); [DSPy](https://github.com/stanfordnlp/dspy); [GEPA FAQ](https://gepa.dev/guides/faq/); [DSPy issue #10484](https://github.com/stanfordnlp/dspy/issues/10484).
- **Practitioner reports:** [Decagon, Optimizing GEPA for production](https://webflow2.decagon.ai/blog/optimizing-gepa-for-production); [Dropbox, Optimizing Dash's relevance judge with DSPy](https://dropbox.tech/machine-learning/optimizing-dropbox-dash-relevance-judge-with-dspy).
- **Databricks docs:** [Free Edition limitations](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations), [Foundation Model APIs limits](https://docs.databricks.com/aws/en/machine-learning/foundation-model-apis/limits), [MLflow Prompt Registry](https://docs.databricks.com/aws/en/mlflow3/genai/prompt-version-mgmt/prompt-registry), [Declarative Automation Bundles](https://docs.databricks.com/aws/en/dev-tools/bundles).

Tested with DSPy 3.0.4, GEPA 0.0.17, MLflow 3.19.0 and serverless environment 4 (Python 3.12). Other versions may behave differently, in particular GEPA's reflection template, which the proposer checks.

**License:** MIT, see [LICENSE](LICENSE). The scorer is ported from the Financial Agent Harness Lab (MIT).
