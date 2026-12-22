# Setup: run it in your own workspace

This guide takes you from an empty Databricks workspace to a full campaign. The project was developed and run on Databricks Free Edition with the versions listed at the end. Deploying to a fresh account has not been tested end to end; the steps below are the ones used in the original workspace, written without its personal settings.

**Terms.** The initial run, configurations, run 1 and run 2 and the campaign are defined in the [README](../README.md#terms), which also lists the short labels used in the code and MLflow (`Run 0`, `c0`, `c3`, `M_s2`).

## 1. Prerequisites

- **A Databricks workspace.** [Free Edition](https://www.databricks.com/learn/free-edition) is enough: serverless compute, the `workspace` catalog and hosted foundation model endpoints.
- **Model endpoint.** The pay-per-token endpoint `databricks-gpt-oss-120b`, used as both solver and reflection model. Check that it appears on your workspace's **Serving** page. To use another endpoint, see [section 3](#3-configure).
- **[Databricks CLI](https://docs.databricks.com/dev-tools/cli/install)** with bundle support; tested with v1.32.0.
- **Local Python 3** with `pyyaml`, for the dataset download. Running the tests locally needs Python 3.12 ([section 8](#8-local-tests)).
- **Optional:** the Databricks extension for VS Code, for syncing and running notebooks from the editor.

Nothing is provisioned beyond schemas, a Volume, Delta tables, an MLflow experiment, one registered prompt and the jobs. There are no warehouses, serving endpoints or vector indexes, and no paid resources.

## 2. Authenticate and deploy

```bash
git clone https://github.com/dimitrisdais/databricks-agent-optimization-lab.git
cd databricks-agent-optimization-lab
databricks auth login --host <your-workspace-url>   # creates or updates a profile in ~/.databrickscfg
```

The bundle uses the CLI profile `DEFAULT`. If your profile has another name, change `profile:` under both targets in [databricks.yml](../databricks.yml).

```bash
databricks bundle validate
databricks bundle deploy          # target dev (default)
```

**What deployment creates**
- **The project folder** `/Workspace/Users/<you>/databricks-agent-optimisation-lab`, with the synced source (bundle and folder names use the spelling `optimisation`). Bundle state goes in a hidden `.bundle` folder.
- **Five jobs**, prefixed `[dev <your name>]` because the target is in development mode:

| Job key | Notebook(s) | Purpose |
|---|---|---|
| `phase0_smoke` | 01 | Synthetic end-to-end smoke test |
| `ingest_dataset` | 02 | Dataset from the Volume into Delta |
| `optimise` | 03 → 04 | The initial run: default GEPA on Train, then Validation |
| `campaign` | 05 → 06 (×4) → 07 → 06 (×2) → 07 → 08 | Six optimization runs, Validation, prompt registration |
| `register_prompts` | 08 | Prompt registration for an earlier campaign |

**What the notebooks create on first use, in `<catalog>.<schema>`**
- the schema itself;
- Delta tables;
- the MLflow experiment `<project folder>/experiments/financial-agent-lab`;
- the registered prompt `mh_solver`.

The only object you create by hand is the Volume ([section 5](#5-load-the-dataset)).

**Sync is one-way**, from local to workspace. Edit locally, then run `databricks bundle deploy` or `databricks bundle sync --watch`. Edits made in the workspace are overwritten.

## 3. Configure

Settings are in two files:
- **[config/lab.yml](../config/lab.yml) (committed):** catalog, schema, endpoints, dataset pin, GEPA budget, pacing, campaign configurations.
- **`config/lab.local.yml` (yours, gitignored):** personal overrides. They are deep-merged over `lab.yml` by `load_config` ([src/lab/config.py](../src/lab/config.py)). The bundle still syncs this file to your workspace, so the notebooks see it.

```bash
cp config/lab.local.example.yml config/lab.local.yml
```

Set only what differs from `lab.yml`. Typical overrides:
- **`catalog`, `schema`:** defaults `workspace` and `financial_agent_lab`.
- **`solver_endpoint`, `reflection_endpoint`:** any chat endpoint that LiteLLM's `databricks/` provider can call.
- **`campaign.start_*`:** to pin the campaign to a particular initial run ([section 6](#6-the-initial-run-default-gepa)).

**Permissions.** On Free Edition you own the `workspace` catalog. In other workspaces you need:
- `USE CATALOG` and `CREATE SCHEMA` on the catalog, or an existing schema where you can create tables, volumes and prompts (registered prompts are Unity Catalog objects in the schema);
- permission to query the model endpoint.

## 4. Check the workspace (Phase 0)

1. **Preflight.** Open [notebooks/00_preflight.py](../notebooks/00_preflight.py) in the workspace, attach serverless compute and run all cells. It checks:
   - the pinned packages and Spark SQL;
   - Unity Catalog/Delta create, read and update;
   - one solver call and one reflection call;
   - a DSPy prediction;
   - MLflow tracking, artifacts, tracing and evaluation;
   - Prompt Registry write and read;
   - whether traces can be stored in Unity Catalog. That needs a SQL warehouse; without one, the notebook reports the experiment-backed fallback.

   Read-only listing checks cover Jobs, AI Search, Apps and Genie. Test objects go to `preflight_schema` and are kept for inspection. The notebook ends with a status table and links, and raises an error if any check is not passing.
2. **Smoke test.** Runs 12 synthetic questions end to end. It ingests them into Delta, takes one prediction, scores a baseline, runs native MLflow evaluation, and finishes with a small GEPA run (`gepa_metric_budget: 20`):

   ```bash
   databricks bundle run phase0_smoke
   ```

   Success: the job finishes and the experiment contains the baseline and GEPA runs. No accuracy gain is expected.

## 5. Load the dataset

The [MultiHiertt reviewed subset](https://huggingface.co/datasets/dimitrisdais/multihiertt-reviewed-subset) is pinned in `config/lab.yml` to one Hugging Face revision and the SHA-256 of both files. The files are not stored in this repository.

```bash
python scripts/download_dataset.py          # → data/raw/reviewed-v1/ (gitignored), hashes checked
databricks schemas create financial_agent_lab workspace     # skip if the smoke test already created it
databricks volumes create workspace financial_agent_lab raw MANAGED
databricks fs mkdir dbfs:/Volumes/workspace/financial_agent_lab/raw/reviewed-v1
databricks fs cp data/raw/reviewed-v1/train.jsonl dbfs:/Volumes/workspace/financial_agent_lab/raw/reviewed-v1/train.jsonl
databricks fs cp data/raw/reviewed-v1/validation.jsonl dbfs:/Volumes/workspace/financial_agent_lab/raw/reviewed-v1/validation.jsonl
databricks bundle run ingest_dataset
```

Replace `workspace` and `financial_agent_lab` if you changed the catalog or schema. The ingest job checks the hashes again. It then writes `mh_questions`, `mh_references` and `mh_manifest` ([WORKFLOW.md](WORKFLOW.md#data)) and prints the counts per split and review status. It can be rerun safely.

## 6. The initial run: default GEPA

```bash
databricks bundle run optimise
```

The `optimise` task runs GEPA on the 52 verified Train questions with a budget of 500 metric calls. It then scores every kept candidate on the 8 open and mechanical-only Train questions, which with GEPA's own scores on the 52 verified ones gives a score out of 60. The `evaluate` task scores the starting prompt and the selected prompt on all 60 Validation questions. In the original workspace the two tasks took 54 and about 20 minutes; the job timeout is 8 hours.

A run is valid only if no model call failed after all its retries (MLflow tag `valid=true`). Otherwise the `optimise` task stops and `evaluate` does not run.

**Small test run first.** Open [notebooks/03_optimise.py](../notebooks/03_optimise.py) and set `LIMIT = 12` and a small `MAX_METRIC_CALLS` in the run-settings cell. Then run it interactively. Runs with a limit are never picked as a campaign start.

## 7. The campaign

```bash
databricks bundle run campaign
```

The job's tasks run in sequence:

| Order | Task keys | What runs |
|---|---|---|
| 1 | `prepare` | Research memory built from the initial run |
| 2 | `A_s1`, `G_s1`, `L_s1`, `M_s1` | Run 1 of each configuration: default GEPA, generalization guidance, generalization + length guidance, generalization + memory |
| 3 | `evaluate_core` | Validation of the starting prompt, the initial GEPA prompt and the four selected prompts |
| 4 | `G_s2`, `M_s2` | Run 2 of generalization guidance and of generalization + memory |
| 5 | `evaluate_extra` | Validation of the two new selected prompts |
| 6 | `register` | All distinct prompts into the Prompt Registry |

The task keys are predefined in [resources/campaign.job.yml](../resources/campaign.job.yml): a configuration letter, then `_s` and the seed. Each task passes the letter and the seed to notebook 06 as job parameters, and the letter selects the configuration's settings in `campaign.arms` in `config/lab.yml`. To add a run or a configuration, add a task there and, for a new configuration, an entry in `campaign.arms`.

Every task after `prepare` runs even if an earlier one failed (`run_if: ALL_DONE`). A failed optimization run is tagged `valid=false` and the later tasks skip it. The job run id becomes the `campaign_id` that ties all of its MLflow runs and Delta rows together. The original campaign ran unattended on serverless compute for about 7.5 hours.

**Which initial run.** By default each task finds the latest full-size valid initial run in the experiment (`campaign.resolve_start` in [src/lab/campaign.py](../src/lab/campaign.py)). It then takes that run's Train table, GEPA's selected candidate and that candidate's SHA-256, and prints the result as `Campaign start: {...}`. To pin a run, set the four `campaign.start_*` values in `config/lab.local.yml`. If `start_sha256` is set, every task checks it before starting.

**Test target.** `-t test` deploys a separate copy: its own folder, jobs and experiment. It uses small sizes (10 Train questions per group, budget 60, 2 Validation questions per status) and registers to `mh_solver_test`. The test experiment has no initial run of its own, so first pin your dev initial run in `config/lab.local.yml`.

```bash
databricks bundle deploy -t test
databricks bundle run campaign -t test --only prepare,A_s1
```

**Registration for an earlier campaign:**

```bash
databricks bundle run register_prompts --params campaign_id=<campaign job run id>
```

Set `dry_run=true` to label prompts without registering them.

**Exporting results** like [results/campaign_2026-12/](../results/campaign_2026-12/). The export reads saved artifacts only and makes no model calls:

```bash
pip install "mlflow-skinny[databricks]==3.19.0" pyyaml
DATABRICKS_CONFIG_PROFILE=<profile> python scripts/export_results.py --experiment-id <id> --campaign-id <campaign job run id> --out results/<name>
```

## 8. Local tests

The tests need no workspace and make no model calls. The scoring and dataset tests also check the real files if you have downloaded them; otherwise they skip those checks.

```bash
python3.12 -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt pyyaml
python tests/test_scoring.py
python tests/test_dataset.py
python tests/test_campaign.py          # includes the proposer parity check against GEPA 0.0.17
python tests/test_prompt_registry.py
python tests/test_config_start.py
```

## 9. Free Edition limits and how the lab handles them

Free Edition limits model requests per second and output tokens per minute. It also has a daily fair-usage quota; see [Free Edition limitations](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations) and [Foundation Model APIs limits](https://docs.databricks.com/aws/en/machine-learning/foundation-model-apis/limits). The limits you get may differ from the ones observed here.

**What went wrong first.** The first optimization attempts used a 20B solver and LiteLLM's default short retries. Those retries ran out about 165 times. GEPA catches a failed call and scores the question as wrong, so rate limits silently lowered candidate scores. Those runs are engineering diagnostics, not results.

**What the lab does now.** All of this is in [src/lab/lm.py](../src/lab/lm.py) and `optimisation` in `config/lab.yml`:
- **Pacing:** calls to the same endpoint start at least `min_call_interval_s: 3` seconds apart. The solver and reflection share this gap, and GEPA runs with one thread (`num_threads: 1`).
- **Retries:** rate limits (429), 5xx errors, timeouts and connection errors are retried after 15 s. The wait then doubles each time, up to 120 s, for at most 8 retries. LiteLLM's own retries are off, so each retry is counted once. Every retry is logged per run (`model_call_stats.json`).
- **Failed calls:** a call that still fails is recorded, not scored. Any recorded failure makes the GEPA run invalid. A network error is never counted as a wrong answer.
- **Token limits:** `gpt-oss` counts its hidden reasoning as output tokens, so the solver gets `solver_max_tokens: 8192`. Campaign reflections get `reflection_max_tokens: 16384`; at 8,192, the initial run had 3 of 12 reflection outputs cut off. A cut-off or near-empty reflection output is rejected as a proposal failure before any metric call is spent on it.
- **Jobs:** every task runs serverless with `max_retries: 0`; the optimization, campaign and registration tasks also set `disable_auto_optimization: true`, so serverless does not retry them automatically. A task that fails is recorded as failed and not rerun silently.

**What happened.** In the original campaign the endpoint returned 117 rate limits. All recovered on retry, and no call failed after its retries. Retries cannot get around an exhausted daily quota: calls then keep failing, the run is marked invalid or the job stops. Start it again after the quota resets.

## 10. Tested versions

| Component | Version |
|---|---|
| Databricks CLI | 1.32 |
| Serverless environment | 4 (Python 3.12.3) |
| DSPy | 3.0.4 |
| GEPA | 0.0.17 |
| MLflow | 3.19.0 (preinstalled in the environment; not upgraded) |
| LiteLLM | 1.114.2 |
| databricks-sdk | 0.49.0 |
| databricks-openai | 0.19.0 |

DSPy, GEPA, LiteLLM and databricks-openai are pinned in [requirements.txt](../requirements.txt), and each notebook installs them in its first cell; MLflow and databricks-sdk are the versions preinstalled in the environment. The proposer depends on the exact text of GEPA 0.0.17's reflection template. With another GEPA version it stops with an error instead of applying guidance to a different template.
