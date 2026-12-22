# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Campaign: prepare the frozen research-memory snapshot
# MAGIC
# MAGIC Once per campaign, before any arm. Builds the seed memory from Run 0 (the default GEPA run that produced c3):
# MAGIC one record per reflective proposal with its deterministic outcome (parent, sample scores, accepted or rejected,
# MAGIC full Train score, prompt hashes and lengths), plus a short "what changed" summary from a few bounded calls.
# MAGIC Written to Delta `research_memory` (source `run0`) and MLflow. Both M arms read this same snapshot.
# MAGIC Also checks that the start program (c3) matches its configured hash and logs each arm's reflection template.
# MAGIC Design: `docs/WORKFLOW.md`.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Run settings (the job passes campaign_id; by hand a new id is generated)
CAMPAIGN_ID = None

# COMMAND ----------

import json, sys, uuid
from pathlib import Path

import mlflow
from databricks.sdk import WorkspaceClient

REPO_ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / "databricks.yml").exists()), None)
assert REPO_ROOT, f"databricks.yml not found above {Path.cwd()}; run this notebook from the synced project folder."
sys.path.insert(0, str(REPO_ROOT / "src"))

from lab import campaign, lm, proposer, research_memory as rm  # noqa: E402
from lab.config import load_config  # noqa: E402
from lab.evaluation import token_usage  # noqa: E402

cfg = load_config(REPO_ROOT)
OPT, CAMP = cfg["optimisation"], cfg["campaign"]
CATALOG, SCHEMA, REFLECTION = cfg["catalog"], cfg["schema"], cfg["reflection_endpoint"]
CAMPAIGN_ID = campaign.param(dbutils, "campaign_id", CAMPAIGN_ID) or f"manual-{uuid.uuid4().hex[:8]}"
SNAPSHOT_ID = f"{CAMPAIGN_ID}-{campaign.SEED_SOURCE}"
MEMORY_TABLE = f"{CATALOG}.{SCHEMA}.{campaign.MEMORY_TABLE}"
EXPERIMENT_DIR, EXPERIMENT = campaign.experiment_path(REPO_ROOT, cfg)
w = WorkspaceClient()
print(f"Campaign {CAMPAIGN_ID} | snapshot {SNAPSHOT_ID}")
print(proposer.parity_check())

# COMMAND ----------

# MAGIC %md ## 1. Run 0 history → deterministic records

# COMMAND ----------

mlflow.set_tracking_uri("databricks")
CAMP = campaign.resolve_start(mlflow, EXPERIMENT, CAMP)
start_text, run0 = campaign.load_start(mlflow, CAMP)
texts = [c["instructions"] for c in run0["candidates"]]
n_full = len(run0["train_uids"])
log_text = mlflow.artifacts.load_text(f"runs:/{CAMP['start_run_id']}/gepa_iterations.log")
tracker = rm.parse_log(log_text)
records = rm.records_from_log(tracker, texts, n_full=n_full, source=campaign.SEED_SOURCE)
for r in records:
    if r["outcome"] == "accepted":
        assert r["proposal_sha"] == run0["candidates"][r["candidate_index"]]["instructions_sha256"], r["record_id"]
print(f"{len(records)} proposals from Run 0:", [r["outcome"] for r in records])

# COMMAND ----------

# MAGIC %md ## 2. Change summaries (bounded calls, reflection model)

# COMMAND ----------

summary_lm = campaign.make_lm(REFLECTION, CAMP["reflection_max_tokens"], OPT)
summaries, prompts = {}, []
batch = CAMP["memory_summary_batch"]
for i in range(0, len(records), batch):
    items = [{"id": r["record_id"], "parent": texts[r["parent_index"]],
              "proposal": tracker.iterations[r["iteration"]].get("proposal")} for r in records[i:i + batch]]
    prompt = rm.summary_prompt(items)
    output = summary_lm(prompt)[0]
    prompts.append({"prompt": prompt, "output": output})
    summaries.update(rm.parse_summaries(output, [it["id"] for it in items]))
if lm.FAILURES:
    raise RuntimeError(f"Summary calls failed: {lm.FAILURES[0]}")
for r in records:
    r["change_summary"] = summaries[r["record_id"]]

# COMMAND ----------

# MAGIC %md ## 3. Persist the snapshot (Delta + MLflow) and log the arm templates

# COMMAND ----------

spark.sql(f"CREATE TABLE IF NOT EXISTS {MEMORY_TABLE} ({rm.TABLE_SCHEMA}) USING DELTA "
          "COMMENT 'GEPA proposal records: Run 0 seed snapshot and campaign sessions (Train-only evidence)'")
w.workspace.mkdirs(EXPERIMENT_DIR)
mlflow.set_experiment(EXPERIMENT)
with mlflow.start_run(run_name=f"{CAMPAIGN_ID}-prepare") as run:
    mlflow.set_tags({"campaign_id": CAMPAIGN_ID, "role": "prepare", "snapshot_id": SNAPSHOT_ID})
    rows = rm.to_rows(records, campaign_id=CAMPAIGN_ID, snapshot_id=SNAPSHOT_ID, arm="seed", seed=None,
                      mlflow_run_id=run.info.run_id)
    spark.createDataFrame(rows, rm.TABLE_SCHEMA).write.mode("append").saveAsTable(MEMORY_TABLE)
    mlflow.log_dict({"snapshot_id": SNAPSHOT_ID, "records": records}, "memory_snapshot.json")
    mlflow.log_dict({"calls": prompts}, "memory_summary_calls.json")
    header = campaign.read_prompt(REPO_ROOT, "reflection_memory.md")
    example = rm.SessionMemory(records, rm.EventTracker(), header, CAMP["memory_max_records"], n_full, "example")
    mlflow.log_text(example.block(start_text)[0], "memory_block_for_start_program.txt")
    mlflow.log_text(proposer.default_signature().prompt_template, "reflection_template_original.txt")
    for arm, arm_cfg in CAMP["arms"].items():
        t = campaign.templates(REPO_ROOT, arm_cfg)
        mlflow.log_text(proposer.build_template(t["generalisation"], t["compactness"], t["memory"]),
                        f"reflection_template_{arm}.txt")
    usage = token_usage(summary_lm)
    mlflow.log_metrics({"n_records": len(records), **{f"memory_{k}": v for k, v in usage.items()}})
    mlflow.set_tag("valid", "true")

print(example.block(start_text)[0])
print("CAMPAIGN_PREPARE_RESULT", json.dumps({"campaign_id": CAMPAIGN_ID, "snapshot_id": SNAPSHOT_ID,
                                             "records": len(records), "summary_usage": usage, "stats": lm.STATS}))
