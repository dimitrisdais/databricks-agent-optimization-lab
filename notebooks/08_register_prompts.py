# Databricks notebook source
# MAGIC %md
# MAGIC # 08 · Register a campaign's prompts in the MLflow Prompt Registry
# MAGIC
# MAGIC Last step of the campaign job, and a standalone job (`register_prompts`) for earlier campaigns.
# MAGIC Collects every distinct prompt of Run 0 (optional) and of the campaign's valid arms with its Train score
# MAGIC (all 60 Train questions) and Validation score (all 60, where evaluated), labels prompts that have no label
# MAGIC yet (short model call), and registers new ones as versions of `<catalog>.<schema>.<prompt_name>`.
# MAGIC Description = label · Train · Val. Prompts already registered (same text) are not registered again; a missing
# MAGIC Validation tag is added. Aliases: `start` (c0 of Run 0), `run0` and one per arm label for selected prompts.
# MAGIC Module: `src/lab/prompt_registry.py`.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Run settings (in the job these come from task/job parameters)
CAMPAIGN_ID = None
INCLUDE_RUN0 = True
PROMPT_NAME = None     # None = campaign.prompt_name from config/lab.yml
DRY_RUN = False        # True = collect and label only, register nothing

# COMMAND ----------

import json, sys
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient

REPO_ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / "databricks.yml").exists()), None)
assert REPO_ROOT, f"databricks.yml not found above {Path.cwd()}; run this notebook from the synced project folder."
sys.path.insert(0, str(REPO_ROOT / "src"))

from lab import campaign, lm, prompt_registry as pr  # noqa: E402
from lab.config import load_config  # noqa: E402
from lab.evaluation import token_usage  # noqa: E402

cfg = load_config(REPO_ROOT)
OPT, CAMP = cfg["optimisation"], cfg["campaign"]
CAMPAIGN_ID = campaign.param(dbutils, "campaign_id", CAMPAIGN_ID)
INCLUDE_RUN0 = str(campaign.param(dbutils, "include_run0", INCLUDE_RUN0)).lower() == "true"
PROMPT_NAME = campaign.param(dbutils, "prompt_name", PROMPT_NAME) or CAMP["prompt_name"]
DRY_RUN = str(campaign.param(dbutils, "dry_run", DRY_RUN)).lower() == "true"
assert CAMPAIGN_ID, "Set CAMPAIGN_ID (the job passes it)."
FULL_NAME = f"{cfg['catalog']}.{cfg['schema']}.{PROMPT_NAME}"
EXPERIMENT_DIR, EXPERIMENT = campaign.experiment_path(REPO_ROOT, cfg)
print(f"Campaign {CAMPAIGN_ID} | Run 0 {INCLUDE_RUN0} | prompt {FULL_NAME} | dry run {DRY_RUN}")

# COMMAND ----------

mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")
EXP_ID = mlflow.set_experiment(EXPERIMENT).experiment_id
if INCLUDE_RUN0:
    CAMP = campaign.resolve_start(mlflow, EXPERIMENT, CAMP)
entries = pr.collect(mlflow, EXP_ID, CAMPAIGN_ID, CAMP, INCLUDE_RUN0)
label_lm = campaign.make_lm(cfg["reflection_endpoint"], CAMP["reflection_max_tokens"], OPT)
errors = pr.label_missing(entries, lambda p: label_lm(p)[0])
overview = pd.DataFrame([{"source": e["source"], "chars": len(e["text"]), "label": e["label"],
                          "train": pr.score_text(*(e["train"] or (None, None))),
                          "val": pr.score_text(*(e["val"] or (None, None))),
                          "selected_in": ",".join(e["selected_in"]), "seen_in": ",".join(e["seen_in"])}
                         for e in entries])
display(overview)
print("Label errors:", errors)

# COMMAND ----------

results = [] if DRY_RUN else pr.register(mlflow, MlflowClient(), FULL_NAME, entries, experiment_id=EXP_ID)
with mlflow.start_run(run_name=f"{CAMPAIGN_ID}-register"):
    mlflow.set_tags({"campaign_id": CAMPAIGN_ID, "role": "register"})
    mlflow.log_params({"prompt_name": FULL_NAME, "include_run0": INCLUDE_RUN0, "dry_run": DRY_RUN})
    mlflow.log_dict({"entries": overview.to_dict("records"), "results": results, "label_errors": errors,
                     "label_usage": token_usage(label_lm), "call_stats": lm.STATS}, "prompt_registry.json")
summary = {"campaign_id": CAMPAIGN_ID, "prompt": FULL_NAME, "distinct": len(entries),
           "registered": sum(r["status"] == "registered" for r in results),
           "existing": sum(r["status"] == "existing" for r in results), "label_errors": errors,
           "results": results}
display(pd.DataFrame(results))
print("REGISTER_RESULT", json.dumps(summary, default=str))
