# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Validation: starting prompt vs GEPA-selected prompt
# MAGIC
# MAGIC Runs after `03_optimise.py` has finished and frozen its choice. Loads the starting prompt (GEPA candidate 0)
# MAGIC and the selected prompt from that GEPA run's MLflow artifacts, and evaluates both on all 60 Validation
# MAGIC questions: verified (headline), open and mechanical-only reported separately. Only these two prompts are
# MAGIC evaluated, so Validation cannot become a way of choosing between candidates.
# MAGIC If the selected prompt is the starting prompt, both runs still happen: the difference then measures
# MAGIC run-to-run variation of the model.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Run settings (used only when the notebook is run by hand; in the job they come from the optimise task)
GEPA_RUN_ID = None   # MLflow run id of a valid "<batch>-gepa" run
LIMIT = None         # e.g. 12 = first 12 questions of each status group

# COMMAND ----------

import json, sys, tempfile
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import dspy
import mlflow
import pandas as pd
from databricks.sdk import WorkspaceClient

REPO_ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / "databricks.yml").exists()), None)
assert REPO_ROOT, f"databricks.yml not found above {Path.cwd()}; run this notebook from the synced project folder."
sys.path.insert(0, str(REPO_ROOT / "src"))

from lab import data, lm, program  # noqa: E402
from lab.config import load_config  # noqa: E402
from lab.evaluation import Recorder, accepted_by_uid, accuracy, ensure_results_table, instructions_of, token_usage  # noqa: E402
from lab.scoring import SCORING_POLICY  # noqa: E402

cfg = load_config(REPO_ROOT)
EV, OPT = cfg["evaluation"], cfg["optimisation"]
CATALOG, SCHEMA = cfg["catalog"], cfg["schema"]
SOLVER = cfg["solver_endpoint"]
RESULTS_TABLE = f"{CATALOG}.{SCHEMA}.mh_eval_results"

GEPA_RUN_ID = dbutils.jobs.taskValues.get(taskKey="optimise", key="gepa_run_id", debugValue=GEPA_RUN_ID)
BATCH = dbutils.jobs.taskValues.get(taskKey="optimise", key="batch_id", debugValue=None)
LIMIT = dbutils.jobs.taskValues.get(taskKey="optimise", key="limit", debugValue=LIMIT or 0) or None
assert GEPA_RUN_ID, "Set GEPA_RUN_ID (or run this notebook as the evaluate task of the optimise job)."

mlflow.set_tracking_uri("databricks")
gepa_run = mlflow.get_run(GEPA_RUN_ID)
assert gepa_run.data.tags.get("valid") == "true", f"GEPA run {GEPA_RUN_ID} is not marked valid."
BATCH = BATCH or gepa_run.data.params["batch_id"]
mlflow.set_experiment(experiment_id=gepa_run.info.experiment_id)
mlflow.dspy.autolog()
w = WorkspaceClient()
host = w.config.host.rstrip("/")
print(f"Batch {BATCH} | GEPA run {GEPA_RUN_ID} | solver {SOLVER} | limit {LIMIT}")

# COMMAND ----------

# MAGIC %md ## 1. Programs and Validation questions

# COMMAND ----------

gepa = mlflow.artifacts.load_dict(f"runs:/{GEPA_RUN_ID}/gepa_candidates.json")
best = gepa["best_idx"]
baseline = program.build_solver(gepa["candidates"][0]["instructions"])
assert instructions_of(baseline) == program.STARTING_INSTRUCTIONS
selected = program.build_solver()
with tempfile.TemporaryDirectory() as tmp:
    selected.load(mlflow.artifacts.download_artifacts(f"runs:/{GEPA_RUN_ID}/selected_program.json", dst_path=tmp))
assert instructions_of(selected) == gepa["candidates"][best]["instructions"]
print(f"Selected candidate {best}" + (" (the starting prompt)" if best == 0 else ""))

questions, references = data.load(spark, CATALOG, SCHEMA)
questions = [q for q in questions if q["original_split"] == "validation"]
references = {q["uid"]: references[q["uid"]] for q in questions}
dataset_version = references[questions[0]["uid"]]["dataset_version"]
statuses = EV["primary_statuses"] + EV["secondary_statuses"]
validation = [q for s in statuses for q in data.select(questions, "validation", [s])[:LIMIT or None]]
print({s: sum(q["review_status"] == s for q in validation) for s in statuses})

# COMMAND ----------

# MAGIC %md ## 2. Evaluate

# COMMAND ----------

solver_lm = lm.PatientLM(f"databricks/{SOLVER}", temperature=0.0, max_tokens=OPT["solver_max_tokens"], cache=False,
                         num_retries=0, rate_limit_retries=OPT["rate_limit_retries"],
                         wait_s=OPT["rate_limit_wait_s"], min_interval_s=OPT["min_call_interval_s"])
dspy.configure(lm=solver_lm)
ensure_results_table(spark, RESULTS_TABLE)
recorder = Recorder(spark, RESULTS_TABLE, BATCH, SOLVER, dataset_version, accepted_by_uid(references))

results, summary = {}, {"batch_id": BATCH, "gepa_run_id": GEPA_RUN_ID, "selected_candidate": best, "limit": LIMIT}
for label, name, prog in [("baseline", "c0", baseline), ("selected", f"c{best}", selected)]:
    with mlflow.start_run(run_name=f"{BATCH}-{label}-validation") as run:
        mlflow.log_params({"batch_id": BATCH, "candidate": name, "role": label, "gepa_run_id": GEPA_RUN_ID,
                           "solver_endpoint": SOLVER, "scoring_policy": SCORING_POLICY, "limit": LIMIT})
        mlflow.log_text(instructions_of(prog), "instructions.txt")
        rows = recorder.evaluate(prog, name, "validation", validation, run.info.run_id)
        results[label] = rows
        for status in statuses:
            acc = accuracy([r for r in rows if r["review_status"] == status])
            mlflow.log_metrics({f"{status}_{k}": v for k, v in acc.items() if v is not None})
            summary[f"{label}_{status}"] = acc
        print(label, {s: summary[f"{label}_{s}"] for s in statuses})
    if lm.FAILURES:
        raise RuntimeError(f"{len(lm.FAILURES)} model call(s) failed after all retries; results incomplete. "
                           f"First: {lm.FAILURES[0]}")

# COMMAND ----------

# MAGIC %md ## 3. Summary

# COMMAND ----------

summary["call_stats"] = lm.STATS
summary["solver_usage"] = token_usage(solver_lm)
print("STEP3_EVALUATE_RESULT", json.dumps(summary, default=str))

paired = pd.DataFrame(results["baseline"])[["uid", "review_status", "answer", "correct"]].merge(
    pd.DataFrame(results["selected"])[["uid", "answer", "correct"]], on="uid", suffixes=("_baseline", "_selected"))
changed = paired[paired["correct_baseline"] != paired["correct_selected"]]
print(f"validation: fixed {int((changed['correct_selected'] == True).sum())}, "
      f"broken {int((changed['correct_baseline'] == True).sum())}")
if len(changed):
    display(changed)
print(f"MLflow experiment: {host}/ml/experiments/{gepa_run.info.experiment_id}")
