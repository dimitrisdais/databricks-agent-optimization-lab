# Databricks notebook source
# MAGIC %md
# MAGIC # 07 · Campaign: frozen prompts on Validation
# MAGIC
# MAGIC Runs after the arms have finished. Collects c0 (starting prompt), c3 (Run 0's selected prompt) and the selected
# MAGIC prompt of every valid arm listed in `ARMS`, removes duplicates (same text = one evaluation) and prompts already
# MAGIC evaluated in this campaign, and scores the rest on all 60 Validation questions, interleaved per question.
# MAGIC Then reports every distinct prompt of the campaign evaluated so far, by review status, with paired changes
# MAGIC against c0 and c3 on the verified questions. Nothing here feeds back into any arm.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Run settings (in the job these come from task/job parameters)
CAMPAIGN_ID = None
ARMS = "A_s1,G_s1,L_s1,M_s1"   # arm labels whose selected prompts to add
INCLUDE_BASE = True            # also c0 and c3 (skipped if already evaluated in this campaign)
EVAL_LIMIT = None              # e.g. 2 = first 2 questions per status (test)

# COMMAND ----------

import json, sys, tempfile
from pathlib import Path

import dspy
import mlflow
import pandas as pd
from databricks.sdk import WorkspaceClient

REPO_ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / "databricks.yml").exists()), None)
assert REPO_ROOT, f"databricks.yml not found above {Path.cwd()}; run this notebook from the synced project folder."
sys.path.insert(0, str(REPO_ROOT / "src"))

from lab import campaign, data, lm, program  # noqa: E402
from lab.config import load_config  # noqa: E402
from lab.evaluation import Recorder, accepted_by_uid, accuracy, ensure_results_table, instructions_of, sha, token_usage  # noqa: E402
from lab.scoring import SCORING_POLICY  # noqa: E402

cfg = load_config(REPO_ROOT)
EV, OPT, CAMP = cfg["evaluation"], cfg["optimisation"], cfg["campaign"]
CAMPAIGN_ID = campaign.param(dbutils, "campaign_id", CAMPAIGN_ID)
ARMS = [a for a in campaign.param(dbutils, "arms", ARMS).split(",") if a]
INCLUDE_BASE = str(campaign.param(dbutils, "include_base", INCLUDE_BASE)).lower() == "true"
EVAL_LIMIT = campaign.as_int(campaign.param(dbutils, "eval_limit", EVAL_LIMIT))
assert CAMPAIGN_ID, "Set CAMPAIGN_ID (the job passes it)."
CATALOG, SCHEMA, SOLVER = cfg["catalog"], cfg["schema"], cfg["solver_endpoint"]
RESULTS_TABLE = f"{CATALOG}.{SCHEMA}.mh_eval_results"
EXPERIMENT_DIR, EXPERIMENT = campaign.experiment_path(REPO_ROOT, cfg)
w = WorkspaceClient()
host = w.config.host.rstrip("/")
print(f"Campaign {CAMPAIGN_ID} | arms {ARMS} | base {INCLUDE_BASE} | eval limit {EVAL_LIMIT}")

# COMMAND ----------

# MAGIC %md ## 1. Frozen programs

# COMMAND ----------

mlflow.set_tracking_uri("databricks")
EXP_ID = mlflow.set_experiment(EXPERIMENT).experiment_id
mlflow.dspy.autolog()
CAMP = campaign.resolve_start(mlflow, EXPERIMENT, CAMP)
start_text, run0 = campaign.load_start(mlflow, CAMP)

programs = []  # (name, instructions)
if INCLUDE_BASE:
    assert run0["candidates"][0]["instructions"] == program.STARTING_INSTRUCTIONS
    programs += [("c0", program.STARTING_INSTRUCTIONS), (f"c{CAMP['start_candidate']}", start_text)]
arm_runs = mlflow.search_runs([EXP_ID], filter_string=f"tags.campaign_id = '{CAMPAIGN_ID}' and tags.role = 'arm'",
                              output_format="list")
status = {}
for label in ARMS:
    runs = [r for r in arm_runs if r.data.tags.get("label") == label]
    valid = [r for r in runs if r.data.tags.get("valid") == "true"]
    status[label] = "valid" if valid else ("invalid" if runs else "missing")
    if not valid:
        continue
    prog = program.build_solver()
    with tempfile.TemporaryDirectory() as tmp:
        prog.load(mlflow.artifacts.download_artifacts(f"runs:/{valid[0].info.run_id}/selected_program.json",
                                                      dst_path=tmp))
    programs.append((label, instructions_of(prog)))
print("Arms:", status)

questions, references = data.load(spark, CATALOG, SCHEMA)
questions = [q for q in questions if q["original_split"] == "validation"]
references = {q["uid"]: references[q["uid"]] for q in questions}
dataset_version = references[questions[0]["uid"]]["dataset_version"]
statuses = EV["primary_statuses"] + EV["secondary_statuses"]
validation = [q for s in statuses for q in data.select(questions, "validation", [s])[:EVAL_LIMIT or None]]

ensure_results_table(spark, RESULTS_TABLE)
done = {r["instructions_sha256"]: r["n"] for r in spark.sql(
    f"SELECT instructions_sha256, count(DISTINCT uid) AS n FROM {RESULTS_TABLE} WHERE batch_id = '{CAMPAIGN_ID}' "
    f"AND eval_set = 'validation' AND error IS NULL GROUP BY instructions_sha256").collect()}
names_by_sha, to_run = {}, []
for name, text in programs:
    key = sha(text)
    names_by_sha.setdefault(key, []).append(name)
    if len(names_by_sha[key]) == 1 and done.get(key, 0) < len(validation):
        to_run.append((name, key, program.build_solver(text)))
print("Distinct prompts:", {k[:8]: v for k, v in names_by_sha.items()})
print("To evaluate:", [n for n, _, _ in to_run], "| questions:", len(validation))

# COMMAND ----------

# MAGIC %md ## 2. Evaluate, interleaved per question

# COMMAND ----------

solver_lm = campaign.make_lm(SOLVER, OPT["solver_max_tokens"], OPT)
dspy.configure(lm=solver_lm)
recorder = Recorder(spark, RESULTS_TABLE, CAMPAIGN_ID, SOLVER, dataset_version, accepted_by_uid(references))
stage = "+".join(ARMS) or "base"
with mlflow.start_run(run_name=f"{CAMPAIGN_ID}-validation-{stage}") as run:
    mlflow.set_tags({"campaign_id": CAMPAIGN_ID, "role": "evaluate", "valid": "running"})
    mlflow.log_params({"arms": ",".join(ARMS), "include_base": INCLUDE_BASE, "eval_limit": EVAL_LIMIT,
                       "solver_endpoint": SOLVER, "scoring_policy": SCORING_POLICY,
                       "evaluated": ",".join(n for n, _, _ in to_run)})
    for name, key, _ in to_run:
        mlflow.log_text(dict(programs)[name], f"programs/{name}.txt")
    for i, q in enumerate(validation):
        rows = [recorder.answer(prog, name, "validation", q, run.info.run_id, key) for name, key, prog in to_run]
        recorder.write(rows)
        if lm.FAILURES:
            mlflow.set_tag("valid", "false")
            raise RuntimeError(f"Model call failed after all retries at question {i}: {lm.FAILURES[0]}")
    mlflow.set_tag("valid", "true")

# COMMAND ----------

# MAGIC %md ## 3. All campaign prompts evaluated so far (paired against c0 and c3 on verified questions)

# COMMAND ----------

rows = [r.asDict() for r in spark.sql(
    f"SELECT * FROM {RESULTS_TABLE} WHERE batch_id = '{CAMPAIGN_ID}' AND eval_set = 'validation'").collect()]
uids = {q["uid"] for q in validation}
by_prog, row_names = {}, {}
for r in sorted((r for r in rows if r["uid"] in uids), key=lambda r: r["created_at"]):
    by_prog.setdefault(r["instructions_sha256"], {})[r["uid"]] = r  # latest answer wins if repeated
    row_names.setdefault(r["instructions_sha256"], set()).add(r["candidate"])
texts = {sha(t): t for _, t in programs}
verified_uids = [q["uid"] for q in validation if q["review_status"] in EV["primary_statuses"]]


def paired(a, b):
    A, B = by_prog.get(a, {}), by_prog.get(b, {})
    common = [u for u in verified_uids if u in A and u in B]
    return {"fixed": sum(bool(B[u]["correct"]) and not A[u]["correct"] for u in common),
            "broken": sum(bool(A[u]["correct"]) and not B[u]["correct"] for u in common), "n": len(common)}


c0_sha, c3_sha = sha(program.STARTING_INSTRUCTIONS), sha(start_text)
report = []
for key, answers in by_prog.items():
    entry = {"program": "=".join(sorted(row_names[key] | set(names_by_sha.get(key, [])))), "sha": key[:12],
             "chars": len(texts[key]) if key in texts else None}
    for s in statuses:
        acc = accuracy([a for a in answers.values() if a["review_status"] == s])
        entry[f"{s}_correct"], entry[f"{s}_n"] = acc["n_correct"], acc["n_scored"]
    entry["errors"] = sum(a["error"] is not None for a in answers.values())
    entry["vs_c0"], entry["vs_c3"] = paired(c0_sha, key), paired(c3_sha, key)
    report.append(entry)

with mlflow.start_run(run_id=run.info.run_id):
    mlflow.log_dict({"arms": status, "programs": report, "question_count": len(validation)},
                    "campaign_validation.json")
    for entry in report:
        mlflow.log_metric(f"verified_correct_{entry['sha']}", entry["verified_correct"])

summary = {"campaign_id": CAMPAIGN_ID, "arms": status, "programs": report, "solver_usage": token_usage(solver_lm),
           "call_stats": lm.STATS}
display(pd.DataFrame(report))
print("CAMPAIGN_EVALUATE_RESULT", json.dumps(summary, default=str))
print(f"MLflow experiment: {host}/ml/experiments/{EXP_ID}")