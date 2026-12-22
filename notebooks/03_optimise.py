# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · GEPA optimisation on Train
# MAGIC
# MAGIC 1. **GEPA** on the verified Train questions. The same set is GEPA's training set (minibatches, reflection) and
# MAGIC    its candidate-evaluation set. GEPA scores every candidate, including the starting prompt (candidate 0),
# MAGIC    on all verified Train questions; those per-question scores are kept.
# MAGIC 2. **Train table**: every candidate is also run on the other Train questions (open and mechanical-only), so each
# MAGIC    solution has a score on all 60 Train questions, reported by review status.
# MAGIC
# MAGIC Validation is not loaded here; `04_evaluate.py` evaluates the starting and selected prompts on it afterwards.
# MAGIC A model call that still fails after all retries makes the run invalid (GEPA would otherwise score it as a
# MAGIC wrong answer): the notebook stops and the evaluate task does not run.
# MAGIC Shared settings: `config/lab.yml`. Per-run switches: the run-settings cell below.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Run settings
MAX_METRIC_CALLS = None   # None = optimisation.max_metric_calls from config/lab.yml
LIMIT = None              # e.g. 12 = smoke test on the first 12 questions of each set; None = all

# COMMAND ----------

import json, logging, sys, tempfile, time, uuid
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
from lab.evaluation import (Recorder, accepted_by_uid, accuracy, ensure_results_table,  # noqa: E402
                            instructions_of, sha, token_usage)
from lab.scoring import SCORING_POLICY  # noqa: E402

cfg = load_config(REPO_ROOT)
EV, OPT = cfg["evaluation"], cfg["optimisation"]
assert EV["scoring_policy"] == SCORING_POLICY, "config scoring_policy differs from the ported scorer."
CATALOG, SCHEMA = cfg["catalog"], cfg["schema"]
SOLVER, REFLECTION = cfg["solver_endpoint"], cfg["reflection_endpoint"]
BUDGET = int(MAX_METRIC_CALLS or OPT["max_metric_calls"])
MINIBATCH = int(OPT["reflection_minibatch_size"])
BATCH = uuid.uuid4().hex[:12]
RESULTS_TABLE = f"{CATALOG}.{SCHEMA}.mh_eval_results"
EXPERIMENT_DIR = str(REPO_ROOT / "experiments").removeprefix("/Workspace")
EXPERIMENT = f"{EXPERIMENT_DIR}/{cfg['experiment_name']}"

versions = {"python": sys.version.split()[0]}
for package in ("dspy", "gepa", "mlflow", "litellm", "databricks-sdk"):
    try:
        versions[package] = version(package)
    except PackageNotFoundError:
        versions[package] = "not installed"
w = WorkspaceClient()
host = w.config.host.rstrip("/")
print(versions)
print(f"Batch {BATCH} | solver {SOLVER} | reflection {REFLECTION} | budget {BUDGET} | minibatch {MINIBATCH} "
      f"| limit {LIMIT}")

# COMMAND ----------

# MAGIC %md ## 1. Data (Train only)
# MAGIC Questions carry only the allowlisted solver fields. The GEPA metric receives verified Train references only.

# COMMAND ----------

questions, references = data.load(spark, CATALOG, SCHEMA)
questions = [q for q in questions if q["original_split"] == "train"]
references = {q["uid"]: references[q["uid"]] for q in questions}
dataset_version = references[questions[0]["uid"]]["dataset_version"]


def take(rows):
    return rows[:LIMIT] if LIMIT else rows


train = take(data.select(questions, "train", EV["primary_statuses"]))
train_other = take(data.select(questions, "train", EV["secondary_statuses"]))
accepted = accepted_by_uid(references)
train_uids = [q["uid"] for q in train]
train_refs = {u: references[u] for u in train_uids}
train_accepted = {u: accepted[u] for u in train_uids}
assert all(r["original_split"] == "train" for r in references.values())
print({"train_primary": len(train), "train_other": len(train_other), "primary_statuses": EV["primary_statuses"],
       "secondary_statuses": EV["secondary_statuses"]})

# COMMAND ----------

# MAGIC %md ## 2. MLflow, models, failure check

# COMMAND ----------

mlflow.set_tracking_uri("databricks")
w.workspace.mkdirs(EXPERIMENT_DIR)
EXP_ID = mlflow.set_experiment(EXPERIMENT).experiment_id
# Trace GEPA's own calls too (solver rollouts and reflection), so each reflection's inputs and output are visible.
mlflow.dspy.autolog(log_traces_from_compile=True)

print(lm.self_test())  # no network: retry recovers a 429, exhausted retries and permanent errors are recorded


def make_lm(endpoint, max_tokens):
    # LiteLLM retries off: PatientLM does all retrying, pacing and failure recording.
    return lm.PatientLM(f"databricks/{endpoint}", temperature=0.0, max_tokens=max_tokens, cache=False,
                        num_retries=0, rate_limit_retries=OPT["rate_limit_retries"],
                        wait_s=OPT["rate_limit_wait_s"], min_interval_s=OPT["min_call_interval_s"])


solver_lm = make_lm(SOLVER, OPT["solver_max_tokens"])
reflection_lm = make_lm(REFLECTION, OPT["reflection_max_tokens"])
dspy.configure(lm=solver_lm)
ensure_results_table(spark, RESULTS_TABLE)
recorder = Recorder(spark, RESULTS_TABLE, BATCH, SOLVER, dataset_version, accepted)


def common_params(candidate):
    return dict(batch_id=BATCH, candidate=candidate, solver_endpoint=SOLVER, reflection_endpoint=REFLECTION,
                dataset_version=dataset_version, scoring_policy=SCORING_POLICY, limit=LIMIT,
                primary_statuses=",".join(EV["primary_statuses"]),
                **{f"version_{k}": v for k, v in versions.items()})


def check_no_failures(where):
    if lm.FAILURES:
        mlflow.log_dict({"failures": lm.FAILURES, "stats": lm.STATS}, "model_call_failures.json")
        mlflow.set_tag("valid", "false")
        raise RuntimeError(f"{len(lm.FAILURES)} model call(s) failed after all retries during {where}; "
                           f"run is invalid. First: {lm.FAILURES[0]}")

# COMMAND ----------

# MAGIC %md ## 3. GEPA on verified Train
# MAGIC `trainset` and `valset` are the same verified Train examples (DSPy 3.0.4 would do the same if `valset` were
# MAGIC omitted; passing it explicitly makes the choice visible). Pareto selection and merge are left at their defaults.

# COMMAND ----------

train_examples = [program.to_example(q) for q in train]
metric = program.make_gepa_metric(train_refs, train_accepted)
log_dir = tempfile.mkdtemp(prefix=f"gepa_{BATCH}_")  # unique: GEPA resumes from an existing log_dir

iteration_log = Path(tempfile.mkdtemp()) / "gepa_iterations.log"
handler = logging.FileHandler(iteration_log, encoding="utf-8")
handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
gepa_logger = logging.getLogger("dspy.teleprompt.gepa")
gepa_logger.addHandler(handler)

with mlflow.start_run(run_name=f"{BATCH}-gepa") as run:
    GEPA_RUN = run.info.run_id
    mlflow.log_params({**common_params("gepa"), "max_metric_calls": BUDGET, "num_threads": OPT["num_threads"],
                       "reflection_minibatch_size": MINIBATCH, "gepa_seed": OPT["seed"],
                       "trainset_size": len(train_examples), "valset": "same as trainset (verified Train)",
                       "min_call_interval_s": OPT["min_call_interval_s"]})
    mlflow.log_dict({"position_to_uid": train_uids}, "gepa_trainset_order.json")
    optimizer = dspy.GEPA(metric=metric, reflection_lm=reflection_lm, max_metric_calls=BUDGET,
                          reflection_minibatch_size=MINIBATCH, num_threads=OPT["num_threads"],
                          track_stats=True, log_dir=log_dir, seed=OPT["seed"])
    started = time.perf_counter()
    try:
        compiled = optimizer.compile(program.build_solver(), trainset=train_examples, valset=train_examples)
    finally:
        gepa_minutes = (time.perf_counter() - started) / 60
        gepa_logger.removeHandler(handler)
        handler.close()
        mlflow.log_artifact(str(iteration_log))
        mlflow.log_artifacts(log_dir, "gepa_log_dir")
        mlflow.log_dict({"stats": lm.STATS, "failures": lm.FAILURES}, "model_call_stats.json")
    check_no_failures("GEPA")

    res = compiled.detailed_results
    candidates = []
    for i, cand in enumerate(res.candidates):
        text = instructions_of(cand)
        candidates.append({"index": i, "parents": res.parents[i], "train_score": res.val_aggregate_scores[i],
                           "discovered_at_metric_call": res.discovery_eval_counts[i], "instructions_sha256": sha(text),
                           "instructions": text,
                           "scores_by_uid": dict(zip(train_uids, res.val_subscores[i]))})
    # track_best_outputs is off: with log_dir, GEPA 0.0.17 pickles its state and fails on DSPy outputs.
    best_outputs = None
    try:  # best answers per question, per candidate that achieved the best score on it (format varies by version)
        if res.best_outputs_valset:
            best_outputs = {train_uids[t]: [{"candidate": c, "answer": str(getattr(p, "answer", p))[:2000]}
                                            for c, preds in outs
                                            for p in (preds if isinstance(preds, list) else [preds])]
                            for t, outs in enumerate(res.best_outputs_valset)}
    except Exception as exc:
        print("Could not serialise best_outputs_valset:", exc)
    mlflow.log_dict({"candidates": candidates, "best_idx": res.best_idx, "total_metric_calls": res.total_metric_calls,
                     "num_full_val_evals": res.num_full_val_evals, "train_uids": train_uids}, "gepa_candidates.json")
    if best_outputs:
        mlflow.log_dict(best_outputs, "gepa_best_outputs.json")
    baseline_text, selected_text = candidates[0]["instructions"], instructions_of(compiled)
    assert baseline_text == program.STARTING_INSTRUCTIONS
    mlflow.log_text(baseline_text, "baseline_instructions.txt")
    mlflow.log_text(selected_text, "selected_instructions.txt")
    for c in candidates:
        mlflow.log_text(c["instructions"], f"candidates/candidate_{c['index']}.txt")

    solver_used, reflection_used = token_usage(solver_lm), token_usage(reflection_lm)
    mlflow.log_metrics({"gepa_minutes": gepa_minutes, "n_candidates": len(candidates), "best_idx": res.best_idx,
                        "best_train_score": res.val_aggregate_scores[res.best_idx],
                        "baseline_train_score": res.val_aggregate_scores[0],
                        "total_metric_calls": res.total_metric_calls or 0,
                        "num_full_val_evals": res.num_full_val_evals or 0,
                        **{f"solver_{k}": v for k, v in solver_used.items()},
                        **{f"reflection_{k}": v for k, v in reflection_used.items()}})
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "selected_program.json")
        compiled.save(path)
        mlflow.log_artifact(path)
        reloaded = program.build_solver()
        reloaded.load(path)
    assert instructions_of(reloaded) == selected_text, "Reloaded program differs from the compiled one."
    mlflow.set_tag("valid", "true")

summary = {"batch_id": BATCH, "gepa_run_id": GEPA_RUN, "solver": SOLVER, "reflection": REFLECTION, "limit": LIMIT,
           "minutes": round(gepa_minutes, 1), "candidates": len(candidates), "best_idx": res.best_idx,
           "scores": [round(s, 4) for s in res.val_aggregate_scores], "parents": res.parents,
           "total_metric_calls": res.total_metric_calls, "full_evals": res.num_full_val_evals,
           "solver_usage": solver_used, "reflection_usage": reflection_used, "call_stats": lm.STATS}
print(json.dumps(summary, indent=1, default=str))

# COMMAND ----------

# MAGIC %md ## 4. Train table: every candidate on all Train questions
# MAGIC Verified questions: GEPA's own per-question scores (written to Delta as `eval_set = train_gepa`).
# MAGIC Open and mechanical-only questions: each candidate is run once here (`eval_set = train_other`).

# COMMAND ----------

by_uid = {q["uid"]: q for q in train}
with mlflow.start_run(run_name=f"{BATCH}-train-table") as run:
    mlflow.log_params({**common_params("all"), "gepa_run_id": GEPA_RUN})
    gepa_rows = [recorder.row(GEPA_RUN, f"c{c['index']}", "train_gepa", by_uid[u], c["instructions_sha256"],
                              None, bool(s == 1.0), "gepa_score")
                 for c in candidates for u, s in c["scores_by_uid"].items()]
    recorder.write(gepa_rows)
    table = []
    for c in candidates:
        rows = recorder.evaluate(program.build_solver(c["instructions"]), f"c{c['index']}", "train_other",
                                 train_other, run.info.run_id)
        verified = [r for r in gepa_rows if r["candidate"] == f"c{c['index']}"]
        entry = {"candidate": c["index"], "parents": c["parents"], "selected": c["index"] == res.best_idx,
                 "verified": sum(r["correct"] for r in verified)}
        for status in EV["secondary_statuses"]:
            entry[status] = sum(bool(r["correct"]) for r in rows if r["review_status"] == status)
        entry["all_train"] = entry["verified"] + sum(entry[s] for s in EV["secondary_statuses"])
        entry["errors"] = accuracy(rows)["n_errors"]
        table.append(entry)
    check_no_failures("Train table")
    counts = {"verified": len(train), **{s: sum(q["review_status"] == s for q in train_other)
                                         for s in EV["secondary_statuses"]}}
    mlflow.log_dict({"counts": counts, "table": table}, "train_table.json")
    for entry in table:
        mlflow.log_metric("all_train_correct", entry["all_train"], step=entry["candidate"])

print("Questions per status:", counts, "| total", len(train) + len(train_other))
display(pd.DataFrame(table))
summary["train_table"] = table

# COMMAND ----------

# MAGIC %md ## 5. Summary and hand-over to the evaluate task

# COMMAND ----------

summary["call_stats_total"] = lm.STATS
summary["solver_usage_total"] = token_usage(solver_lm)
summary["reflection_usage_total"] = token_usage(reflection_lm)
print("STEP3_OPTIMISE_RESULT", json.dumps(summary, default=str))
for key, value in {"batch_id": BATCH, "gepa_run_id": GEPA_RUN, "limit": LIMIT or 0}.items():
    dbutils.jobs.taskValues.set(key=key, value=value)
print(f"MLflow experiment: {host}/ml/experiments/{EXP_ID}")
