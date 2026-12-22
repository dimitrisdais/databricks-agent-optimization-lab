# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · Campaign arm: one GEPA continuation from c3
# MAGIC
# MAGIC Arms (config `campaign.arms`, texts in `prompts/`):
# MAGIC - **A** GEPA's default reflection prompt, unchanged.
# MAGIC - **G** one paragraph of the default replaced by generalisation guidance.
# MAGIC - **L** G plus compactness guidance.
# MAGIC - **M** G plus research memory (Run 0 snapshot from the prepare task, plus this session's own proposals).
# MAGIC
# MAGIC Every arm: same start program (c3 of Run 0, checked by hash), same 52 verified Train questions as GEPA trainset
# MAGIC and valset, same models, minibatch and budget; seed from the task. All arms use the same proposer hook
# MAGIC (`src/lab/proposer.py`), so all reflection prompts and outputs are recorded. Afterwards every fully evaluated
# MAGIC candidate is also run on the 8 open/mechanical-only Train questions. Validation is not loaded here.
# MAGIC Design: `docs/WORKFLOW.md`.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Run settings (in the job these come from task/job parameters)
ARM = "A"                 # A, G, L or M
SEED = 1
CAMPAIGN_ID = None        # job run id in the job; by hand a new id is generated (M then needs a prepared snapshot)
LIMIT = None              # e.g. 10 = test on the first 10 questions of each Train group
MAX_METRIC_CALLS = None   # None = optimisation.max_metric_calls

# COMMAND ----------

import json, logging, sys, tempfile, time, traceback, uuid
from pathlib import Path

import dspy
import mlflow
import pandas as pd
from databricks.sdk import WorkspaceClient

REPO_ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / "databricks.yml").exists()), None)
assert REPO_ROOT, f"databricks.yml not found above {Path.cwd()}; run this notebook from the synced project folder."
sys.path.insert(0, str(REPO_ROOT / "src"))

from lab import campaign, data, lm, program, prompt_registry, proposer, research_memory as rm  # noqa: E402
from lab.config import load_config  # noqa: E402
from lab.evaluation import (Recorder, accepted_by_uid, accuracy, ensure_results_table,  # noqa: E402
                            instructions_of, sha, token_usage)
from lab.scoring import SCORING_POLICY  # noqa: E402

cfg = load_config(REPO_ROOT)
EV, OPT, CAMP = cfg["evaluation"], cfg["optimisation"], cfg["campaign"]
ARM = campaign.param(dbutils, "arm", ARM)
SEED = int(campaign.param(dbutils, "seed", SEED))
CAMPAIGN_ID = campaign.param(dbutils, "campaign_id", CAMPAIGN_ID) or f"manual-{uuid.uuid4().hex[:8]}"
LIMIT = campaign.as_int(campaign.param(dbutils, "limit", LIMIT))
BUDGET = int(campaign.param(dbutils, "max_metric_calls", MAX_METRIC_CALLS) or OPT["max_metric_calls"])
ARM_CFG = CAMP["arms"][ARM]
LABEL = f"{ARM}_s{SEED}"
CATALOG, SCHEMA = cfg["catalog"], cfg["schema"]
SOLVER, REFLECTION = cfg["solver_endpoint"], cfg["reflection_endpoint"]
MINIBATCH = int(OPT["reflection_minibatch_size"])
RESULTS_TABLE = f"{CATALOG}.{SCHEMA}.mh_eval_results"
MEMORY_TABLE = f"{CATALOG}.{SCHEMA}.{campaign.MEMORY_TABLE}"
EXPERIMENT_DIR, EXPERIMENT = campaign.experiment_path(REPO_ROOT, cfg)
versions = campaign.versions()
w = WorkspaceClient()
host = w.config.host.rstrip("/")
print(versions)
print(f"Campaign {CAMPAIGN_ID} | arm {LABEL} {ARM_CFG} | budget {BUDGET} | minibatch {MINIBATCH} | limit {LIMIT}")
print(proposer.parity_check())

# COMMAND ----------

# MAGIC %md ## 1. Data (Train only) and start program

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

mlflow.set_tracking_uri("databricks")
CAMP = campaign.resolve_start(mlflow, EXPERIMENT, CAMP)
start_text, run0 = campaign.load_start(mlflow, CAMP)
print({"train_primary": len(train), "train_other": len(train_other), "start_chars": len(start_text)})

# COMMAND ----------

# MAGIC %md ## 2. Models, proposer, memory

# COMMAND ----------

w.workspace.mkdirs(EXPERIMENT_DIR)
EXP_ID = mlflow.set_experiment(EXPERIMENT).experiment_id
mlflow.dspy.autolog(log_traces_from_compile=True)
print(lm.self_test())

solver_lm = campaign.make_lm(SOLVER, OPT["solver_max_tokens"], OPT)
reflection_lm = campaign.make_lm(REFLECTION, CAMP["reflection_max_tokens"], OPT)
memory_lm = campaign.make_lm(REFLECTION, CAMP["reflection_max_tokens"], OPT)  # separate token accounting
dspy.configure(lm=solver_lm)
ensure_results_table(spark, RESULTS_TABLE)
recorder = Recorder(spark, RESULTS_TABLE, CAMPAIGN_ID, SOLVER, dataset_version, accepted)

guidance = campaign.templates(REPO_ROOT, ARM_CFG)
template = proposer.build_template(guidance["generalisation"], guidance["compactness"], guidance["memory"])
tracker = rm.EventTracker()
seed_records, SNAPSHOT_ID, summarise = [], None, None
if ARM_CFG["memory"]:
    SNAPSHOT_ID = f"{CAMPAIGN_ID}-{campaign.SEED_SOURCE}"
    seed_records = [r.asDict() for r in spark.sql(
        f"SELECT * FROM {MEMORY_TABLE} WHERE campaign_id = '{CAMPAIGN_ID}' AND snapshot_id = '{SNAPSHOT_ID}' "
        f"AND source = '{campaign.SEED_SOURCE}' ORDER BY iteration").collect()]
    assert seed_records, f"No memory snapshot {SNAPSHOT_ID}; run the prepare task first."

    def summarise(items):  # one short call per new proposal (M only; counted as memory overhead)
        out = memory_lm(rm.summary_prompt(items))[0]
        return rm.parse_summaries(out, [i["id"] for i in items])

# Every arm records its proposals and outcomes; only M (memory slot in the template) shows them to the reflector.
memory = rm.SessionMemory(seed_records, tracker, campaign.read_prompt(REPO_ROOT, "reflection_memory.md"),
                          CAMP["memory_max_records"], len(train), LABEL, summarise)
guided = proposer.GuidedProposer(reflection_lm, template, tracker, memory, CAMP["min_proposal_chars"])
print(f"Template: {'default' if template == proposer.default_signature().prompt_template else 'modified'} | "
      f"memory records: {len(seed_records)}")


def failed_check(where):
    if lm.FAILURES:
        raise RuntimeError(f"{len(lm.FAILURES)} model call(s) failed after all retries during {where}; "
                           f"arm is invalid. First: {lm.FAILURES[0]}")

# COMMAND ----------

# MAGIC %md ## 3. GEPA continuation, Train table, artifacts

# COMMAND ----------

train_examples = [program.to_example(q) for q in train]
metric = program.make_gepa_metric(train_refs, train_accepted)
log_dir = tempfile.mkdtemp(prefix=f"gepa_{LABEL}_")
iteration_log = Path(tempfile.mkdtemp()) / "gepa_iterations.log"
file_handler = logging.FileHandler(iteration_log, encoding="utf-8")
file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
tracker_handler = rm.TrackerHandler(tracker)
gepa_logger = logging.getLogger("dspy.teleprompt.gepa")
for h in (file_handler, tracker_handler):
    gepa_logger.addHandler(h)


def log_session_artifacts(run_id):
    """Reflection calls, proposal records, memory rows; called also when the arm fails."""
    for h in (file_handler, tracker_handler):
        gepa_logger.removeHandler(h)
    file_handler.close()
    mlflow.log_artifact(str(iteration_log))
    mlflow.log_artifacts(log_dir, "gepa_log_dir")
    mlflow.log_dict({"stats": lm.STATS, "failures": lm.FAILURES}, "model_call_stats.json")
    calls = guided.calls
    for c in calls:
        mlflow.log_text(c["prompt"], f"reflection/iter_{c['iteration']:03d}_prompt.md")
        mlflow.log_text(c["output"], f"reflection/iter_{c['iteration']:03d}_output.txt")
    mlflow.log_dict({"calls": [{k: v for k, v in c.items() if k not in ("prompt", "output")} for c in calls]},
                    "reflection_calls.json")
    # Proposal records for every arm (only M injects them): deterministic outcomes from GEPA's log.
    memory.sync()
    session = memory.session
    mlflow.log_dict({"iterations": tracker.iterations, "records": session,
                     "summary_errors": memory.summary_errors}, "proposal_records.json")
    rows = rm.to_rows(session, campaign_id=CAMPAIGN_ID, snapshot_id=SNAPSHOT_ID, arm=ARM, seed=SEED,
                      mlflow_run_id=run_id)
    if rows:
        spark.createDataFrame(rows, rm.TABLE_SCHEMA).write.mode("append").saveAsTable(MEMORY_TABLE)
    return session


with mlflow.start_run(run_name=f"{CAMPAIGN_ID}-{LABEL}") as run:
    RUN_ID = run.info.run_id
    mlflow.set_tags({"campaign_id": CAMPAIGN_ID, "role": "arm", "arm": ARM, "seed": str(SEED), "label": LABEL,
                     "valid": "running"})
    mlflow.log_params({"campaign_id": CAMPAIGN_ID, "arm": ARM, "seed": SEED, **ARM_CFG, "limit": LIMIT,
                       "max_metric_calls": BUDGET, "reflection_minibatch_size": MINIBATCH,
                       "reflection_max_tokens": CAMP["reflection_max_tokens"],
                       "solver_max_tokens": OPT["solver_max_tokens"], "min_proposal_chars": CAMP["min_proposal_chars"],
                       "solver_endpoint": SOLVER, "reflection_endpoint": REFLECTION, "num_threads": OPT["num_threads"],
                       "start_run_id": CAMP["start_run_id"], "start_candidate": CAMP["start_candidate"],
                       "start_sha256": CAMP["start_sha256"], "snapshot_id": SNAPSHOT_ID,
                       "memory_records_seed": len(seed_records), "dataset_version": dataset_version,
                       "scoring_policy": SCORING_POLICY, "template_sha256": sha(template),
                       **{f"version_{k}": v for k, v in versions.items()}})
    mlflow.log_text(proposer.default_signature().prompt_template, "reflection_template_original.txt")
    mlflow.log_text(template, "reflection_template_used.txt")
    mlflow.log_text(start_text, "start_instructions.txt")
    mlflow.log_dict({"position_to_uid": train_uids}, "gepa_trainset_order.json")
    try:
        optimizer = dspy.GEPA(metric=metric, reflection_lm=reflection_lm, instruction_proposer=guided,
                              max_metric_calls=BUDGET, reflection_minibatch_size=MINIBATCH,
                              num_threads=OPT["num_threads"], track_stats=True, log_dir=log_dir, seed=SEED)
        started = time.perf_counter()
        try:
            compiled = optimizer.compile(program.build_solver(start_text), trainset=train_examples,
                                         valset=train_examples)
        finally:
            gepa_minutes = (time.perf_counter() - started) / 60
            session = log_session_artifacts(RUN_ID)
        failed_check("GEPA")

        res = compiled.detailed_results
        candidates = []
        for i, cand in enumerate(res.candidates):
            text = instructions_of(cand)
            candidates.append({"index": i, "parents": res.parents[i], "train_score": res.val_aggregate_scores[i],
                               "chars": len(text), "discovered_at_metric_call": res.discovery_eval_counts[i],
                               "instructions_sha256": sha(text), "instructions": text,
                               "scores_by_uid": dict(zip(train_uids, res.val_subscores[i]))})
        assert candidates[0]["instructions"] == start_text
        selected_text = instructions_of(compiled)
        mlflow.log_dict({"candidates": candidates, "best_idx": res.best_idx,
                         "total_metric_calls": res.total_metric_calls, "num_full_val_evals": res.num_full_val_evals,
                         "train_uids": train_uids}, "gepa_candidates.json")
        mlflow.log_text(selected_text, "selected_instructions.txt")
        for c in candidates:
            mlflow.log_text(c["instructions"], f"candidates/candidate_{c['index']}.txt")

        # Train table: GEPA's scores on the verified questions + one run on the other Train questions
        by_uid = {q["uid"]: q for q in train}
        gepa_rows = [recorder.row(RUN_ID, f"{LABEL}:c{c['index']}", "train_gepa", by_uid[u], c["instructions_sha256"],
                                  None, bool(s == 1.0), "gepa_score")
                     for c in candidates for u, s in c["scores_by_uid"].items()]
        recorder.write(gepa_rows)
        table = []
        for c in candidates:
            entry = {"candidate": c["index"], "parents": c["parents"], "selected": c["index"] == res.best_idx,
                     "chars": c["chars"], "verified": round(c["train_score"] * len(train))}
            if CAMP["train_other"] and train_other:
                rows = recorder.evaluate(program.build_solver(c["instructions"]), f"{LABEL}:c{c['index']}",
                                         "train_other", train_other, RUN_ID)
                for status in EV["secondary_statuses"]:
                    entry[status] = sum(bool(r["correct"]) for r in rows if r["review_status"] == status)
                entry["all_train"] = entry["verified"] + sum(entry[s] for s in EV["secondary_statuses"])
                entry["errors"] = accuracy(rows)["n_errors"]
            table.append(entry)
        failed_check("Train table")
        mlflow.log_dict({"counts": {"verified": len(train), "other": len(train_other)}, "table": table},
                        "train_table.json")
        for e in table:
            mlflow.log_metrics({"cand_verified": e["verified"], "cand_chars": e["chars"],
                                **({"cand_all_train": e["all_train"]} if "all_train" in e else {})}, step=e["candidate"])

        outcomes = [r["outcome"] for r in session]
        solver_used, reflection_used, memory_used = token_usage(solver_lm), token_usage(reflection_lm), token_usage(memory_lm)
        mlflow.log_metrics({
            "gepa_minutes": gepa_minutes, "n_candidates": len(candidates), "best_idx": res.best_idx,
            "start_train_score": res.val_aggregate_scores[0], "best_train_score": res.val_aggregate_scores[res.best_idx],
            "selected_chars": len(selected_text), "total_metric_calls": res.total_metric_calls or 0,
            "n_proposals": len(guided.calls), "n_accepted": outcomes.count("accepted"),
            "n_rejected_sample": outcomes.count("rejected_sample"), "n_proposal_failed": outcomes.count("proposal_failed"),
            "n_reflection_cut_off": sum(c["finish_reason"] == "length" for c in guided.calls),
            "n_skipped_perfect": sum(ev.get("outcome") == "skipped_perfect" for ev in tracker.iterations.values()),
            **{f"solver_{k}": v for k, v in solver_used.items()},
            **{f"reflection_{k}": v for k, v in reflection_used.items()},
            **{f"memory_{k}": v for k, v in memory_used.items()}})

        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "selected_program.json")
            compiled.save(path)
            mlflow.log_artifact(path)
            reloaded = program.build_solver()
            reloaded.load(path)
        assert instructions_of(reloaded) == selected_text, "Reloaded program differs from the compiled one."
        mlflow.set_tag("valid", "true")
    except Exception:
        mlflow.set_tag("valid", "false")
        mlflow.log_text(traceback.format_exc(), "error.txt")
        raise

    # Short labels for the new candidates (Prompt Registry descriptions), after the arm is complete and valid:
    # optional, so a failure here is logged and never changes the arm's results or validity.
    label_lm = campaign.make_lm(REFLECTION, CAMP["reflection_max_tokens"], OPT)
    try:
        texts = {c["index"]: c["instructions"] for c in candidates}
        intents = {r["proposal_sha"]: r.get("change_summary") for r in session if r.get("proposal_sha")}
        items = [{"id": str(c["index"]), "text": c["instructions"],
                  "parent": texts.get(next((p for p in c["parents"] or [] if p is not None), None)),
                  "intent": intents.get(c["instructions_sha256"])} for c in candidates if c["index"] > 0]
        labels, label_errors = prompt_registry.describe(lambda p: label_lm(p)[0], items)
    except Exception as e:
        labels, label_errors = {}, [f"{type(e).__name__}: {e}"]
    mlflow.log_dict({"labels": labels, "errors": label_errors, "usage": token_usage(label_lm)}, "candidate_labels.json")
    mlflow.log_metrics({"labels_written": len(labels), "label_errors": len(label_errors)})

summary = {"campaign_id": CAMPAIGN_ID, "arm": LABEL, "run_id": RUN_ID, "minutes": round(gepa_minutes, 1),
           "best_idx": res.best_idx, "scores": [round(s, 4) for s in res.val_aggregate_scores],
           "parents": res.parents, "chars": [c["chars"] for c in candidates], "outcomes": outcomes,
           "total_metric_calls": res.total_metric_calls, "train_table": table, "solver_usage": solver_used,
           "reflection_usage": reflection_used, "memory_usage": memory_used, "call_stats": lm.STATS,
           "memory_summary_errors": memory.summary_errors, "labels": labels, "label_errors": label_errors}
display(pd.DataFrame(table))
print("CAMPAIGN_ARM_RESULT", json.dumps(summary, default=str))
print(f"MLflow experiment: {host}/ml/experiments/{EXP_ID}")
