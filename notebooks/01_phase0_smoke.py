# Databricks notebook source
# MAGIC %md
# MAGIC # Financial Agent Optimisation Lab | Phase 0 smoke test
# MAGIC **Synthetic integration test, not a benchmark.** Serverless compute, run cell groups in order.
# MAGIC 1. Install pinned packages (`requirements.txt`) and load settings (`config/lab.yml`).
# MAGIC 2. Ingest the repo's synthetic CSV into Delta; run one prediction, then the baseline.
# MAGIC 3. Enable GEPA (`RUN_GEPA = True` in the run-settings cell) only after the baseline works; compare and replay.
# MAGIC
# MAGIC Shared settings come from `config/lab.yml`; per-run switches are in the run-settings cell below. No external data, paid provisioning, API keys, RAG or deployment. No accuracy gain is required. Stop on quota or authentication errors.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Configuration
# MAGIC Edit the run settings below in the local repo (saving syncs them to Databricks). Endpoints, catalog, schema and budget come from `config/lab.yml`. A new batch ID is generated each time the configuration cell runs.

# COMMAND ----------

# Run settings
RUN_GEPA = True        # set False to check only the first prediction and baseline
METRIC_BUDGET = None   # None = gepa_metric_budget from config/lab.yml

# COMMAND ----------

import sys, math, time, uuid, inspect, json, tempfile, difflib, re
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
from urllib.parse import quote
import pandas as pd
import dspy
import mlflow
from databricks.sdk import WorkspaceClient

# Repo root = nearest folder containing databricks.yml (synced bundle files or job run).
REPO_ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / "databricks.yml").exists()), None)
assert REPO_ROOT, f"databricks.yml not found above {Path.cwd()}; run this notebook from the synced project folder."
sys.path.insert(0, str(REPO_ROOT / "src"))
from lab.config import load_config  # noqa: E402

cfg = load_config(REPO_ROOT)  # config/lab.yml overlaid with config/lab.local.yml if present

versions = {"python": sys.version.split()[0]}
for package in ("dspy", "gepa", "mlflow", "litellm", "databricks-sdk", "databricks-openai"):
    try:
        versions[package] = version(package)
    except PackageNotFoundError:
        versions[package] = "not installed"
print(versions)

w = WorkspaceClient()
host = w.config.host.rstrip("/")
print("Workspace:", host, "| Repo root:", REPO_ROOT)

# COMMAND ----------

SOLVER = str(cfg.get("solver_endpoint")).strip()
REFLECTION = str(cfg.get("reflection_endpoint") or "").strip() or SOLVER
CATALOG = str(cfg.get("catalog")).strip()
SCHEMA = str(cfg.get("schema")).strip()
assert SOLVER, "Set solver_endpoint in config/lab.yml."
assert all(re.fullmatch(r"[A-Za-z0-9_]+", x) for x in (CATALOG, SCHEMA)), "catalog/schema must be simple identifiers."
BUDGET = int(METRIC_BUDGET or cfg.get("gepa_metric_budget"))
assert 6 <= BUDGET <= 40, "Use a small 6–40 metric-call budget for Phase 0."
BATCH = uuid.uuid4().hex[:12]
DATASET_CSV = REPO_ROOT / cfg.get("smoke_dataset_csv")
DATASET_VERSION = cfg.get("smoke_dataset_version")
SCORER_VERSION = "numeric-isclose-v1"
DATA_TABLE = f"{CATALOG}.{SCHEMA}.financial_smoke_questions_v1"
RESULT_TABLE = f"{CATALOG}.{SCHEMA}.financial_smoke_attempts_v1"
# MLflow experiments live in the project folder on Databricks: <project>/experiments (workspace-only, not in git)
EXPERIMENT_DIR = str(REPO_ROOT / "experiments").removeprefix("/Workspace")
EXPERIMENT = f"{EXPERIMENT_DIR}/{cfg.get('experiment_name')}"
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
print("Batch:", BATCH, "| Dataset:", DATA_TABLE, "| Experiment:", EXPERIMENT)
print("Solver:", SOLVER, "| Reflection:", REFLECTION, "| Run GEPA:", RUN_GEPA, "| GEPA budget:", BUDGET)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Unity Catalog and Delta
# MAGIC Twelve synthetic financial questions from `data/financial_smoke_dataset.csv` (6 train, 3 selection, 3 test). The gold label is used only by the evaluator. All percentages use 20 for 20%. The table is created once; on later runs its contents are checked against the CSV and the run stops if they differ (bump `smoke_dataset_version` and the table name for a new version).

# COMMAND ----------

source = pd.read_csv(DATASET_CSV, dtype={"id": str, "split": str, "context": str, "question": str,
                                         "gold": float, "dataset_version": str})
assert set(source["dataset_version"]) == {DATASET_VERSION}, "CSV dataset_version differs from config."
expected = sorted(source.to_dict("records"), key=lambda x: x["id"])
if not spark.catalog.tableExists(DATA_TABLE):
    spark.createDataFrame(source).write.format("delta").mode("overwrite").saveAsTable(DATA_TABLE)
rows = [r.asDict() for r in spark.table(DATA_TABLE).collect()]
assert sorted(rows, key=lambda x: x["id"]) == expected, "Existing table differs from CSV; use a new dataset version/table."
display(spark.table(DATA_TABLE).groupBy("split").count())
TRAIN = [r for r in rows if r["split"] == "train"]
SELECT = [r for r in rows if r["split"] == "selection"]
TEST = sorted([r for r in rows if r["split"] == "test"], key=lambda x: x["id"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. MLflow and DSPy
# MAGIC One module, one numeric output. The LiteLLM Databricks provider uses workspace-native authentication; no tokens in cells or logs. MLflow tracing is a capability check; tracking and Delta remain useful if tracing fails.

# COMMAND ----------

mlflow.set_tracking_uri("databricks")
w.workspace.mkdirs(EXPERIMENT_DIR)
experiment = mlflow.set_experiment(EXPERIMENT)
EXP_ID = experiment.experiment_id
try:
    mlflow.dspy.autolog(log_traces_from_eval=True)
    tracing_status = "enabled (verify trace after prediction)"
except Exception as exc:
    tracing_status = f"autolog unavailable: {type(exc).__name__}"
print(tracing_status)

def make_lm(endpoint, max_tokens):
    return dspy.LM(f"databricks/{endpoint}", temperature=0.0,
                   max_tokens=max_tokens, cache=False,
                   num_retries=int(cfg.get("lm_num_retries")))  # backoff on 429 per-second rate limits
solver_lm = make_lm(SOLVER, 512)
reflection_lm = make_lm(REFLECTION, 2048)
dspy.configure(lm=solver_lm)

class FinancialQA(dspy.Signature):
    """Answer the financial question using the given context. Return one number in the requested units. For percentages, return 20 for 20%."""
    context: str = dspy.InputField()
    question: str = dspy.InputField()
    answer: float = dspy.OutputField()

class Solver(dspy.Module):
    def __init__(self):
        self.qa = dspy.Predict(FinancialQA)
    def forward(self, context, question):
        return self.qa(context=context, question=question)

def score_number(value, gold):
    try:
        number = float(value)
        if isinstance(value, bool) or not math.isfinite(number):
            raise ValueError("Non-finite or boolean")
    except (ValueError, TypeError, OverflowError):
        return 0.0, "parse_failure", None
    correct = math.isclose(number, float(gold), rel_tol=1e-6, abs_tol=1e-6)
    return float(correct), "correct" if correct else "numeric_mismatch", number

assert score_number(20, 20)[0] == 1
assert score_number("20%", 20)[1] == "parse_failure"
assert score_number(float("nan"), 20)[1] == "parse_failure"
assert score_number(0.2, 20)[0] == 0
baseline = Solver()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. First actual LLM call
# MAGIC Inspect the answer, score, latency and trace ID. If this fails, stop here; do not start GEPA. No model response is mocked.

# COMMAND ----------

def last_trace():
    try:
        return mlflow.get_last_active_trace_id()
    except Exception:
        return None

first = next(r for r in TRAIN if r["id"] == "t1")
before = last_trace()
start = time.perf_counter()
prediction = baseline(context=first["context"], question=first["question"])
first_trace = last_trace()
if first_trace == before:
    first_trace = None
print({"answer": str(prediction.answer), "gold": first["gold"],
       "score": score_number(prediction.answer, first["gold"])[0],
       "latency_ms": round(1000*(time.perf_counter()-start)),
       "trace_id": first_trace})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Baseline evaluation and persistence
# MAGIC Each attempt receives a unique ID and is written to Delta immediately. Execution failures count as zero in accuracy but are reported separately. Abort on the first execution failure to avoid hammering an unavailable endpoint. Rerunning the cell creates a fresh MLflow run; use its run ID to select the corresponding results.

# COMMAND ----------

RESULT_SCHEMA = """batch_id string, run_id string, candidate_id string,
question_id string, split string, dataset_version string, scorer_version string,
prediction string, parsed double, gold double, score double, status string,
latency_ms double, trace_id string, endpoint string, attempt_id string, error_type string"""
spark.sql(f"CREATE TABLE IF NOT EXISTS {RESULT_TABLE} ({RESULT_SCHEMA}) USING DELTA")

def persist(row):
    spark.createDataFrame([row], RESULT_SCHEMA).write.format("delta").mode("append").saveAsTable(RESULT_TABLE)

def evaluate_program(program, candidate, run_id, examples):
    results = []
    for r in examples:
        before = last_trace()
        start = time.perf_counter()
        raw, parsed, err = None, None, None
        try:
            pred = program(context=r["context"], question=r["question"])
            raw = str(pred.answer)
            score, status, parsed = score_number(pred.answer, r["gold"])
        except Exception as exc:
            score, status, err = 0.0, "execution_failure", type(exc).__name__
        trace_id = last_trace()
        if trace_id == before:
            trace_id = None
        record = dict(batch_id=BATCH, run_id=run_id, candidate_id=candidate, question_id=r["id"],
                      split=r["split"], dataset_version=r["dataset_version"], scorer_version=SCORER_VERSION,
                      prediction=raw, parsed=parsed, gold=r["gold"], score=score, status=status,
                      latency_ms=1000*(time.perf_counter()-start), trace_id=trace_id,
                      endpoint=SOLVER, attempt_id=uuid.uuid4().hex, error_type=err)
        persist(record)
        results.append(record)
        if err:
            raise RuntimeError(f"Stopped after {err}; inspect the trace and workspace quota.")
    return results

def log_config(candidate):
    mlflow.log_params(dict(batch_id=BATCH, candidate=candidate, solver_endpoint=SOLVER,
                           reflection_endpoint=REFLECTION, dataset_version=DATASET_VERSION,
                           scorer_version=SCORER_VERSION, metric_budget=BUDGET,
                           **{f"version_{k}": v for k,v in versions.items()}))

def log_summary(results):
    mlflow.log_metrics({"accuracy": sum(r["score"] for r in results)/len(results),
                        "n_attempted": len(results),
                        "n_correct": sum(r["score"] for r in results),
                        "mean_latency_ms": sum(r["latency_ms"] for r in results)/len(results)})
    mlflow.log_dict({"results": results}, "results.json")

with mlflow.start_run(run_name=f"{BATCH}-baseline") as run:
    BASE_RUN = run.info.run_id
    log_config("baseline")
    mlflow.log_text(baseline.qa.signature.instructions, "instructions.txt")
    baseline_results = evaluate_program(baseline, "baseline", BASE_RUN, TEST)
    log_summary(baseline_results)
display(pd.DataFrame(baseline_results))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Native MLflow GenAI evaluation
# MAGIC Score the already-recorded baseline outputs; no extra inference or LLM judge. If the managed evaluation API is unavailable, the deterministic results above remain valid. This cell may create a separate evaluation run/trace.

# COMMAND ----------

def managed_eval(results, label):
    from mlflow.genai.scorers import scorer
    @scorer
    def numerical_correctness(outputs, expectations):
        return score_number(outputs["answer"], expectations["gold"])[0]
    by_id = {r["id"]: r for r in rows}
    records = [{"inputs": {k: by_id[r["question_id"]][k] for k in ("context", "question")},
                "outputs": {"answer": r["prediction"]},
                "expectations": {"gold": r["gold"]}} for r in results]
    with mlflow.start_run(run_name=f"{BATCH}-{label}-genai-eval") as run:
        mlflow.set_tag("batch_id", BATCH)
        result = mlflow.genai.evaluate(data=records, scorers=[numerical_correctness])
        print("Evaluation run:", run.info.run_id, result.metrics)
    return result

try:
    base_managed_eval = managed_eval(baseline_results, "baseline")
except Exception as exc:
    print("Native GenAI evaluation unavailable:", type(exc).__name__, "- Delta scores retained.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. GEPA prompt optimisation (opt-in)
# MAGIC Runs only when `RUN_GEPA = True` in the run-settings cell. Training = 6 rows; candidate selection = 3 rows. Test rows never enter GEPA. The metric budget is not a hard endpoint-call cap: reflection, adapter fallbacks and provider internals may add calls. One worker, caching disabled; up to `lm_num_retries` backoff retries absorb per-second rate limits (429). Skip-perfect-score is disabled solely to exercise reflection even if every toy example is correct; no improvement is expected. Stop if quota errors or abnormal call volume occur.

# COMMAND ----------

def to_example(r):
    return dspy.Example(context=r["context"], question=r["question"], answer=r["gold"]).with_inputs("context", "question")

def gepa_metric(example, pred, trace=None, pred_name=None, pred_trace=None):
    value = getattr(pred, "answer", None)
    score, status, _ = score_number(value, example.answer)
    feedback = ("Correct numerical answer." if score else
                f"{status}. Expected {example.answer}; received {value!s}. Check requested units and arithmetic.")
    return dspy.Prediction(score=score, feedback=feedback)

OPT_RUN = None
optimized_results = []
if RUN_GEPA:
    print("GEPA signature:", inspect.signature(dspy.GEPA))
    before_history = (len(solver_lm.history), len(reflection_lm.history))
    with mlflow.start_run(run_name=f"{BATCH}-gepa") as run:
        OPT_RUN = run.info.run_id
        log_config("gepa")
        optimizer = dspy.GEPA(metric=gepa_metric, reflection_lm=reflection_lm,
                              max_metric_calls=BUDGET, num_threads=1,
                              reflection_minibatch_size=2, skip_perfect_score=False,
                              seed=42)
        compiled = optimizer.compile(Solver(), trainset=[to_example(r) for r in TRAIN],
                                     valset=[to_example(r) for r in SELECT])
        selected_prompt = compiled.qa.signature.instructions
        original_prompt = baseline.qa.signature.instructions
        diff = "\n".join(difflib.unified_diff(original_prompt.splitlines(), selected_prompt.splitlines(),
                                               fromfile="baseline", tofile="gepa", lineterm=""))
        mlflow.log_text(original_prompt, "baseline_instructions.txt")
        mlflow.log_text(selected_prompt, "selected_instructions.txt")
        mlflow.log_text(diff or "(no instruction change)", "prompt_diff.txt")
        print(diff or "No instruction change selected.")
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td)/"compiled_program.json")
            compiled.save(path)
            mlflow.log_artifact(path)
            replay = Solver()
            replay.load(path)
        # Re-evaluate the reloaded selected program on exactly the baseline IDs.
        optimized_results = evaluate_program(replay, "gepa", OPT_RUN, TEST)
        log_summary(optimized_results)
        history_deltas = (len(solver_lm.history)-before_history[0],
                          len(reflection_lm.history)-before_history[1])
        mlflow.log_metrics({"observed_solver_history_entries": history_deltas[0],
                            "observed_reflection_history_entries": history_deltas[1]})
        print("Observed LM history deltas (not authoritative endpoint counts):", history_deltas)
    display(pd.DataFrame(optimized_results))
else:
    print("GEPA skipped. Set RUN_GEPA = True in the run-settings cell after validating the baseline.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Paired comparison and navigation
# MAGIC Use the actual run IDs rather than mixing reruns. This is a 3-example integration check; no statistical or generalisation claims.

# COMMAND ----------

if optimized_results:
    left = pd.DataFrame(baseline_results)[["question_id","prediction","score","status","latency_ms"]]
    right = pd.DataFrame(optimized_results)[["question_id","prediction","score","status","latency_ms"]]
    paired = left.merge(right, on="question_id", suffixes=("_baseline","_gepa"), validate="one_to_one")
    paired["score_change"] = paired["score_gepa"] - paired["score_baseline"]
    display(paired)
    try:
        opt_managed_eval = managed_eval(optimized_results, "gepa")
    except Exception as exc:
        print("Native GenAI evaluation:", type(exc).__name__)
else:
    print("No selected candidate results yet.")

links = [("MLflow experiment", f"{host}/ml/experiments/{EXP_ID}"),
         ("Baseline run", f"{host}/ml/experiments/{EXP_ID}/runs/{BASE_RUN}"),
         ("Catalog Explorer", f"{host}/explore/data/{CATALOG}/{SCHEMA}")]
if OPT_RUN:
    links.append(("GEPA run", f"{host}/ml/experiments/{EXP_ID}/runs/{OPT_RUN}"))
if first_trace:
    links.append(("First prediction trace", f"{host}/ml/experiments/{EXP_ID}/traces/{quote(first_trace, safe='')}"))
from html import escape
displayHTML("<ul>" + "".join(f'<li><a href="{escape(url, quote=True)}" target="_blank">{escape(label)}</a></li>' for label,url in links) + "</ul>")
print("Dataset:", DATA_TABLE, "| Results:", RESULT_TABLE)
display(spark.table(RESULT_TABLE).where(f"batch_id = '{BATCH}'").select(
    "candidate_id","question_id","prediction","gold","score","status","latency_ms","trace_id"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Next
# MAGIC Once this runs cleanly end to end, add a one-task job under `resources/` (serverless, same notebook, no retries) and run it with `databricks bundle run`.
# MAGIC
# MAGIC References: [Databricks DSPy guide](https://docs.databricks.com/aws/en/agents/dspy), [GEPA source](https://github.com/stanfordnlp/dspy/blob/main/dspy/teleprompt/gepa/gepa.py), [Free Edition limits](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations), [MLflow custom scorers](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/custom/), [MLflow DSPy tracing](https://docs.databricks.com/aws/en/mlflow3/genai/tracing/integrations/dspy).
