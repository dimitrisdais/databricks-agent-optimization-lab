# Databricks notebook source
# MAGIC %md
# MAGIC # Workspace preflight
# MAGIC Verify the environment, permissions and integrations needed before the financial agent optimisation lab, on Databricks Free Edition (serverless).
# MAGIC
# MAGIC Checks: pinned dependencies, Spark SQL, native authentication, the synthetic CSV in the repo, Unity Catalog/Delta CRUD, hosted solver and reflection inference via `DatabricksOpenAI`, DSPy prediction, MLflow tracking/artifacts/tracing/evaluation, Prompt Registry and UC trace storage (with SQL readback). Read-only discovery of Jobs, AI Search, Apps and Genie, plus external homepage connectivity. Discovery verifies listing access only.
# MAGIC
# MAGIC **Setup:** attach serverless compute and run top to bottom. Settings come from `config/lab.yml`; packages from `requirements.txt` (installed by the first cell). Test tables, prompts and experiments go to the **preflight schema** and the project `experiments/` folder, and are kept for inspection. Only synthetic data is used. Nothing is provisioned; MLflow is not upgraded.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 0. Configuration and reporting

# COMMAND ----------

import sys, time, uuid, re, importlib, importlib.metadata as md
from pathlib import Path
from itertools import islice

# Repo root = nearest folder containing databricks.yml (synced bundle files or job run).
REPO_ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / "databricks.yml").exists()), None)
assert REPO_ROOT, f"databricks.yml not found above {Path.cwd()}; run this notebook from the synced project folder."
sys.path.insert(0, str(REPO_ROOT / "src"))
from lab.config import load_config  # noqa: E402

cfg = load_config(REPO_ROOT)  # config/lab.yml overlaid with config/lab.local.yml if present

RUN_ID = uuid.uuid4().hex[:12]
CATALOG = cfg.get("catalog")
SCHEMA = cfg.get("preflight_schema")
SOLVER_ENDPOINT = cfg.get("solver_endpoint")
REFLECTION_ENDPOINT = cfg.get("reflection_endpoint")
DATASET_CSV = REPO_ROOT / cfg.get("smoke_dataset_csv")
# MLflow experiments live in the project folder on Databricks: <project>/experiments (workspace-only, not in git)
EXPERIMENT_DIR = str(REPO_ROOT / "experiments").removeprefix("/Workspace")
RUN_SOLVER_INFERENCE = True
RUN_REFLECTION_INFERENCE = True
RUN_DSPY = True
RUN_EXTERNAL_CHECKS = True
RUN_PROMPT_WRITE = True
SQL_WAREHOUSE_ID = ""  # Optional existing warehouse ID; never create one
TRACE_CATALOG = CATALOG  # Must support UC trace storage
TRACE_SCHEMA = SCHEMA
results, state = {}, {}
def redact(value):
    msg = str(value)
    msg = re.sub(r"(?i)(Bearer\s+|dapi)[A-Za-z0-9._-]+", "[redacted]", msg)
    msg = re.sub(r"(?i)(api[_-]?key|token|password|authorization)([\s:=]+)[^\s,;]+", r"\1\2[redacted]", msg)
    return msg[:1000]
def record(name, status, detail):
    results[name] = {"test": name, "status": status, "detail": redact(detail)}
    print(f"{name}: {status} | {results[name]['detail']}")
def check(name, fn, status="confirmed working", requires=(), enabled=True):
    if not enabled:
        record(name, "disabled", "Disabled by configuration")
        return None
    missing = [k for k in requires if not state.get(k)]
    if missing:
        record(name, "blocked", "Missing prerequisite: " + ", ".join(missing))
        return None
    try:
        value = fn()
        record(name, status, value)
        return value
    except Exception as exc:
        msg = redact(exc)
        lower = msg.lower()
        if isinstance(exc, ModuleNotFoundError):
            label = "missing dependency"
        elif any(x in lower for x in ("permission_denied","permission denied","403","unauthorized","401","unauthenticated")):
            label = "permission/authentication denied"
        elif any(x in lower for x in ("429","rate limit","quota","resource_exhausted")):
            label = "quota/rate limited"
        elif "unsupported_operation" in lower or "not supported" in lower:
            label = "unsupported operation"
        else:
            label = "failed"
        record(name, label, f"{type(exc).__name__}: {msg}")
        return None
def ident(s):
    return "`" + s.replace("`", "``") + "`"
print("Diagnostic ID:", RUN_ID)
print("Repo root:", REPO_ROOT)
print("Target:", f"{CATALOG}.{SCHEMA}", "| Experiments:", EXPERIMENT_DIR)
print("Endpoints:", SOLVER_ENDPOINT, "/", REFLECTION_ENDPOINT)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Environment preflight
# MAGIC Verify imports and exact research pins (from `requirements.txt`). Managed libraries may lack distribution metadata. Stop if essential dependencies are unavailable.

# COMMAND ----------

pins = {"dspy":"3.0.4", "gepa":"0.0.17", "litellm":"1.114.2", "cachetools":"7.3.6", "databricks-openai":"0.19.0"}
packages = {"dspy":"dspy", "gepa":"gepa", "litellm":"litellm", "cachetools":"cachetools", "mlflow":"mlflow", "databricks-sdk":"databricks.sdk", "databricks-openai":"databricks_openai", "openai":"openai", "pandas":"pandas", "pyspark":"pyspark", "requests":"requests"}
print("Python:", sys.version)
for package, module in packages.items():
    def probe(package=package,module=module):
        mod = importlib.import_module(module)
        try: v = md.version(package)
        except md.PackageNotFoundError: v = getattr(mod,"__version__","unknown")
        if package in pins and v != pins[package]:
            raise ValueError(f"Expected {pins[package]}, found {v}")
        state["import_"+package] = True
        state["version_"+package] = v
        return v
    check("Import "+package,probe)
if not all(state.get("import_"+p) for p in packages):
    raise RuntimeError("Dependencies missing or wrong version. Rerun the %pip cell (top of notebook) and restart Python.")
def interfaces():
    import dspy
    from databricks_openai import DatabricksOpenAI
    assert all(callable(getattr(dspy,k,None)) for k in ("LM","Signature","Predict","GEPA"))
    return "Required DSPy interfaces and DatabricksOpenAI import available"
check("Required interfaces",interfaces)
if results["Required interfaces"]["status"] != "confirmed working":
    raise RuntimeError("Required interfaces missing; inspect requirements.txt")
def spark_probe():
    assert spark.sql("SELECT 1 AS smoke").first()[0] == 1
    state["spark"] = True
    return f"Spark {spark.version}; SELECT 1 succeeded"
check("Spark SQL", spark_probe)


# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Workspace authentication and files
# MAGIC
# MAGIC Use workspace-native Databricks SDK authentication. Read the repo's synthetic CSV as a small workspace file with pandas, not distributed Spark file I/O. Create the project `experiments/` folder if missing.

# COMMAND ----------

def authenticate():
    from databricks.sdk import WorkspaceClient
    ws = WorkspaceClient()
    ws.current_user.me()
    state["ws"] = ws
    return "Current-user API succeeded"
check("SDK authentication", authenticate, requires=("import_databricks-sdk",))
check("Workspace API", lambda: str(state["ws"].workspace.get_status("/").object_type), requires=("ws",))
def experiment_dir():
    state["ws"].workspace.mkdirs(EXPERIMENT_DIR)
    state["experiment_dir"] = EXPERIMENT_DIR
    return EXPERIMENT_DIR
check("Experiment folder", experiment_dir, requires=("ws",))
def read_csv():
    import pandas as pd
    df = pd.read_csv(DATASET_CSV)
    display(df.head(3))
    return f"{DATASET_CSV.name}: {len(df)} rows; columns={list(df.columns)}"
check("Repo CSV", read_csv)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Unity Catalog and Delta Lake
# MAGIC
# MAGIC Use native SQL DDL/DML rather than the unsupported DataFrame errorifexists save mode. Each execution creates a unique table in the preflight schema; no pre-existing table is overwritten. Read/update are blocked if write fails.

# COMMAND ----------

check("Catalog discovery", lambda: [r[0] for r in spark.sql("SHOW CATALOGS").collect()], requires=("spark",))
def context():
    row = spark.sql("SELECT current_catalog(), current_schema()").first()
    state["catalog"] = CATALOG or row[0]
    return f"Current: {row[0]}.{row[1]}; target: {state['catalog']}.{SCHEMA}"
check("Catalog context", context, requires=("spark",))
check("Schema discovery", lambda: [r[0] for r in spark.sql(f"SHOW SCHEMAS IN {ident(state['catalog'])}").collect()], requires=("catalog",))
def create_schema():
    if state["catalog"] in ("hive_metastore", "system", "samples"):
        raise ValueError("Select a writable Unity Catalog catalog")
    schema = ident(state["catalog"])+"."+ident(SCHEMA)
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {schema}").collect()
    state["schema"] = schema
    return schema
check("Schema create/access", create_schema, requires=("catalog",))
def create_table():
    table = state["schema"]+"."+ident("delta_smoke_"+uuid.uuid4().hex[:12])
    spark.sql(f"CREATE TABLE {table} (id BIGINT, val STRING) USING DELTA").collect()
    state["created_table"] = table
    return table
check("Delta create", create_table, requires=("schema",))
def insert_table():
    spark.sql(f"INSERT INTO {state['created_table']} VALUES (1,'a'),(2,'b'),(3,'c')").collect()
    state["delta_inserted"] = True
    return "Inserted 3 rows"
check("Delta insert", insert_table, requires=("created_table",))
def read_table():
    records = spark.table(state["created_table"]).orderBy("id").collect()
    assert [(r.id,r.val) for r in records] == [(1,"a"),(2,"b"),(3,"c")]
    state["delta_read"] = True
    return "Verified all 3 records"
check("Delta read", read_table, requires=("delta_inserted",))
def update_table():
    spark.sql(f"UPDATE {state['created_table']} SET val='z' WHERE id=2").collect()
    assert spark.table(state["created_table"]).where("id=2").first()["val"] == "z"
    display(spark.table(state["created_table"]).orderBy("id"))
    return "Update verified"
check("Delta update", update_table, requires=("delta_read",))
check("Volume discovery", lambda: [r.asDict() for r in spark.sql(f"SHOW VOLUMES IN {state['schema']}").collect()], "discovery verified", requires=("schema",))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Hosted model inference
# MAGIC Use the recommended DatabricksOpenAI client with native authentication. Two small arithmetic requests; no retries configured.

# COMMAND ----------

def endpoints():
    eps = list(state["ws"].serving_endpoints.list())
    state["endpoint_names"] = [ep.name for ep in eps]
    for ep in eps:
        print(ep.name, "| task:", getattr(ep,"task",None), "|", getattr(getattr(ep,"state",None),"ready",None))
    return f"{len(eps)} visible endpoints"
check("Endpoint discovery", endpoints, "discovery verified", requires=("ws",))
def direct_inference(endpoint, role):
    if "endpoint_names" in state and endpoint not in state["endpoint_names"]:
        raise ValueError(f"{endpoint} not visible in discovered endpoints")
    from databricks_openai import DatabricksOpenAI
    client = DatabricksOpenAI(max_retries=0, timeout=60)
    t = time.perf_counter()
    response = client.chat.completions.create(model=endpoint,
        messages=[{"role":"user","content":"What is 2 + 3? Return only the number."}], max_tokens=512)
    elapsed = time.perf_counter()-t
    answer = response.choices[0].message.content
    usage = response.usage.model_dump() if response.usage is not None else None
    state[role+"_response"] = {"answer":answer,"usage":usage,"latency_ms":round(elapsed*1000),"finish_reason":response.choices[0].finish_reason}
    if not answer or not answer.strip():
        raise ValueError(f"No final answer; finish_reason={response.choices[0].finish_reason}; latency={elapsed:.2f}s; usage={usage}")
    assert float(answer.strip()) == 5, f"Unexpected answer: {answer!r}"
    state[role+"_ok"] = True
    return f"{endpoint}; answer={answer!r}; latency={elapsed:.2f}s; usage={usage}"
check("Solver hosted inference", lambda: direct_inference(SOLVER_ENDPOINT,"solver"), requires=("ws",), enabled=RUN_SOLVER_INFERENCE)
if REFLECTION_ENDPOINT == SOLVER_ENDPOINT and state.get("solver_ok"):
    state["reflection_ok"] = True
    record("Reflection hosted inference", "confirmed working", "Same endpoint; reused solver probe")
else:
    check("Reflection hosted inference", lambda: direct_inference(REFLECTION_ENDPOINT,"reflection"), requires=("ws",), enabled=RUN_REFLECTION_INFERENCE)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. MLflow destination and DSPy prediction
# MAGIC Prefer a fresh UC-backed experiment when supported. The probe checks the documented client version, existing SQL warehouse and schema, then binds a new experiment, writes a manual trace and verifies both SDK retrieval and a matching span in the UC table. If any step fails, report the reason and switch to an experiment-backed destination. This fallback does not establish UC support. No warehouse creation or permissions changes.

# COMMAND ----------

def get_trace(trace_id):
    import mlflow
    flush = getattr(mlflow,"flush_trace_async_logging",None)
    if callable(flush):
        flush()
    trace = mlflow.get_trace(trace_id)
    assert trace is not None, "Trace not retrieved"
    return trace
def uc_trace_probe():
    import os, mlflow
    from packaging.version import Version
    mlflow.set_tracking_uri("databricks")
    if Version(mlflow.__version__) < Version("3.14.0"):
        raise RuntimeError(f"UC OTel requires MLflow >=3.14.0; found {mlflow.__version__}. No automatic upgrade.")
    from mlflow.entities.trace_location import UnityCatalog
    ws = state["ws"]
    warehouses = list(ws.warehouses.list())
    print("Visible SQL warehouses:", [(w.id,w.name,str(w.state)) for w in warehouses])
    warehouse_id = SQL_WAREHOUSE_ID or (warehouses[0].id if len(warehouses)==1 else None)
    if not warehouse_id:
        raise RuntimeError("Set SQL_WAREHOUSE_ID to an existing accessible warehouse")
    os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = warehouse_id
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {ident(TRACE_CATALOG)}.{ident(TRACE_SCHEMA)}").collect()
    prefix = "preflight_"+RUN_ID
    path = f"{EXPERIMENT_DIR}/preflight_uc_{RUN_ID}"
    exp = mlflow.set_experiment(experiment_name=path,trace_location=UnityCatalog(catalog_name=TRACE_CATALOG,schema_name=TRACE_SCHEMA,table_prefix=prefix))
    table = exp.trace_location.full_otel_spans_table_name
    name = "uc_probe_"+RUN_ID
    with mlflow.start_span(name=name) as span:
        span.set_inputs({"x":2}); span.set_outputs({"y":3}); tid=span.trace_id
    get_trace(tid)
    # Inspect the actual table schema rather than assume column casing.
    df = spark.table(table)
    name_col = next((k for k in df.columns if k.lower().replace("_", "") in ("name","spanname")),None)
    if not name_col: raise RuntimeError(f"Cannot identify span name column: {df.columns}")
    from pyspark.sql import functions as F
    for _ in range(6):
        if spark.table(table).where(F.col(name_col)==name).limit(1).count(): break
        time.sleep(3)
    else: raise RuntimeError("Probe span not visible in UC table within polling window")
    state.update(experiment_id=exp.experiment_id,trace_backend="unity_catalog",uc_span_table=table)
    return f"SDK and SQL readback verified: {table}; trace={tid}"
check("UC trace round trip",uc_trace_probe,requires=("ws","schema","experiment_dir"))
def tracking_setup():
    import mlflow
    mlflow.set_tracking_uri("databricks")
    if state.get("trace_backend") != "unity_catalog":
        exp = mlflow.set_experiment(f"{EXPERIMENT_DIR}/preflight_fallback")
        state.update(experiment_id=exp.experiment_id,trace_backend="experiment")
    return f"experiment={state['experiment_id']}; backend={state['trace_backend']}"
check("MLflow experiment",tracking_setup,requires=("experiment_dir",))
def enable_tracing():
    import mlflow
    mlflow.dspy.autolog()
    state["auto_trace"] = True
    return "Configured; actual DSPy trace checked below"
check("DSPy autolog configuration", enable_tracing, "confirmed working", requires=("experiment_id","import_dspy"))
def last_trace():
    try:
        import mlflow
        return mlflow.get_last_active_trace_id()
    except Exception:
        return None
def dspy_predict():
    import dspy
    lm = dspy.LM("databricks/"+SOLVER_ENDPOINT, max_tokens=512, num_retries=0, cache=False)
    class Arithmetic(dspy.Signature):
        """Answer the arithmetic question with a single number."""
        question: str = dspy.InputField()
        answer: float = dspy.OutputField()
    before = last_trace()
    t = time.perf_counter()
    with dspy.context(lm=lm):
        pred = dspy.Predict(Arithmetic)(question="What is 2 + 3?")
    state["prediction"] = float(pred.answer)
    assert state["prediction"] == 5
    state["dspy_ok"] = True
    after = last_trace()
    if after and after != before and state.get("auto_trace"):
        state["dspy_trace_id"] = after
    return f"answer={state['prediction']}; correct={state['prediction']==5}; latency={time.perf_counter()-t:.2f}s"
check("DSPy hosted prediction", dspy_predict, requires=("ws", "import_dspy"), enabled=RUN_DSPY)


# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. MLflow tracking, tracing, evaluation and prompt registry
# MAGIC Verify actual artifact and trace retrieval, evaluate the recorded DSPy prediction without new inference, and register/load a synthetic prompt. Model registry listing is read-only.

# COMMAND ----------

def tracking():
    import mlflow
    from mlflow.tracking import MlflowClient
    with mlflow.start_run(experiment_id=state["experiment_id"],run_name="preflight_"+RUN_ID) as run:
        mlflow.log_param("diagnostic_id", RUN_ID)
        mlflow.log_metric("smoke",1.0)
        mlflow.log_text("preflight","smoke.txt")
        state["run_id"] = run.info.run_id
    assert MlflowClient().get_run(state["run_id"]).data.metrics["smoke"] == 1.0
    return state["run_id"]
check("MLflow tracking", tracking, requires=("experiment_id",))
def artifact():
    import mlflow
    path = mlflow.artifacts.download_artifacts(run_id=state["run_id"],artifact_path="smoke.txt")
    assert Path(path).read_text()=="preflight"
    return "Artifact round trip verified"
check("MLflow artifact", artifact, requires=("run_id",))
def manual_trace():
    import mlflow
    with mlflow.start_span(name="preflight_"+RUN_ID) as span:
        span.set_inputs({"x":2})
        span.set_outputs({"y":3})
        trace_id = span.trace_id
    get_trace(trace_id)
    state["manual_trace_id"] = trace_id
    return trace_id
check("MLflow manual trace", manual_trace, requires=("experiment_id",))
def dspy_trace():
    trace = get_trace(state["dspy_trace_id"])
    spans = getattr(trace.data,"spans",[])
    return f"{state['dspy_trace_id']}; spans={len(spans)}; names={[s.name for s in spans][:10]}"
check("DSPy automatic trace", dspy_trace, requires=("dspy_ok","auto_trace","dspy_trace_id"))
def evaluate():
    import mlflow
    from mlflow.genai.scorers import scorer
    @scorer
    def numerical_correct(outputs, expectations):
        try:
            return float(outputs["answer"]) == float(expectations["answer"])
        except (ValueError,TypeError):
            return False
    answer = state["prediction"]
    with mlflow.start_run(experiment_id=state["experiment_id"],run_name="preflight_eval_"+RUN_ID):
        result = mlflow.genai.evaluate(data=[{"inputs":{"question":"What is 2 + 3?"},"outputs":{"answer":answer},"expectations":{"answer":5}}],scorers=[numerical_correct])
    return f"DSPy: {result.metrics}"
check("MLflow GenAI evaluation", evaluate, requires=("experiment_id","dspy_ok"))
def registry():
    from mlflow.tracking import MlflowClient
    return f"{len(list(islice(MlflowClient(registry_uri='databricks-uc').search_registered_models(),5)))} visible models (up to 5)"
check("UC Model Registry", registry, "discovery verified", requires=("import_mlflow",))
def prompt_write():
    import mlflow
    mlflow.set_registry_uri("databricks-uc")
    name = f"{state['catalog']}.{SCHEMA}.preflight_{RUN_ID}"
    p = mlflow.genai.register_prompt(name=name,template="Answer {{question}} briefly.")
    state["prompt_uri"] = f"prompts:/{name}/{p.version}"
    loaded = mlflow.genai.load_prompt(state["prompt_uri"])
    assert loaded.template == p.template
    return state["prompt_uri"]
check("Prompt Registry round trip", prompt_write, requires=("schema","import_mlflow"), enabled=RUN_PROMPT_WRITE)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Additional platform capabilities
# MAGIC
# MAGIC Read-only discovery for existing assets. External HTTP checks are small and unauthenticated; success does not prove cloning, dataset download or package access. No job execution, app deployment, AI Search or Genie creation.

# COMMAND ----------

for name, fn in [
    ("Lakeflow Jobs", lambda: state["ws"].jobs.list()),
    ("AI Search", lambda: state["ws"].vector_search_endpoints.list_endpoints()),
    ("Databricks Apps", lambda: state["ws"].apps.list()),
    # REST call: GenieAPI.list_spaces is missing from some databricks-sdk versions (e.g. 0.49 in serverless env 4)
    ("Genie Spaces", lambda: (state["ws"].api_client.do("GET", "/api/2.0/genie/spaces") or {}).get("spaces", []))]:
    def discover(fn=fn):
        response = fn()
        items = getattr(response,"spaces",response)
        return f"{len(list(islice(iter(items or []),5)))} visible items (up to 5)"
    check(name, discover, "discovery verified", requires=("ws",))
for host in ["https://github.com","https://huggingface.co"]:
    def network(host=host):
        import requests
        with requests.get(host,timeout=8,stream=True) as response:
            response.raise_for_status()
            return f"HTTP {response.status_code}; homepage only"
    check(host,network,enabled=RUN_EXTERNAL_CHECKS)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Report
# MAGIC Only checks actually implemented appear here. Blocked or failed checks remain visible; discovery is not deployment validation. Test assets are retained.

# COMMAND ----------

import pandas as pd
report = pd.DataFrame(list(results.values()))
display(report)
print(report.groupby("status").size().to_string())
print("Trace backend:",state.get("trace_backend"))
print("UC spans table:",state.get("uc_span_table"))
print("\nNavigation:")
print("Catalog Explorer:",state.get("created_table","No table created"))
print("Prompt Registry:",state.get("prompt_uri","No prompt registered"))
print("Run ID:",state.get("run_id"))
if state.get("ws") and state.get("experiment_id"):
    host=state["ws"].config.host.rstrip("/")
    exp=state["experiment_id"]
    print("Experiment:",f"{host}/ml/experiments/{exp}")
    for key in ("manual_trace_id","dspy_trace_id"):
        if state.get(key):
            print(key,f"{host}/ml/experiments/{exp}/traces/{state[key]}")
failed = report[~report["status"].isin(["confirmed working","discovery verified","disabled"])]
if len(failed):
    raise RuntimeError(f"{len(failed)} check(s) not passing: {list(failed['test'])}")
print("All checks passing.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## References
# MAGIC - [UC trace storage and requirements](https://docs.databricks.com/aws/en/mlflow3/genai/tracing/trace-unity-catalog)
# MAGIC - [DatabricksOpenAI](https://api-docs.databricks.com/python/databricks-ai-bridge/latest/databricks_openai.html)
# MAGIC - [Free Edition limitations](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations)
