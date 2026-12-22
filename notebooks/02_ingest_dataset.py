# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Ingest the MultiHiertt Reviewed Subset into Unity Catalog
# MAGIC
# MAGIC Reads the pinned JSONL files from the Unity Catalog Volume, verifies their SHA-256 hashes and writes three
# MAGIC managed Delta tables in `<catalog>.<schema>`. The original Train/Validation splits are kept as they are
# MAGIC (`original_split` column); there is no further partitioning.
# MAGIC
# MAGIC | Table | Contents | Read by |
# MAGIC |---|---|---|
# MAGIC | `mh_questions` | uid, question, paragraphs, tables (raw HTML) | solver (allowlisted fields only) |
# MAGIC | `mh_references` | published label and evidence, review status, reviewed answer, unit, alternatives | evaluator only |
# MAGIC | `mh_manifest` | source repo, revision, file hashes, record counts | provenance |
# MAGIC
# MAGIC Idempotent: every run overwrites the tables with the same content. Upload the files first (docs/SETUP.md, "Load the dataset").
# MAGIC All settings come from `config/lab.yml`.

# COMMAND ----------

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from pyspark.sql import types as T

REPO_ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / "databricks.yml").exists()), None)
assert REPO_ROOT, f"databricks.yml not found above {Path.cwd()}; run this notebook from the synced project folder."
sys.path.insert(0, str(REPO_ROOT / "src"))

from lab import dataset as D  # noqa: E402
from lab.config import load_config  # noqa: E402

cfg = load_config(REPO_ROOT)
CATALOG, SCHEMA = cfg["catalog"], cfg["schema"]
DS = cfg["dataset"]
SOURCE_DIR = Path(f"/Volumes/{CATALOG}/{SCHEMA}/{DS['volume']}/{DS['version']}")
print(f"Source: {SOURCE_DIR}\nTarget: {CATALOG}.{SCHEMA}\nDataset: {DS['hf_repo']}@{DS['hf_revision'][:12]} ({DS['version']})")

# COMMAND ----------

# MAGIC %md ## 1. Read and verify the source files

# COMMAND ----------

records, hashes = D.load_source(SOURCE_DIR, DS["files"])
print({split: len(rows) for split, rows in records.items()}, "| hashes verified")

questions = [D.question_row(r, s, DS["version"]) for s, rs in records.items() for r in rs]
references = [D.reference_row(r, s, DS["version"]) for s, rs in records.items() for r in rs]
checks = D.check(questions, references)
for c in checks:
    print(f"{'OK  ' if c['ok'] else 'FAIL'} {c['check']}  {c['detail']}")
assert all(c["ok"] for c in checks), "Integrity checks failed; nothing written."
print(json.dumps(D.summary(references), indent=1))

# COMMAND ----------

# MAGIC %md ## 2. Write the Delta tables

# COMMAND ----------

S = T.StringType()
QUESTIONS_SCHEMA = T.StructType([
    T.StructField("uid", S, False),
    T.StructField("question", S, False),
    T.StructField("paragraphs", T.ArrayType(S), False),
    T.StructField("tables", T.ArrayType(S), False),
    T.StructField("original_split", S, False),
    T.StructField("dataset_version", S, False),
])
REFERENCES_SCHEMA = T.StructType([
    T.StructField("uid", S, False),
    T.StructField("original_split", S, False),
    T.StructField("dataset_version", S, False),
    T.StructField("published_answer", T.DoubleType(), True),
    T.StructField("published_program", S, True),
    T.StructField("question_type", S, True),
    T.StructField("table_evidence", T.ArrayType(S), True),
    T.StructField("text_evidence", T.ArrayType(T.IntegerType()), True),
    T.StructField("table_description", T.MapType(S, S), True),
    T.StructField("review_status", S, False),
    T.StructField("label_change", S, True),
    T.StructField("reviewed_answer", S, True),
    T.StructField("reviewed_unit", S, True),
    T.StructField("review_reasoning", S, True),
    T.StructField("alternatives", T.ArrayType(T.StructType([
        T.StructField("answer", S, True), T.StructField("unit", S, True), T.StructField("assumption", S, True),
    ])), True),
])
MANIFEST_SCHEMA = T.StructType([
    T.StructField("dataset_version", S, False),
    T.StructField("hf_repo", S, False),
    T.StructField("hf_revision", S, False),
    T.StructField("original_split", S, False),
    T.StructField("source_path", S, False),
    T.StructField("sha256", S, False),
    T.StructField("records", T.LongType(), False),
    T.StructField("ingested_at", T.TimestampType(), False),
])

now = datetime.now(timezone.utc)
manifest = [{
    "dataset_version": DS["version"], "hf_repo": DS["hf_repo"], "hf_revision": DS["hf_revision"],
    "original_split": split, "source_path": str(SOURCE_DIR / f"{split}.jsonl"), "sha256": hashes[split],
    "records": len(records[split]), "ingested_at": now,
} for split in records]

COMMENTS = {
    "mh_questions": "MultiHiertt Reviewed Subset: solver-facing inputs (uid, question, paragraphs, raw HTML tables).",
    "mh_references": "MultiHiertt Reviewed Subset: evaluator-only labels, evidence and review. Never pass to the solver.",
    "mh_manifest": "Provenance of the ingested files: Hugging Face revision, SHA-256, counts.",
}
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
for name, rows, schema in [
    ("mh_questions", questions, QUESTIONS_SCHEMA),
    ("mh_references", references, REFERENCES_SCHEMA),
    ("mh_manifest", manifest, MANIFEST_SCHEMA),
]:
    table = f"{CATALOG}.{SCHEMA}.{name}"
    (spark.createDataFrame(rows, schema).write.format("delta").mode("overwrite")
        .option("overwriteSchema", "true").saveAsTable(table))
    spark.sql(f"COMMENT ON TABLE {table} IS '{COMMENTS[name]}'")
    print(f"Wrote {table}: {len(rows)} rows")

# COMMAND ----------

# MAGIC %md ## 3. Verify what landed in Delta

# COMMAND ----------

T_ = f"{CATALOG}.{SCHEMA}"
landed = spark.sql(f"""
    SELECT
      (SELECT count(*) FROM {T_}.mh_questions)                                   AS questions,
      (SELECT count(DISTINCT uid) FROM {T_}.mh_questions)                        AS distinct_uids,
      (SELECT count(*) FROM {T_}.mh_references)                                  AS references,
      (SELECT count(*) FROM {T_}.mh_questions q LEFT ANTI JOIN {T_}.mh_references r USING (uid)) AS q_without_ref,
      (SELECT count(*) FROM {T_}.mh_questions q JOIN {T_}.mh_references r USING (uid)
        WHERE q.original_split != r.original_split)                              AS split_mismatch
""").first().asDict()
print(landed)
assert landed == {"questions": 120, "distinct_uids": 120, "references": 120,
                  "q_without_ref": 0, "split_mismatch": 0}, landed

display(spark.sql(f"""
    SELECT original_split, review_status, label_change, count(*) AS n
    FROM {T_}.mh_references GROUP BY ALL ORDER BY original_split, review_status, label_change
"""))
print("INGEST_RESULT", json.dumps({"landed": landed, "status": D.summary(references)}))
