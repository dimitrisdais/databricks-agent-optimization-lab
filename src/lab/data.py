"""Load the ingested dataset from Unity Catalog, keeping solver inputs and references apart."""

from .dataset import SOLVER_FIELDS


def load(spark, catalog: str, schema: str) -> tuple[list[dict], dict[str, dict]]:
    """Return (questions, references_by_uid). Questions carry only the allowlisted solver fields plus
    original_split and review_status (used to select records, never passed to the solver)."""
    prefix = f"{catalog}.{schema}"
    columns = ", ".join(f"q.{c}" for c in SOLVER_FIELDS)
    rows = spark.sql(f"""
        SELECT {columns}, q.original_split, r.review_status
        FROM {prefix}.mh_questions q JOIN {prefix}.mh_references r USING (uid)
        ORDER BY q.original_split, q.uid
    """).collect()
    questions = [row.asDict(recursive=True) for row in rows]
    references = {r["uid"]: r.asDict(recursive=True) for r in spark.table(f"{prefix}.mh_references").collect()}
    return questions, references


def select(questions: list[dict], split: str, statuses) -> list[dict]:
    return [q for q in questions if q["original_split"] == split and q["review_status"] in set(statuses)]
