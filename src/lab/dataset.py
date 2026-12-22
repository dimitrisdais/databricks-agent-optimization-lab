"""MultiHiertt Reviewed Subset: read the pinned JSONL files, split each record into solver inputs and
evaluator-only references, and check the result. The original Train/Validation splits are kept as they are.

Pure Python (no Spark), so it runs and is tested locally; notebooks/02_ingest_dataset.py writes the rows to Delta.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

# The only fields the solver may see. Everything else in a record is evaluator-only.
SOLVER_FIELDS = ("uid", "question", "paragraphs", "tables")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_source(folder: Path, expected_sha256: dict[str, str]) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """Read <folder>/<split>.jsonl for each split in `expected_sha256`; fail if any hash differs."""
    records, hashes = {}, {}
    for split, expected in expected_sha256.items():
        path = Path(folder) / f"{split}.jsonl"
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"{path}: SHA-256 {actual} does not match the pinned {expected}")
        records[split], hashes[split] = read_jsonl(path), actual
    return records, hashes


def question_row(record: dict, original_split: str, dataset_version: str) -> dict:
    """Solver-facing row: exactly SOLVER_FIELDS plus provenance."""
    return {
        "uid": record["uid"],
        "question": record["qa"]["question"],
        "paragraphs": list(record["paragraphs"]),
        "tables": list(record["tables"]),  # raw HTML, unchanged
        "original_split": original_split,
        "dataset_version": dataset_version,
    }


def reference_row(record: dict, original_split: str, dataset_version: str) -> dict:
    """Evaluator-only row: published label, annotated evidence and the review."""
    qa, review = record["qa"], record["review"]
    return {
        "uid": record["uid"],
        "original_split": original_split,
        "dataset_version": dataset_version,
        "published_answer": float(qa["answer"]),
        "published_program": qa["program"],
        "question_type": qa["question_type"],
        "table_evidence": [str(x) for x in qa["table_evidence"]],
        "text_evidence": [int(x) for x in qa["text_evidence"]],
        "table_description": {str(k): str(v) for k, v in record["table_description"].items()},
        "review_status": review["status"],
        "label_change": review["label_change"],
        "reviewed_answer": review["answer"],
        "reviewed_unit": review["unit"],
        "review_reasoning": review["reasoning"],
        "alternatives": [
            {"answer": str(a.get("answer")), "unit": a.get("unit"), "assumption": a.get("assumption")}
            for a in review["alternatives"]
        ],
    }


def check(questions: list[dict], references: list[dict]) -> list[dict]:
    """Integrity checks; each result is {check, ok, detail}. Run on the rows before writing to Delta."""
    results = []

    def add(name, ok, detail=""):
        results.append({"check": name, "ok": bool(ok), "detail": str(detail)})

    q_uids = [q["uid"] for q in questions]
    r_uids = {r["uid"] for r in references}
    add("uids unique across splits", len(q_uids) == len(set(q_uids)), f"{len(q_uids)} rows, {len(set(q_uids))} unique")
    add("every question has a reference", set(q_uids) == r_uids, f"missing {len(set(q_uids) ^ r_uids)}")
    solver_cols = set(questions[0]) - {"original_split", "dataset_version"}
    add("solver columns = allowlist", solver_cols == set(SOLVER_FIELDS), sorted(solver_cols))
    verified_without_answer = [r["uid"] for r in references if r["review_status"] == "verified" and not r["reviewed_answer"]]
    add("verified records have a reviewed answer", not verified_without_answer, verified_without_answer)
    return results


def summary(references: list[dict]) -> dict:
    """Review status (and label change) per original split, for the results note."""
    return dict(Counter(f"{r['original_split']}/{r['review_status']}/{r['label_change']}" for r in references))
