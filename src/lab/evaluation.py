"""Shared evaluation helpers for notebooks 03 (optimise) and 04 (evaluate).

Every evaluated answer is appended to the Delta table `mh_eval_results`, scored with scoring-v1.
"""

import hashlib
import time
from datetime import datetime, timezone

import mlflow

from .scoring import SCORING_POLICY, accepted_references, compare

RESULT_SCHEMA = """batch_id string, mlflow_run_id string, candidate string, eval_set string, uid string,
original_split string, review_status string, answer string, correct boolean, match string, latency_ms double,
error string, trace_id string, solver_endpoint string, instructions_sha256 string, scoring_policy string,
dataset_version string, created_at timestamp"""


def ensure_results_table(spark, table: str):
    spark.sql(f"CREATE TABLE IF NOT EXISTS {table} ({RESULT_SCHEMA}) USING DELTA "
              f"COMMENT 'Per-question answers and scoring-v1 verdicts from notebooks/03_optimise.py and 04_evaluate.py'")


def accepted_by_uid(references: dict) -> dict:
    """Accepted references per uid; None = no reference (e.g. an open question without alternatives)."""
    accepted = {}
    for uid, ref in references.items():
        try:
            accepted[uid] = accepted_references(ref) or None
        except ValueError:
            accepted[uid] = None
    return accepted


def instructions_of(prog) -> str:
    return prog.predict.signature.instructions


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _last_trace():
    try:
        return mlflow.get_last_active_trace_id()
    except Exception:
        return None


class Recorder:
    """Runs a program on questions, scores each answer and appends the rows to Delta."""

    def __init__(self, spark, table, batch_id, solver_endpoint, dataset_version, accepted):
        self.spark, self.table, self.batch_id = spark, table, batch_id
        self.solver_endpoint, self.dataset_version, self.accepted = solver_endpoint, dataset_version, accepted

    def row(self, run_id, candidate, eval_set, q, instr_sha, answer, correct, match, latency_ms=None,
            error=None, trace_id=None):
        return dict(batch_id=self.batch_id, mlflow_run_id=run_id, candidate=candidate, eval_set=eval_set,
                    uid=q["uid"], original_split=q["original_split"], review_status=q["review_status"],
                    answer=answer, correct=correct, match=match, latency_ms=latency_ms, error=error,
                    trace_id=trace_id, solver_endpoint=self.solver_endpoint, instructions_sha256=instr_sha,
                    scoring_policy=SCORING_POLICY, dataset_version=self.dataset_version,
                    created_at=datetime.now(timezone.utc))

    def write(self, rows):
        if rows:
            self.spark.createDataFrame(rows, RESULT_SCHEMA).write.mode("append").saveAsTable(self.table)

    def answer(self, prog, candidate, eval_set, q, run_id, instr_sha=None):
        """Run one question and return its scored row (not written)."""
        start, before = time.perf_counter(), _last_trace()
        answer, error = None, None
        try:
            pred = prog(**{k: q[k] for k in ("question", "paragraphs", "tables")})
            answer = str(pred.answer)
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc)[:300]}"
        trace_id = _last_trace()
        refs = self.accepted[q["uid"]]
        if error:
            correct, match = False, "execution_failure"
        elif refs is None:
            correct, match = None, "no_reference"
        else:
            verdict = compare(answer, refs)
            correct, match = verdict["correct"], verdict["match"]
        return self.row(run_id, candidate, eval_set, q, instr_sha or sha(instructions_of(prog)), answer, correct,
                        match, 1000 * (time.perf_counter() - start), error, None if trace_id == before else trace_id)

    def evaluate(self, prog, candidate, eval_set, questions, run_id, max_consecutive_errors=3):
        results, consecutive = [], 0
        instr_sha = sha(instructions_of(prog))
        for q in questions:
            row = self.answer(prog, candidate, eval_set, q, run_id, instr_sha)
            results.append(row)
            consecutive = consecutive + 1 if row["error"] else 0
            error = row["error"]
            if consecutive >= max_consecutive_errors:
                self.write(results)
                raise RuntimeError(f"Stopped after {consecutive} consecutive errors; last: {error}")
        self.write(results)
        return results


def accuracy(results) -> dict:
    scored = [r for r in results if r["correct"] is not None]
    n_correct = sum(bool(r["correct"]) for r in scored)
    return {"n": len(results), "n_scored": len(scored), "n_correct": n_correct,
            "accuracy": round(n_correct / len(scored), 4) if scored else None,
            "n_errors": sum(r["error"] is not None for r in results)}


def token_usage(lm) -> dict:
    usage = {"calls": len(lm.history), "prompt_tokens": 0, "completion_tokens": 0, "truncated": 0}
    for entry in lm.history:
        u = entry.get("usage") or {}
        usage["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
        usage["completion_tokens"] += int(u.get("completion_tokens") or 0)
        try:
            usage["truncated"] += entry["response"].choices[0].finish_reason == "length"
        except Exception:
            pass
    return usage
