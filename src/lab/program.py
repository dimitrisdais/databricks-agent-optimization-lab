"""The DSPy solver and the GEPA metric.

The solver sees only the allowlisted inputs (question, paragraphs, raw HTML tables). Starting instructions are the
harness-lab solver prompt (solver/harnesses/S1.txt) with the tool, file and sandbox lines removed, because this
solver is a single model call without tools.
"""

import dspy

from .scoring import compare

STARTING_INSTRUCTIONS = """You are solving ONE MultiHiertt financial reasoning task.
The inputs contain the question and the FULL document context (paragraphs and raw HTML financial tables).
No separate retrieval is needed.

Context selection before calculating
The supplied tables and paragraphs may come from different companies, filings, or
reporting periods. Identify the tables and paragraphs relevant to the question and
establish the company, period, metric, and financial scope where the context supports
them. Check table headers, column-specific footnotes, and units. Neighboring items
may come from different documents. Combine figures across sources only when the
question calls for it. Leave missing company, filing, or period details unknown.

Treat HTML row/column hierarchy and financial units carefully. Reason over multiple
tables and passages as needed. Do not guess.

answer: final answer only (number, text or list as appropriate), no units unless asked.
If you genuinely cannot solve it, answer with the string UNRESOLVED."""


class FinancialQA(dspy.Signature):
    question: str = dspy.InputField()
    paragraphs: list[str] = dspy.InputField(desc="Text passages from the filings")
    tables: list[str] = dspy.InputField(desc="Financial tables as raw HTML")
    answer: str = dspy.OutputField()


def build_solver(instructions: str = STARTING_INSTRUCTIONS) -> dspy.Module:
    return dspy.ChainOfThought(FinancialQA.with_instructions(instructions))


def to_example(question_row: dict) -> dspy.Example:
    """Only the allowlisted solver fields become inputs; uid is carried for the metric lookup."""
    return dspy.Example(uid=question_row["uid"], question=question_row["question"],
                        paragraphs=list(question_row["paragraphs"]), tables=list(question_row["tables"])
                        ).with_inputs("question", "paragraphs", "tables")


def _describe(entry: dict) -> str:
    unit = f" {entry['unit']}" if entry.get("unit") else ""
    note = f" (if: {entry['assumption']})" if entry.get("assumption") else ""
    return f"{entry['answer']}{unit}{note}"


def make_gepa_metric(train_references: dict, train_accepted: dict):
    """GEPA metric over verified Train only. Score = scoring-v1 correctness. Feedback states the outcome and,
    when wrong, the accepted reference(s) and the reviewer's explanation of the Train answer.
    `train_references` / `train_accepted` are keyed by uid and must contain Train records only."""

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        uid = gold.uid
        if uid not in train_accepted:
            raise KeyError(f"{uid} is not a Train reference; GEPA must only see Train examples.")
        answer = getattr(pred, "answer", None)
        verdict = compare(answer, train_accepted[uid])
        score = float(verdict["correct"])
        if verdict["correct"]:
            feedback = f"Correct (scoring-v1 match: {verdict['match']})."
        else:
            ref = train_references[uid]
            accepted = "; ".join(_describe(entry) for entry, _ in train_accepted[uid])
            reason = {"abstained": "The answer was UNRESOLVED.",
                      "invalid": f"The answer could not be parsed as one number ({verdict.get('reason')}).",
                      "no_numeric_match": "The number does not match any accepted reference."}[verdict["match"]]
            feedback = (f"Incorrect. {reason} Answer given: {answer!r}. Accepted reference(s): {accepted}. "
                        f"Reviewer explanation of the reference: {ref['review_reasoning']}")
        return dspy.Prediction(score=score, feedback=feedback)

    return metric
