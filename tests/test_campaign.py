"""Tests for the campaign proposer and research memory. No network, no dspy.

Needs the `gepa` package (0.0.17) importable. Locally without it installed:
    python tests/test_campaign.py <path to an unpacked gepa 0.0.17 wheel> [<Run 0 gepa_iterations.log> <gepa_candidates.json>]
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])

from lab import proposer, research_memory as rm  # noqa: E402


class FakeResponse:
    def __init__(self, finish):
        self.choices = [type("C", (), {"finish_reason": finish})()]


class FakeLM:
    """Mimics dspy.LM: __call__ returns a list of strings and appends to history."""

    def __init__(self, outputs):
        self.outputs, self.history, self.prompts = list(outputs), [], []

    def __call__(self, prompt):
        text, finish = self.outputs.pop(0)
        self.prompts.append(prompt)
        self.history.append({"response": FakeResponse(finish), "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
        return [text]


def test_parity_and_templates():
    assert proposer.parity_check() == "proposer parity check passed"
    default = proposer.default_signature().prompt_template
    guidance = (ROOT / "prompts" / "reflection_generalisation.md").read_text(encoding="utf-8")
    compact = (ROOT / "prompts" / "reflection_compactness.md").read_text(encoding="utf-8")
    g = proposer.build_template(guidance)
    assert proposer.DEFAULT_PARAGRAPH not in g and guidance.strip() in g
    assert g.replace(guidance.strip(), proposer.DEFAULT_PARAGRAPH) == default  # only the paragraph changed
    l = proposer.build_template(guidance, compact)
    assert compact.strip() in l and l.index(guidance.strip()) < l.index(compact.strip())
    m = proposer.build_template(guidance, memory=True)
    assert m.index(proposer.MEMORY_SLOT) < m.index(proposer.TASK_ANCHOR)
    assert m.replace(proposer.MEMORY_SLOT + "\n\n", "") == g


def feed(tracker, *messages):
    for msg in messages:
        tracker.feed(msg)


def test_proposer_memory_flow():
    tracker = rm.EventTracker()
    header = (ROOT / "prompts" / "reflection_memory.md").read_text(encoding="utf-8")
    parent = "P" * 1000
    seed = [{"source": "run0", "record_id": "run0-it8", "iteration": 8, "parent_index": 2, "parent_sha": rm.sha("x"),
             "parent_chars": 5297, "parent_correct": 43, "proposal_sha": rm.sha(parent), "proposal_chars": 1000,
             "sample_parent": 6.0, "sample_proposal": 8.0, "outcome": "accepted", "full_correct": 45, "n_full": 52,
             "candidate_index": 3, "change_summary": "Added a table parsing section."}]
    summaries = []

    def summarise(items):
        summaries.append(items)
        return {i["id"]: "Rewrote the unit rules." for i in items}

    memory = rm.SessionMemory(seed, tracker, header, max_records=10, n_full=52, label="M_s1", summarise=summarise)
    good = "N" * 900
    lm = FakeLM([(f"```\n{good}\n```", "stop"), ("rambling", "length")])
    prop = proposer.GuidedProposer(lm, proposer.build_template("G", memory=True), tracker, memory)
    dataset = {"predict": [{"Inputs": {"question": "q"}, "Generated Outputs": {"answer": "1"}, "Feedback": "f"}]}

    feed(tracker, "Iteration 1: Selected program 0 score: 0.8653846153846154")
    out = prop({"predict": parent}, dataset, ["predict"])
    assert out == {"predict": good}
    assert "run0-it8" in lm.prompts[0] and "This change produced the current instructions" in lm.prompts[0]
    feed(tracker, f"Iteration 1: Proposed new text for predict: {good}",
         "Iteration 1: New subsample score 7.0 is not better than old score 9.0, skipping")

    feed(tracker, "Iteration 2: Selected program 0 score: 0.8653846153846154")
    try:
        prop({"predict": parent}, dataset, ["predict"])
        raise AssertionError("truncated output was accepted")
    except proposer.ProposalFailed:
        pass
    feed(tracker, "Iteration 2: Exception during reflection/proposal: Iteration 2: output cut off at the token cap")
    assert "M_s1-it1" in lm.prompts[1] and "rejected on the sample (7 vs 9" in lm.prompts[1]
    memory.sync()
    outcomes = {r["record_id"]: r["outcome"] for r in memory.session}
    assert outcomes == {"M_s1-it1": "rejected_sample", "M_s1-it2": "proposal_failed"}, outcomes
    assert len(summaries) == 1  # no summary call for a failed proposal
    assert [c["failed"] for c in prop.calls] == [None, "output cut off at the token cap"]
    rows = rm.to_rows(memory.session, campaign_id="c", snapshot_id="s", arm="M", seed=1, mlflow_run_id="r")
    assert set(rows[0]) == set(rm.FIELDS)


def test_summaries_parse():
    text = 'Here: [{"id": "a", "summary": "x"}, {"id": "b", "summary": "y"}]'
    assert rm.parse_summaries(text, ["a", "b"]) == {"a": "x", "b": "y"}
    try:
        rm.parse_summaries(text, ["a", "c"])
        raise AssertionError("missing id not detected")
    except ValueError:
        pass


def test_run0_log(log_path, candidates_path):
    tracker = rm.parse_log(Path(log_path).read_text(encoding="utf-8"))
    cands = json.loads(Path(candidates_path).read_text(encoding="utf-8"))
    texts = [c["instructions"] for c in cands["candidates"]]
    records = rm.records_from_log(tracker, texts, n_full=52, source="run0")
    outcomes = [r["outcome"] for r in records]
    assert len(records) == 12, len(records)
    assert outcomes.count("accepted") == 4 and outcomes.count("rejected_sample") == 8, outcomes
    accepted = {r["candidate_index"]: r for r in records if r["outcome"] == "accepted"}
    for idx, r in accepted.items():
        assert r["proposal_sha"] == cands["candidates"][idx]["instructions_sha256"], idx
        assert r["full_correct"] == round(cands["candidates"][idx]["train_score"] * 52)
    assert tracker.iterations[6]["outcome"] == "skipped_perfect"
    prompt = rm.summary_prompt([{"id": r["record_id"], "parent": texts[r["parent_index"]],
                                 "proposal": tracker.iterations[r["iteration"]]["proposal"]} for r in records[:6]])
    print(f"run0: {len(records)} proposals {outcomes}; summary prompt for 6 = {len(prompt):,} chars")


if __name__ == "__main__":
    test_parity_and_templates()
    test_proposer_memory_flow()
    test_summaries_parse()
    if len(sys.argv) > 3:
        test_run0_log(sys.argv[2], sys.argv[3])
    print("campaign tests passed")
