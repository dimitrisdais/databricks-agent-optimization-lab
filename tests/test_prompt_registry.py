"""Prompt Registry module without network: fake MLflow with Run 0, one arm and one Validation report.
Run: python tests/test_prompt_registry.py"""

import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lab import prompt_registry as pr  # noqa: E402

P0 = "Answer the question. Return the final answer only."
P1 = P0 + "\nRound ratios to two decimals."
P2 = P1 + "\nUse the most recent year when the year is not given."
P3 = "Answer briefly. Return the final answer only."


def run(run_id, tags):
    return NS(info=NS(run_id=run_id), data=NS(tags=tags))


ARTIFACTS = {
    ("r0", "gepa_candidates.json"): {"best_idx": 1, "candidates": [
        {"index": 0, "parents": [None], "instructions": P0}, {"index": 1, "parents": [0], "instructions": P1}]},
    ("r0t", "train_table.json"): {"counts": {"verified": 52, "open": 4, "mechanical_only": 4},
                                  "table": [{"candidate": 0, "all_train": 39}, {"candidate": 1, "all_train": 50}]},
    ("prep", "memory_snapshot.json"): {"records": [{"proposal_sha": pr.sha(P1), "change_summary": "Adds rounding."}]},
    ("a1", "gepa_candidates.json"): {"best_idx": 2, "candidates": [
        {"index": 0, "parents": [None], "instructions": P1}, {"index": 1, "parents": [0], "instructions": P2},
        {"index": 2, "parents": [0], "instructions": P3}]},
    ("a1", "train_table.json"): {"counts": {"verified": 52, "other": 8},
                                 "table": [{"candidate": 0, "all_train": 46}, {"candidate": 1, "all_train": 47},
                                           {"candidate": 2, "all_train": 48}]},
    ("a1", "candidate_labels.json"): {"labels": {"1": "Adds default-year rule"}},
    ("ev", "campaign_validation.json"): {"programs": [
        {"sha": pr.sha(P0)[:12], "verified_correct": 33, "verified_n": 54, "open_correct": 1, "open_n": 3,
         "mechanical_only_correct": 0, "mechanical_only_n": 3, "errors": 0, "vs_c0": {"n": 54}},
        {"sha": pr.sha(P3)[:12], "verified_correct": 37, "verified_n": 54, "open_correct": 0, "open_n": 3,
         "mechanical_only_correct": 0, "mechanical_only_n": 3}]},
}
RUNS = [run("prep", {"role": "prepare"}), run("a1", {"role": "arm", "valid": "true", "label": "A_s1", "arm": "A",
                                                     "seed": "1"}),
        run("bad", {"role": "arm", "valid": "false", "label": "G_s1"}), run("ev", {"role": "evaluate", "valid": "true"})]


class FakeRegistry:
    def __init__(self):
        self.versions, self.aliases, self.prompts = [], {}, []

    def register_prompt(self, name, template, commit_message, tags):
        v = NS(version=len(self.versions) + 1, template=template, commit_message=commit_message, tags=dict(tags))
        self.versions.append(v)
        return v

    def set_prompt_alias(self, name, alias, version):
        self.aliases[alias] = version

    def search_prompt_versions(self, name):
        return list(self.versions)

    def set_prompt_version_tag(self, name, version, key, value):
        self.versions[version - 1].tags[key] = value

    def get_prompt(self, name):
        return NS(tags=dict(getattr(self, "prompt_tags", {})))

    def set_prompt_tag(self, name, key, value):
        self.prompt_tags = {**getattr(self, "prompt_tags", {}), key: value}


reg = FakeRegistry()
mlflow = NS(search_runs=lambda *a, **k: RUNS,
            artifacts=NS(load_dict=lambda uri: ARTIFACTS[tuple(uri.removeprefix("runs:/").split("/", 1))]),
            genai=NS(register_prompt=reg.register_prompt, set_prompt_alias=reg.set_prompt_alias))
CAMP = {"start_run_id": "r0", "start_train_table_run_id": "r0t"}


def test_labels_parse_and_prompt():
    out = pr.parse_labels('x [{"id": "a", "label": "One two three four five six seven eight nine ten eleven."}]',
                          ["a", "b"])
    assert out == {"a": "One two three four five six seven eight nine ten"}
    text = pr.describe_prompt([{"id": "a", "text": P1, "parent": P0, "intent": "Adds rounding."},
                               {"id": "b", "text": P0, "parent": None}])
    assert "```diff" in text and "no parent" in text and "Intended change: Adds rounding." in text
    labels, errors = pr.describe(lambda p: 1 / 0, [{"id": "a", "text": P0, "parent": None}])
    assert labels == {} and errors and "ZeroDivisionError" in errors[0]


def test_collect_and_register():
    entries = pr.collect(mlflow, "exp", "camp", CAMP)
    assert [e["source"] for e in entries] == ["run0:c0", "run0:c1", "A_s1:c1", "A_s1:c2"]  # A_s1:c0 = run0:c1
    e = {x["source"]: x for x in entries}
    assert e["run0:c1"]["seen_in"] == ["run0:c1", "A_s1:c0"] and e["run0:c1"]["selected_in"] == ["run0"]
    assert e["run0:c0"]["train"] == (39, 60) and e["run0:c0"]["val"] == (34, 60)
    assert e["A_s1:c2"]["train"] == (48, 60) and e["A_s1:c2"]["val"] == (37, 60) and e["A_s1:c2"]["selected_in"] == ["A_s1"]
    assert e["run0:c1"]["intent"] == "Adds rounding." and e["A_s1:c1"]["label"] == "Adds default-year rule"
    assert e["run0:c1"]["parent_text"] == P0 and e["A_s1:c1"]["parent_text"] == P1

    calls = []

    def complete(prompt):
        calls.append(prompt)
        ids = [line.split()[2] for line in prompt.splitlines() if line.startswith("### Version")]
        return str([{"id": i, "label": f"Label {i}"} for i in ids]).replace("'", '"')

    assert pr.label_missing(entries, complete) == [] and len(calls) == 1  # 3 unlabelled, one batch
    res = pr.register(mlflow, reg, "c.s.p", entries)
    assert [r["version"] for r in res] == [1, 2, 3, 4] and all(r["status"] == "registered" for r in res)
    assert reg.versions[0].commit_message == f"Label {pr.sha(P0)[:12]} · Train 39/60 (65%) · Val 34/60 (57%)"
    assert reg.versions[2].commit_message == "Adds default-year rule · Train 47/60 (78%) · Val –"
    assert reg.aliases == {"start": 1, "run0": 2, "a_s1": 4}
    assert reg.versions[1].tags["seen_in"] == "run0:c1,A_s1:c0" and reg.versions[3].tags["chars"] == str(len(P3))

    # Re-run: nothing new; a Validation score that arrived later is added as a tag
    entries[2]["val"] = (40, 60)
    res = pr.register(mlflow, reg, "c.s.p", entries, experiment_id="42")
    assert reg.prompt_tags["_mlflow_experiment_ids"] == ",42,"
    assert len(reg.versions) == 4 and all(r["status"] == "existing" for r in res)
    assert reg.versions[2].tags["val"] == "40/60 (67%)"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
