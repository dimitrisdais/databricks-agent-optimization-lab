"""Tests for src/lab/dataset.py. Run with `pytest` or plainly: `python tests/test_dataset.py`.
Tests on the real files are skipped unless scripts/download_dataset.py has been run."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lab import dataset as D  # noqa: E402
from lab.config import load_config  # noqa: E402

CFG = load_config(ROOT)
RAW = ROOT / "data" / "raw" / CFG["dataset"]["version"]


def _record(uid, status="verified", change="unchanged"):
    return {
        "uid": uid,
        "paragraphs": ["p"],
        "tables": ["<table></table>"],
        "table_description": {"0-0-0": "d"},
        "qa": {"question": "q?", "answer": 1.0, "program": "add(1,0)", "table_evidence": ["0-0-0"],
               "text_evidence": [0], "question_type": "arithmetic"},
        "review": {"status": status, "label_change": change, "answer": "1" if status == "verified" else None,
                   "unit": None, "reasoning": "r", "alternatives": []},
    }


def test_question_row_exposes_only_allowlisted_fields():
    row = D.question_row(_record("x"), "train", "v")
    assert set(row) - {"original_split", "dataset_version"} == set(D.SOLVER_FIELDS)


def test_hash_mismatch_is_rejected(tmp_path=None):
    import tempfile
    folder = Path(tmp_path or tempfile.mkdtemp())
    (folder / "train.jsonl").write_text("{}\n", encoding="utf-8")
    try:
        D.load_source(folder, {"train": "0" * 64})
    except ValueError:
        return
    raise AssertionError("hash mismatch not detected")


def test_real_dataset_counts_and_checks():
    if not RAW.exists():
        print("skip: real dataset not downloaded")
        return
    records, _ = D.load_source(RAW, CFG["dataset"]["files"])
    version = CFG["dataset"]["version"]
    questions = [D.question_row(r, s, version) for s, rs in records.items() for r in rs]
    references = [D.reference_row(r, s, version) for s, rs in records.items() for r in rs]
    failed = [c for c in D.check(questions, references) if not c["ok"]]
    assert not failed, failed
    assert D.summary(references) == {
        "train/verified/unchanged": 42, "train/verified/corrected": 10,
        "train/open/undecided": 4, "train/mechanical_only/undecided": 4,
        "validation/verified/unchanged": 45, "validation/verified/corrected": 9,
        "validation/open/undecided": 3, "validation/mechanical_only/undecided": 3}


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"{len(tests)} tests passed")
