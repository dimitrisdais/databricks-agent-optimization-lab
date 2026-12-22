"""Tests for the ported scoring-v1 scorer. Run with `pytest` or `python tests/test_scoring.py`."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lab import dataset as D  # noqa: E402
from lab.config import load_config  # noqa: E402
from lab.scoring import accepted_references, compare, parse_reference  # noqa: E402

CFG = load_config(ROOT)
RAW = ROOT / "data" / "raw" / CFG["dataset"]["version"]


def test_rounding_units_format_and_lists():
    # Cases from the harness lab's tests/test_release.py.
    cases = [
        ("4651", "4651.14805", None, True),
        ("4652", "4651.14805", None, False),
        ("743.24", "743.2", "thousand barrels", True),
        ("743.26", "743.2", "thousand barrels", False),
        ("3.8 mph", "3.8", "mph", True),
        ("3.8 km/h", "3.8", "mph", False),
        ("67.95% (2014–2015, using 2014 as the baseline)", "0.67951", "ratio", True),
        ("Decreased by 16.8", "-16.8", "USD million", True),
        ("-16.8 million (an increase)", "-16.8", "USD million", False),
        ("[3149, 2536, 1995]", "7680", "million", False),
    ]
    for answer, target, unit, expected in cases:
        entry = {"answer": target, "unit": unit, "kind": "primary"}
        assert compare(answer, [(entry, parse_reference(target, unit))])["correct"] == expected, answer


def test_abstain_and_invalid():
    accepted = [({"answer": "1", "unit": None, "kind": "primary"}, parse_reference("1", None))]
    assert compare("UNRESOLVED", accepted)["match"] == "abstained"
    assert compare("no idea", accepted)["match"] == "invalid"


def test_reference_policy_on_real_data():
    if not RAW.exists():
        print("skip: real dataset not downloaded")
        return
    records, _ = D.load_source(RAW, CFG["dataset"]["files"])
    for split, rows in records.items():
        for record in rows:
            ref = D.reference_row(record, split, "v")
            accepted = accepted_references(ref)
            kinds = [e["kind"] for e, _ in accepted]
            status = ref["review_status"]
            if status == "verified":
                assert kinds[0] == "primary" and compare(ref["reviewed_answer"], accepted)["correct"]
            elif status == "mechanical_only":
                assert kinds == ["published"]
            else:
                assert set(kinds) <= {"alternative"}


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"{len(tests)} tests passed")
