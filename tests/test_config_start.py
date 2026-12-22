"""Config overlay (config/lab.local.yml) and automatic campaign start (campaign.resolve_start). No network.
Run: python tests/test_config_start.py"""

import hashlib
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lab import campaign  # noqa: E402
from lab.config import load_config  # noqa: E402


def test_local_overlay():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "config").mkdir()
        (root / "config" / "lab.yml").write_text("catalog: workspace\ncampaign:\n  start_run_id:\n  prompt_name: p\n")
        assert load_config(root)["campaign"]["start_run_id"] is None
        (root / "config" / "lab.local.yml").write_text("campaign:\n  start_run_id: abc\n")
        cfg = load_config(root)
        assert cfg["campaign"] == {"start_run_id": "abc", "prompt_name": "p"} and cfg["catalog"] == "workspace"


def run(run_id, name, start):
    return NS(info=NS(run_id=run_id, run_name=name, start_time=start))


class FakeMlflow:
    """Experiment with two finished full GEPA runs (newest first, as ordered by search_runs) and their tables."""
    TEXTS = ["start prompt", "better prompt"]

    def __init__(self):
        self.filters = []
        self.artifacts = NS(load_dict=lambda uri: {"best_idx": 1, "candidates": [
            {"instructions": t, "instructions_sha256": hashlib.sha256(t.encode()).hexdigest()} for t in self.TEXTS]})

    def get_experiment_by_name(self, name):
        return NS(experiment_id="7")

    def search_runs(self, ids, filter_string, order_by, output_format):
        self.filters.append(filter_string)
        if "gepa_run_id = 'new'" in filter_string:
            return [run("tt-new", "x-train-table", 3)]
        return [run("arm", "camp-A_s1", 5), run("new", "b-gepa", 4), run("old", "a-gepa", 1)]


def test_resolve_start():
    mlf = FakeMlflow()
    empty = {"start_run_id": None, "start_train_table_run_id": None, "start_candidate": None, "start_sha256": None}
    camp = campaign.resolve_start(mlf, "/exp", empty)
    assert camp["start_run_id"] == "new" and camp["start_train_table_run_id"] == "tt-new"
    assert camp["start_candidate"] == 1 and camp["start_sha256"] == hashlib.sha256(b"better prompt").hexdigest()
    assert "params.limit = 'None'" in mlf.filters[0] and "tags.valid = 'true'" in mlf.filters[0]
    text, _ = campaign.load_start(mlf, camp)
    assert text == "better prompt"
    # Pinned values are used as given; a wrong SHA is caught
    pinned = campaign.resolve_start(FakeMlflow(), "/exp", {**empty, "start_run_id": "old", "start_train_table_run_id": "t",
                                                           "start_candidate": 0})
    assert pinned["start_run_id"] == "old" and pinned["start_sha256"] == hashlib.sha256(b"start prompt").hexdigest()
    try:
        campaign.resolve_start(FakeMlflow(), "/exp", {**camp, "start_sha256": "0" * 64})
        raise AssertionError("wrong SHA accepted")
    except AssertionError as exc:
        assert "differs" in str(exc)


if __name__ == "__main__":
    test_local_overlay()
    test_resolve_start()
    print("config/start tests passed")
