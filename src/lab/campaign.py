"""Shared setup for the campaign notebooks (05 prepare, 06 arm, 07 evaluate)."""

import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


MEMORY_TABLE = "research_memory"
SEED_SOURCE = "run0"


def param(dbutils, name, default):
    """Job/task parameter (read as a widget) if set and non-empty, else the notebook default."""
    try:
        value = dbutils.widgets.get(name)
    except Exception:
        return default
    return default if value in ("", None) else value


def as_int(value):
    return None if value in (None, "", "None") else int(value)


def versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for package in ("dspy", "gepa", "mlflow", "litellm", "databricks-sdk"):
        try:
            out[package] = version(package)
        except PackageNotFoundError:
            out[package] = "not installed"
    return out


def make_lm(endpoint, max_tokens, opt):
    # LiteLLM retries off: PatientLM does all retrying, pacing and failure recording.
    from . import lm  # imported here so the module loads without dspy (local tests)
    return lm.PatientLM(f"databricks/{endpoint}", temperature=0.0, max_tokens=max_tokens, cache=False,
                        num_retries=0, rate_limit_retries=opt["rate_limit_retries"],
                        wait_s=opt["rate_limit_wait_s"], min_interval_s=opt["min_call_interval_s"])


def experiment_path(repo_root: Path, cfg: dict) -> tuple[str, str]:
    directory = str(repo_root / "experiments").removeprefix("/Workspace")
    return directory, f"{directory}/{cfg['experiment_name']}"


def read_prompt(repo_root: Path, name: str) -> str:
    return (repo_root / "prompts" / name).read_text(encoding="utf-8")


def templates(repo_root: Path, arm_cfg: dict) -> dict:
    """Guidance texts for one arm (None where switched off)."""
    return {"generalisation": read_prompt(repo_root, "reflection_generalisation.md") if arm_cfg["generalisation"]
            else None,
            "compactness": read_prompt(repo_root, "reflection_compactness.md") if arm_cfg["compactness"] else None,
            "memory": arm_cfg["memory"]}


def _latest(mlflow, experiment_id: str, filter_string: str, suffix: str):
    runs = mlflow.search_runs([experiment_id], filter_string=filter_string, order_by=["attributes.start_time DESC"],
                              output_format="list")
    return next((r for r in runs if (r.info.run_name or "").endswith(suffix)), None)


def resolve_start(mlflow, experiment_name: str, camp: dict) -> dict:
    """Fills the campaign's starting point where config leaves it empty (portable default):
    start_run_id = latest finished, valid, full-size `*-gepa` run of notebook 03 in this experiment;
    start_train_table_run_id = its `*-train-table` run; start_candidate = GEPA's selected candidate (best_idx);
    start_sha256 = SHA-256 of that prompt. Values set in config (e.g. config/lab.local.yml) are used and checked."""
    from .evaluation import sha
    camp = dict(camp)
    exp = mlflow.get_experiment_by_name(experiment_name)
    if not camp.get("start_run_id"):
        run = exp and _latest(mlflow, exp.experiment_id, "attributes.status = 'FINISHED' AND tags.valid = 'true' "
                                                         "AND params.limit = 'None'", "-gepa")
        if not run:
            raise RuntimeError(f"No finished full-size GEPA run in {experiment_name}. Run the `optimise` job first "
                               "(LIMIT = None), or set campaign.start_run_id in config/lab.local.yml.")
        camp["start_run_id"] = run.info.run_id
    if not camp.get("start_train_table_run_id"):
        run = exp and _latest(mlflow, exp.experiment_id, f"params.gepa_run_id = '{camp['start_run_id']}'",
                              "-train-table")
        if not run:
            raise RuntimeError(f"No train-table run for GEPA run {camp['start_run_id']}; set "
                               "campaign.start_train_table_run_id in config/lab.local.yml.")
        camp["start_train_table_run_id"] = run.info.run_id
    run0 = mlflow.artifacts.load_dict(f"runs:/{camp['start_run_id']}/gepa_candidates.json")
    if camp.get("start_candidate") in (None, ""):
        camp["start_candidate"] = run0["best_idx"]
    text_sha = sha(run0["candidates"][int(camp["start_candidate"])]["instructions"])
    if camp.get("start_sha256"):
        assert text_sha == camp["start_sha256"], "Start candidate differs from the configured SHA-256."
    camp["start_sha256"] = text_sha
    print("Campaign start:", {k: camp[k] for k in ("start_run_id", "start_train_table_run_id", "start_candidate",
                                                    "start_sha256")})
    return camp


def load_start(mlflow, camp: dict) -> tuple[str, dict]:
    """Run 0's starting candidate (after resolve_start), checked against its SHA-256; also returns Run 0's
    candidate file."""
    from .evaluation import sha
    run0 = mlflow.artifacts.load_dict(f"runs:/{camp['start_run_id']}/gepa_candidates.json")
    text = run0["candidates"][camp["start_candidate"]]["instructions"]
    assert sha(text) == camp["start_sha256"], "Start candidate differs from the configured SHA-256."
    return text, run0
