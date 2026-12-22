"""Find the project root and load config/lab.yml."""

from pathlib import Path

import yaml


def find_repo_root(start: Path | None = None) -> Path:
    """Nearest folder at or above `start` that contains databricks.yml (works locally, synced and in jobs)."""
    start = (start or Path.cwd()).resolve()
    for folder in (start, *start.parents):
        if (folder / "databricks.yml").exists():
            return folder
    raise FileNotFoundError(f"databricks.yml not found above {start}; run from inside the project folder.")


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in (override or {}).items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def load_config(repo_root: Path | None = None) -> dict:
    """config/lab.yml, overlaid with config/lab.local.yml if present (personal settings, gitignored, like .env)."""
    root = repo_root or find_repo_root()
    with open(root / "config" / "lab.yml", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    local = root / "config" / "lab.local.yml"
    if local.exists():
        with open(local, encoding="utf-8") as handle:
            cfg = _merge(cfg, yaml.safe_load(handle) or {})
    return cfg
