"""Download the pinned MultiHiertt Reviewed Subset into data/raw/<version>/ and verify the SHA-256 hashes.

Usage (from the project root):  python scripts/download_dataset.py
Settings come from the `dataset` section of config/lab.yml. Needs PyYAML; no login (public dataset).
Then upload the files to the Unity Catalog Volume (see docs/SETUP.md, "Load the dataset").
"""

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lab.config import load_config  # noqa: E402
from lab.dataset import sha256_file  # noqa: E402


def main() -> int:
    ds = load_config(ROOT)["dataset"]
    target = ROOT / "data" / "raw" / ds["version"]
    target.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/datasets/{ds['hf_repo']}/resolve/{ds['hf_revision']}"
    failed = False
    for split, expected in ds["files"].items():
        path = target / f"{split}.jsonl"
        if not path.exists() or sha256_file(path) != expected:
            print(f"Downloading {split}.jsonl @ {ds['hf_revision'][:12]} ...")
            urllib.request.urlretrieve(f"{base}/{split}.jsonl", path)
        actual = sha256_file(path)
        ok = actual == expected
        failed |= not ok
        print(f"{'OK  ' if ok else 'FAIL'} {path.relative_to(ROOT)} sha256={actual}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
