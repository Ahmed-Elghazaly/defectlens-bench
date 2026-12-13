"""Build the Kaggle dataset that carries the shared evaluator's code (src/defectlens_bench) to Kaggle notebooks.

What: copies src/defectlens_bench into OUT/defectlens_bench, writes OUT/MANIFEST.json (git commit and SHA-256 of
every file) and OUT/dataset-metadata.json (private dataset nanonanite/defectlens-bench-eval-code).
Why: re-scoring runs on Kaggle next to the saved maps (17 GB that stay off the Mac); the notebook checks the manifest
so it scores with exactly this commit's code.
Usage: python benchmark/kaggle/make_code_bundle.py OUT
  then: uvx --python 3.12 --with six kaggle datasets create -p OUT   (first time; later: datasets version -m MSG)
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET_ID = "nanonanite/defectlens-bench-eval-code"


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "defectlens_bench"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(ROOT / "src" / "defectlens_bench", dest, ignore=shutil.ignore_patterns("__pycache__"))
    files = {p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(dest.rglob("*.py"))}
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "src"], capture_output=True, text=True,
                           check=True).stdout.strip()
    if dirty:
        raise SystemExit("src/ has uncommitted changes: commit first, so the manifest names the code exactly")
    (out / "MANIFEST.json").write_text(json.dumps({"commit": commit, "files": files}, indent=1))
    (out / "dataset-metadata.json").write_text(json.dumps(
        {"title": "defectlens-bench-eval-code", "id": DATASET_ID, "licenses": [{"name": "other"}]}, indent=1))
    print(f"bundle at {out}: {len(files)} files, commit {commit[:10]}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
