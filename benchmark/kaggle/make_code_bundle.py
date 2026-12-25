"""Build the Kaggle dataset that carries the shared evaluator's code (src/defectlens_bench) to Kaggle notebooks.

What: copies src/defectlens_bench into OUT/defectlens_bench and the run data into OUT/benchmark_data (canonical
test sets, standard draws, SubspaceAD's notebook as the source of its functions, MRAD's code bundle, the shared Kaggle
setup, V1's module and W1's code for the enhancement run), writes OUT/MANIFEST.json (git commit
and SHA-256 of every file) and OUT/dataset-metadata.json (private dataset nanonanite/defectlens-bench-eval-code).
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
    data = out / "benchmark_data"  # what the runs need besides the code (folders are kept: upload with -r tar)
    if data.exists():
        shutil.rmtree(data)
    shutil.copytree(ROOT / "benchmark" / "testsets", data / "testsets")
    shutil.copy(ROOT / "benchmark" / "draws.csv", data / "draws.csv")
    shutil.copy(ROOT / "benchmark" / "subspacead_own_draws.json", data / "subspacead_own_draws.json")  # parity mode
    shutil.copy(ROOT / "benchmark" / "pixel_draws.py", data / "pixel_draws.py")  # pixel-AUROC bootstrap draws
    shutil.copy(ROOT / "benchmark/kaggle/pixel_draws/jobs.json", data / "pixel_draws_jobs.json")
    shutil.copy(ROOT / "methods/subspacead/notebooks/industrial_6datasets.stripped.ipynb", data / "subspacead.ipynb")
    shutil.copy(ROOT / "methods/mrad/KAGGLE_READY_V2/mrad_v2_bundles.json", data / "mrad_v2_bundles.json")
    shutil.copy(ROOT / "benchmark/kaggle/common.py", data / "kaggle_common.py")
    (data / "v1").mkdir()
    v1 = ROOT / "enhancements/experiments/enhance/v1_goodphoto"  # V1's module (SHA-256 pinned by w1) and W1's code
    shutil.copy(v1 / "train_eval/main.py", data / "v1" / "v1_main.py")
    shutil.copy(v1 / "w1/w1.py", data / "v1" / "w1.py")
    # the GPU runners' own code: for the CPU preflight (benchmark/kaggle/preflight) and the gap-filling runs
    # (gap_run.py)
    (data / "runners").mkdir()
    for name in ("enhance", "subspacead", "mrad", "ablation", "speed"):
        shutil.copy(ROOT / f"benchmark/kaggle/{name}/main.py", data / "runners" / f"{name}_main.py")
    shutil.copy(ROOT / "benchmark/kaggle/gap/gap_run.py", data / "gap_run.py")
    (data / "gap").mkdir()  # the new gap runners' helpers, for the gap preflight (benchmark/kaggle/gap/preflight)
    for name in ("anomalyvfm_liver", "adaptclip_gap"):
        shutil.copy(ROOT / f"benchmark/kaggle/gap/{name}/main.py", data / "gap" / f"{name}_main.py")
    # Liver CT's copy, file by file (benchmark/kaggle/liver_prep v1), for kaggle_common.add_liver
    shutil.copy(ROOT / "benchmark/kaggle/liver_prep/run_v1/LIVER_MANIFEST.json", data / "liver_manifest.json")
    files = {p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted([*dest.rglob("*.py"), *data.rglob("*") ]) if p.is_file()}
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    copied = ["src", "benchmark", "methods/mrad/KAGGLE_READY_V2", "enhancements/experiments/enhance/v1_goodphoto"]
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", *copied], capture_output=True, text=True,
                           check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"{copied} has uncommitted changes: commit first, so the manifest names them exactly")
    (out / "MANIFEST.json").write_text(json.dumps({"commit": commit, "files": files}, indent=1))
    (out / "dataset-metadata.json").write_text(json.dumps(
        {"title": "defectlens-bench-eval-code", "id": DATASET_ID, "licenses": [{"name": "other"}]}, indent=1))
    print(f"bundle at {out}: {len(files)} files, commit {commit[:10]}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
