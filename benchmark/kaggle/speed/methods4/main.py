"""Speed, memory and parameters of AnomalyVFM-Ref, SubspaceAD and MRAD (benchmark/kaggle/speed/main.py), run from the
eval-code bundle through benchmark/kaggle/gap/gap_run.py."""

import sys
from pathlib import Path

SETTINGS = {"METHOD": "methods4"}

code = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json") if (p.parent / "defectlens_bench").is_dir()]
if len(code) != 1:
    raise RuntimeError(f"expected one eval-code bundle, found {code}")
sys.path.insert(0, str(code[0] / "benchmark_data"))
import gap_run  # noqa: E402

gap_run.run("speed", {"mvtec"}, code[0] / "benchmark_data", SETTINGS)
