"""Ablation notebook "views": the arms in RUN of benchmark/kaggle/ablation/main.py (each arm is explained there),
run from the eval-code bundle through benchmark/kaggle/gap/gap_run.py."""

import sys
from pathlib import Path

SETTINGS = {"RUN": ("ref-rot1",),
 "TRACE": {"mvtec": ["bottle", "hazelnut", "metal_nut", "transistor"],
           "visa": ["capsules", "pcb1"],
           "mpdd": ["bracket_white", "metal_plate"],
           "btad": ["01"]}}

code = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json") if (p.parent / "defectlens_bench").is_dir()]
if len(code) != 1:
    raise RuntimeError(f"expected one eval-code bundle, found {code}")
sys.path.insert(0, str(code[0] / "benchmark_data"))
import gap_run  # noqa: E402

CORE = {"mvtec", "visa", "mpdd", "btad", "dtd_synthetic", "ksdd2"}
gap_run.run("ablation", CORE, code[0] / "benchmark_data", SETTINGS)
