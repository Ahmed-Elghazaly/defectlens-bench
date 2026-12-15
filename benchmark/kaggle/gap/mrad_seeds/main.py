"""Gap-filling run: MRAD's stage-3 FT+ head at its two other training seeds (s222, s333), which MRAD trained but never
evaluated (its final evaluation and the benchmark's MRAD-FT+ column use s111), on the 8 stage-3 sets: the MRAD runner
(benchmark/kaggle/mrad/main.py, through gap_run) with STAGE1 = False and FT_SEEDS = (s222, s333). Gives MRAD-FT+'s
training-seed spread; rows are new variants stage3-ft-plus-s222 / -s333.
"""

import sys
from pathlib import Path

SETS = {"mvtec", "visa", "mpdd", "btad", "dtd_synthetic", "ksdd", "ksdd2", "dagm"}
SETTINGS = {"STAGE1": False, "FT_SEEDS": ("s222", "s333")}

code = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json") if (p.parent / "defectlens_bench").is_dir()]
if len(code) != 1:
    raise RuntimeError(f"expected one eval-code bundle, found {code}")
sys.path.insert(0, str(code[0] / "benchmark_data"))
import gap_run  # noqa: E402

gap_run.run("mrad", SETS, code[0] / "benchmark_data", SETTINGS)
