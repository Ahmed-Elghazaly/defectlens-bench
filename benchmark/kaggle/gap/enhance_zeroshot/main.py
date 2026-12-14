"""Gap-filling run: the enhance runner (benchmark/kaggle/enhance/main.py) on the 10 sets without a training pool
(k = 0 and transductive only; no standard draws exist there), through benchmark/kaggle/gap/gap_run.py (the runner's
own code from the eval-code bundle, ONLY = SETS)."""

import sys
from pathlib import Path

SETS = {"ksdd", "headct", "brainmri", "br35h", "isic", "cvc_clinicdb", "cvc_colondb", "kvasir", "endo", "tn3k"}

code = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json") if (p.parent / "defectlens_bench").is_dir()]
if len(code) != 1:
    raise RuntimeError(f"expected one eval-code bundle, found {code}")
sys.path.insert(0, str(code[0] / "benchmark_data"))
import gap_run  # noqa: E402

gap_run.run("enhance", SETS, code[0] / "benchmark_data")
