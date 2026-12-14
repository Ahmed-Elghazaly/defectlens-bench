"""Gap-filling run: the subspacead runner (benchmark/kaggle/subspacead/main.py) on Liver CT only, through
benchmark/kaggle/gap/gap_run.py (the runner's own code from the eval-code bundle, ONLY = {"liver_ct"})."""

import sys
from pathlib import Path

code = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json") if (p.parent / "defectlens_bench").is_dir()]
if len(code) != 1:
    raise RuntimeError(f"expected one eval-code bundle, found {code}")
sys.path.insert(0, str(code[0] / "benchmark_data"))
import gap_run  # noqa: E402

gap_run.run("subspacead", {"liver_ct"}, code[0] / "benchmark_data")
