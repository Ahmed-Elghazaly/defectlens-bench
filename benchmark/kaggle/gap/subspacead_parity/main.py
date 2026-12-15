"""Parity run: the SubspaceAD runner (benchmark/kaggle/subspacead/main.py, through gap_run) with SubspaceAD's OWN
recorded few-shot references and its own rotation key (REFS = "own", benchmark_data/subspacead_own_draws.json made by
benchmark/subspacead_own_draws.py) on the five sets of its recorded industrial run. Its rows (variant
R-own-draws-rerun) must equal the recorded R-own-draws rows (check_parity.py) and its PCA ranks the recorded ones
(RUN.json own_rank_match): proof that the runner reproduces SubspaceAD's own few-shot code. No batch pass, no maps.
"""

import sys
from pathlib import Path

SETS = {"mvtec", "visa", "mpdd", "btad", "dtd_synthetic"}
SETTINGS = {"BATCH": False, "KEEP_ALL_SCORES": False, "KEEP_SEED": "none", "REFS": "own"}

code = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json") if (p.parent / "defectlens_bench").is_dir()]
if len(code) != 1:
    raise RuntimeError(f"expected one eval-code bundle, found {code}")
sys.path.insert(0, str(code[0] / "benchmark_data"))
import gap_run  # noqa: E402

gap_run.run("subspacead", SETS, code[0] / "benchmark_data", SETTINGS)
