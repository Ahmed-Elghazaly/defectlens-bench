"""Gap run: SubspaceAD with the standard draws and SubspaceAD's OWN rotation key (KEY = "own": its _stat_key on the
path inside the dataset, the key with which the runner reproduced SubspaceAD's recorded runs exactly, results/
subspacead_parity), on the 8 few-shot sets. Replaces the first standard-draw run (results/subspacead, keyed on the
absolute path: another draw of rotation angles, machine-dependent for Liver CT) in RESULTS.md; that run stays on
record. Keeps every setting's per-image scores (INDEX.csv) for the bootstrap; no batch pass (unchanged), no maps.
"""

import sys
from pathlib import Path

SETS = {"mvtec", "visa", "mpdd", "btad", "dtd_synthetic", "ksdd2", "dagm", "liver_ct"}
SETTINGS = {"BATCH": False, "KEEP_ALL_SCORES": True, "KEEP_SEED": "none", "KEY": "own"}

code = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json") if (p.parent / "defectlens_bench").is_dir()]
if len(code) != 1:
    raise RuntimeError(f"expected one eval-code bundle, found {code}")
sys.path.insert(0, str(code[0] / "benchmark_data"))
import gap_run  # noqa: E402

gap_run.run("subspacead", SETS, code[0] / "benchmark_data", SETTINGS)
