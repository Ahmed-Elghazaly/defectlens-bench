"""Gap-filling run: SubspaceAD's per-image scores of the standard draws at seeds 20 and 30, which the re-run v3 scored
but did not keep (benchmark/results/subspacead: maps and class files of seed 10 only), for benchmark/bootstrap_run.py.
The SubspaceAD runner (benchmark/kaggle/subspacead/main.py, through gap_run) on the 8 few-shot sets with
  BATCH = False            no batch zero-shot pass (already kept; it would double the feature extraction),
  KEEP_ALL_SCORES = True   ids / scores / labels of every setting + INDEX.csv (the scored files' SHA-256),
  KEEP_SEED = "none"       no maps (seed 10's are kept from v3); seed 10's file hashes check that the re-run is
                           byte-identical to v3.
The rows equal v3's (deterministic PCA; checked at import); they are not imported as results.
"""

import sys
from pathlib import Path

SETS = {"mvtec", "visa", "mpdd", "btad", "dtd_synthetic", "ksdd2", "dagm", "liver_ct"}
SETTINGS = {"BATCH": False, "KEEP_ALL_SCORES": True, "KEEP_SEED": "none"}

code = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json") if (p.parent / "defectlens_bench").is_dir()]
if len(code) != 1:
    raise RuntimeError(f"expected one eval-code bundle, found {code}")
sys.path.insert(0, str(code[0] / "benchmark_data"))
import gap_run  # noqa: E402

gap_run.run("subspacead", SETS, code[0] / "benchmark_data", SETTINGS)
