"""One-off consolidation of methods/subspacead into one complete version (run once on 2026-12-11; kept as the record).

Why: the team's repository kept three generations side by side (official -> benchmark_6datasets -> all_metrics); the
owner asked for one clean, most complete version (2026-12-11). Checked by content before anything was removed:
  - code: the 6-dataset notebook is the official notebook plus 4 datasets (only the dataset lists and loaders differ);
    the all-metrics 6-dataset notebook is the 6-dataset code plus 1,397 added lines (4 extra metrics) and also holds the
    visuals part; the Drive copy and the GitHub copies differ from the executed Kaggle copies only in the smoke flag
    `QUICK = True`.
  - numbers: the official run's 432 runs and the 6-dataset run's 784 runs are all in the all-metrics run's all_runs.csv
    with identical values on every shared column (0 differences); all 640 summary-table cells are equal; per-item
    scores (62,192 rows) are identical; ROI proposals differ only in the 4th decimal (rounding); eval672 and calibration
    tables are subsets; the remaining figures are the same figures re-drawn with 6 datasets.
Kept from the older generations because only they have it: the 6-dataset run's cache (subspacead_ckpt: fitted PCA
statistics, per-item scores, maps), its model record (__huggingface_repos__.json), and 4 heatmaps (DTD, KSDD2, MPDD).
Added: the KSDD2 + DAGM run's output files (Kaggle ezzkhaled04/rema-2ds), which existed only on Kaggle.
Result layout (one notebook per benchmark, one results folder per notebook):
  notebooks/industrial_6datasets  results/industrial_6datasets   MVTec AD, VisA, MPDD, BTAD, DTD-Synthetic, KSDD2
  notebooks/medical_9datasets     results/medical_9datasets      HeadCT, BrainMRI, Br35H, ISIC, CVC-ClinicDB,
                                                                 CVC-ColonDB, Kvasir, Endo, TN3K
  notebooks/ksdd2_dagm            results/ksdd2_dagm             KSDD2 (512-px processed copy, official split), DAGM
Usage: python tools/consolidate_subspacead.py <folder holding the downloaded rema-2ds output>
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import import_git as ig  # noqa: E402
import reorganize as ro  # noqa: E402

M = "methods/subspacead"
NB_OLD, RES_OLD = f"{M}/notebooks/all_metrics", f"{M}/results/all_metrics"
BENCH = f"{M}/results/benchmark_6datasets"
IND, MED, KD = f"{M}/results/industrial_6datasets", f"{M}/results/medical_9datasets", f"{M}/results/ksdd2_dagm"
HEAT = "subspacead_official_assets/heatmaps"

MOVES = [
    (f"{NB_OLD}/subspace-all-metrices-visuals-6datasets.ipynb", f"{M}/notebooks/industrial_6datasets.ipynb"),
    (f"{NB_OLD}/subspace-all-metrices-visuals-6datasets.stripped.ipynb",
     f"{M}/notebooks/industrial_6datasets.stripped.ipynb"),
    (f"{NB_OLD}/subspace-benchmaerk-new9-datasets.ipynb", f"{M}/notebooks/medical_9datasets.ipynb"),
    (f"{NB_OLD}/subspace-benchmaerk-new9-datasets.stripped.ipynb", f"{M}/notebooks/medical_9datasets.stripped.ipynb"),
    (f"{NB_OLD}/Rem_2_datasets.ipynb", f"{M}/notebooks/ksdd2_dagm.ipynb"),
    (f"{NB_OLD}/Rem_2_datasets.stripped.ipynb", f"{M}/notebooks/ksdd2_dagm.stripped.ipynb"),
    (f"{RES_OLD}/old_6datasets", IND),
    (f"{RES_OLD}/new_9datasets", MED),
    (f"{BENCH}/notebook_results/subspacead_ckpt", f"{IND}/subspacead_ckpt"),
    (f"{BENCH}/notebook_results/__huggingface_repos__.json", f"{IND}/__huggingface_repos__.json"),
    *[(f"{BENCH}/visuals/{HEAT}/heatmap_{c}.png", f"{IND}/{HEAT}/heatmap_{c}.png")
      for c in ("dtd_Woven_127", "ksdd2_ksdd2", "mpdd_bracket_black", "mpdd_tubes")],
    (f"{M}/docs/benchmark_6datasets/README.md", f"{M}/docs/team_README.md"),
]
NB_NEW = f"{M}/notebooks/industrial_6datasets.ipynb"
REMOVALS = [
    (f"{M}/notebooks/official", "first version (MVTec AD + VisA only, plus a visuals notebook); the industrial "
     "notebook is the same code with 4 more datasets, 4 more metrics and the visuals part", NB_NEW),
    (f"{M}/notebooks/benchmark_6datasets", "same 784 runs; the industrial notebook is this code plus 4 metrics and "
     "the visuals part (copies with QUICK = True are the smoke-test setting of the same code)", NB_NEW),
    (f"{NB_OLD}/subspace-all-metrices-visuals-6datasets.drive.ipynb", "Drive copy of the industrial notebook that "
     "differs only in QUICK = True (smoke-test flag); the executed Kaggle copy is kept", NB_NEW),
    (f"{M}/results/official", "432 runs, all with identical values in the industrial results (784 runs); ROI "
     "proposals equal to the 4th decimal; figures re-drawn there with 6 datasets; heatmaps byte-identical there", IND),
    (BENCH, "784 runs, identical values in the industrial results (which add 4 metrics); figures byte-identical "
     "there; its cache, model record and 4 extra heatmaps were moved there", IND),
]


def main(argv: list[str]) -> None:
    out = Path(argv[1])
    rows = ig.import_dir(out, ig.ROOT / KD, "kaggle_ezzkhaled04", "https://www.kaggle.com/code/ezzkhaled04/rema-2ds",
                         exclude=["*.zip"])
    print(f"imported {len(rows)} files of the KSDD2 + DAGM run")
    print(ro.apply(ig.ROOT, ig.STAGING, MOVES, REMOVALS))


if __name__ == "__main__":
    main(sys.argv)
