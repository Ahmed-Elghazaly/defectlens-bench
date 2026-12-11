# SubspaceAD — training-free few-shot anomaly detection with a PCA subspace (reproduced and extended)

**Paper:** SubspaceAD: Training-Free Few-Shot Anomaly Detection via Subspace Modeling, CVPR 2026,
[arXiv 2602.23013](https://arxiv.org/abs/2602.23013) · **Upstream code:**
[CLendering/SubspaceAD](https://github.com/CLendering/SubspaceAD) (re-implemented in notebooks; same maths)
**Who:** Ezz Khaled, Ahmed Ayman · **Source of this folder:** github.com/EzzKhaled/Subspace_Anamoly @ `8a548eb`, the
team's Drive export, and Kaggle ezzkhaled04/rema-2ds outputs (every file: `ledgers/PROVENANCE.csv` at the repo root)

## 1. What it does (plain words)
Input: one photo of a product, plus 1, 2 or 4 normal photos of it. Output: an anomaly score and an anomaly map.
Nothing is trained: a frozen DINOv2-giant (with registers) turns each photo into patch features (672 px input → 48 × 48
patches, layers −12 to −18 averaged); a PCA fitted on the normal photos' patches (99 % of the variance) describes
"normal"; a patch's score is how badly the PCA can rebuild it. Two settings: **R** (few-shot: the normal photos plus
30 random rotations each, 5 seeds) and **T** (batched zero-shot: the PCA is fitted on the whole unlabeled test set of
the category, so no normal photo is needed but the model sees the test batch).

## 2. What we ran (one notebook per benchmark; `notebooks/<name>` produced `results/<name>`)
| Notebook / results | Datasets | Shots | Seeds | Run record |
|---|---|---|---|---|
| `industrial_6datasets` | MVTec AD, VisA, MPDD, BTAD, DTD-Synthetic, KSDD2 (raw release) | R: 1, 2, 4; T: 0 | 5 | Kaggle ezzkhaled04/subspace-all-metrices-visuals-6datasets-ipynb |
| `medical_9datasets` | HeadCT, BrainMRI, Br35H, ISIC, CVC-ClinicDB, CVC-ColonDB, Kvasir, Endo, TN3K | R: 1, 2, 4 on HeadCT, BrainMRI, Br35H (the sets with normal training photos); T on all 9 | 5 | Kaggle ezzkhaled04/subspace-benchmaerk-new9-datasets |
| `ksdd2_dagm` | KSDD2 (512-px processed copy, official train/val/test split), DAGM 2007 (10 classes) | R: 1, 2, 4; T: 0 | 5 | Kaggle ezzkhaled04/rema-2ds |

Every run is a row of `results/<name>/results_full/all_runs.csv` (medical notebook: `results_other_full/`), with dataset, category, setting, shots, seed and 14 metrics;
per-image scores in `per_item_all.parquet`; cached PCA statistics and maps in `subspacead_ckpt*/` (Hugging Face).

## 3. Headline numbers (as recorded; nothing here is re-computed)
Image AUROC in percent, mean ± std over 5 seeds. Ours: `results/industrial_6datasets/results_full/*_summary.csv`;
official: reported by the official README (single seed), as copied in `docs/team_README.md`.

| Dataset | | 1-shot | 2-shot | 4-shot | 0-shot (T) |
|---|---|---|---|---|---|
| MVTec AD | ours (measured) | 95.84 ± 0.60 | 96.55 ± 0.79 | 97.99 ± 0.32 | 96.55 |
| MVTec AD | official (reported) | 97.1 | 97.5 | 98.0 | 96.6 |
| VisA | ours (measured) | 92.74 ± 0.70 | 93.85 ± 0.54 | 94.75 ± 0.21 | 94.08 |
| VisA | official (reported) | 93.2 | 93.8 | 94.7 | 94.1 |

Pixel AUROC / AUPRO@30, ours: MVTec AD 4-shot 97.90 / 95.13, T 95.84 / 93.38; VisA 4-shot 98.46 / 96.17, T 98.45 / 96.10.
Reading: 4-shot and 0-shot match the official numbers within 0.05 point; the gap is largest at 1-shot (−1.26 MVTec
AD, −0.46 VisA). Recorded numbers are never edited (AGENTS.md §2).

## 4. Folder map
| Path | What is in it |
|---|---|
| `notebooks/industrial_6datasets.*`, `medical_9datasets.*`, `ksdd2_dagm.*` | the executed Kaggle notebooks: `.ipynb` with outputs on Hugging Face, `.stripped.ipynb` (code only) in git |
| `results/<name>/results_full/` (medical: `results_other_full/`) | every run, per-category and summary tables per dataset and setting, per-image scores |
| `results/<name>/subspacead_official_assets/` | figures, heat maps, 672-px pixel re-evaluation, calibration statistics, VLM region proposals |
| `results/<name>/__results___files/` | the pictures the notebook printed |
| `results/<name>/subspacead_ckpt*/` | the notebook's cache (feature fingerprints, PCA fits, maps, test sets); big files on Hugging Face |
| `docs/` | `SubspaceAD_Paper.pdf`, slides and benchmark deck (Hugging Face), `team_README.md` (the team's write-up; its file list describes the layout before consolidation), `links/` (Kaggle and GitHub links), `history/` |

## 5. How to run
- The code is the notebooks (no separate package, no tests). Run a notebook on Kaggle (2 × T4) with the datasets
  attached; `QUICK = True` in its first cell runs a smoke test first.
- Big files: `python tools/fetch_artifacts.py methods/subspacead/<path>` from the repo root.

## 6. Differences from the paper / upstream, and known gaps
1. Same maths as the official code (backbone, layers, float64 PCA with `eigh`, score, map); fp32 weights with fp16
   autocast; PCA from summed statistics (cacheable); blocks after the deepest used layer removed (same features).
2. Five seeds instead of the official one.
3. Pixel metrics computed at 256 px, re-checked at 672 px (pixel AUROC changes by at most 0.02 point).
4. **KSDD2 is evaluated twice on different data copies:** the raw release in `industrial_6datasets`, a 512-px
   processed copy with the official split in `ksdd2_dagm`; the numbers differ (4-shot image AP 68.75 vs 74.31). The
   shared evaluator has to fix one copy.

## 7. Changes made when this folder was imported and consolidated
- One version instead of three generations (2026-12-11, `tools/consolidate_subspacead.py`): the first notebook (MVTec
  AD + VisA) and the 6-dataset notebook are contained in `industrial_6datasets` (same code plus 4 datasets, 4
  metrics and the visuals; all 784 runs, 640 summary cells and 62,192 per-image rows identical). They were removed;
  each removed file is listed with its reason in `ledgers/REMOVED.csv`. Kept from them because only they had it: the
  6-dataset run's cache, its model record and 4 heat maps.
- `results/ksdd2_dagm/` imported from the Kaggle notebook's output (it existed only there).
- This README is new; the team's README is `docs/team_README.md`.
