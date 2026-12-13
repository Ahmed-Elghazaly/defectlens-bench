# benchmark — one protocol, one evaluator, every method

Every method in this repository is scored here by the same code on the same test sets. The methods' own recorded
numbers stay untouched in their folders; this folder adds the comparable ones.

## 1. The evaluator
`src/defectlens_bench/eval/` (version `1.0.0`; every result row carries it). 14 metrics, the columns of the team's
comparison table. Exact definitions are in the docstring of `metrics.py`; each is tested against its reference
(`tests/eval/`: scikit-learn 1.10, the adeval package 1.1.0, MRAD's `unified_metrics.py`, AnomalyVFM/AdaptCLIP's
`fullmetrics.py`, SubspaceAD's notebook functions, a brute-force AUPRO and MRAD's closed-form 10 × 10 case).

| Level | Metrics |
|---|---|
| image | I-AUROC, I-AP, I-AUPR, I-F1max, I-TPR@1%FPR, I-TPR@5%FPR |
| pixel | P-AUROC, P-AP, P-AUPR, P-F1max, P-PRarea-adeval, AUPRO@30, AUPRO@5, PRO@30-MRADgrid |

Where the teams' earlier code differed, the evaluator follows one reference and says which:
- **AUPR** (image and pixel) = scikit-learn's precision-recall curve + trapezoid (the team specification). AdaptCLIP's
  recorded "AUPR" used torchmetrics' point order, which gives slightly different values; fullmetrics kept it as a
  parity-only column.
- **P-PRarea-adeval** = the adeval package's own `auroc_and_aupr` (1,001 thresholds). SubspaceAD's port matches it
  exactly; MRAD's 1,024-bin fallback does not, so MRAD's recorded values of this metric are not comparable.
- **AUPRO@30 / @5** = MVTec AD's official definition, computed on every distinct value (no threshold sampling).
  SubspaceAD's recorded values used its official code's 300 quantile thresholds; fullmetrics sampled 4,000 per band.
- **PRO@30-MRADgrid** = MRAD's 200-step grid, kept for comparison with MRAD's paper; it is not AUPRO@30.

## 2. What is scored
- **Maps:** every method's anomaly maps are compared at 256 × 256 float16 (bilinear, antialiased when shrinking),
  masks resized nearest-neighbour (> 0.5): the compact format of `compact.py`, which AnomalyVFM-Repro and
  AdaptCLIP-Repro already wrote. **Image score:** each method's own.
- **Pixel metrics** pool all pixels of all test images of a class. **Per dataset:** the mean over classes; for
  few-shot, that mean per seed, then the mean and sample standard deviation (ddof = 1) over seeds.
- **Undefined metrics** are left empty with the reason: image metrics on sets without normal test images (ISIC,
  CVC-ClinicDB, CVC-ColonDB, Kvasir, Endo, TN3K), pixel metrics on sets without masks (HeadCT, BrainMRI, Br35H,
  Liver CT), and degenerate classes.

## 3. Datasets, test sets and few-shot references
- **18 test datasets** (`ledgers/DATASETS.csv`; canonical names in `protocol.py`).
- **Canonical test sets** (`testsets/<dataset>.csv`: class, normalized id, label; `make_testsets.py`) come from
  AnomalyVFM's released-checkpoint run (its loaders read the authors' data copies with the expected counts), except
  the KSDD labels (the dataset's own 52 defective images) and Liver CT (MRAD only); every list matches the counts of
  `ledgers/DATASETS.csv`. Image ids are matched across methods by `protocol.norm_id` (per-dataset rule). Every
  result row says whether its images and labels equal the canonical list (`testset` column).
- **KSDD:** the 399 whole images. AdaptCLIP's KSDD rows use its paper's 340 strips and are marked as another test set.
- **KSDD2:** the official release (1,004 test images). SubspaceAD's second KSDD2 run used a 512-px resized copy of the
  same images; it is kept as recorded and marked.
- **Few-shot** is canonical only where a training pool of normal images exists: MVTec AD, VisA, MPDD, BTAD,
  DTD-Synthetic, KSDD2, DAGM. The standard references are `draws.csv` (k = 1, 2, 4; seeds 10, 20, 30), taken from
  AdaptCLIP's recorded lists (`make_draws.py`). HeadCT, BrainMRI and Br35H have no train split: few-shot rows there
  drew references from the test set and are marked.

## 4. Results
| Run folder | What was scored | Class files |
|---|---|---|
| `results/p7_maps/` | AnomalyVFM (released RADIO, code-config retrain) and AdaptCLIP (our B2 retrain) saved 256 px maps of their phase-7 runs: 17 sets zero-shot, 11 sets few-shot seed 10 (Kaggle `defectlens-bench-rescore-p7` v3, CPU, 2.5 min; outputs imported unchanged in `kaggle_v3/`, test-set checks redone by `recheck_p7.py`) | 396 |
| `results/image_scores/` | every saved image-score file without maps: AdaptCLIP few-shot seeds 20 and 30, MRAD stage-1 models (TF / FT / CLIP, 18 sets) and stage-3 FT+ / CLIP+ (8 sets), SubspaceAD (own few-shot draws, batch zero-shot); pixel metrics empty ("maps not saved") | 1,722 |

`summary.csv` merges them (one row per method, variant, dataset and shot count; 204 rows) and `STATUS.csv` lists
per row whether image and pixel metrics exist, whether the test set is canonical and which few-shot draws were used
(`build_table.py`). Checks so far: every re-scored image metric equals the method's own recorded value (AdaptCLIP,
AnomalyVFM, MRAD, SubspaceAD spot-checked); pixel metrics from the 256 px maps equal fullmetrics on the same files
(within 1e-5) and differ from AdaptCLIP's / AnomalyVFM's recorded pixel numbers because those used native map sizes
(96 / 518 px). Rows marked not canonical: AdaptCLIP KSDD (340 strips), AnomalyVFM KSDD (2 small defects labelled
normal by its 96 px mask resize), SubspaceAD HeadCT / BrainMRI / Br35H (10 normal images held out as references).

Still missing (next runs): pixel metrics of MRAD (no maps saved), SubspaceAD few-shot and part of batch zero-shot
(maps not cached), AdaptCLIP few-shot seeds 20 / 30; few-shot runs with the standard draws for SubspaceAD and the
enhancements; MRAD and SubspaceAD on KSDD, AnomalyVFM / AdaptCLIP on Liver CT.

## 5. Run it
```bash
uv run --no-project --python 3.12 --with numpy --with scipy python -m defectlens_bench.eval.score files JOBS.csv OUT.csv --testsets benchmark/testsets
```
(from the repo root with `PYTHONPATH=src`). Re-scoring next to big files on Kaggle: `kaggle/rescore_p7/` and
`kaggle/make_code_bundle.py`. Tests: `uv run --no-project --python 3.12 --with pytest --with numpy --with scipy
--with scikit-learn --with ADEval==1.1.0 --with torch pytest tests -q`.
