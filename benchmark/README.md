# benchmark — one protocol, one evaluator, every method

Every method in this repository is scored here by the same code on the same test sets. The methods' own recorded
numbers stay untouched in their folders; this folder adds the comparable ones.

## 1. The evaluator
`src/defectlens_bench/eval/` (version `1.3.0`; every result row carries its version, and summary rows list the
versions they average). 14 metrics, the columns of the team's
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

Version 1.1.0 (2026-12-14): class files keep image scores at float64. 1.0.0 rounded them to float32, which turns
near-equal scores into ties: of the 10,188 defined image values of `results/image_scores` (1,722 rows), 28 changed,
all MRAD, by at most 0.021 points (DAGM Class3 I-AP 71.106 -> 71.126, = MRAD's own value). AdaptCLIP, AnomalyVFM and
SubspaceAD produce float32 scores, so their values are identical under both versions.
Version 1.2.0 (2026-12-14): ground truth always comes from the benchmark. Masks were already canonical; labels now
are too whenever every image of a file is in the class's canonical test set (`label_source` says so and counts the
method's own labels that differ: AnomalyVFM's KSDD files label 2 defective images normal because its 96 px mask
resize lost the defects). A method's own labels are used only for images outside the canonical set (AdaptCLIP's
340 KSDD strips). Every recorded image-only file already had the canonical labels (no value changed).

**AP is not one quantity across papers:** AdaptCLIP's own evaluator reports as "AP" a trapezoid area under its
precision-recall curve (its fullmetrics' I-AUPR-trapz), up to 3.5 points below average precision on the same scores
(MPDD connector); the benchmark's I-AP is average precision (sklearn) and its I-AUPR a trapezoid area with sklearn's
curve. Compare AdaptCLIP's published AP with the benchmark's I-AUPR-like values only with that in mind
(`PARITY.csv` compares AdaptCLIP's I-AUROC and F1-max, which agree to 1e-5).

## 2. What is scored
- **Maps:** every method's anomaly maps are compared at 256 × 256 float16 (bilinear, antialiased when shrinking),
  masks resized nearest-neighbour (> 0.5): the compact format of `compact.py`, which AnomalyVFM-Repro and
  AdaptCLIP-Repro already wrote. **Image score:** each method's own.
- **Resolution matters for AUPRO on some sets (measured, 2026-12-14).** Scoring at 256 px instead of a method's native
  518 px changes AUPRO@30 by up to 17 points on Kvasir and TN3K (AdaptCLIP's own native values 47.7 / 44.0 vs 64.8 /
  61.6 here; MRAD's recorded values move alike for its FT / CLIP heads, much less for TF), while P-AUROC stays within
  0.1 and MVTec AD within 0.05. The masks are not the cause: the same masks give head-dependent gaps, and
  `kaggle/mask_components` (run_v1) found the masks' regions unchanged by the resize on TN3K (1.13 regions per image at
  both sizes) and VisA's many tiny regions (55 % of native regions) without a large AUPRO gap. The likely cause is the
  maps themselves: shrinking a noisy 518 px map smooths it. Every method is scored at 256 px, so comparisons here are
  fair; absolute AUPRO values on these sets are not comparable with papers that score at other resolutions.
- **Pixel metrics** pool all pixels of all test images of a class. **Per dataset:** the mean over classes; for
  few-shot, that mean per seed, then the mean and sample standard deviation (ddof = 1) over seeds.
- **Undefined metrics** are left empty with the reason: image metrics on sets without normal test images (ISIC,
  CVC-ClinicDB, CVC-ColonDB, Kvasir, Endo, TN3K), pixel metrics on sets without masks (HeadCT, BrainMRI, Br35H),
  pixel metrics of files without saved maps ("maps not saved"), and degenerate classes.

## 3. Datasets, test sets and few-shot references
- **18 test datasets** (`ledgers/DATASETS.csv`; canonical names in `protocol.py`).
- **Canonical test sets** (`testsets/<dataset>.csv`: class, normalized id, label; `make_testsets.py`) come from
  AnomalyVFM's released-checkpoint run (its loaders read the authors' data copies with the expected counts), except
  the KSDD labels (the dataset's own 52 defective images) and Liver CT (MRAD's files; checked against the BMAD copy by
  `kaggle/liver_prep`); every list matches the counts of
  `ledgers/DATASETS.csv`. Image ids are matched across methods by `protocol.norm_id` (per-dataset rule). Every
  result row says whether its images and labels equal the canonical list (`testset` column).
- **KSDD:** the 399 whole images. AdaptCLIP's KSDD rows use its paper's 340 strips and are marked as another test set.
- **KSDD2:** the official release (1,004 test images). SubspaceAD's second KSDD2 run used a 512-px resized copy of the
  same images; it is kept as recorded and marked.
- **Liver CT (BMAD)** (evaluator 1.3.0): the copy MRAD used (Kaggle `duongkaiba/bmad-aaclip`, `Liver_AD/hist_DIY`;
  CC BY-NC-SA) has a mask for every test image and 1,542 normal training images, so it is scored like the other
  pixel-level sets. `kaggle/liver_prep` recorded every file's SHA-256, checked the test set against the canonical list,
  checked the masks (binary, empty on all 833 normal images, non-empty on all 660 defective ones) and made the
  canonical 256 px masks with the store's rule (10 tumours vanish at 256 px). Before this, only MRAD had scored it, at
  image level, as its paper does.
- **Few-shot** is canonical only where a training pool of normal images exists: MVTec AD, VisA, MPDD, BTAD,
  DTD-Synthetic, KSDD2, DAGM, Liver CT. The standard references are `draws.csv` (k = 1, 2, 4; seeds 10, 20, 30), taken
  from AdaptCLIP's recorded lists (`make_draws.py`); Liver CT's with AdaptCLIP's own sampler on its sorted training
  list. AdaptCLIP's sampler draws with replacement: 16 of the 531 recorded lists repeat an image (every method sees the
  same lists; Liver CT's 9 lists repeat none). Where a 2-shot list is one image twice, a method that keeps the
  references' features as a set gives the 1-shot output exactly (AdaptCLIP, MVTec AD metal_nut seed 30: byte-identical
  class files, found by the score extraction's SHA-256 index). HeadCT, BrainMRI and Br35H have no train split: few-shot rows there drew references from the test set
  and are marked.
- **Transductive** rows see the class's unlabelled test images (SubspaceAD's batch zero-shot fits its PCA on them; the
  enhancement's transductive rows use the most normal-looking ones as references); `STATUS.csv` names them so,
  although their shot count is 0.

## 4. Results
| Run folder | What was scored | Class files |
|---|---|---|
| `results/p7_maps/` | AnomalyVFM (released RADIO, code-config retrain) and AdaptCLIP (our B2 retrain) saved 256 px maps: 17 sets zero-shot; 11 sets few-shot seed 10 (phase-7 runs) and, on the 7 few-shot sets, seeds 20 / 30 (gpu9's code re-run to save maps, Kaggle `defectlens-bench-adaptclip-maps`). Scored by Kaggle `defectlens-bench-rescore-p7` v6 (CPU, 11 min; evaluator 1.2.0, canonical masks and test sets; imported unchanged in `kaggle_v6/`, checks redone by `recheck_p7.py`). The re-run seeds reproduce the recorded image metrics exactly (largest difference 0.0000, 354 class files: `PARITY.csv`). v5 is not used: it built its test lists from AnomalyVFM's files (KSDD: 2 defects labelled normal) | 750 |
| `results/image_scores/` | every saved image-score file without maps: AdaptCLIP few-shot seeds 20 and 30 where no re-run map exists (KSDD strips, medical sets), MRAD stage-1 models (TF / FT / CLIP, 18 sets) and stage-3 FT+ / CLIP+ (8 sets), SubspaceAD (own few-shot draws, batch zero-shot); pixel metrics empty ("maps not saved"). Settings scored with maps elsewhere go to `superseded.csv` (354 AdaptCLIP files) | 1,368 |
| `results/enhance/` | the enhancement (V1 run v3 and V1 + its frozen add-on) under the protocol on the 7 few-shot sets: k = 0, the standard draws (k = 1, 2, 4; seeds 10/20/30) and transductive (8 test images): Kaggle `hamadacghcvg/defectlens-bench-enhance` v1 (2 x T4, 281 min; every row re-checked against its raw file by `import_run.py`). V1 at k = 0 equals V1 run v3's recorded values and the transductive rows equal EXP-V1j's (largest difference 0.0000: `PARITY.csv`) | 1,239 |
| `results/mrad/` | MRAD re-run with maps (Kaggle `defectlens-bench-mrad` v2, 2 x T4, 332 min): stage-1 TF / FT / CLIP on the 14 sets with masks, stage-3 FT+ / CLIP+ on the 8 industrial sets; the recorded checkpoints (SHA-256). Maps (~11 GB) stay in the Kaggle output; every row's images, labels and image metrics were re-checked against MRAD's own float64 score files of the same run (largest difference 5e-7). Against the recorded scores: median difference 0 on every image metric, exact on MVTec AD, VisA, MPDD, BTAD, KSDD (`PARITY.csv`) | 318 |
| `results/subspacead/` | SubspaceAD re-run (Kaggle `defectlens-bench-subspacead` v3, 2 x T4, 260 min): the standard draws on the 7 few-shot sets (k = 1, 2, 4; seeds 10/20/30) and batch zero-shot on all 17 sets; maps of seed 10 and batch (~9 GB) stay in the Kaggle output. Batch zero-shot equals the recorded run to 0.0000 wherever the test images are the same (`PARITY.csv`; the recorded HeadCT / BrainMRI / Br35H runs held out 10 normal images) | 600 |
| `results/mrad_liver/` | MRAD stage 1 on Liver CT (gap run `defectlens-bench-mrad-liver` v1; its summary step failed after the GPU work and the scored rows were recovered: RUN.json says how). Image metrics = MRAD's recorded Liver CT values (within 0.023) | 3 |
| `results/adaptclip_gap/` | AdaptCLIP (our MVTec-trained B2 checkpoint) on Liver CT, 0 / 1 / 2 / 4 shots with the standard draws (AdaptCLIP's own picks equal `draws.csv`, checked in the run), and on KSDD's 399 whole images (the canonical test set; its paper's 340 strips are the variant `...-340strips`): Kaggle `hamadacghcvg/defectlens-bench-adaptclip-gap` v1 | 11 |
| `results/subspacead_liver/` | SubspaceAD on Liver CT (gap run `defectlens-bench-subspacead-liver` v1): the standard draws (k = 1, 2, 4; seeds 10/20/30) and batch zero-shot; maps of seed 10 and batch kept | 10 |
| `results/enhance_liver/` | the enhancement (V1 and V1 + its frozen add-on) on Liver CT: k = 0, the standard draws (k = 1, 2, 4; seeds 10/20/30) and transductive (gap run `hamadacghcvg/defectlens-bench-enhance-liver` v2, 103 min; v1 stayed queued and was cancelled); rows re-checked against the raw file | 21 |
| `results/enhance_zeroshot/` | V1 at k = 0 and transductive (V1, V1 + add-on) on the 10 sets without a training pool (KSDD and the 9 medical sets; no standard draws exist there): gap run `defectlens-bench-enhance-zeroshot` v1; the runner's no-draw path was rehearsed against the full path (equal). No earlier V1 numbers exist on these sets (V1 run v3 measured VisA and MPDD), so these are new measurements without a parity reference | 30 |
| `results/anomalyvfm_liver/` | AnomalyVFM (released RADIO and our code-config retrain) zero-shot on Liver CT with a Liver CT loader in the official style (gap run `hamadacghcvg/defectlens-bench-anomalyvfm-liver` v1, 42 min); both 256 px map files equal their manifests' SHA-256. Its STATUS.json says `ok: false` only because the runner never set the flag (fixed since; phase "done", no error) | 2 |
| `results/subspacead_scores/` | not imported as rows: SubspaceAD's standard-draw scores of all three seeds (v3 kept seed 10 only), for `bootstrap_run.py`; Kaggle `defectlens-bench-subspacead-scores` v1 (171 min; batch pass skipped, no maps; `INDEX.csv` by the scored file's SHA-256). Equal to v3 byte for byte on the 7 industrial sets (531 files; `PARITY.csv`); on Liver CT another draw of SubspaceAD's rotation angles (the runner seeds them from the data path, which Kaggle's mount changed): DECISIONS 2026-12-15. The same job ran on both accounts (both left Kaggle's queue at once); the two outputs are byte-identical | – |
| `results/subspacead_parity/` | proof run, not shown in RESULTS.md: the SubspaceAD runner with SubspaceAD's own recorded references and rotation key (`REFS = "own"`, `subspacead_own_draws.json`) on MVTec AD, VisA, MPDD, BTAD, DTD-Synthetic (Kaggle `defectlens-bench-subspacead-parity` v1, 160 min): all 720 PCA ranks equal the recorded ones and all 720 rows equal SubspaceAD's recorded image metrics (0.0000, same test images; `PARITY.csv`, variant `R-own-draws-rerun`). The benchmark's standard-draw rows use the runner's own rotation key (DECISIONS 2026-12-15) | 720 |
| `results/subspacead_ownkey/` | SubspaceAD's standard draws (k = 1, 2, 4; seeds 10/20/30) on the 8 few-shot sets with SubspaceAD's own rotation key (`KEY = "own"`, variant `R-standard-draws-ownkey`, preferred by RESULTS.md over `R-standard-draws`), every seed's scores kept (Kaggle `hamadacghcvg/defectlens-bench-subspacead-ownkey` v1, 605 min). Every row equals its own score file (540 of 540, `PARITY.csv`). Against the runner's earlier key the dataset means move by at most 0.55 I-AUROC points (MPDD, k = 1) and 0.05 P-AUROC; Liver CT's scores now pass the bootstrap's I-AUROC check (DECISIONS 2026-12-17) | 540 |
| `results/mrad_seeds/` | MRAD's stage-3 FT+ head at its two other training seeds (s222, s333; trained by MRAD, never evaluated before) on the 8 stage-3 sets: gap run `hamadacghcvg/defectlens-bench-mrad-seeds` v1 (373 min; checkpoints = the SHA-256 in MRAD's manifest). New variants `stage3-ft-plus-s222` / `-s333`; RESULTS.md shows them next to seed 111 with mean ± SD. Maps stay in the Kaggle output | 120 |
| `results/pixel_draws_local/`, `results/pixel_draws_kaggle/` | pixel-AUROC bootstrap draws (`pixel_draws.py`): 142 class files here, 581 on Kaggle (CPU job `defectlens-bench-pixel-draws` v1, 32 min; every file found by SHA-256); binned point values within 0.0012 of the rows' exact P-AUROC | – |
| `results/scores_extract/` | not a scoring run: per-image ids, scores and labels of the class files that stay on Kaggle (P7 / P7maps, MRAD v2, SubspaceAD v3; 1,406 files), keyed in `INDEX.csv` by the original file's SHA-256 (= the row's `file_sha256`), for `bootstrap_run.py`. Kaggle `defectlens-bench-scores-extract` v1 (CPU); imported with `tools/import_git.import_dir` (it has no per_class.csv) | – |

**Known text slip in recorded rows:** the add-on rows of the enhancement runs (`results/enhance`, `enhance_liver`,
`enhance_zeroshot`) carry V1's pixel values (same maps, correct) next to the reason of the add-on's own map-less file
("maps not saved" or "dataset has no pixel masks"); the runner copies V1's reason since 2026-12-15. Values are
unaffected; the files are kept as the runs wrote them.

**`RESULTS.md`** (generated by `make_results.py`, never edited) is the comparison (core groups leave out the five sets marked § that are not scored the way papers score them: KSDD whole images, DAGM's team split, Liver CT, and Kvasir / TN3K for AUPRO): zero-shot, few-shot (standard
draws only, mean ± SD over the 3 seeds) and transductive results in separate tables, one model per column (only the
cross-dataset rule picks the VisA-trained model for MVTec AD), re-runs before recorded runs (marked †), non-canonical
test sets marked ‡ and kept out of group means, and group means only where a method has every dataset of the group.

`summary.csv` merges them (one row per method, variant, dataset and shot count; 204 rows) and `STATUS.csv` lists
per row whether image and pixel metrics exist, whether the test set is canonical and which few-shot draws were used
(`build_table.py`). Checks so far: every re-scored image metric equals the method's own recorded value (AdaptCLIP,
AnomalyVFM, MRAD, SubspaceAD spot-checked); pixel metrics from the 256 px maps equal fullmetrics on the same files
(within 1e-5) and differ from AdaptCLIP's / AnomalyVFM's recorded pixel numbers because those used native map sizes
(96 / 518 px). Rows marked not canonical: AdaptCLIP KSDD (340 strips), AnomalyVFM KSDD (2 small defects labelled
normal by its 96 px mask resize), SubspaceAD HeadCT / BrainMRI / Br35H (10 normal images held out as references).

Every planned gap run is imported (2026-12-15). `kaggle/preflight` (CPU) runs every GPU runner's setup and a few real images before a
GPU job is pushed.

**Significance (`BOOTSTRAP.csv`, `bootstrap_run.py`):** for every pair of columns in a RESULTS.md table and every
dataset, the I-AUROC difference with its paired, stratified cluster-bootstrap 95 % interval (B = 1000, the image is
the cluster, normal and defective images resampled separately within each class; `bootstrap.py`). Few-shot pairs use
the three standard seeds with one image resample shared by all of them, so the difference is the one the table shows
(mean over seeds); the interval holds image sampling noise only, not seed noise (that is the table's SD). A
difference is called significant only when its interval excludes 0. Before pairing, each row's per-image scores (from
its class file, the score extraction of Kaggle-only files `kaggle/scores_extract`, or regenerated from saved scores)
must give back the row's own I-AUROC to 1e-5 with the labels the evaluator used; rows that do not are left out and
counted. Pairs without per-image scores on both sides, or without a canonical test set, are listed with the reason.
Pixel AUROC has its own intervals (`BOOTSTRAP_PIXEL.csv`, `bootstrap_pixel_run.py` with `pixel_draws.py`; zero-shot
and transductive tables only): each method's 1,000 draws are computed where its maps are (Kaggle CPU job
`kaggle/pixel_draws` for the maps that stay on Kaggle, here for the rest), under a resample fixed by the class name so
that they pair; every binned point value must equal the row's exact P-AUROC within 0.02 (DECISIONS 2026-12-15).

**Our model's ablation, training seeds and cost (2026-12-25/26; six core sets, same protocol):** the runs are in
`results/ablation_<arm>/` (imported and checked by `import_ablation.py`; not part of summary.csv or RESULTS.md).
`ablation_table.py` writes `ABLATION.csv` (image AUROC, one choice changed at a time) and `ABLATION_MAPS.csv` (maps without
the add-on), `ablation_bootstrap.py` writes `ABLATION_BOOTSTRAP.csv` (paired intervals, full model minus the changed one) and
`seed_table.py` writes `SEEDS.csv` (training seeds 12, 13, 14 against the other methods; a lead is stable if all three are
above). `speed_table.py` writes `SPEED.csv` from `results/speed/` (time, memory and parameters on one T4), `compare_block.py`
writes `COMPARE_BLOCK.csv` and `contamination.py` writes `CONTAMINATION.csv`. Rules and results: EXP-S1, A1, A2, A3 in
`enhancements/experiments/registry.yaml`.

**Importing a finished run:** `import_run.py NAME DOWNLOADED_DIR --kernel OWNER/SLUG --version N` copies the output
into `results/NAME/kaggle_vN/` with provenance, re-checks every row against its class file (SHA-256, image ids,
labels, test-set verdict) and writes `results/NAME/per_class.csv`; for the MRAD re-run (scored with 1.0.0) it
recomputes the image metrics from MRAD's own float64 score files. `build_table.py` refuses a setting scored in two
rows. **Parity:** `check_parity.py` writes `PARITY.csv`: every `...-rerun` variant against the recorded scores of
the same method (same evaluator, per class), MRAD against its own evaluator's recorded per-class values (14
metrics), the enhancements against their registered experiments (EXP-V1d k = 0 per class, EXP-V1j per dataset).
Check already done on recorded files: the benchmark evaluator on MRAD's recorded float64 scores equals MRAD's own
recorded image metrics within 0.0001 points (70 classes × 6 metrics, stage 1 and stage 3).

## 5. Run it
```bash
uv run --no-project --python 3.12 --with numpy --with scipy python -m defectlens_bench.eval.score files JOBS.csv OUT.csv --testsets benchmark/testsets
```
(from the repo root with `PYTHONPATH=src`). Re-scoring next to big files on Kaggle: `kaggle/rescore_p7/` and
`kaggle/make_code_bundle.py`. Tests: `uv run --no-project --python 3.12 --with pytest --with numpy --with scipy
--with scikit-learn --with ADEval==1.1.0 --with torch --with pandas --with huggingface_hub pytest tests -q`.
