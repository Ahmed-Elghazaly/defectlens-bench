# Phase 1 Closeout Forensic & Integrity Audit (`MRAD v2`)

**Generated:** `2026-12-09`
**Workspace Root:** `d:/Graduation Project/Week 10/MRAD Clip`
**Raw Output Root (Untouched Evidence):** `outputs/paper_exact_lr5e-4_bce_seed111/`
**Consolidated Output Root:** [eval_all_heads_consolidated/](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/outputs/paper_exact_lr5e-4_bce_seed111/eval_all_heads_consolidated/consolidated_manifest.json)

---

## 1. Phase 1 Completeness vs. `MRAD_V2_MASTER_SPEC.md`

| Requirement | Status | Exact Verified Evidence |
|---|---|---|
| One unified `src_v2/` package + original `src/` byte-identical | **VERIFIED** | [src_v2/](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/src_v2/__init__.py) implemented across 10 modules; `336/336` pre-Phase-1 immutable files across `src/`, `ref_repo_1fedf0e/`, `KAGGLE_READY/`, `audit_phase0/`, `audit_phase1/`, `thesis_outputs/` verified `0` SHA-256 diffs via `pytest` |
| `METRICS.md` & `tests_v2/paper_reference.json` | **VERIFIED** | Documented definitions separating `PRO@30 (200-grid)`, `AUPRO@30`/`@5`, `F1-max (Oracle F1)`, `AP` vs `AUPR` vs `adeval PR-area`, and `DIAGNOSTIC ONLY` logit-PRO; [paper_reference.json](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/tests_v2/paper_reference.json) |
| Verified CPU Backfill (`0.00` GPU h) | **VERIFIED (`FULL_CPU_RUN`)** | Session 0 (`mrad-v2-backfill-cpu.ipynb`) verified `27` checkpoint `.pth/.meta.json` pairs (`0` mismatches), `18` legacy eval dirs (`6` datasets × `3` heads incl. `Reverse VisA` = `VERIFIED_COMPLETE`), backfilled `96` cells (refusing strided pixel maps `842/2162`) |
| Mandatory On-GPU Shared-Backbone Equivalence Gate | **VERIFIED (`6/6` SESSIONS `PASS`)** | All `6` GPU sessions passed the 8-image end-to-end gate (`max_feature_abs_diff = 0.0`, `max_map_abs_diff = 0.0`, `max_fused_score_abs_diff = 0.0`, `official_pro_canary_abs_diff <= 7.11e-15`) |
| Full `18/18` Dataset Evaluation (`TF`, `FT`, `CLIP`) | **VERIFIED (`FULL_GPU_RUN`)** | All `18` datasets evaluated across 6 sessions: `23,974` test images, `71,922` score records (`0` NaN/Inf, `0` duplicate `sample_id`s, `max |0.5*y_cls + 0.5*topk_mean - score| == 0.0`), `60,253.319 s` (`16.737 h`) total dataset eval wall time |
| Consolidated Artifacts & Tables | **VERIFIED** | [consolidated_manifest.json](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/outputs/paper_exact_lr5e-4_bce_seed111/eval_all_heads_consolidated/consolidated_manifest.json), [TABLE_FILL_MATRIX.csv](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/audit_phase1_v2/TABLE_FILL_MATRIX.csv) (`756` rows: **`552` `FILLED_VERIFIED`**, `96` `n/a` image-only, `108` `n/a` pixel-only, **`0` `NEEDS_GPU_INFERENCE`**, **`0` `UNTRACEABLE`**), [RESULTS_PROVENANCE.csv](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/audit_phase1_v2/RESULTS_PROVENANCE.csv), [PAPER_VS_OLD_VS_NEW.md](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/audit_phase1_v2/PAPER_VS_OLD_VS_NEW.md) |
| Full-Set `F2` Diagnostics (`MRAD-FT` vs `AUPRO`) | **VERIFIED** | [F2_FULL_DIAGNOSTICS_SUMMARY.csv](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/audit_phase1_v2/F2_FULL_DIAGNOSTICS_SUMMARY.csv) & [F2_FULL_DIAGNOSTICS_ANALYSIS.md](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/audit_phase1_v2/F2_FULL_DIAGNOSTICS_ANALYSIS.md) |
| Exploratory `F5` / `F3` CPU Diagnostics | **VERIFIED (`exploratory, test-informed`)** | [EXPLORATORY_CPU_SCORE_DIAGNOSTICS.json](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/audit_phase1_v2/EXPLORATORY_CPU_SCORE_DIAGNOSTICS.json) covering all `12` image-scored datasets (`RUN_DIAGNOSTICS = False` remains default in shipped notebooks) |

---

## 2. Audit of All 7 Executed Phase 1 Notebooks & Synced Runtime Fixes

| Executed Notebook | Runtime | Outcome | Root Finding / Hotfix Synced Permanently to `src_v2/` |
|---|---|---|---|
| `mrad-v2-backfill-cpu.ipynb` | Kaggle CPU (`0.00` GPU h) | Completed (`0` errors, `0` diffs vs `KAGGLE_READY_V2`) | Verified `27` checkpoints, `3` banks, `18` Run B eval dirs (`Reverse VisA` = `VERIFIED_COMPLETE`), `96` CPU cells (`TABLE_FILL_MATRIX_BACKFILLED.csv`) |
| `mrad-v2-eval-small-v5.ipynb` | Kaggle Tesla T4 | Completed `7` datasets (`135s–1027s`), then hit `BrokenProcessPool` (30 GB RAM OOM) | Synced extension-aware `sample_id` disambiguation (`Y92.jpg`/`Y92.png` on `brainmri`); confirmed multi-process PRO RAM spikes under dense masks |
| `mrad-v2-eval-small-v6.ipynb` | Kaggle Tesla T4 | Completed `cvc_clinicdb` (`2443.25s`), `tn3k` (`2724.38s`) | Synced default `ASYNC_WORKERS=1, ASYNC_INFLIGHT=1, executor_kind="thread"`, `CANARY_BUDGET_SECONDS=900.0`, external `mrad_v2_bundles.json`, and `pip install thop ftfy regex` offline `try/except ImportError` fallbacks in `patch_ref_repo_copy` |
| `mrad-v2-eval-medium-v5.ipynb` | Kaggle Tesla T4 | Completed `btad` (`2374.29s`), then hit worker/OOM termination on later datasets | Added `gc.collect()` + `torch.cuda.empty_cache()` between datasets & calibrated `_PROJ_SEC_PER_IMG` from `Newly Measured` timings |
| `mrad-v2-eval-large-v1.ipynb` | Kaggle Tesla T4 | Completed `mvtec` (`4240.81s`), then raised `ValueError` on `visa` (`47` duplicate `sample_id`s, e.g. `visa:test:capsules:011`) | Synced universal deterministic `disambiguate_meta_sample_ids()` in `BaseDatasetAdapterV2.prepare_and_audit()` before saving `meta.json` and validating integrity |
| `mrad-v2-eval-large-v2.ipynb` | Kaggle Tesla T4 | Completed `visa` (`5472.90s`), `br35h` (`2219.77s`) cleanly | Verified `47` `visa` `sample_id` collisions cleanly disambiguated; confirmed zero score duplicates |
| `mrad_v2_eval_medium_gpu.ipynb` | Colab NVIDIA L4 (22.03 GB VRAM, High-RAM) | Completed `liver_ct` (`627.76s`), `dtd_synthetic` (`3117.04s`), `kvasir` (`7968.92s`), `ksdd2` (`3556.87s`), `dagm` (`20913.17s`) | Synced nested `img/`/`images/` fallback in `_build_binary_folder_image_only_meta` (`liver_ct` `833/660 = 1493`), `LIGHTWEIGHT_RESULT_EXCLUDE_DIRS` (excludes `work_data/` from Drive backup), `restore_completed_datasets_from_backup`, `_is_dataset_completion_valid` (`*_completion.json`), and optional `AUTO_DISCONNECT_COLAB` |

---

## 3. Root-Cause Ledger (`F1–F13`) — Phase 1 Closeout Status

| ID | Issue / Question | Phase 1 Status | Verified Evidence / Open Causality |
|---|---|---|---|
| `F1` | `MRAD-TF` reproduces Paper Table 1 | **VERIFIED MATCH** (`13/14` main benchmarks) | Matches within `0.1%` paper rounding on `MVTec`, `BTAD`, `MPDD`, `DTD`, `KSDD2`, `BrainMRI`, `Br35H`, `ISIC`, `ColonDB`, `ClinicDB`, `Kvasir`, `Endo`, `HeadCT`; diverges on Reverse `VisA` image (`F5`) & App C.6 `Liver CT` (`60.0/51.9` vs `66.3/62.1`) |
| `F2` | `MRAD-FT` official `PRO@30` gap vs Paper | **CALIBRATION + GRID INTERACTION VERIFIED; TRAINING CAUSALITY OPEN FOR PHASE 2** | `0.0` float32 `0/1` ties; `0.0` logit rank delta; `P-AUROC` macro `92.6391%` & `AUPRO@30` `81.7905%` vs `MRAD-CLIP` `92.3511%` / `81.0834%`. Industrial/TN3K 200-grid FPR coverage collapses (`1.68%–71.19%`), while medical polyp/skin coverage is `82.99%–98.90%` and beats paper PRO on all `5` |
| `F3` | Saved `MRAD-CLIP` epoch checkpoints | **RESOLVED FOR `MVTec` (PHASE 0); PHASE 2 TO COMPARE SELECTION** | Phase 1 baseline matches paper checkpoint selection (`visa` / `mvtec` saved epochs verified by SHA-256 in `BACKFILL_PROVENANCE_REPORT.json`) |
| `F4` | Missing `CosineAnnealingLR` in `train_mrad.py` vs Paper Sec. 4.1 | **VERIFIED DIFFERENCE (CONFIG); ISOLATED TEST QUEUED IN PHASE 2** | `train_mrad.py` uses constant LR (no scheduler); isolated one-factor ablation `(a)` scheduled first in Phase 2 |
| `F5` | Reverse `VisA` (`MVTec -> VisA`) `MRAD-TF` `I-AUROC/I-AP` (`73.1 / 77.9` vs Paper `75.0 / 79.1`) | **EXPLAINED BY `k` IN EXPLORATORY CPU DIAGNOSTIC (TAGGED `"exploratory, test-informed"`)** | In [EXPLORATORY_CPU_SCORE_DIAGNOSTICS.json](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/audit_phase1_v2/EXPLORATORY_CPU_SCORE_DIAGNOSTICS.json), `k=0.5` gives `73.1221 / 77.9263`, while **`k=0.7` (`REPO_DEFAULT`) gives `74.9622 / 79.1250`** (matches Paper `75.0 / 79.1`!). Note: on `KSDD2`, `MRAD-CLIP` peaks at `k=0.0` (`95.9549` vs `92.2392` at `k=0.5`), motivating auxiliary-validated `k` testing in Phase 2 |
| `F6` | Run A vs Run B same-seed discrepancy | **RESOLVED (PHASE 0) + SAME-SEED REPEAT VERIFIED IN PHASE 1** | Phase 1 repeats exact `0.0000` diff on `mvtec, btad, mpdd, visa` (T4 -> T4); `<= 0.018` on `dtd_synthetic` (T4 -> L4); `<= 0.0991` on `ksdd2` (A100 -> L4) |
| `F7` | Dataset split counts (`SDD`, `DAGM`, `Liver CT`, `TN3K`, `VisA`, `KSDD2`) | **VERIFIED** | `14/14` main comparable datasets = `MATCH_PAPER`; `liver_ct` (`833/660 = 1493`) = `MATCH_PAPER`; `tn3k` (`0/614 = 614`) = `MATCH_PAPER` (`N/R` exploratory); **`sdd` (`347/52 = 399` vs `181/74`) & `dagm` (`6996/1054 = 8050` vs `2000/2000`) cleanly flagged `DIFFERS_FROM_PAPER`** |
| `F8` | `train_mrad.py` determinism & artifact completeness | **VERIFIED** | Zero NaN/Inf across `71,922` score records; SHA-256 verification enforced in backfill & evaluation |
| `F9` | Missing medical + extra benchmarks in Run B | **CLOSED (`18/18` COMPLETE)** | All `10` medical/exploratory + `8` industrial benchmarks now evaluated across `TF/FT/CLIP` |
| `F10` | Unreported metrics (`I-F1-max`, `I-TPR@1%/5%`, `P-AP`, `P-AUPR`, `AUPRO@5/@30`) | **CLOSED (`552/552` APPLICABLE CELLS FILLED)** | Complete unified metrics computed & recorded in `TABLE_FILL_MATRIX.csv` |
| `F11` | Artifact discovery & version pinning | **CLOSED** | Session 0 backfill verified `27` checkpoints and `18` eval folders (`0` version mismatches) |
| `F12` | 3 drifted embedded `src` bundles | **CLOSED** | Replaced by ONE versioned `src_v2/` package + `mrad_v2_bundles.json` (`0`-drift test in `pytest`) |
| `F13` | Slow sequential CPU PRO | **CLOSED** | Bounded async CPU PRO (`max_workers=1, max_inflight=1, thread`) verified mathematically identical (`0.0`–`7.11e-15` vs official `cal_pro_score`) and OOM-safe |

---

## 4. Phase 1 Measured Dataset Wall Times (`Newly Measured`)

| Session | Hardware | Datasets | Wall Time (Dataset Eval) |
|---|---|---|---:|
| `kaggle_small_v5` | Tesla T4 | `headct` (135.3s), `endo` (496.7s), `brainmri` (176.1s), `sdd` (998.7s), `isic` (1027.2s), `cvc_colondb` (973.3s), `mpdd` (786.9s) | `4,594.158 s` (`1.276 h`) |
| `kaggle_small_v6` | Tesla T4 | `cvc_clinicdb` (2443.3s), `tn3k` (2724.4s) | `5,167.629 s` (`1.435 h`) |
| `kaggle_medium_v5` | Tesla T4 | `btad` (2374.3s) | `2,374.286 s` (`0.660 h`) |
| `kaggle_large_v1` | Tesla T4 | `mvtec` (4240.8s) | `4,240.812 s` (`1.178 h`) |
| `kaggle_large_v2` | Tesla T4 | `visa` (5472.9s), `br35h` (2219.8s) | `7,692.662 s` (`2.137 h`) |
| `colab_l4_remaining_5` | NVIDIA L4 | `liver_ct` (627.8s), `dtd_synthetic` (3117.0s), `kvasir` (7968.9s), `ksdd2` (3556.9s), `dagm` (20913.2s) | `36,183.772 s` (`10.051 h`) |
| **Total (`18/18`)** | **T4 + L4** | **`23,974` test images (`71,922` score rows)** | **`60,253.319 s` (`16.737 h`)** |
