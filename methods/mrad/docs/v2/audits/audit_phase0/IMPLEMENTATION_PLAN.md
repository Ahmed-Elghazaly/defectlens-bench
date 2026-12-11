# MRAD v2 — PHASE 1–3 IMPLEMENTATION PLAN (FOR APPROVAL ONLY; NOT EXECUTED)

- **Immutability Contract:** `./src/` (all 20 files), `./ref_repo_1fedf0e/` (`1fedf0e`), `./KAGGLE_READY/`, `./thesis_outputs/`, and `./audit_phase1/` remain **100% byte-identical**. All new code lives exclusively under `src_v2/`, `configs/`, `tests_v2/`, `KAGGLE_READY_V2/`, and `outputs/<EXP_TAG>/`.
- **Execution Status:** `GENERATED` / `NOT_RUN` (awaiting Phase 1 approval).

---

## 1. Unified `src_v2/` Architecture (Eliminating `F12` 5-Bundle Drift)

Replace all 5 drifted notebook bundles (`gpu_v1`, `gpu_v2`, `gpu_v3`, `cpu_v1`, `cpu_v2`) with **ONE** single-source `src_v2/` package reused identically across all Phase 3 notebooks:
- `src_v2/env_utils.py`: Portable path resolution, Kaggle Internet-OFF input verification, mandatory reproducibility logger (`torch`/`CUDA`/`cuDNN`, `cudnn.deterministic`, `cudnn.benchmark`, `use_deterministic_algorithms`, precision, seeds, GPU model), atomic saves.
- `src_v2/unified_metrics.py` + `METRICS.md`: Complete, equivalence-tested 14-metric engine + `DIAGNOSTIC ONLY` row.
- `src_v2/async_pro.py`: Bounded CPU worker pool (`Queue(maxsize=2)` / `BoundedSemaphore`) for official 200-grid PRO.
- `src_v2/eval_all_heads.py`: Shared-backbone compatibility gate + single-pass multi-head (`TF/FT/CLIP`) inference + per-category 14-metric evaluation & optional `scores.json` export.
- `src_v2/train_mrad_v2.py`: Reproducible training supporting protocol-bundle flags, one-factor ablations, family-level aux validation, and `Top-M` sparse memory bank isolation.
- `src_v2/backfill_cpu.py`: Strict Sec. 4.3 completeness/provenance validator + 0-GPU CPU backfill engine.
- `src_v2/datasets/`: Unified adapters for all 18 datasets (`mvtec, visa, btad, mpdd, dtd_synthetic, sdd, ksdd2, dagm, headct, brainmri, br35h, isic, cvc_colondb, cvc_clinicdb, kvasir, endo, liver_ct, tn3k`) with stem-verified pairing and Table 3 test-count assertions + `SKIPPED_DATASETS.csv`.
- `tests_v2/`: `py_compile`, AST magic-stripped notebook checks, `nbformat` (`DRY_RUN=False` assertion), equivalence tests vs `./ref_repo_1fedf0e/utils/metrics.py`, analytical continuous-AUPRO test, `B=1` / non-square / image-only / pixel-only edge cases, CPU `nbclient` mock end-to-end tests.

---

## 2. Mathematical & Computational Metric Specifications (`METRICS.md`, Spec Sec. 4.2)

### Class 1 — Official Paper-Compatible PRO (`PRO @30% (MRAD 200-grid)`)
- Exact match to `ref_repo_1fedf0e/utils/metrics.py:5-29` `cal_pro_score(masks, amaps, max_step=200, expect_fpr=0.3)`: 200 uniform thresholds `np.arange(min_th, max_th, (max_th - min_th) / 200.0)`, `amaps > th`, 8-connected `skimage.measure.label(mask)`, unweighted mean over regions, strict `fprs < 0.3`, min-max FPR rescaling `(fprs - fprs.min()) / (fprs.max() - fprs.min())`, `sklearn.metrics.auc`. Verified via numerical equivalence test `< 1e-12` against `ref_repo`.

### Class 2 — Mathematically Defined Continuous `AUPRO @30%` and `AUPRO @5%`
- **Connectivity & Weighting:** 2D 8-connectivity (`scipy.ndimage.label(mask > 0, structure=np.ones((3,3)))`, identical to `skimage.measure.label` 2D default); unweighted average over all $R$ connected components across all images in the category. If $R = 0$ or $N_{\text{neg}} = 0$, return `"n/a (degenerate masks)"`.
- **Threshold Domain (Exact Finite Unique Scores):** Sort all negative-pixel scores `neg_sorted` and per-region pixel scores `reg_sorted[r]` (in `float64` or `float32` matching `amaps`). Evaluate at every unique finite threshold $t \in \text{unique}(\text{amaps})$ using `side='right'` (`amap > t`), prepending `(FPR=0.0, PRO=0.0)` at $t = +\infty$ and appending `(FPR=1.0, PRO=1.0)` at $t = -\infty$. Sort by ascending `FPR` (ties collapsed to max/exact order; piecewise linear interpolation between adjacent distinct `(FPR, PRO)` points).
- **Clipping & Normalization:** For clipping boundary $\alpha \in \{0.30, 0.05\}$, linearly interpolate $\text{PRO}(\alpha)$ between the adjacent points straddling $\alpha$, integrate via trapezoidal rule over $[0, \alpha]$, and **divide by exact $\alpha$** ($\text{AUPRO}@\alpha = \frac{1}{\alpha}\int_0^\alpha \text{PRO}(f)\,df$).
- **Analytical Reference Test:** Synthetic $10 \times 10$ test fixture (80 negative pixels with scores $1, 2, \dots, 80$; 2 positive regions of 10 pixels each with exact chosen scores) whose closed-form rational integral $\frac{1}{\alpha}\int_0^\alpha \text{PRO}(f)\,df$ is asserted to `< 1e-6`.
- **Non-Comparability Guardrail:** Explicitly mark non-comparable to `SubspaceAD` / `AnomalyVFM` unless their exact threshold/connectivity/interpolation conventions are verified.

### Class 3 — `DIAGNOSTIC ONLY` Metrics
- `PRO @30% (MRAD 200-grid, logit-calibrated)`: First record exact `float32` `amap == 0.0` and `amap == 1.0` tie fractions. If ties exist on `MRAD-FT`, compute pre-softmax logit margin `z_anom - z_norm` (before bilinear upsampling + `gaussian_filter(sigma=4)`), apply `cal_pro_score`, and verify invariance of `P-AUROC`, `P-AP`, and continuous `AUPRO@30`. Never substitute for Class 1 in paper tables.

### PR, F1-Max & Operating-Point Metrics (Macro Primary + Pooled Secondary)
- `Image/Pixel AP`: `sklearn.metrics.average_precision_score` (stepwise precision-recall, no optimistic interpolation).
- `Image/Pixel AUPR`: `sklearn.metrics.auc(recall, precision)` (trapezoidal PR-AUC over `precision_recall_curve`).
- `Pixel PR area (adeval)`: Exact `adeval` reference formulation (never silently aliased to `AP` or `AUPR`; documented equivalence/delta in `METRICS.md`).
- `F1-max (Oracle F1 — descriptive)`: Max over `precision_recall_curve` thresholds, explicitly labeled descriptive-only (never used for selection/calibration).
- `Image TPR @1% / @5% FPR`: Exact `max(TPR)` subject to `FPR <= alpha` (stepwise) and linear `np.interp` documented in `METRICS.md`.
- Image-only datasets (`HeadCT, BrainMRI, Br35H, Liver CT`) emit `"n/a (image-only: no pixel GT masks)"`; pixel-only (`ISIC, ColonDB, ClinicDB, Kvasir, Endo, TN3K`) emit `"n/a (pixel-only: 0 normal test images)"`.

---

## 3. Phase 1 — Shared-Backbone Gate, Bounded Async PRO, CPU Backfill & Inference Expansion
1. **CPU Backfill (`backfill_cpu.py`, 0 GPU):** Verify Sec. 4.3 completeness/provenance on any attached Kaggle `scores.json` & reverse `run_manifest.json` + `.meta.json` before filling missing image extras (`F1-max`, `AUPR`, `TPR@1%/5%`). Never backfill pixel extras from strided/capped maps.
2. **Shared-Backbone Compatibility Gate (`eval_all_heads.py`):**
   - Statically and at runtime assert `MRAD-TF`, `MRAD-FT`, and `MRAD-CLIP` share identical `ViT-L/14@336px` (SHA `3035c92b...`), `518×518` bicubic transform, `features_list=[6,12,18,24]`, `DPAM_layer=24`, `average_neighbor(1,3,5)`, and L2 normalization; run canary max-abs-diff `< 1e-6` check vs independent paths before enabling single-pass shared encoding.
3. **Bounded Async CPU PRO (`async_pro.py`):**
   - Pass explicit `np.array(..., copy=True)` per category into a bounded `ThreadPoolExecutor` / `ProcessPoolExecutor` (`max_workers=2..4`, `max_inflight=2` via `BoundedSemaphore` so RAM `< 4 GB`), re-raise any worker exception immediately, assert exact category & image counts match, and verify bit-identical / `< 1e-12` equivalence against sequential `cal_pro_score`.
4. **Priority Diagnostic Step 1 (Inference-Only, Existing Checkpoints):**
   - Run full-set `MRAD-FT` tie/distribution/threshold-coverage + continuous `AUPRO@30` diagnostics across ALL evaluated datasets.
   - Run `"exploratory, test-informed"` checks on `F3` (saved `mrad_clip_epoch_2..6` on `screw, metal_nut, transistor` and `KSDD2`) and `F5` (Reverse `VisA` `k`-fusion sweep on `y_cls` & `topk_mean`).

---

## 4. Phase 2 — Family-Holdout Validation & Controlled `MRAD-FT+` / `MRAD-CLIP+` Ablations
- **Pre-Registered Family Holdouts (`Sec. 4.1`):**
  - `VisA` aux validation: hold out whole `pcb*` family (`pcb1, pcb2, pcb3, pcb4`, 4/12 classes) or `macaroni1 + macaroni2`, pre-declared in `configs/aux_val_visa.yaml`.
  - `MVTec` aux validation: hold out whole texture family (`carpet, grid, leather, tile, wood`, 5/15 classes), pre-declared in `configs/aux_val_mvtec.yaml`.
- **Pre-Registered Multi-Metric Selection Rule:** Rank candidates on held-out aux family using normalized composite across `{P-AUROC, I-AUROC, I-AP, Continuous AUPRO@30, Official PRO@30}` (reporting ALL 5 metrics; never omitting official PRO).
- **Strict Separation:**
  1. *Protocol-Bundle Comparison:* `PAPER_EXACT` (`LR=5e-4, BCE, k=0.5`) vs `REPO_DEFAULT` (`LR=4e-4, CE/0.07, k=0.7`), listing all changed variables simultaneously.
  2. *One-Factor-at-a-Time Ablations (FT first):* `(a)` `F4` scheduler-only (`use_ft_scheduler=True` vs `False` inside `mrad-ft`), `(b)` warmup-ramped EMA, `(c)` `2×`-cost H-flip TTA, `(d)` multi-percentile fusion (`0.5%/1%/2%`), `(e)` strict memory-bank-isolated `Top-M` sparse retrieval (`M ∈ {64, 128, 256}`, target test samples NEVER in bank), `(f)` multi-seed (`111, 222, 333` only after budget approval).
- Pre-register `configs/final_ft_plus.yaml` & `configs/final_clip_plus.yaml` (+ SHA-256) BEFORE single target evaluation.

---

## 5. Phase 3 — Modular Offline-Capable Notebooks (`KAGGLE_READY_V2/`)
Deliver 4 unified notebooks (all `DRY_RUN=False` shipped, Sec. 3.3 Internet-OFF Kaggle `"Save & Run All"` compliant, Cell 1 Pre-Flight, Cell 2 configurable GPU Canary, `nbclient` CPU dry-run verified):
1. `MRAD_v2_backfill_cpu.ipynb` (`0` GPU)
2. `MRAD_v2_eval_all_heads_gpu.ipynb` (baseline `TF/FT/CLIP` across all 18 datasets + `SKIPPED_DATASETS.csv`)
3. `MRAD_v2_improved_gpu.ipynb` (aux holdout validation + pre-registered `FT+`/`CLIP+` train & eval)
4. `MRAD_v2_master_export_cpu.ipynb` (`0` GPU, consumes one consolidated results dataset + manifest, exports all final tables, 220-DPI plots, and clean thesis ZIP).
