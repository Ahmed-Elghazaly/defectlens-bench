# Phase 2 Continuation Plan — Industrial `MRAD-FT+` & `MRAD-CLIP+` (`MRAD_V2_MASTER_SPEC.md`)

**Date:** `2026-12-09`
**Hard Deadline (Phase 2 + Phase 3 Final Deliverables):** **Thursday, Dec 10, 2026 at 4:00 PM EET**
**Verified Remaining GPU Budget:**
- **Kaggle GPU Quota Remaining:** **`15.0` hours** (per-session target cap `<= 4.0h`, hard cap `9h`)
- **Colab Pro Balance Remaining:** **`337.21` compute units** (`L4` / `A100` High-RAM available; exact live UI burn rate must be checked in Colab UI before launching each session)

**Scope Constraint Agreed with User:**
- **Phase 1 Medical Benchmarks (`10` medical datasets) are FINAL** (`HeadCT`, `BrainMRI`, `Br35H`, `ISIC`, `CVC-ColonDB`, `CVC-ClinicDB`, `Kvasir`, `Endo`, `Liver CT`, `TN3K`). No additional Phase 2 retraining or target sweeps will be spent on medical datasets.
- **Phase 2 Scope (`8` Industrial Datasets):** `mvtec`, `visa`, `btad`, `mpdd`, `dtd_synthetic`, `sdd`, `ksdd2`, `dagm` (evaluating `VisA`-aux models on all 7 non-VisA targets + `MVTec`-aux models on reverse `VisA`). Notice that per `DATASET_PROTOCOL_MATRIX_PHASE1_VERIFIED.csv`, `sdd` (`347/52 = 399`) and `dagm` (`6,996/1,054 = 8,050`) remain flagged `DIFFERS_FROM_PAPER` / `"team split, not paper-comparable"` and are excluded from paper-delta claims.

---

## 1. Non-Negotiable Protocol Rules (`MRAD_V2_MASTER_SPEC.md` Sec. 5 Phase 2)

1. **Family-Level Held-Out Auxiliary Validation Splits (Zero Target Leakage):**
   - **VisA Auxiliary Split (`VisA -> 7 industrial targets`):** Hold out complete category family **`pcb1`, `pcb2`, `pcb3`, `pcb4`** as the auxiliary validation fold; train candidate adapters strictly on the remaining **8 VisA categories** (`candle, capsules, cashew, chewinggum, fryum, macaroni1, macaroni2, pipe_fryum`) — leaving `macaroni1/2` unsplit as a single training family so zero near-duplicate family leakage occurs.
   - **MVTec Auxiliary Split (`MVTec -> VisA` reverse direction):** Hold out the complete **5-texture family** (`carpet, grid, leather, tile, wood`) as the auxiliary validation fold; train candidate adapters strictly on the remaining **10 MVTec object categories**.
   - **Separate `EXP_TAG`s:** VisA-aux and MVTec-aux runs always use distinct `EXP_TAG` prefixes and separate directories; never mix banks, checkpoints, or validation metrics across directions.
   - *(Note on Auxiliary-Val -> Full-Aux Final Training)*: Model selection happens strictly on the held-out auxiliary validation split; once ONE winning `MRAD-FT+` config and at most ONE winning `MRAD-CLIP+` config per auxiliary direction are frozen and hashed (`configs/final_ft_plus.yaml`, `configs/final_clip_plus.yaml`), final Phase 2 weights are trained on the **official full auxiliary training set** (`VisA` 12-class for the 7 industrial targets; `MVTec` 15-class for `VisA`) with zero exposure to any target test set.

2. **Pre-Registered Multi-Metric Model-Selection Rule (Declared BEFORE Any Run):**
   - Every auxiliary validation run MUST log and report **all 5 pre-registered metrics**:
     1. `P-AUROC` (Pixel AUROC)
     2. `I-AUROC` (Image AUROC)
     3. `I-AP` (Image Average Precision)
     4. Continuous `AUPRO@30`
     5. Official `PRO@30 (MRAD 200-grid)`
   - **Pre-registered selection formula (on held-out auxiliary validation split, vs. Phase 1 baseline re-evaluated on the identical split):**
     * **Guardrail 1 (Non-degradation gate):** A candidate config is disqualified if ANY of `{P-AUROC, I-AUROC, I-AP, Continuous AUPRO@30}` drops by more than `0.50` percentage points on the validation split relative to the split baseline, OR if official `PRO@30` collapses by `> 2.00` percentage points without a documented 200-grid coverage root cause.
     * **Guardrail 2 (Mean Normalized Improvement Score):** Among non-disqualified candidates, rank by mean delta `S = (ΔP-AUROC + ΔI-AUROC + ΔI-AP + ΔAUPRO@30 + ΔPRO@30) / 5.0` across all 5 metrics; tie-break first by `ΔI-AUROC + ΔP-AUROC`, second by `ΔAUPRO@30`, third by lower wall-clock cost / parameter simplicity (preferring baseline if `|S| < 0.15` pts).
     * **Zero metric hiding:** Report ALL 5 metrics (including `PRO@30 (MRAD 200-grid)`) for every candidate and final model regardless of ranking.

---

## 2. Experimental Design — Protocol-Bundle vs. One-Factor Ablations

### A. Protocol-Bundle Comparison (Reported Strictly as Multi-Variable Bundle)
- Compare **`PAPER_EXACT`** (`LR=5e-4`, `BCE`, `k=0.5`, constant LR, epoch `1`/`6`) vs. **`REPO_DEFAULT`** (`LR=4e-4`, `CE(probs/0.07)`, `k=0.7`, constant LR, ref repo defaults) on the VisA-aux (`8 train / 4 pcb val`) and MVTec-aux (`10 obj train / 5 tex val`) validation splits (`MRAD-FT` first, then `MRAD-CLIP`).
- Report strictly as a multi-variable bundle comparison listing all changed hyperparameters; **never** attribute the outcome to a single variable (`k` or `CE` or `LR`) without an isolated run.

### B. One-Factor-at-a-Time Ablations (`MRAD-FT` Fast Track First, Hypothesized — Not Presumed Wins)
Each ablation modifies **exactly ONE variable** while holding all other 9 training/eval variables fixed to the Phase 1 baseline (`seed=111`):

| ID | Factor Varied | Baseline Control | Hypothesis / Guardrail |
|---|---|---|---|
| **(a)** `F4` Scheduler-Only | `CosineAnnealingLR(T_max=total_steps, eta_min=0)` | Constant LR (`no cosine`) | Tests whether cosine decay improves `MRAD-FT` calibration / validation metrics and stabilizes multi-seed variance; verify stability across seeds `(111, 222)` if beneficial |
| **(b)** Warmup-Ramped EMA | EMA decay ramped (`0.90 -> 0.995`) over epoch-1 warmup (`~271` steps/epoch) | No EMA | Smooths short-epoch adapter weights without over-lagging early steps |
| **(c)** Horizontal-Flip TTA | Average original + horizontally flipped prediction maps/scores (`inference-only`) | Single-pass inference (`1×`) | Explicit **`2×` inference cost** declared; parameter-free, zero retraining |
| **(d)** Multi-Percentile Image Fusion | `y_topk` mixture over top `{0.5%, 1.0%, 2.0%}` patch/pixel percentiles + fixed `k ∈ {0.5, 0.7}` chosen strictly on auxiliary validation | Single `1%` (`k=0.5`) | Directly tests Phase 1 `F5` finding (`k=0.7` helped VisA `MRAD-TF` `73.1 -> 75.0`, whereas `k=0.0` helped KSDD2 `MRAD-CLIP` `92.2 -> 96.0`) without touching target test labels |
| **(e)** Top-`M` Sparse Memory Retrieval | Inference-only AND `train+test matched` sparse `Top-M` softmax (`M ∈ {64, 128, 256}`) | Full softmax / `Top-1` (`M=1`) | **Strict Bank Isolation:** memory bank contains ONLY auxiliary train normal patches (`3,093` VisA or MVTec normal); target test images/embeddings/masks NEVER enter any bank. Log exact bank SHA-256 and split IDs |
| **(f)** Multi-Seed Stability Study | Seeds `111, 222, 333` on the top selected `FT+` (and final `CLIP+` if budget permits) | Single seed `111` | Report `mean ± std (n=3)` separately from single-seed runs and any ensemble |

---

## 3. Session Plan, Compute Budget & Timeline to Thursday Dec 10, 4:00 PM EET

Runtime projections below are calibrated from **`Newly Measured` Phase 1 T4/L4 timings** and tagged **`Analytically Estimated` / `Unverified Projection`** (especially `dagm` and `Top-M` / `TTA` overhead):

### Compute Allocation Strategy (`<= 15h` Kaggle T4 + Colab L4/A100 `337.21` units)
1. **Colab / Kaggle Session 2A — VisA-Aux Validation Screening (`MRAD-FT+` fast ablations `Protocol Bundle`, `(a)-(e)`, seeds `111,222` on `VisA 8->4`):**
   - Training `MRAD-FT` (1 epoch over 8 VisA classes) + evaluating 4 `pcb` classes is lightweight (~`12–18 min` per config on T4 / `~6–10 min` on A100/L4 — **`Unverified Projection`**).
   - ~`12` validation configs × `~12 min` = **`~2.5 h` (`1` Kaggle T4 session OR `~1.0–1.5 h` Colab L4/A100)**.
2. **Session 2B — MVTec-Aux Validation Screening (`MRAD-FT+` + `MRAD-CLIP` bundle/top ablations on `MVTec 10->5`) + Freeze `configs/final_ft_plus.yaml` & `configs/final_clip_plus.yaml`:**
   - ~`8` validation configs × `~12–15 min` = **`~2.0 h` Kaggle T4** (or **`~1.0 h` Colab L4/A100**), then freeze & hash YAML configs before any target-test run.
3. **Session 2C — Full-Aux Final Training (`FT+` seeds `111,222,333` + `CLIP+` seed `111` on `VisA 12` and `MVTec 15`):**
   - 4 `FT+` runs (short 1-epoch) + 2 `CLIP+` runs (6 epochs): **`~3.0–3.5 h` Kaggle T4** (or **`~1.5–2.0 h` Colab L4/A100**).
4. **Session 2D & 2E — Target Inference Across the `8` Industrial Datasets (`FT+`, `CLIP+`, plus `TF + TTA / Top-M` if frozen):**
   - Phase 1 `Newly Measured` wall time for `7` non-DAGM industrial datasets (`mpdd 787s + sdd 999s + btad 2374s + mvtec 4241s + visa 5473s [T4]` + `dtd 3117s + ksdd2 3557s [L4]`) was **`5.71 h`** combined across 3 heads. On **2 parallel/staged sessions** (`Kaggle T4 <= 4h` for `mpdd, sdd, btad, mvtec, visa` and **Colab A100/L4** for `dtd_synthetic, ksdd2, dagm` — note `dagm` alone took `5.81h` on L4, so running `dagm` on **Colab A100 High-RAM** targets **`~2.0–3.0 h` `Unverified Projection`**):
   - Total target inference time: **`~4.0 h` Kaggle T4** (`<= 4h` cap) + **`~4.0–5.0 h` Colab L4/A100**.
5. **Phase 3 CPU Notebook (`MRAD_v2_master_export_cpu.ipynb`):** `0.00` GPU hours (`~15 min` CPU for plots, tables, LaTeX/XLSX exports, and clean thesis ZIP).

**Budget Margin Summary:**
- **Kaggle T4 Planned:** `~9.5–11.5 h` out of **`15.0 h` remaining** (`>= 3.5h` safety reserve; split into `<= 4h` atomic sessions).
- **Colab Pro Planned:** `~6–8 h` on L4/A100 (at typical L4/A100 rates — check live Colab UI burn rate before start so total stays well inside **`337.21` units**).
- **Deadline Schedule (Target Finish: Thursday Dec 10, 2026 < 2:00 PM EET, leaving >= 2h buffer before 4:00 PM EET):**
  - **Today Afternoon/Evening (Dec 9):** Implement Phase 2 scripts/notebook (`MRAD_v2_improved_gpu.ipynb` + `tests_v2/` + `configs/`), complete Sessions `2A + 2B` auxiliary validation & freeze `final_ft_plus.yaml` / `final_clip_plus.yaml`.
  - **Tonight (Dec 9):** Run Sessions `2C + 2D + 2E` (final training + 8-dataset industrial inference with atomic Drive/Kaggle checkpoints).
  - **Thursday Morning (Dec 10, 9:00 AM – 2:00 PM EET):** Consolidate Phase 2 results, run Phase 3 `MRAD_v2_master_export_cpu.ipynb` (`220-DPI` plots, RGB heatmaps, CSV/XLSX/MD/TEX tables, `RESULTS_PROVENANCE.csv`, thesis ZIP), verify, and deliver final closeout before `4:00 PM EET`.

---

## 4. Phase 2 Engineering Guardrails Carried Over From Phase 1 Lessons
1. Keep `ASYNC_WORKERS = 1`, `ASYNC_INFLIGHT = 1`, `executor_kind = "thread"`, explicit `gc.collect()` + `torch.cuda.empty_cache()` between datasets (zero 30 GB RAM OOMs).
2. Use `src_v2` external `mrad_v2_bundles.json` (zero 3.14-only AST syntax; validated with Python 3.11 AST + `nbclient` dry-run).
3. Enforce atomic per-run / per-dataset checkpoints + lightweight Drive backups (`work_data/` excluded) + optional `runtime.unassign()` for unattended Colab runs.
4. Keep `MRAD` scope strictly enforced (never touch `AdaptCLIP`, `AnomalyVFM`, or `SubspaceAD`).
