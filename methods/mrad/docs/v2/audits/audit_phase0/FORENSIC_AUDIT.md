# PHASE 0 FORENSIC AUDIT (`MRAD v2` — Strict Read-Only Static Inspection)

- **Audit Timestamp:** 2026-12-07 | **Execution Mode:** Strict Read-Only Static Inspection (zero project code, notebooks, or GPU jobs executed)
- **Resolved Workspace Root:** `D:\Graduation Project\Week 10\MRAD Clip` (`376` files, `254,804,595` bytes; `is_git_repo_at_root = false`)
- **Pinned Upstream Clone (`./ref_repo_1fedf0e/`):** Verified at commit `1fedf0e613343bdfa525889c800454c41b0394f7` (`Sat Mar 14 00:04:48 2026 +0800`, `"Update README.md"`); zero tracked file modifications (`git status --porcelain` shows only untracked `__pycache__/`).
- **Local Compute & Tools Verified:** Python `3.14.3`, `torch 2.15.0+cpu` (`torch.cuda.is_available() == False` — **NO GPU available locally** despite NVIDIA driver `555.99`), `PyMuPDF 1.28.6`, `python-pptx 1.0.2`, `nbformat 5.11.1`, `numpy 2.4.4`, `pandas 3.1.1`. `pdftotext` CLI and `pypdf` are not installed (used `pymupdf` read-only).

---

## 1. Workspace Inventory & Missing-Files Disclosure (Spec Sec. 1)

| Item | Local Status | Details & Provenance Impact |
|---|---|---|
| `Anomaly Detection Training Results.pdf` | **PRESENT** (`95,679` B, 2 pp.) | 14 datasets × 10 method columns (`AdaptCLIP 0/1/2/4-shot`, `AnomalyVFM 0-shot`, `MRAD-FT`, `MRAD-CLIP`, `SubspaceAD 1/2/4-shot`), 14 metrics. |
| `docs/MRAD Zero-Shot Anomaly Detection...pdf` | **PRESENT** (`6,786,650` B, 34 pp.) | Published ICLR 2026 camera-ready (`arXiv:2602.00522v1`), SHA-256 recorded in `PAPER_REFERENCE.json`. |
| `docs/MRAD_Chronological_Presentation.pptx` | **PRESENT** (`12,135,406` B, 20 slides) | Audited slide-by-slide in Section 3 below (plus `MRAD_Final` [15], `MRAD_Master` [18], `MRAD_presentation_full (1)` [18]). |
| `thesis_outputs/All_benchmarks_master/` | **PRESENT** | 5 executed notebooks, `run_manifest.json`, `extra_dataset_results.json`, 6 `dataset_audit_*.json`, `parameter_audit_live.json`, `checkpoints_metadata/{mrad-ft_visa, mrad-clip_visa}/*`, 14 table sets, 71 PNGs (`220 DPI`). |
| `scores.json` & `metrics.json` | **MISSING LOCALLY (`0` files)** | Generated on Kaggle in `/kaggle/working/results/...`; excluded from local `thesis_outputs/`. Image-level extras (`F1-max`, `AUPR`, `TPR@1%/5% FPR`) cannot be CPU-backfilled locally until Kaggle `scores.json` files are attached and pass Sec. 4.3 completeness checks. |
| Raw `.pth` ckpts, `.pt` banks, `.npz` maps | **MISSING LOCALLY (`0` binaries)** | Run B VisA-aux checkpoints (`FT`: `d4ec5c08...`, `CLIP`: `b9f9487d...`) & VisA banks (`5f66f4c2...`, `6b27c0f5...`) reside in Kaggle (`ahmed03aymann/mrad-baseline-gpu`) and Google Drive (`mrad_baseline_min`). Note `huggingface_REPO.txt` (`ezzkeleg/mrad-visa-to-mvtec`, dated `2026-11-29`) hosts earlier Run A artifacts (`4372e632...` / `20513531...`), NOT Run B. |
| Reverse `VisA` manifest & `mrad-*_mvtec/*.meta.json` | **MISSING LOCALLY (`0` files)** | `run_manifest.json` & `.meta.json` for `paper_exact_lr5e-4_bce_seed111_rev_mvtec_to_visa` were not copied into `thesis_outputs/`. Thus `VisA` `MRAD-FT`/`MRAD-CLIP` are **`NOTEBOOK_OUTPUT_ONLY` / `UNTRACEABLE`** locally until attached from `ahmed03aymann/mrad-reverse-visa-gpu`. |
| Historical Run A (`MRAD_runipynb.ipynb`) | **MISSING LOCALLY (`0` files)** | Observed only via secondary Nov 29 audit logs (`audit_phase1/`) and summary slides (`MRAD_presentation_full (1).pptx`) -> **`UNTRACEABLE`**. |

---

## 2. Static Audit of Findings `F1–F13`

### `F1` — `MRAD-TF` Reproduction & Paper Rounding Precision (`VERIFIED` at 1-dp on 5/6 datasets; `VERIFIED DIFFERENCE` on Reverse `VisA` image metrics)
- **Paper Precision:** Paper Tables 1 and 13–20 round all metrics to **1 decimal place** (`0.1%`, half-ULP interval `±0.05`). Prior claims of `"exact parity within ±0.04"` are invalid precision claims because the paper's true unrounded digits are unknown inside `[x - 0.05, x + 0.05]`.
- **Verified 1-dp Matches (`EXACTLY protocol-matched` at 1-dp):**
  - `MVTec AD` (`86.74 / 63.49 / 79.00 / 90.01` vs Paper `86.7 / 63.5 / 79.0 / 90.0`; all 60 per-category cells in Tables 13–16 round identically to 1-dp in `mrad-baseline-gpu.ipynb` Cell 23).
  - `MPDD` (`92.69 / 76.23 / 67.88 / 73.78` vs `92.7 / 76.2 / 67.9 / 73.8`), `BTAD` (`80.48 / 36.33 / 86.30 / 90.34` vs `80.5 / 36.3 / 86.3 / 90.3`), `DTD-Synthetic` (`90.73 / 73.79 / 79.11 / 89.58` vs `90.7 / 73.8 / 79.1 / 89.6`), `KSDD2` (`94.87 / 87.13 / 90.40 / 82.64` vs `94.9 / 87.1 / 90.4 / 82.6`).
- **Reverse `VisA` (`MVTec -> VisA`):** Pixel metrics match at 1-dp (`91.00` vs `91.0`, `70.99` vs `71.0`, plus 24/24 category pixel cells in Tables 17–18), whereas image metrics show a **`VERIFIED DIFFERENCE`**: `I-AUROC = 73.12` vs `75.0` (`-1.88`) and `I-AP = 77.93` vs `79.1` (`-1.17`).

### `F2` — `MRAD-FT` PRO Discrepancy & 9-Point PRO Code Inspection (`VERIFIED` mechanism vs `UNRESOLVED` training cause)
**9-Point PRO Code Inspection (`ref_repo_1fedf0e/` vs `src/test_mrad.py`):**
1. **Exact Official PRO Function:** `ref_repo_1fedf0e/utils/metrics.py:5-29` `cal_pro_score(masks, amaps, max_step=200, expect_fpr=0.3)`, invoked by `pixel_level_metrics(results, obj, "pixel-aupro")` at `metrics.py:49-61` and `test.py:229,237`.
2. **Threshold Generation & Spacing:** `min_th, max_th = amaps.min(), amaps.max()`; `delta = (max_th - min_th) / max_step`; `for th in np.arange(min_th, max_th, delta):` (`metrics.py:8-11`) — **200 uniformly spaced linear thresholds** across `[min, max)`.
3. **Score Polarity & Normalization:** Higher score = more anomalous (`binary_amaps[amaps > th] = 1` at `metrics.py:12`). **No min-max, quantile, or logit normalization** is applied to `amaps` before `cal_pro_score`. Raw `MRAD-FT` maps are `softmax` probabilities `seg_similarity_map[..., 1]` (`test.py:153,186`) smoothed with `gaussian_filter(sigma=4)` (`test.py:191`).
4. **Image Resizing & Mask Preprocessing:** Images resized to `(518, 518)` via `BICUBIC` + center crop (`utils/transforms.py:15-23`); masks converted to `> 0` uint8 (`utils/dataset.py:87-88`), resized to `(518, 518)` via default `BILINEAR` (`transforms.py:17`), then re-binarized at `> 0.5` (`test.py:121`, `src/test_mrad.py:617`).
5. **FPR Traversal & Clipping:** Sweeps thresholds upward from `min_th` (`FPR` drops monotonically from `1.0` toward `0.0`). Filters `idxes = fprs < expect_fpr` (`0.3`) (`metrics.py:25`) with **no boundary interpolation at `FPR = 0.30` or `FPR = 0.0`**.
6. **Region-Overlap Computation:** `measure.regionprops(measure.label(mask))` (`metrics.py:15`, `skimage` 2D default 8-connectivity) per image, computing `tp_pixels / region.area` for every GT connected component across all test images of the category and taking unweighted arithmetic mean (`np.array(pro).mean()`, equal weight per component; fails with `NaN`/empty mean if a category has 0 positive masks). Note: recomputes `measure.label(mask)` redundantly 200 times.
7. **Integration Method & Normalization:** Rescales surviving `fprs` via `fprs = (fprs - fprs.min()) / (fprs.max() - fprs.min())` (`metrics.py:27`) — stretching `[fpr_min, fpr_max]` to `[0, 1]` regardless of whether `fpr_max` is `0.299` or `0.021` — then calls `sklearn.metrics.auc(fprs, pros[idxes])` (trapezoidal rule, `metrics.py:28`).
8. **Resolution:** Runs strictly on `518×518` resized anomaly maps and masks (`test.py:181,215-216`).
9. **Local Evaluator Parity (`src/test_mrad.py`):** **`VERIFIED MATCH`** — `src/test_mrad.py:337-338,762-763` imports and calls `ref_repo_1fedf0e/utils/metrics.py` directly (`metrics_backend = "official_skimage"`), with `_cal_pro_scipy_fallback` (`lines 72-112`) used only if `skimage` is absent.

**F2 Guardrail & Two Audited Errors in Prior Claims:**
- **Guardrail:** On 4 MVTec categories (`capsule, carpet, grid, zipper`) in `pro_diagnostics_table.csv`, `95.9%–98.0%` of `MRAD-FT` pixels are `< 0.01` (`p50 = 0.0000`, `max = 0.9992–1.0000`), so step 1 (`th ≈ 0.005`) jumps straight to `Fmax_200 = 0.0213–0.0397`, giving `PRO_Official_200 = 56.64 / 81.84 / 58.48 / 60.57` vs `PRO_Diag_NegQ = 93.63 / 98.09 / 92.43 / 88.31`. Per the **F2 Guardrail**, this proves **metric-protocol sensitivity** on our trained `MRAD-FT` maps — it does **NOT** prove why the paper's `MRAD-FT` achieved `85.4` (MVTec), `90.6` (MPDD), `74.3` (BTAD), `90.8` (DTD), and `89.8` (KSDD2) using the **same** `cal_pro_score` (while the paper's `DAGM` FT PRO `74.9` vs CLIP `90.3` shows a similar signature).
- **Audited Flaw #1 (False `"BCE 200-step cliff"` label):** `BCE` (`cls_loss='bce'`) is applied **only** to `image_proj` (`Y_cls`), which is completely disjoint from `patch_proj` (`Y_seg`, trained solely with `FocalLoss + BinaryDiceLoss` on unnormalized dot products `proj(q) @ proj(k).T` at `τ = 1`, `mrad.py:139-156`). Weight-norm inflation in `patch_proj` cannot be directly caused by `BCE` (could arise from `LR = 5e-4` vs `4e-4`, missing background Dice in Stage 1, or PyTorch/RNG differences — **`HYPOTHESIS TO TEST`** in Phase 2).
- **Audited Flaw #2 (Incomplete Group B PRO diagnostics):** `pro_diagnostics_group_b.csv` evaluated strided/capped `.npz` subsets (`12–38` maps/cat), e.g., KSDD2 `38/1004` maps gave `PRO_Official_200 = 59.964` vs full-set `68.9108`. Full-set diagnostics across all categories are required in Phase 1.

### `F3` — `MRAD-CLIP` Paper-Comparison Discrepancies (`UNRESOLVED`)
- Run B MVTec (`92.04 / 84.30 / 92.33 / 96.57`) lags Paper Table 1 single-run (`93.0 / 86.8 / 94.0 / 97.4`) by `-0.96 / -2.50 / -1.67 / -0.83`, and lags Paper Table 9 multi-seed mean (`92.7` P-AUROC, `93.6` I-AUROC, `max_deviation ≤ 0.4`, `PRO` & `I-AP` `N/R`, `n_seeds` `N/R`) by `-0.66 / -1.27`.
- Per-category gaps (`mrad-baseline-gpu.ipynb` Cell 23 vs Paper Tables 13–16): concentrated in `screw` (`I-AUROC 75.9 vs 86.7`, `-10.8`), `transistor` (`I-AUROC 83.3 vs 89.1`, `-5.8`; `P-AUROC 67.5 vs 75.0`, `-7.5`), `metal_nut` (`I-AUROC 75.9 vs 78.8`, `-2.9`; `P-AUROC 77.9 vs 79.4`, `-1.5`), and `pill` (`P-AUROC 87.4 vs 91.3`, `-3.9`). On `KSDD2`, CLIP lags Paper Table 1 (`97.93 / 93.04 / 92.32 / 85.60` vs `98.9 / 95.6 / 95.1 / 88.9`).
- `checkpoints_metadata/mrad-clip_visa/mrad_clip_epoch_{1..6}.meta.json` confirms all 6 epochs exist on Kaggle (`run.sh` tests epochs `2..6` in parallel; paper does not specify epoch selection).

### `F4` — Scheduler Difference & Static Determinism Check (`HYPOTHESIS TO TEST`)
- **Verified Code Difference:** `ref_repo_1fedf0e/train.py:90-94` and `src/train_mrad.py:341-358` attach `CosineAnnealingLR(T_max=ft_total_steps, eta_min=1e-6)` ONLY when `model_type == 'mrad-ft'`. In `mrad-clip` Stage 1, LR stays constant (`5e-4`), producing lower VisA `seg_loss` (`0.7916` vs `0.9470`) and higher `patch_proj`/`image_proj` norms, whereas `run.sh:103-113` evaluates `mrad_clip_epoch_1.pth` (`--model_type mrad-ft`).
- **Static Determinism Audit (`src/train_mrad.py` & `src/env_utils.py:76-83`):** Sets `random`, `np.random`, `torch.manual_seed`, `torch.cuda.manual_seed_all`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, `EpochSampler`, and `worker_init_fn`. **Gaps:** `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG` are **NOT set** (CUDA bilinear interpolation backward / atomic scatter ops may be non-deterministic), and `cudnn` flags are not logged in `env_info.json`.
- **Phase 2 Requirement:** Because `mrad-clip` instantiates `prompt_proj` & `prompt_learner` before Stage 1 (consuming RNG state), the controlled scheduler ablation must vary `--use_ft_scheduler true` vs `false` inside `--model_type mrad-ft` only, holding all 9 other factors fixed.

### `F5` — Reverse `VisA` Image-Level Gap (`UNRESOLVED` — Narrowed `HYPOTHESIS`)
- `24/24` per-category pixel scores (`P-AUROC` & `PRO`) in `mrad-reverse-visa-gpu.ipynb` Cell 25 match Paper Tables 17–18 to `0.0–0.1%`, confirming `1cls.csv` (`962/1,200`), `518×518` preprocessing, and MVTec patch bank (`2,976` entries). `MRAD-TF` `Y_cls` (`softmax(Q_cls K_cls^T) V_cls`) is permutation-invariant over the deterministic `1,725` MVTec CLS keys. Thus the `-1.88` `I-AUROC` / `-1.17` `I-AP` lag is hypothesized to stem from `k = 0.5` vs `test.py:299` default `k = 0.7` (or `test.py:199` commented `max`), which can be tested on logged `(y_cls, topk_mean)` in Phase 1.

### `F6` — Run A vs Run B Provenance & Same-Seed Repeat Rule
- **Run A (`MRAD_runipynb.ipynb`, Nov 29) vs Run B (`paper_exact_lr5e-4_bce_seed111`, Nov 30):** Classified **`CONFIGURATION/RUN DISCREPANCY` (NOT a same-seed repeat)** AND Run A is **`UNTRACEABLE`** locally (`MRAD_runipynb.ipynb` absent):
  1. Different VisA memory bank SHA-256s (`8d4756cd...`/`e52281c0...` vs `5f66f4c2...`/`6b27c0f5...`).
  2. Different checkpoint SHA-256s (`4372e632...`/`20513531...` vs `d4ec5c08...`/`b9f9487d...`).
  3. Run A resumed CLIP mid-run at ep `2/6` from an unverified prior `resume.pth` (missing Ep 1 & Ep 4 logs), skipped FT on bare `os.path.exists`, leaked `85.7M` CLIP text gradients, used transposed `(W,H)` normal masks, and `num_workers=0`.
- **Primary Baseline Choice:** Run B (`paper_exact_lr5e-4_bce_seed111`) is selected solely for predeclared protocol fidelity and complete provenance on 5/6 datasets (requiring Kaggle `.meta.json` attachment for Reverse `VisA`).

### `F7–F10` — Paper Protocol, Upstream Code & Compute (`VERIFIED`)
- **Auxiliary Rule (`F7`):** `VisA` (`2,162 / 3,093`) for all targets except `VisA` itself → `MVTec-AD` (`1,725 / 2,976`); 16 main datasets + Appendix C.6 `Liver CT` (`1,493` slices); `TN3K` is `N/R`.
- **Layers & V-V Attention (`F8`):** `features_list = [6, 12, 18, 24]` with `DAPM_replace(DPAM_layer=24)` (`AnomalyCLIP.py:368-381`, converting `resblocks[-1..-23]` = blocks 2..24 to V-V attention; only index `3` = layer 24 is consumed via `idx >= feature_map_layer[3]`).
- **`generate_dataset_json/` Defects (`F9`):** `DAGM.py` writes `'Train'/'Test'` keys (incompatible with `Dataset(mode='test')`); `clinicDB.py` points to `CVC300` (300 images vs 612); scripts hardcode `/remote-home/...` inside `img_path` (`br35.py`, `brainmri.py`, `clinicDB.py`, `colonDB.py`, `endoTect.py`, `kvasir.py`, `tn3k.py`) and use sorted-index `masks[idx]` pairing; `ksdd2.py` & `liver_ct.py` are absent.
- **Dead Modules & KSDD2 (`F10`):** `prompt_learner.mlp` (`4,722,432`) and `compound_prompt_projections` (`5,512,192`) are dead (`0` grad) and MUST stay untouched (`9,491,968` params vs `54 MB` checkpoint proof). KSDD2 unused `train/` has `2,333` images vs `2,331` masks (`10301 (copy).png`); `test/` is strictly `894 / 110 = 1,004`.

### `F11` & `F12` & `F13` — Coverage, Bundle Drift & PRO Bottleneck (`VERIFIED`)
- **Coverage (`F11`):** Across `756` cells (`18 × 3 × 14`): `32 FILLED_VERIFIED`, `28 FILLED_FROM_ARTIFACT (CPU)`, `12 UNTRACEABLE` (Reverse-VisA missing local `.meta.json`/`run_manifest.json`), `480 NEEDS_GPU_INFERENCE`, `0 NEEDS_TRAINING`, `204 NOT_APPLICABLE` (`96` image-only + `108` pixel-only). Saved `.npz` dumps were strided/capped (`589/1725` MVTec, `842/2162` VisA, `119/458` MPDD, `78/741` BTAD, `315/1304` DTD, `38/1004` KSDD2) and are absent locally.
- **Bundle Drift (`F12`):** Across 13 `.ipynb` files, there are **5 unique `_EMBEDDED_SRC_BUNDLE` snapshots** (`gpu_v1_7669b250ff44` in `mrad-baseline-gpu`, `gpu_v2_8833a8434cc4` in `mrad-reverse-visa-gpu` & `mrad-extra-datasets-groupb-gpu` [failing on KSDD2 `train/`], `gpu_v3_colab_049d55066877` in `mrad-ksdd2-colab-a100` & `KAGGLE_READY/*.ipynb`, `cpu_v2_2b1687915fb5` in `All_benchmarks_master` CPU & `KAGGLE_READY`, `cpu_v1_legacy_a052e0bc086f` in `mvtec_baseline` CPU). Also `mrad-ksdd2-colab-a100.ipynb` Cell 0 still has stale `MRAD_extra_datasets_groupB_gpu.ipynb` title, and `README_START_HERE.md:6` still says Group B & Reverse VisA are `"NOT RUN"`.
- **PRO Bottleneck (`F13`, `Historically Measured`):** Across the 12 non-reverse T4 evals (`19,017.3s` = `5.28h`), CPU PRO took `10,281.4s` (**`54.06%`** of eval wall-time; `metrics_total_time_s = 11,565.5s` = `60.8%`). Across all 15 T4 evals (`28,322.8s` = `7.87h`), CPU PRO took `14,844.0s` (**`52.41%`**). On Colab A100 (`KSDD2`), CPU PRO took `2,044.2s` out of `2,905.2s` (**`70.36%`**).

---

## 3. Forensic Audit of `docs/MRAD_Chronological_Presentation.pptx` (20 Slides) & `MRAD_presentation_full (1).pptx`

| Slide(s) | Presentation Claim | Raw Artifact / Code Reality | Audit Verdict |
|---|---|---|---|
| **1–3, 6, 8–9, 13, 17, 19–20** | Architecture, dataset counts, 220-DPI heatmaps (`0` gray fallbacks), SubspaceAD comparison, public links | Matches `run_manifest.json`, `FINAL_AUDIT_REPORT.md`, `mrad_vs_subspacead_final.csv`, `00_MRAD_Kaggle_Sessions_and_Links.docx` | **`VERIFIED MATCH`** *(with minor counts caveat below)* |
| **4** | `10.23M` dead params, `3.98M` active (`28.0%`), `2,755,584` FT (`100%`), `0` CLIP backbone grads | Matches `parameter_audit_live.json` & `PARAMETER_AUDIT.json` | **`VERIFIED MATCH`** |
| **5, 7, 14, 15** | `"within ±0.04"` / `"16/16 cells exact"` MRAD-TF parity; `"42/42 pytest"` | Paper rounds to `0.1%` (half-ULP `±0.05`) — sub-rounding exactness cannot be verified; `tests/` has **37** test functions (**42** parametrized cases including `B={1,2,3}×{bce,ce}`) | **`PARTIAL / OVERSTATEMENT`** |
| **7, 11** | Cites `MRAD_presentation_full` Epoch 3 (`86.4 PRO / 93.2 I-AUROC / 97.1 I-AP`) | Comes from **Run A** (`MRAD_presentation_full (1).pptx`), which is missing from workspace (`UNTRACEABLE`) and had test-informed epoch selection + `85.7M` CLIP text grad leak | **`UNTRACEABLE / CAVEATED`** |
| **10, 15, 16** | `"BCE 200-step cliff"` caused FT PRO collapse; KSDD2 `"Official PRO = 59.96 vs Paper 89.8"` | **2 errors:** (1) `BCE` is applied ONLY to `image_proj`, not `patch_proj` (`Focal+Dice`); (2) Slide 15's `59.96` is from `38/1004` strided `.npz` maps (`3.8%`), whereas full-set KSDD2 FT PRO is **`68.91`** (`extra_dataset_results.json`); Slide 10 extrapolates 4/15 MVTec classes to full MVTec | **`VERIFIED ERROR (F2)`** |
| **11, 12** | Attributes Reverse `VisA` TF image gap (`-1.88 / -1.17`) and MVTec CLIP gap to `k=0.5` vs `0.7` | Plausible hypothesis (`F5`), NOT yet tested by an isolated `k`-ablation on saved VisA `(y_cls, topk_mean)` | **`UNVERIFIED HYPOTHESIS`** |
| **18** | `"explicit freeze_clip_backbone() cut peak training VRAM from 9.4 GB (paper RTX 3090) down to 5.41 GB (5,410 MB) on Kaggle T4"` | **Overstated attribution:** `85.7M` fp32 text grads allocate only `~327 MiB` (`0.34 GB`), NOT `4.0 GB`. Remaining difference reflects `torch.cuda.max_memory_allocated` vs RTX 3090 `nvidia-smi` / CUDA caching allocator / PyTorch 2.11 vs 2.0 | **`VERIFIED OVERSTATEMENT`** |
