# GPU COST, SESSION CHUNKING & RISK ESTIMATE (`MRAD v2`)

---

## USER GPU BUDGET GATE (FILL BEFORE PHASE 1 APPROVAL)
- **Kaggle Weekly GPU Quota:** `____ h` *(typical free tier ~30 h/week)*
- **Colab Compute Units:** `____ units`
- **Per-Session Cap:** `____ h` *(Kaggle interactive/commit max 9–12 h)*
- **Phase 0 GPU Used:** **`0.00 h`** *(local environment verified CPU-only: `torch 2.15.0+cpu`, `cuda_available = False`)*

---

## 1. Historical Compute Baseline (`Historically Measured`)

All figures below come directly from saved execution artifacts (`run_manifest.json`, `extra_dataset_results.json`, `history.json`, and notebook outputs) at `518×518` input resolution, `ViT-L/14@336px`, `batch_size = 8` (train) / `batch_size = 1` (eval):

| Run / Notebook | Hardware | Task & Dataset (Samples) | Train Time | Eval Inf Time | Eval CPU PRO Time | Total Wall Time | Evidence Level |
|---|---|---|---:|---:|---:|---:|---|
| `mrad-baseline-gpu` | Kaggle T4 | VisA bank + FT (1 ep) + CLIP (5 ep) + MVTec eval (1,725 × 3) | `1,297.2s` (FT) + `7,950.3s` (CLIP) = `2.57h` | `3,126.3s` (`0.87h`) | `4,161.7s` (`1.16h`, `53.5%` of eval) | **`5h 14m 40s`** | `Historically Measured` |
| `mrad-reverse-visa-gpu` | Kaggle T4 | MVTec bank + FT (1 ep) + CLIP (5 ep) + VisA eval (2,162 × 3) | `1,083.1s` (FT) + `6,638.9s` (CLIP) = `2.15h` | `4,116.1s` (`1.14h`) | `4,562.6s` (`1.27h`, `49.0%` of eval) | **`5h 11m 47s`** | `Historically Measured` |
| `mrad-extra-datasets-groupb-gpu` | Kaggle T4 | MPDD (458) + BTAD (741) + DTD (1,304) × 3 (`0` train) | `0s` | `4,325.6s` (`1.20h`) | `5,117.3s` (`1.42h`, `54.7%` of eval) | **`3h 25m 08s`** | `Historically Measured` |
| `mrad-ksdd2-colab-a100` | Colab A100-40GB | KSDD2 (1,004 × 3, `0` train) | `0s` | `484.9s` (`0.13h`) | `2,044.2s` (`0.57h`, **`70.4%`** of eval) | **`~49m`** (`2,905s` eval) | `Historically Measured` |
| `mrad-analysis-visuals-cpu` | Kaggle CPU | Diagnostics, 71 PNGs, tables, ZIP (`0` GPU) | — | — | — | **`21m 51s` (CPU)** | `Historically Measured` |

**Measured Forward Latencies (`bs=1, 518×518`):**
- **Kaggle T4:** `517.3–606.0 ms/img` (`~0.55 s/img` per model; `~1.65 s/img` across 3 sequential heads).
- **Colab A100:** `156.0–167.0 ms/img` (`~0.16 s/img` per model).
- **Sequential CPU PRO Overhead:** `~0.79–0.85 s/img` per model on Kaggle/Colab (`200×` redundant `skimage.measure.label` calls per category).

---

## 2. Phase 1 & Phase 2 Compute Estimates (Separating `Analytically Estimated` vs. `Unverified Projection`)

### Phase 1 — Baseline Evaluation Expansion (`16,862` Total Test Images Across 18 Datasets; `0` Retraining)
*Assumptions for `Analytically Estimated` sequential baseline:* scales linearly from measured T4 `0.55 s/img` forward + `0.80 s/img` sequential PRO per pixel-evaluated head (`3×` heads), and `0.55 s/img` forward only for image-only datasets (`Br35H, HeadCT, BrainMRI, Liver CT`).
*Assumptions for `Unverified Projection` optimized `src_v2` pipeline:* assumes (1) compatibility-gated single shared CLIP backbone pass (`1×` `ViT-L/14` encode instead of `3×`), (2) precomputing `ndimage.label` regions once per category instead of 200×, and (3) overlapping CPU PRO in bounded background workers. **Must remain tagged `Unverified Projection` until `Newly Measured` in an approved GPU benchmark.**

| Dataset Group | Datasets (Test Images) | Sequential Baseline T4 (`Analytically Estimated`) | Shared+Async T4 (`Unverified Projection`) | Shared+Async A100 (`Unverified Projection`) |
|---|---|---:|---:|---:|
| **Already-Run 6 Industrial (Full 14-Metric Re-eval)** | MVTec (1,725), VisA (2,162), MPDD (458), BTAD (741), DTD (1,304), KSDD2 (1,004) = **7,394** | `~8.32 h` | `~1.1–1.4 h` | `~0.35–0.50 h` |
| **Missing 2 Official Industrial** | SDD (255), DAGM (4,000) = **4,255** | `~4.79 h` | `~0.65–0.85 h` | `~0.20–0.30 h` |
| **4 Image-Only Medical** | Br35H (3,000), HeadCT (200), BrainMRI (253), Liver CT (1,493) = **4,946** | `~2.27 h` | `~0.75–0.90 h` | `~0.22–0.30 h` |
| **6 Pixel-Only Medical (incl. Exploratory TN3K)** | ISIC (379), ColonDB (380), ClinicDB (612), Kvasir (1,000), Endo (200), TN3K (614) = **3,185** | `~3.58 h` | `~0.50–0.65 h` | `~0.16–0.25 h` |
| **Phase 1 Exploratory Probes (`F3` Ep 2–6 on MVTec + `F5` CPU)** | MVTec CLIP ep 2–5 (`4 × 1,725` + `F5` on CPU if scores exist) | `~1.80 h` | `~0.45–0.60 h` | `~0.15–0.20 h` |
| **TOTAL PHASE 1** | **19,780 img-evals (incl. probes)** | **`~20.76 h` (`Analytically Estimated`)** | **`~3.45–4.40 h` (`Unverified Projection`)** | **`~1.08–1.55 h` (`Unverified Projection`)** |

### Phase 2 — Controlled Ablations & `MRAD+` (`Analytically Estimated` / `Unverified Projection`)
- **Stage 1 FT Training (1 epoch, VisA `271` steps or MVTec `216` steps):** `~0.36 h` (`21.6 min`) on T4 (`Historically Measured` `1,297s` VisA / `1,083s` MVTec).
- **Stage 2 CLIP Training (5 epochs):** `~1.85 h` on T4 (`Historically Measured` `6,653s` VisA CLIP stage); `~0.6–0.8 h` on A100 (`Analytically Estimated`).
- **Aux Family-Holdout Grid (e.g., 6–8 cheap FT one-factor ablations on VisA-holdout `8` non-PCB classes + validation eval):** `~3.0–4.5 h` T4 (`Analytically Estimated`), or `~1.0–1.5 h` A100 (`Unverified Projection`).
- **Final Pre-Registered `FT+` + `CLIP+` Train (1× VisA, 1× MVTec) + Single Target Pass:** `~5.5–7.5 h` T4 (`Unverified Projection`) or `~1.8–2.5 h` A100 (`Unverified Projection`).
- **Optional 3-Seed Study (`111, 222, 333`):** `2×` additional FT+CLIP training (`~4.4 h` T4 for VisA-aux alone; requires explicit budget sign-off).

---

## 3. Kaggle Session Chunking Plan (Safe `< 9h` Sessions, `< 20 GB` `/kaggle/working`)

1. **Session 0 (CPU, `0 h` GPU):** Attach Kaggle `MRAD-Baseline-GPU`, `MRAD-Extra-Datasets-GroupB-GPU`, `MRAD-Reverse-VisA-GPU`, and `mrad-ksdd2-results` -> run `MRAD_v2_backfill_cpu.ipynb` to verify `scores.json` & reverse `.meta.json` and backfill up to 72 image-level extra cells at zero GPU cost.
2. **Session 1A (GPU T4 or A100, est. `~1.8–2.5 h` T4 `Unverified Projection`):** `MRAD_v2_eval_all_heads_gpu.ipynb` — Group 1 (`VisA-aux` checkpoints -> `MVTec`, `MPDD`, `BTAD`, `DTD-Synthetic`, `KSDD2`, `SDD`, `DAGM`), atomic save after each dataset, no full-dataset `.npz` storage (compute all 14 metrics in RAM per category and free).
3. **Session 1B (GPU T4 or A100, est. `~1.7–2.2 h` T4 `Unverified Projection`):** `MRAD_v2_eval_all_heads_gpu.ipynb` — Group 2 (`VisA-aux` -> 8 Medical + `Liver CT` + `TN3K`, plus `MVTec-aux` -> `VisA` + `F3` epoch 2–5 MVTec probe).
4. **Session 2A / 2B (Phase 2, after Phase 1 review):** `MRAD_v2_improved_gpu.ipynb` split into (2A) Aux-Holdout FT/CLIP Ablations + Config Pre-registration, and (2B) Final `FT+`/`CLIP+` Train & Single-Pass Target Eval.

---

## 4. Technical & Reproducibility Risk Register

| Risk | Severity | Impact | Mitigation in Phase 1–3 |
|---|---|---|---|
| **Unconfirmed Kaggle Slugs (`SDD`, `DAGM`, Medical ×9, `Liver CT`, `TN3K`)** | **HIGH** | Missing datasets or wrong dataset versions (e.g., `DAGM` `2,000/2,000` vs `7,000/1,050`; `CVC300` vs `ClinicDB 612`) | Confirm exact Kaggle inputs/slugs with user before Phase 1 GPU run; enforce Table 3 count assertions + `SKIPPED_DATASETS.csv`. |
| **Missing Local `scores.json` & Reverse-VisA `.meta.json`** | **HIGH** | Cannot backfill 72 image cells or verify Reverse VisA checkpoints locally | Attach original Kaggle session outputs in Phase 1 CPU session (0 GPU) or re-run in Session 1A/1B. |
| **Shared-Backbone Subtle Mismatch** | **MEDIUM** | Invalidates `TF/FT/CLIP` parity if any transform/normalization/DPAM hook differs | Mandatory runtime Compatibility Gate (`max_abs_diff < 1e-6`) on canary batch before enabling shared encoding. |
| **RAM OOM on High-Count Categories (e.g. `DAGM` 4,000 imgs, `Br35H` 3,000 imgs)** | **MEDIUM** | Storing `4,000 × 518 × 518 × float32` maps (`~4.3 GB`) in RAM + async queue could OOM Kaggle 13–30 GB CPU RAM | Process and evaluate **one category at a time** (largest single category `DAGM` is 400 test images = `~430 MB` float32), `gc.collect()` + bounded async queue `maxsize=2`. |
| **Non-Deterministic CUDA Kernels (`F4`)** | **MEDIUM** | `F.interpolate` bilinear backward lacks deterministic guarantee without `use_deterministic_algorithms` | Log `cudnn` flags + `use_deterministic_algorithms` explicitly; run multi-seed (`111,222,333`) before drawing causal claims on small deltas. |
