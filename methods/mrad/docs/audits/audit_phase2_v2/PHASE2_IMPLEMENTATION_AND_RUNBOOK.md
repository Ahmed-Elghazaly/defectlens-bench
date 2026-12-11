# Phase 2 Implementation Audit & GPU Execution Runbook (`MRAD v2`)

**Generated:** `2026-12-09`
**Notebook Deliverable:** [MRAD_v2_improved_gpu.ipynb](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/KAGGLE_READY_V2/MRAD_v2_improved_gpu.ipynb) (unified bundle: [mrad_v2_bundles.json](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/KAGGLE_READY_V2/mrad_v2_bundles.json))
**Scope:** Strictly the **8 industrial datasets** (`mpdd`, `sdd`, `btad`, `ksdd2`, `dtd_synthetic`, `mvtec`, `visa`, `dagm`). All `10` Phase 1 medical benchmarks remain locked as final.
**Budget Envelope:** `15.0` hours remaining Kaggle GPU + `337.21` Colab Pro units (`L4` / `A100` High-RAM); hard deadline **Thursday, Dec 10, 2026 at 4:00 PM EET**.

---

## 1. Local CPU Verification Summary (Pre-GPU Handoff)

| Check | Level | Result |
|---|---|---|
| Full `pytest` suite (`python -B -m pytest tests_v2 -v`) | **`CPU_TESTED`** | **`28 passed in 67.06s`** (`0` failed, `0` skipped) |
| End-to-End `nbclient` CPU Dry-Run (`MRAD_v2_improved_gpu.ipynb`) | **`CPU_TESTED`** | **`CPU_DRY_RUN_PASSED`** (`36.39s`, `0` errors, `gate_status=PASS`, `gate_active_heads=['mrad-ft', 'mrad-clip']`, `gate_max_feature_abs_diff=0.0`, `mrad_tf_skipped=True`, `heatmap_pack_samples=8`) |
| Rebuilt Phase 1 Notebooks + Colab Mode `nbclient` Dry-Runs | **`CPU_TESTED`** | **`3/3` `CPU_DRY_RUN_PASSED`** (`MRAD_v2_backfill_cpu` `15.54s`, `MRAD_v2_eval_all_heads_gpu` `16.71s`, `colab_mode` `16.92s`) |
| Python 3.11 AST (`feature_version=(3, 11)`), PEP 701 & Zero Bundle Drift | **`STATICALLY_CHECKED` + `CPU_TESTED`** | `0` Python 3.14-only syntax; `DRY_RUN=False` & `RUN_DIAGNOSTICS=False` shipped across all 3 notebooks; `0` drift between `src_v2/` + `configs/` and notebook bundles |
| Immutable Historical Directories (`src/`, `ref_repo_1fedf0e/`, `KAGGLE_READY/`, `audit_phase0/`, `audit_phase1/`, `thesis_outputs/`) | **`CPU_TESTED`** | `336/336` files **`100%` byte-identical** (`0` SHA-256 diffs) |
| Live GPU Execution (`Sessions 2A–2E`) | **`NOT_RUN`** | Local machine has no GPU; user executes `MRAD_v2_improved_gpu.ipynb` on Kaggle / Colab Pro |

---

## 2. Exact Session-by-Session GPU Runbook (`MRAD_v2_improved_gpu.ipynb`)

Upload [MRAD_v2_improved_gpu.ipynb](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/KAGGLE_READY_V2/MRAD_v2_improved_gpu.ipynb) (self-contained — embeds ONE unified `src_v2/` + `configs/` + `MRAD` ref bundle) to Kaggle or Colab Pro.

### Async PRO Hardware Knobs (Cell 1)
- **Kaggle T4 (`30 GB` RAM):** Keep defaults `ASYNC_WORKERS = None`, `ASYNC_INFLIGHT = None`, `ASYNC_EXECUTOR_KIND = "thread"` -> auto-resolves to **`(1, 1, "thread")`** (zero `BrokenProcessPool` OOMs).
- **Colab L4 / A100 High-RAM (`50–83 GB` RAM):** Auto-resolves to **`(2, 2, "thread")`**; you may safely scale to `ASYNC_WORKERS = 3` or `4`, `ASYNC_INFLIGHT = 3` (`"thread"`) on A100 High-RAM for faster `dagm` / `mvtec` / `visa` PRO.
- **Colab Drive Backup & Auto-Disconnect:** Set `DRIVE_BACKUP_DIR = "/content/drive/MyDrive/MRAD_v2_phase2_outputs"` and `AUTO_DISCONNECT_COLAB = True` for unattended runs (`backup_phase2_artifacts_to_dir` copies results/ckpts/banks/`heatmap_pack/` ONLY — **strictly excludes `work_data/`**!).

### Execution Order

| Session | Platform (Recommended) | `PHASE2_STAGE` & Key Knobs | Required Input Datasets | Runtime Est. (`Unverified Projection`) |
|---|---|---|---|---|
| **2A (FT)** | Kaggle T4 or Colab L4/A100 | `PHASE2_STAGE = "aux_screen_visa_ft"` | `ess1004/visa-anomaly-detection`, CLIP `ViT-L-14-336px.pt` | `~2.0–2.5h` T4 / `~0.8–1.2h` A100/L4 |
| **2A (CLIP)** | Colab L4/A100 or Kaggle T4 | `PHASE2_STAGE = "aux_screen_visa_clip"` | Same as 2A (FT) | `~2.0–2.5h` T4 / `~0.8–1.2h` A100/L4 |
| **2B** | Kaggle T4 or Colab L4/A100 | `PHASE2_STAGE = "aux_screen_mvtec_all"` | `ipythonx/mvtec-ad`, CLIP `ViT-L-14-336px.pt` | `~2.5–3.0h` T4 / `~1.0–1.5h` A100/L4 |
| **Freeze Gate** | Local CPU (`0` GPU) | Inspect `aux_screening/{visa,mvtec}/leaderboard_*.csv` & `recommended_*.yaml`; freeze winning hyperparameters into `configs/final_ft_plus.yaml` & `configs/final_clip_plus.yaml` (`status: FROZEN_FOR_TARGET_EVAL` + `.sha256`) | Output from 2A + 2B | `< 5 min` CPU |
| **2C** | Colab L4/A100 or Kaggle T4 | `PHASE2_STAGE = "final_train_full_aux"`, `FINAL_TRAIN_AUX_LIST = ["visa", "mvtec"]` | `visa`, `mvtec`, CLIP `ViT-L-14-336px.pt`, frozen YAMLs | `~3.0–3.5h` T4 / `~1.2–1.8h` A100/L4 |
| **2D** | Kaggle T4 (`<= 4h`) | `PHASE2_STAGE = "final_eval_industrial"`, `BATCH_PROFILE = "industrial_non_dagm"` (or split `industrial_small` + `industrial_medium` + `industrial_large`), `SAVE_HEATMAP_PACK = True` | Industrial datasets + Session 2C `final_ckpts/` + `banks/` + CLIP | `~3.8h` T4 (2 heads only, `MRAD-TF` skipped!) |
| **2E (`DAGM`)** | **Colab A100 High-RAM** (`ASYNC_WORKERS=4, ASYNC_INFLIGHT=3`) | `PHASE2_STAGE = "final_eval_industrial"`, `BATCH_PROFILE = "industrial_dagm"`, `SAVE_HEATMAP_PACK = True`, `AUTO_DISCONNECT_COLAB = True` | `dagm` + Session 2C `final_ckpts/visa/` + `banks/` + CLIP | `~1.5–2.5h` A100 (`~33%` faster with `MRAD-TF` skipped + `4` PRO threads!) |

> **Parameterized Colab Compute Unit Formula:** `estimated_units = estimated_hours * live_UI_burn_rate` — read the exact live burn rate per accelerator (`A100 High-RAM` / `L4` / `T4`) directly from the Colab UI Resources pane and set `COLAB_LIVE_UI_BURN_RATE_PER_HOUR` in Cell 1 before launching.
