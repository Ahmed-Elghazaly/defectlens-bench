# MRAD v2 — PHASE 1 VERIFICATION REPORT

- **Generated (UTC):** `2026-12-07T11:50:08+00:00`
- **Local Environment:** Python `3.14.3`, PyTorch `2.15.0+cpu` (`cuda_available = False` — **CPU-only local boundary**)
- **Target Compatibility (`STATICALLY_CHECKED`):** Python `3.11–3.13` (`ast.parse(..., feature_version=(3, 11))` + PEP 701 f-string check + `py_compile`) & PyTorch `2.4–2.11`

## 1. Honest Verification Status Table
| Verification Item | Status | Evidence / Scope |
|---|---|---|
| `pytest tests_v2` (`18/18`) | **`CPU_TESTED`** | Synthetic/unit tests: 18 adapters (`MATCH_PAPER` / `DIFFERS_FROM_PAPER` / `TEAM_SPLIT`), Sec. 4.3 backfill, async PRO (`process` & `thread`), continuous AUPRO analytical `10×10`, Python `3.11` AST/PEP-701 check, immutability (`336` files). |
| `nbclient` CPU Dry-Run (`DRY_RUN=True`) | **`CPU_TESTED`** | Executed `MRAD_v2_backfill_cpu.ipynb` (`9.17s`), `MRAD_v2_eval_all_heads_gpu.ipynb` Kaggle mode (`11.36s`, Gate `PASS`), and Colab mode simulation (`13.21s`), all `0` errors. |
| Shipped Notebook Defaults (`DRY_RUN=False`, `RUN_DIAGNOSTICS=False`) | **`STATICALLY_CHECKED`** | AST literal-eval assertions + `nbformat.validate` + SHA-256 bundle sync passed. |
| Immutability (`src/`, `ref_repo_1fedf0e/`, `KAGGLE_READY/`, `thesis_outputs/`, `audit_phase0/`, `audit_phase1/`) | **`VERIFIED`** | `0` SHA-256 diffs across `336` files; `ref_repo_1fedf0e` `HEAD = 1fedf0e613343bdfa525889c800454c41b0394f7` clean. |
| Real ViT-L/14@336px Checkpoints & On-GPU 8-Image Gate + 18-Dataset Inference | **`NOT_RUN`** | Requires Kaggle GPU (`29.0h` quota) or Colab Pro (`391.16` units); never marked `PASS` locally. |

## 2. Numerical Equivalence & Analytical Measurements (`CPU_TESTED`)
- `cal_pro_official_prelabeled_exact` vs reference `cal_pro_score`: `max_abs_diff = 0.000e+00` (threshold `< 1e-12`)
- `BoundedAsyncCategoryEvaluator` (`process`) vs sequential Official PRO: `abs_diff = 0.000e+00`
- `BoundedAsyncCategoryEvaluator` (`process`) vs sequential Continuous `AUPRO@30%`: `abs_diff = 0.000e+00`
- Continuous `AUPRO@30%` & `@5%` analytical `10×10` errors: `1.421e-14` and `1.421e-14` (threshold `< 1e-9`)

## 3. Ready Batch Profiles & Unverified Runtime/Unit Projections
- **`small`** (`9` datasets, `3,288` images): `headct, endo, brainmri, sdd, isic, cvc_colondb, mpdd, cvc_clinicdb, tn3k` — est. `~0.59 h` Kaggle T4 / `~0.17 h` Colab A100 (`Unverified Projection`)
- **`medium`** (`5` datasets, `5,542` images): `btad, kvasir, ksdd2, dtd_synthetic, liver_ct` — est. `~1.00 h` Kaggle T4 / `~0.29 h` Colab A100 (`Unverified Projection`)
- **`large`** (`4` datasets, `10,887` images): `mvtec, visa, br35h, dagm` — est. `~1.95 h` Kaggle T4 / `~0.57 h` Colab A100 (`Unverified Projection`)
- **Colab Compute Unit Formula:** `estimated_units = estimated_hours * live_UI_burn_rate` (available: `391.16` units; user reads live rate from Colab UI before running).
