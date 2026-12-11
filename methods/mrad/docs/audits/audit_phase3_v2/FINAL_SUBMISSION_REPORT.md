# MRAD v2 Final Submission Audit & Phase 3 Master Export Report

**Generated:** 2026-12-10 (~1:20 PM EET — 2h 40m ahead of the 4:00 PM EET deadline)
**Scope:** MRAD-only (`MRAD-TF`, `MRAD-FT`, `MRAD-CLIP` Phase 1 18/18 baseline + `MRAD-FT+` & `MRAD-CLIP+` Phase 2 8/8 industrial improvements + 0-GPU Phase 3 thesis export)
**Overall Status:** **100% PASS — SUBMISSION READY**

---

## 1. Wave 2 Completeness & Integrity Audit Checklist

Source: `audit_phase2_v2/WAVE2_INTEGRITY_AUDIT.json` (`errors = []`, `warnings = []`, `audit_overall_status = "PASS"`).

| Audit Gate | Expected | Verified Observed | Status |
|---|---|---|---|
| Industrial Datasets (`2D_non_dagm` + `2E_dagm`) | 8/8 (`mvtec`, `visa`, `btad`, `mpdd`, `dtd_synthetic`, `ksdd2`, `sdd`, `dagm`), 0 duplicates, 0 `budget_stopped` | 8/8 complete (`7` in `2D_non_dagm` L4 `2.521 h`; `1` in `2E_dagm` A100 `1.5182 h`), 0 duplicates, `budget_stopped = []`, 0 NaN/Inf | **PASS** |
| Active Heads & Config Provenance | Both `mrad-ft` (`FT+`) & `mrad-clip` (`CLIP+`) per dataset; `use_hflip_tta = True`, `k = 0.5`; `MRAD-TF` skipped | 8/8 datasets have both heads; all `checkpoint_sha256` match `2C_train` `s111`; `mrad_tf_skipped = True` | **PASS** |
| Session `2C_train` Banks & Checkpoints | 2 full official banks (`visa`, `mvtec`) + 8 checkpoints (`3` seeds `FT+` + `1` seed `CLIP+` per aux) matching frozen YAMLs | 2/2 banks (`VisA: 2162/3093`, `MVTec: 1725/2976`) + 8/8 checkpoints `VERIFIED` (exact SHA-256 match); frozen `final_ft_plus.yaml` (`3f9cdfb5...`) & `final_clip_plus.yaml` (`e2991a28...`) verified | **PASS** |
| Shared-Backbone Equivalence Gates (`2D` & `2E`) | `status == "PASS"`, `max_feature_abs_diff == 0.0`, `failures == []` in BOTH sessions | `2D_non_dagm` (L4): `PASS`, `0.0` abs diff (`FT+`, `CLIP+`, PRO canary `0.0`); `2E_dagm` (A100): `PASS`, `0.0` abs diff (`FT+`, `CLIP+`, PRO canary `0.0`) | **PASS** |
| True-RGB Heatmap Packs (`heatmap_pack/`) | 8/8 datasets, `<= 24` samples/dataset, `true_rgb_guaranteed = True`, 0 corrupt `.npz` | 8/8 `VERIFIED`, **156** true-RGB `.npz` samples (`47.1 MB` total), `bad_npz_count = 0` | **PASS** |
| Immutability Lock (Phase 1 + Historical) | `outputs/paper_exact_lr5e-4_bce_seed111/` (18/18) + raw `sessions/` + 336 pre-Phase-1 files untouched | 18/18 Phase 1 datasets intact; raw `sessions/` untouched; `test_immutable_workspace_byte_identical` **PASSED** (0 SHA-256 diffs; `ref_repo_1fedf0e` clean at `1fedf0e`) | **PASS** |
| Local CPU Verification Gate (`pytest` + `nbclient`) | Python 3.11 AST + 0 bundle drift (4 notebooks) + unit tests + `nbclient` dry-runs | **`35/35 pytest PASSED`** (`68.34s`); **`5/5 nbclient` dry-runs PASSED** (all 4 shipped notebooks + Colab mode, `DRY_RUN=False`, `RUN_DIAGNOSTICS=False`) | **PASS** |

---

## 2. Phase 1 vs. Phase 2 Industrial Results (`8/8` Datasets)

Source: `outputs/phase3_master_export/tables/mrad_paper_vs_old_vs_improved.csv`.
Frozen Phase 2 configuration: `PAPER_EXACT` training (`LR=5e-4`, BCE, `k=0.5`, `CosineAnnealingLR` ON for `FT+`, OFF for `CLIP+`) + **Horizontal-Flip Test-Time Augmentation (`use_hflip_tta: true`, `2.0x` inference cost, `0` extra parameters)**.
`*` = `SDD` and `DAGM` use non-paper splits (`team split, not paper-comparable`) and are kept strictly separate from the 6-dataset `MATCH_PAPER` macro mean.

### A. `MRAD-FT` (Phase 1 Baseline) vs. `MRAD-FT+` (Phase 2 H-Flip TTA)

| Dataset | Split | I-AUROC (P1 → P2, Δ) | I-AP (P1 → P2, Δ) | I-F1 (P1 → P2, Δ) | P-AUROC (P1 → P2, Δ) | P-AP (P1 → P2, Δ) | P-F1 (P1 → P2, Δ) | PRO@30 (P1 → P2, Δ) | AUPRO@30 (P1 → P2, Δ) | AUPRO@5 (P1 → P2, Δ) | F2 Cov % (P1 → P2) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MVTec-AD | Match | 92.42 → **92.75** (`+0.33`) | 96.69 → **96.80** (`+0.11`) | 93.09 → **93.23** (`+0.15`) | 92.47 → **92.53** (`+0.05`) | 44.36 → **44.84** (`+0.48`) | 45.32 → **45.81** (`+0.49`) | 73.42 → **75.50** (`+2.08`) | 87.14 → **87.51** (`+0.37`) | 65.77 → **66.85** (`+1.08`) | 41.38 → 42.91 |
| VisA | Match | 82.17 → **82.55** (`+0.38`) | 85.17 → **85.79** (`+0.61`) | 80.86 → **81.32** (`+0.45`) | 95.88 → **96.05** (`+0.17`) | 24.81 → **25.30** (`+0.49`) | 31.18 → **31.63** (`+0.46`) | 85.59 → **86.53** (`+0.94`) | 89.22 → **89.79** (`+0.57`) | 63.61 → **64.48** (`+0.87`) | 71.19 → 73.63 |
| BTAD | Match | 92.66 → **93.49** (`+0.83`) | 96.17 → **96.54** (`+0.37`) | 91.67 → 90.92 (`-0.74`) | 95.89 → **96.40** (`+0.51`) | 50.05 → **50.97** (`+0.91`) | 52.37 → **52.76** (`+0.38`) | 55.59 → **57.00** (`+1.41`) | 77.88 → **79.04** (`+1.16`) | 54.03 → **55.73** (`+1.69`) | 34.58 → 36.49 |
| MPDD | Match | 80.43 → **80.65** (`+0.23`) | 82.93 → 82.68 (`-0.25`) | 81.83 → **82.26** (`+0.43`) | 97.81 → **97.92** (`+0.11`) | 32.80 → **33.67** (`+0.87`) | 35.45 → **36.70** (`+1.24`) | 63.02 → **66.59** (`+3.57`) | 92.08 → **92.37** (`+0.29`) | 66.81 → **68.13** (`+1.32`) | 17.17 → 18.41 |
| DTD-Synthetic | Match | 94.53 → **94.90** (`+0.36`) | 97.67 → **97.92** (`+0.25`) | 93.44 → **93.79** (`+0.35`) | 97.93 → **98.05** (`+0.11`) | 61.86 → **63.30** (`+1.44`) | 59.82 → **60.79** (`+0.97`) | 70.65 → **72.77** (`+2.12`) | 92.81 → **93.27** (`+0.45`) | 80.35 → **80.87** (`+0.53`) | 11.96 → 13.54 |
| KSDD2 | Match | 92.99 → 92.27 (`-0.73`) | 86.22 → 85.76 (`-0.46`) | 86.00 → **86.57** (`+0.57`) | 99.18 → **99.30** (`+0.12`) | 62.50 → 62.30 (`-0.21`) | 59.58 → 59.00 (`-0.58`) | 68.81 → **68.93** (`+0.12`) | 96.68 → **96.87** (`+0.19`) | 90.11 → **90.56** (`+0.45`) | 1.68 → 1.74 |
| **MEAN (6 Match)** | **Match** | **89.20 → 89.43 (`+0.23`)** | **90.81 → 90.91 (`+0.11`)** | **87.82 → 88.02 (`+0.20`)** | **96.53 → 96.71 (`+0.18`)** | **46.06 → 46.73 (`+0.67`)** | **47.29 → 47.78 (`+0.49`)** | **69.51 → 71.22 (`+1.70`)** | **89.30 → 89.81 (`+0.51`)** | **70.11 → 71.10 (`+0.99`)** | **29.66 → 31.12 (`+1.46`)** |
| SDD* | Team Split | 95.72 → **96.28** (`+0.56`) | 76.53 → **76.86** (`+0.34`) | 76.92 → **77.67** (`+0.75`) | 96.85 → **97.18** (`+0.33`) | 17.65 → **18.14** (`+0.48`) | 29.83 → 29.35 (`-0.48`) | 48.27 → **49.92** (`+1.65`) | 73.03 → **75.28** (`+2.26`) | 56.22 → **56.39** (`+0.16`) | 8.21 → 9.37 |
| DAGM* | Team Split | 98.09 → **98.48** (`+0.39`) | 94.11 → **95.23** (`+1.12`) | 91.76 → **93.05** (`+1.28`) | 97.71 → **98.03** (`+0.31`) | 53.67 → **55.89** (`+2.22`) | 54.40 → **56.07** (`+1.67`) | 57.25 → **60.60** (`+3.35`) | 94.78 → **95.41** (`+0.63`) | 83.76 → **85.15** (`+1.39`) | 2.20 → 2.36 |
| **MEAN (All 8)** | **Extended** | **91.13 → 91.42 (`+0.29`)** | **89.44 → 89.70 (`+0.26`)** | **86.95 → 87.35 (`+0.40`)** | **96.72 → 96.93 (`+0.21`)** | **43.46 → 44.30 (`+0.84`)** | **46.00 → 46.51 (`+0.52`)** | **65.33 → 67.23 (`+1.90`)** | **87.95 → 88.69 (`+0.74`)** | **70.08 → 71.02 (`+0.94`)** | **23.55 → 24.81 (`+1.26`)** |

### B. `MRAD-CLIP` (Phase 1 Baseline) vs. `MRAD-CLIP+` (Phase 2 H-Flip TTA)

| Dataset | Split | I-AUROC (P1 → P2, Δ) | I-AP (P1 → P2, Δ) | I-F1 (P1 → P2, Δ) | P-AUROC (P1 → P2, Δ) | P-AP (P1 → P2, Δ) | P-F1 (P1 → P2, Δ) | PRO@30 (P1 → P2, Δ) | AUPRO@30 (P1 → P2, Δ) | AUPRO@5 (P1 → P2, Δ) | F2 Cov % (P1 → P2) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MVTec-AD | Match | 92.33 → **93.50** (`+1.17`) | 96.57 → **97.12** (`+0.55`) | 92.85 → **93.74** (`+0.89`) | 92.04 → **92.79** (`+0.75`) | 42.79 → **44.33** (`+1.54`) | 44.82 → **46.38** (`+1.56`) | 84.30 → **86.44** (`+2.14`) | 86.82 → **88.01** (`+1.19`) | 64.60 → **66.55** (`+1.95`) | 76.47 → 82.20 |
| VisA | Match | 84.85 → **85.07** (`+0.23`) | 86.92 → **87.43** (`+0.51`) | 82.61 → **82.99** (`+0.38`) | 95.57 → 95.54 (`-0.03`) | 25.31 → **25.70** (`+0.39`) | 32.05 → **32.53** (`+0.47`) | 87.69 → **88.21** (`+0.52`) | 88.94 → **89.25** (`+0.31`) | 65.62 → **66.02** (`+0.40`) | 84.94 → 85.35 |
| BTAD | Match | 92.22 → **93.56** (`+1.34`) | 94.65 → **95.71** (`+1.06`) | 89.46 → **90.39** (`+0.93`) | 95.11 → **95.67** (`+0.56`) | 41.69 → **43.82** (`+2.13`) | 45.69 → **47.56** (`+1.87`) | 71.24 → **73.49** (`+2.25`) | 74.12 → **75.55** (`+1.43`) | 47.38 → **49.21** (`+1.82`) | 85.75 → 89.51 |
| MPDD | Match | 79.89 → **80.95** (`+1.06`) | 81.41 → **82.65** (`+1.23`) | 81.00 → **83.48** (`+2.48`) | 97.55 → **97.84** (`+0.29`) | 32.28 → **35.07** (`+2.79`) | 36.35 → **39.88** (`+3.52`) | 89.76 → **90.34** (`+0.58`) | 90.88 → **91.73** (`+0.85`) | 64.38 → **65.87** (`+1.48`) | 91.15 → 86.17 |
| DTD-Synthetic | Match | 95.80 → **96.43** (`+0.63`) | 98.26 → **98.54** (`+0.28`) | 94.80 → **95.34** (`+0.54`) | 98.41 → **98.63** (`+0.22`) | 64.78 → **65.91** (`+1.13`) | 62.83 → **63.67** (`+0.85`) | 89.38 → **90.46** (`+1.09`) | 93.80 → **94.52** (`+0.72`) | 82.78 → **83.87** (`+1.08`) | 58.33 → 52.35 |
| KSDD2 | Match | 92.24 → **92.54** (`+0.30`) | 85.54 → **86.24** (`+0.71`) | 84.69 → **86.29** (`+1.60`) | 97.91 → **98.01** (`+0.10`) | 61.31 → **62.88** (`+1.57`) | 61.84 → **62.76** (`+0.92`) | 92.97 → **94.21** (`+1.23`) | 95.67 → **96.27** (`+0.60`) | 88.04 → **89.71** (`+1.67`) | 50.78 → 53.68 |
| **MEAN (6 Match)** | **Match** | **89.55 → 90.34 (`+0.79`)** | **90.56 → 91.28 (`+0.72`)** | **87.57 → 88.71 (`+1.14`)** | **96.10 → 96.41 (`+0.31`)** | **44.70 → 46.29 (`+1.59`)** | **47.26 → 48.80 (`+1.53`)** | **85.89 → 87.19 (`+1.30`)** | **88.37 → 89.22 (`+0.85`)** | **68.80 → 70.20 (`+1.40`)** | **74.57 → 74.88 (`+0.31`)** |
| SDD* | Team Split | 92.06 → **92.35** (`+0.29`) | 67.47 → 61.98 (`-5.50`) | 63.27 → 62.12 (`-1.14`) | 94.48 → **94.85** (`+0.36`) | 10.07 → **10.07** (`+0.00`) | 20.32 → **20.56** (`+0.24`) | 64.63 → **67.95** (`+3.32`) | 68.35 → **70.25** (`+1.89`) | 49.98 → 48.21 (`-1.77`) | 60.44 → 80.69 |
| DAGM* | Team Split | 98.47 → **98.82** (`+0.35`) | 94.69 → **95.79** (`+1.10`) | 91.58 → **93.04** (`+1.46`) | 96.73 → **97.21** (`+0.48`) | 52.47 → **56.59** (`+4.12`) | 54.88 → **58.05** (`+3.18`) | 90.97 → **92.81** (`+1.84`) | 93.71 → **94.63** (`+0.92`) | 81.83 → **84.08** (`+2.26`) | 63.15 → 69.83 |
| **MEAN (All 8)** | **Extended** | **90.98 → 91.65 (`+0.67`)** | **88.19 → 88.18 (`-0.01`)** | **85.03 → 85.92 (`+0.89`)** | **95.97 → 96.32 (`+0.34`)** | **41.34 → 43.05 (`+1.71`)** | **44.85 → 46.42 (`+1.58`)** | **83.87 → 85.49 (`+1.62`)** | **86.54 → 87.53 (`+0.99`)** | **68.08 → 69.19 (`+1.11`)** | **71.38 → 74.97 (`+3.60`)** |

---

## 3. Exact Inventory of Phase 3 Deliverables

All Phase 3 deliverables live under `outputs/phase3_master_export/` and are bundled cleanly inside **`outputs/phase3_master_export/MRAD_V2_THESIS_DELIVERABLES.zip`**:
- **Submission ZIP:** `outputs/phase3_master_export/MRAD_V2_THESIS_DELIVERABLES.zip` (`35.26 MB`, `36,974,275` bytes, `77` entries, SHA-256: `fa83151fd59166236b940c3afc0127faa1cd8b6190c2a9b7ecc150c33a7c84d0`). Excludes raw datasets and large `.pth`/`.pt` weights.
- **Executed Phase 3 Notebook:** `outputs/phase3_master_export/MRAD_v2_master_export_cpu_executed.ipynb` (`191,597` bytes, `52.40s` CPU runtime, SHA-256: `91f6c59858cc178790d413de1f13f6dd2a5cb378fc131f886d6d6f88e33e3a0f`).
- **Unified Tables (`13` files in `outputs/phase3_master_export/tables/`):**
  - `mrad_expanded_team_table.{csv,xlsx,md,tex}` (Phase 1 full `18/18` baseline, `14` metrics)
  - `mrad_paper_vs_old_vs_improved.{csv,xlsx,md,tex}` (Phase 2 `8/8` industrial comparison + `6`-match & `8`-extended means)
  - `mrad_wave1_screening_ablations.{csv,xlsx,md,tex}` (Wave 1 `50/50` screening ledger)
  - `MRAD_V2_MASTER_THESIS_TABLES.xlsx` (`51,629` bytes, 5 styled sheets, SHA-256: `57429274ab269fe974c2335d5534022c9b62755fafb6568e629b6614d0c083ac`)
- **Publication 220-DPI Figures (`5` files in `outputs/phase3_master_export/figures/`):**
  - `fig01_industrial_phase1_vs_phase2_bars.png` (SHA-256: `9c571440...`)
  - `fig02_phase2_delta_heatmap.png` (SHA-256: `d8994638...`)
  - `fig03_f2_f4_causal_pro_vs_aupro.png` (SHA-256: `c64777d9...`)
  - `fig04_wave1_ablation_leaderboard.png` (SHA-256: `2ef62f2f...`)
  - `fig05_full_18_benchmark_overview.png` (SHA-256: `8a01b2bd...`)
- **220-DPI True-RGB Anomaly Heatmaps (`9` PNGs + `HEATMAP_INDEX.json` in `outputs/phase3_master_export/heatmaps/`):**
  - `hero_8_industrial_datasets_220dpi.png` (`5.39 MB`, SHA-256: `23cfeff3...`)
  - `grid_{mvtec,visa,btad,mpdd,dtd_synthetic,ksdd2,sdd,dagm}_220dpi.png` (all `true_rgb = True`, `zero_gray_fallbacks = True`)
- **Provenance & Inventory:** `RESULTS_PROVENANCE.csv` (`671,457` bytes, `784` rows = `640` Phase 1 + `144` Phase 2 Wave 2), `CHECKPOINT_AND_OUTPUT_INVENTORY.json`, `ENVIRONMENT_LOCK.json`, `REPRODUCTION_COMMANDS.md`, plus `metadata/` audit bundle.
