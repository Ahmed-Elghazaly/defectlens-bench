All_benchmarks_master# MRAD Master Benchmark Audit Report (`All_benchmarks_master`)

- **Audit Target:** `thesis_outputs/All_benchmarks_master/` (read-only audit; zero verified result files modified or deleted)
- **Experiment Namespace (`EXP_TAG`):** `paper_exact_lr5e-4_bce_seed111` (pinned upstream commit `1fedf0e613343bdfa525889c800454c41b0394f7`)
- **Benchmarks Covered:** 6 Industrial ZSAD Datasets (`MVTec AD`, `VisA`, `MPDD`, `BTAD`, `DTD-Synthetic`, `KSDD2`) × 3 Models (`MRAD-TF`, `MRAD-FT`, `MRAD-CLIP`) = **18 evaluations**

---

## Executive Verdict Summary

| # | Audit Area | Verdict | Key Finding |
|---|---|---|---|
| 1 | Executed Notebooks (`executed_notebooks/`) | **WARN** *(Resolved)* | 5/5 valid JSON/nbformat; 4/5 have 0 errors; `mrad-extra-datasets-groupb-gpu.ipynb` preserves the pre-fix KSDD2 `train/` error in Cell 27 (resolved & completed cleanly in `mrad-ksdd2-colab-a100.ipynb`). |
| 2 | Tables, Audits, PRO Diagnostics & LaTeX (`results/`) | **PASS** | 6/6 dataset audits PASS; 18/18 Master Table 1 rows complete (`0` NaN/null); efficiency table populated; 30/78 PRO cliff rows quantified; 0 evaluated datasets in skipped ledger; 13/13 `.tex` tables syntax-clean. |
| 3 | Programmatic Visuals & RGB Heatmaps (`results/{figures,hardest,heatmaps}/`) | **PASS** | 71/71 PNGs valid, 0 corrupted, all 71 at `220×220` DPI (0 `< 200` DPI); 42 heatmaps verified with **0** solid-gray `127` fallbacks. |
| 4 | Checkpoints Metadata & Manifest Parity (`checkpoints_metadata/` & `run_manifest.json`) | **PASS** *(1 Info WARN)* | All required files present; exact 3-way SHA-256 match for both `mrad-ft_visa` and `mrad-clip_visa`; `efficiency_table4_style.csv` matches `history.json` (`run_manifest.json` predated scalar timing/VRAM fields). |
| 5 | GitHub Push Readiness (Workspace Scan, Read-Only) | **WARN** | 0 files > 95 MB (max `5.82 MB`), 0 `.zip` files; **missing root `.gitignore`**, 8 `__pycache__/` dirs (42 `.pyc` files), and nested `ref_repo_1fedf0e/.git` need attention before `git init`/`git push`. |
| 6 | SubspaceAD Comparison Template (`mrad_vs_subspacead_template.csv`) | **PASS** | 12 columns × 18 MRAD rows cleanly populated and ready for SubspaceAD metrics. |

---

## 1. Executed Notebooks Check (`executed_notebooks/`) — **WARN** *(1 Resolved Legacy Error)*

| Notebook | Valid JSON / nbformat | Total Cells | Code Cells w/ Output | Error Outputs | Traceback Streams | Status |
|---|---:|---:|---:|---:|---:|---|
| `mrad-baseline-gpu.ipynb` | Yes | 28 | 13 / 13 | 0 | 0 | **PASS** |
| `mrad-reverse-visa-gpu.ipynb` | Yes | 30 | 14 / 14 | 0 | 0 | **PASS** |
| `mrad-extra-datasets-groupb-gpu.ipynb` | Yes | 30 | 13 / 14 | 1 | 0 | **WARN (Resolved)** |
| `mrad-ksdd2-colab-a100.ipynb` | Yes | 32 | 16 / 16 | 0 | 0 | **PASS** |
| `mrad-analysis-visuals-cpu.ipynb` | Yes | 21 | 10 / 10 | 0 | 0 | **PASS** |

- **Detail on `mrad-extra-datasets-groupb-gpu.ipynb` Cell 27:**
  - `ValueError: [ksdd2/train] Image/mask count mismatch: 2333 images vs 2331 masks.`
  - This Kaggle Version #2 notebook completed **MPDD**, **BTAD**, and **DTD-Synthetic** cleanly before halting on two stray duplicate files (`10301 (copy).png`, `10301_GT (copy).png`) inside KSDD2's unused `train/` folder.
  - The issue was fixed in `KSDD2Adapter` (logging unused `train/` unpaired files under `exclusions` while keeping `test/` 100% strict) and KSDD2 was executed cleanly with zero errors in `mrad-ksdd2-colab-a100.ipynb`.

---

## 2. Tables & Metrics Integrity (`results/` & `results/tables/`) — **PASS**

### 2A. Dataset Audits (`results/dataset_audit_<ds>.json`) — **PASS (6/6)**

| Dataset | Status | Categories | Test Normal | Test Anomalous | Test Total | Errors | Exclusions | Warnings / Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `mvtec` | PASS | 15 | 467 | 1,258 | 1,725 | 0 | 0 | None |
| `visa` | PASS | 12 | 962 | 1,200 | 2,162 | 0 | 0 | 1 benign: 1,043 grayscale masks binarized via `> 0` |
| `mpdd` | PASS | 6 | 176 | 282 | 458 | 0 | 0 | 1 benign: 7 grayscale masks binarized via `> 0` |
| `btad` | PASS | 3 | 451 | 290 | 741 | 0 | 0 | 1 upstream caveat: 11 anomalous masks have 0 positive pixels |
| `dtd_synthetic` | PASS | 12 | 357 | 947 | 1,304 | 0 | 0 | 1 benign: 3 grayscale masks binarized via `> 0` |
| `ksdd2` | PASS | 1 | 894 | 110 | 1,004 | 0 | 2 | 2 unused `train/` copy files excluded; `test/` 100% strict (1,004/1,004) |

### 2B. Master Table 1 (`master_table1_all_benchmarks.{csv,md,tex}`) — **PASS**

- **Row Count:** `18 / 18` (all 6 datasets × 3 models: `MRAD-TF`, `MRAD-FT`, `MRAD-CLIP`).
- **Missing / `NaN` / `null` `Ours` Values:** `0`.
- **Parity across `.csv`, `.md`, `.tex`:** Verified present and consistent.

| Group | Dataset | Model | P-AUROC (Δ) | PRO (Δ) | I-AUROC (Δ) | I-AP (Δ) |
|---|---|---|---:|---:|---:|---:|
| Group A | MVTec AD | MRAD-TF | 86.74 (+0.04) | 63.49 (-0.01) | 79.00 (-0.00) | 90.01 (+0.01) |
| Group A | MVTec AD | MRAD-FT | 92.47 (+0.27) | 73.42 (-11.98) | 92.42 (+0.12) | 96.69 (+0.09) |
| Group A | MVTec AD | MRAD-CLIP | 92.04 (-0.96) | 84.30 (-2.50) | 92.33 (-1.67) | 96.57 (-0.83) |
| Group A | VisA | MRAD-TF | 91.00 (-0.00) | 70.99 (-0.01) | 73.12 (-1.88) | 77.93 (-1.17) |
| Group A | VisA | MRAD-FT | 95.88 (-0.02) | 85.59 (-3.51) | 82.17 (-3.33) | 85.17 (-2.63) |
| Group A | VisA | MRAD-CLIP | 95.57 (-0.33) | 87.69 (-0.31) | 84.85 (-0.85) | 86.92 (-1.38) |
| Group B | MPDD | MRAD-TF | 92.69 (-0.01) | 76.23 (+0.03) | 67.88 (-0.02) | 73.78 (-0.02) |
| Group B | MPDD | MRAD-FT | 97.81 (+0.41) | 63.02 (-27.58) | 80.43 (+0.53) | 82.93 (+2.33) |
| Group B | MPDD | MRAD-CLIP | 97.55 (-0.35) | 89.76 (-0.84) | 79.89 (-1.91) | 81.41 (-1.99) |
| Group B | BTAD | MRAD-TF | 80.48 (-0.02) | 36.33 (+0.03) | 86.30 (+0.00) | 90.34 (+0.04) |
| Group B | BTAD | MRAD-FT | 95.89 (+1.19) | 55.59 (-18.71) | 92.66 (-1.84) | 96.17 (-1.53) |
| Group B | BTAD | MRAD-CLIP | 95.11 (-0.29) | 71.24 (-1.56) | 92.22 (-0.58) | 94.65 (+0.45) |
| Group B | DTD-Synthetic | MRAD-TF | 90.73 (+0.03) | 73.79 (-0.01) | 79.11 (+0.01) | 89.58 (-0.02) |
| Group B | DTD-Synthetic | MRAD-FT | 97.93 (+0.73) | 70.65 (-20.15) | 94.53 (+0.43) | 97.67 (-0.13) |
| Group B | DTD-Synthetic | MRAD-CLIP | 98.41 (+0.31) | 89.38 (-0.42) | 95.80 (-0.20) | 98.26 (-0.14) |
| Group B | KSDD2 | MRAD-TF | 94.87 (-0.03) | 87.13 (+0.03) | 90.40 (+0.00) | 82.64 (+0.04) |
| Group B | KSDD2 | MRAD-FT | 99.19 (+0.39) | 68.91 (-20.89) | 93.01 (+0.11) | 86.16 (-0.44) |
| Group B | KSDD2 | MRAD-CLIP | 97.93 (-0.97) | 93.04 (-2.56) | 92.32 (-2.78) | 85.60 (-3.30) |

### 2C. Efficiency Table (`efficiency_table4_style.csv`) — **PASS**

| Model | ArchParams | ActiveGradParams | FrozenCLIPParams | BankEntries | BankMB | TrainTime_s | TrainPeakVRAM_MB | InferPeakVRAM_MB | FwdLatency_ms | FwdFPS | EvalTotal_s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MRAD-TF | 0 | 0 | 428,756,225 | 2162/3093 | 18.46 | -- | -- | 2053.56 | 567.042 | 1.764 | 2560.676 |
| MRAD-FT | 2,755,584 | 2,755,584 | 428,756,225 | 2162/3093 | 18.46 | 1297.2 | 5192.4 | 2063.45 | 517.330 | 1.933 | 2600.745 |
| MRAD-CLIP | 14,214,400 | 3,979,776 | 428,756,225 | 2162/3093 | 18.46 | 7950.3 | 5410.4 | 2110.48 | 532.841 | 1.877 | 2622.695 |

### 2D. PRO Discretization Cliff Diagnostics (`pro_diagnostics_table.csv` & `pro_diagnostics_group_b.csv`) — **PASS**

- **Total Cliff Rows:** **30 / 78** diagnostic rows have `Cliff == True`:
  - **MVTec AD (`pro_diagnostics_table.csv`):** **6 / 12** (`MRAD-FT`: 4/4, `MRAD-CLIP`: 2/4, `MRAD-TF`: 0/4).
  - **Group B (`pro_diagnostics_group_b.csv`):** **24 / 66** (`MRAD-FT`: 20/22, `MRAD-CLIP`: 4/22, `MRAD-TF`: 0/22).
- Every `MRAD-FT` PRO deficit vs. the paper (`-11.98` to `-27.58`) occurs despite `MRAD-FT` *outperforming* the paper on `P-AUROC` across all 5 benchmarks (`+0.27` to `+1.19`). Switching from the official 200-step uniform grid to 1000-step / Neg-Quantile thresholds recovers **+11 to +53 PRO points** across cliff categories:

| Dataset | Model | Category | Frac < 0.01 | Fmax (200-step) | PRO Official (200) | PRO Diag (1000) | PRO Neg-Quantile | Recovery (NegQ − 200) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| MVTec AD | MRAD-FT | `capsule` | 98.0% | 0.0213 | 56.64 | 70.64 | 93.63 | +36.99 |
| MVTec AD | MRAD-FT | `carpet` | 95.9% | 0.0300 | 81.84 | 86.00 | 98.09 | +16.25 |
| MVTec AD | MRAD-FT | `grid` | 96.8% | 0.0310 | 58.48 | 65.04 | 92.43 | +33.94 |
| MVTec AD | MRAD-FT | `zipper` | 97.0% | 0.0397 | 60.57 | 79.68 | 88.31 | +27.74 |
| MVTec AD | MRAD-CLIP | `carpet` | 94.5% | 0.0756 | 92.40 | 97.03 | 98.02 | +5.62 |
| MVTec AD | MRAD-CLIP | `grid` | 94.7% | 0.0890 | 81.55 | 90.48 | 94.20 | +12.65 |
| MPDD | MRAD-FT | `bracket_black` | 99.0% | 0.0233 | 57.18 | 72.26 | 90.57 | +33.39 |
| MPDD | MRAD-FT | `bracket_white` | 99.2% | 0.0119 | 79.61 | 94.15 | 99.12 | +19.51 |
| MPDD | MRAD-FT | `connector` | 98.9% | 0.0639 | 52.18 | 71.33 | 88.52 | +36.34 |
| MPDD | MRAD-FT | `metal_plate` | 83.7% | 0.0822 | 82.59 | 89.57 | 94.78 | +12.20 |
| MPDD | MRAD-FT | `tubes` | 98.4% | 0.0216 | 64.49 | 84.53 | 94.74 | +30.25 |
| BTAD | MRAD-FT | `01` | 96.7% | 0.0269 | 24.58 | 58.80 | 73.99 | +49.42 |
| BTAD | MRAD-FT | `02` | 84.5% | 0.1462 | 61.70 | 70.56 | 72.91 | +11.21 |
| DTD-Synthetic | MRAD-FT | `Blotchy_099` | 92.6% | 0.0853 | 83.64 | 91.70 | 94.65 | +11.02 |
| DTD-Synthetic | MRAD-FT | `Fibrous_183` | 95.8% | 0.0419 | 88.41 | 96.37 | 98.34 | +9.93 |
| DTD-Synthetic | MRAD-FT | `Marbled_078` | 95.2% | 0.0426 | 81.11 | 91.13 | 96.82 | +15.71 |
| DTD-Synthetic | MRAD-FT | `Matted_069` | 95.3% | 0.0713 | 89.62 | 97.25 | 97.48 | +7.87 |
| DTD-Synthetic | MRAD-FT | `Mesh_114` | 99.0% | 0.0080 | 37.41 | 48.40 | 78.70 | +41.30 |
| DTD-Synthetic | MRAD-FT | `Perforated_037` | 99.1% | 0.0055 | 25.35 | 32.05 | 78.39 | +53.04 |
| DTD-Synthetic | MRAD-FT | `Stratified_154` | 97.6% | 0.0182 | 76.82 | 80.37 | 98.17 | +21.36 |
| DTD-Synthetic | MRAD-FT | `Woven_001` | 97.7% | 0.0191 | 75.25 | 78.82 | 98.03 | +22.78 |
| DTD-Synthetic | MRAD-FT | `Woven_068` | 97.3% | 0.0262 | 62.96 | 75.87 | 95.42 | +32.46 |
| DTD-Synthetic | MRAD-FT | `Woven_104` | 95.2% | 0.0644 | 86.32 | 92.72 | 93.77 | +7.45 |
| DTD-Synthetic | MRAD-FT | `Woven_125` | 96.7% | 0.0247 | 73.96 | 79.43 | 97.83 | +23.87 |
| DTD-Synthetic | MRAD-FT | `Woven_127` | 98.0% | 0.0254 | 64.92 | 77.37 | 86.88 | +21.96 |
| DTD-Synthetic | MRAD-CLIP | `Mesh_114` | 95.1% | 0.0654 | 70.88 | 78.37 | 80.77 | +9.88 |
| DTD-Synthetic | MRAD-CLIP | `Perforated_037` | 97.5% | 0.0690 | 65.51 | 75.73 | 81.82 | +16.31 |
| DTD-Synthetic | MRAD-CLIP | `Woven_001` | 97.4% | 0.0338 | 87.07 | 97.24 | 98.56 | +11.50 |
| DTD-Synthetic | MRAD-CLIP | `Woven_068` | 90.1% | 0.0969 | 88.37 | 94.73 | 95.76 | +7.39 |
| KSDD2 | MRAD-FT | `electrical commutators` | 95.8% | 0.0246 | 59.96 | 73.63 | 92.32 | +32.36 |

### 2E. Skipped Datasets Ledger (`skipped_datasets_ledger.csv`) — **PASS**

- Contains **9** intentionally skipped/deferred datasets (`MVTec AD 2`, `Real-IAD`, `Real-IAD D3`, `MVTec 3D-AD (RGB)`, `MIAD`, `3CAD`, `WFDD`, `CableInspect-AD`, `DAGM 2007`).
- **Erroneously skipped evaluated benchmarks:** `0` (none of `mvtec`, `visa`, `mpdd`, `btad`, `dtd_synthetic`, `ksdd2` appear in the ledger).

### 2F. LaTeX `.tex` Validation (`results/tables/*.tex`) — **PASS (13/13)**

All 13 `.tex` files passed structural and syntax checks (`0` unbalanced `\begin{table}`/`\end{table}` or `\begin{tabular}`/`\end{tabular}`, `0` column-count mismatches, `0` unescaped `_` or `%`):
- `efficiency_table4_style.tex` (14 cols), `group_a_paper_comparison_mvtec.tex` (8 cols), `group_b_cross_domain_benchmark.tex` (8 cols), `group_b_per_category_{btad,dtd_synthetic,ksdd2,mpdd}.tex` (7 cols each), `master_table1_all_benchmarks.tex` (15 cols), `mrad_vs_subspacead_template.tex` (12 cols), `paper_vs_repo_comparison.tex` (4 cols), `pro_diagnostics_group_b.tex` (12 cols), `pro_diagnostics_table.tex` (14 cols), `skipped_datasets_ledger.tex` (3 cols).

---

## 3. Programmatic Visual & RGB Heatmap Verification — **PASS**

- **Total PNGs Inspected (Pillow + NumPy):** **71 / 71** opened cleanly (**0** corrupted or empty files).
- **DPI Metadata Check:** **71 / 71** files are `220.0 × 220.0` DPI (**0** files `< 200` DPI).
- **Folder & Dimension Summary:**
  - `results/figures/`: **27** PNGs (`1404–3010 × 869–1998` px)
  - `results/hardest/`: **2** PNGs (`2752 × 2819` px)
  - `results/heatmaps/` + `results/heatmaps/group_b/`: **42** PNGs total (37 per-category grids + 5 overview grids)

### Exact Heatmap Counts & RGB Original-Strip Verification

| Dataset | Location | Per-Category Grids | Overview Grids | Total PNGs | True-RGB Grids (`max\|R-G,R-B\| > 0`) | Native Monochrome Source Grids | Gray `127` Fallbacks |
|---|---|---:|---:|---:|---:|---:|---:|
| `mvtec` | `results/heatmaps/` | 15 | 1 | **16** | 12 (`max_diff` 39–153) | 3 (`grid`, `screw`, `zipper`; `std` 19.7–45.7) | **0** |
| `mpdd` | `results/heatmaps/group_b/mpdd/` | 6 | 1 | **7** | 6 (`max_diff` 75–181) | 0 | **0** |
| `btad` | `results/heatmaps/group_b/btad/` | 3 | 1 | **4** | 3 (`max_diff` 68–255) | 0 | **0** |
| `dtd_synthetic` | `results/heatmaps/group_b/dtd_synthetic/` | 12 | 1 | **13** | 11 (`max_diff` 27–226) | 1 (`Perforated_037`; `std` 66.1) | **0** |
| `ksdd2` | `results/heatmaps/group_b/ksdd2/` | 1 | 1 | **2** | 1 (`max_diff` 100) | 0 | **0** |
| **Total** | | **37** | **5** | **42** | **33** | **4** *(verified real source imagery)* | **0** |

- **Note on the 4 zero-chroma per-category grids:** `MVTec/grid`, `MVTec/screw`, `MVTec/zipper`, and `DTD-Synthetic/Perforated_037` are natively grayscale/monochrome images in their official datasets. Programmatic contrast checks (`pixel_std = 19.7–66.1`, `frac_exact_127 <= 0.5%`) and direct visual inspection confirmed real textured original images with **0** missing-image gray `127` fallback panels. All 5 `overview_MRAD-CLIP.png` grids (including the single-category centered `ksdd2/overview_MRAD-CLIP.png`) were likewise verified.

---

## 4. Checkpoints Metadata & Manifest Parity — **PASS** *(1 Informational WARN)*

| Checkpoint Dir | `history.json` | `log.txt` | `*_final.meta.json` | Final SHA-256 | 3-Way SHA Match (`meta` / `train` / `eval`) | `history.json` Train Time / Peak VRAM | `efficiency_table4_style.csv` |
|---|---|---|---|---|---:|---|---|
| `mrad-ft_visa` | Yes (1 epoch) | Yes (1,344 B, 11 lines) | Yes (11.03 MB ckpt) | `d4ec5c080f0488e43c4359d9787ef55f1be00a38579e774d6cfd86d0cfd1cb18` | **PASS** (Exact) | `1297.186 s` / `5192.43 MB` | `1297.2 s` / `5192.4 MB` (**Match**) |
| `mrad-clip_visa` | Yes (6 epochs) | Yes (5,164 B, 46 lines) | Yes (57.28 MB ckpt) | `b9f9487d3acb187a5d16c89a87c25535aab0b526e6040d1c17476fd9b71c17db` | **PASS** (Exact) | `7950.317 s` / `5410.44 MB` | `7950.3 s` / `5410.4 MB` (**Match**) |

- **Informational `WARN`:** `results/run_manifest.json["training_summaries"]` (produced by the earlier `MRAD-Baseline-GPU` run prior to adding scalar timing/VRAM fields to the manifest writer) stores `save_dir`, `final_path`, and `final_sha256` without `total_train_time_s` / `peak_train_vram_mb`. However, `checkpoints_metadata/*/history.json` records the exact per-epoch durations and peak VRAM values, and Notebook 2's `history.json` fallback populated `efficiency_table4_style.csv` with exact parity (`1297.2 s / 5192.4 MB` and `7950.3 s / 5410.4 MB`).

---

## 5. GitHub Push Readiness Check (Read-Only Workspace Scan) — **WARN**

- **Workspace Scanned:** `D:\Graduation Project\Week 10\MRAD Clip` (`354` files excluding nested `.git`, total `199.86 MB`).
- **Git Repo Status at Root:** Not initialized (`is_git_repo_at_root = false`).
- **Files > 95 MB:** **0** (**PASS** — in fact 0 files > 20 MB; largest file is `5.82 MB`: `ref_repo_1fedf0e/figures/mrad.png`).
- **`.zip` / Checkpoint Weights:** **0** `.zip` files and **0** `.pt/.pth/.ckpt/.npz` binaries (**PASS**). Only one small `1.36 MB` `.gz` file exists (`ref_repo_1fedf0e/AnomalyCLIP_lib/bpe_simple_vocab_16e6.txt.gz`, upstream CLIP tokenizer vocabulary).
- **Items Requiring Action Before `git init` / `git push` (`WARN`):**
  1. **Missing root `.gitignore`:** No `.gitignore` file currently exists at `MRAD Clip/.gitignore`.
  2. **8 `__pycache__/` directories (42 `.pyc` files):** Present under `src/`, `src/analysis/`, `src/datasets/`, `tests/`, and `ref_repo_1fedf0e/` (including `AnomalyCLIP_lib/`, `models/`, `utils/`).
  3. **Nested `ref_repo_1fedf0e/.git/`:** `ref_repo_1fedf0e/` is a nested Git clone; running `git add .` at root without ignoring `ref_repo_1fedf0e/` (or adding it formally as a Git submodule) will record an unresolvable gitlink on GitHub.

### Recommended Root `.gitignore` Entries (Not Yet Created — Read-Only Audit)

```gitignore
# Python bytecode & test caches
__pycache__/
*.py[cod]
*$py.class
.pytest_cache/
.mypy_cache/

# Jupyter & OS artifacts
.ipynb_checkpoints/
.DS_Store
Thumbs.db

# Archives & large binary artifacts / datasets / checkpoints
*.zip
*.tar
*.tar.gz
*.tgz
*.tar.xz
*.7z
*.rar
*.pt
*.pth
*.ckpt
*.safetensors
*.npz
*.npy
cache/
checkpoints/
data/
tmp/

# Nested upstream clone (ignore OR track via `git submodule add`)
ref_repo_1fedf0e/
```

---

## 6. SubspaceAD Comparison Template (`results/tables/mrad_vs_subspacead_template.csv`) — **PASS**

- **Columns (12):** `Dataset`, `Model`, `Protocol`, `P-AUROC`, `PRO`, `I-AUROC`, `I-AP`, `SubspaceAD_Protocol`, `SubspaceAD_P-AUROC`, `SubspaceAD_PRO`, `SubspaceAD_I-AUROC`, `SubspaceAD_I-AP`
- **Current Contents (18 rows):**

```csv
Dataset,Model,Protocol,P-AUROC,PRO,I-AUROC,I-AP,SubspaceAD_Protocol,SubspaceAD_P-AUROC,SubspaceAD_PRO,SubspaceAD_I-AUROC,SubspaceAD_I-AP
MVTec AD,MRAD-TF,0-shot,86.74,63.49,79.00,90.01,few-shot (verify 0-shot/k-shot),--,--,--,--
MVTec AD,MRAD-FT,0-shot,92.47,73.42,92.42,96.69,few-shot (verify 0-shot/k-shot),--,--,--,--
MVTec AD,MRAD-CLIP,0-shot,92.04,84.30,92.33,96.57,few-shot (verify 0-shot/k-shot),--,--,--,--
VisA,MRAD-TF,0-shot,91.00,70.99,73.12,77.93,few-shot (verify 0-shot/k-shot),--,--,--,--
VisA,MRAD-FT,0-shot,95.88,85.59,82.17,85.17,few-shot (verify 0-shot/k-shot),--,--,--,--
VisA,MRAD-CLIP,0-shot,95.57,87.69,84.85,86.92,few-shot (verify 0-shot/k-shot),--,--,--,--
MPDD,MRAD-TF,0-shot,92.69,76.23,67.88,73.78,few-shot (verify 0-shot/k-shot),--,--,--,--
MPDD,MRAD-FT,0-shot,97.81,63.02,80.43,82.93,few-shot (verify 0-shot/k-shot),--,--,--,--
MPDD,MRAD-CLIP,0-shot,97.55,89.76,79.89,81.41,few-shot (verify 0-shot/k-shot),--,--,--,--
BTAD,MRAD-TF,0-shot,80.48,36.33,86.30,90.34,few-shot (verify 0-shot/k-shot),--,--,--,--
BTAD,MRAD-FT,0-shot,95.89,55.59,92.66,96.17,few-shot (verify 0-shot/k-shot),--,--,--,--
BTAD,MRAD-CLIP,0-shot,95.11,71.24,92.22,94.65,few-shot (verify 0-shot/k-shot),--,--,--,--
DTD-Synthetic,MRAD-TF,0-shot,90.73,73.79,79.11,89.58,few-shot (verify 0-shot/k-shot),--,--,--,--
DTD-Synthetic,MRAD-FT,0-shot,97.93,70.65,94.53,97.67,few-shot (verify 0-shot/k-shot),--,--,--,--
DTD-Synthetic,MRAD-CLIP,0-shot,98.41,89.38,95.80,98.26,few-shot (verify 0-shot/k-shot),--,--,--,--
KSDD2,MRAD-TF,0-shot,94.87,87.13,90.40,82.64,few-shot (verify 0-shot/k-shot),--,--,--,--
KSDD2,MRAD-FT,0-shot,99.19,68.91,93.01,86.16,few-shot (verify 0-shot/k-shot),--,--,--,--
KSDD2,MRAD-CLIP,0-shot,97.93,93.04,92.32,85.60,few-shot (verify 0-shot/k-shot),--,--,--,--
```
