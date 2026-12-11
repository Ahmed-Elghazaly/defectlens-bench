# Final MRAD vs. SubspaceAD Benchmark Comparison

## Protocol & Source Provenance Notes

- **MRAD (Ours, `518×518` eval):** Inductive cross-dataset **0-shot** anomaly detection (`VisA → MVTec/MPDD/BTAD/DTD-Synthetic/KSDD2` and `MVTec → VisA`) using an auxiliary memory bank without target test-set statistics. Metrics from `mrad_vs_subspacead_template.csv` (official `skimage` PRO capped at `30%` FPR).
- **SubspaceAD Primary Summaries (`256×256` mask eval):** Read from `_subspacead_ref/{mvtec,visa}_regime{T,R}_summary.csv` and verified against `_subspacead_ref/all_runs.csv` (432 runs). Columns mapped strictly: `pix_auroc → P-AUROC`, `aupro_30 → PRO` (matching MRAD's `30%` FPR cap), `img_auroc → I-AUROC`, `img_ap → I-AP`.
  - **Regime T (`0-shot`, transductive):** Single deterministic run (`seed 0`, no normal reference shots; fits per-category subspace over target test data).
  - **Regime R (`1-shot / 2-shot / 4-shot`, few-shot):** Reported as **5-seed `mean ± std`** (`seeds 0–4`).
- **SubspaceAD High-Res Pixel Check (`672×672` mask eval):** Read from `_subspacead_ref/eval672/eval256_vs_eval672_comparison.csv` (verified against `eval672/eval672_per_run.csv`, `seed 0` only). Contains pixel-level metrics only (`pix_auroc_672`, `aupro_30_672`); `I-AUROC` and `I-AP` are marked `--` strictly because image-level metrics are not present in `eval672/` (image-level scores are independent of pixel mask evaluation resolution and equal the `256×256` summary values).
- **Unevaluated Datasets:** SubspaceAD was evaluated only on `MVTec AD` and `VisA`. All four Group B benchmarks (`MPDD`, `BTAD`, `DTD-Synthetic`, `KSDD2`) are strictly left as `--`.

---

## Table A — Apples-to-Apples Zero-Shot Comparison Across All 6 Benchmarks (MRAD 0-Shot Cross-Dataset vs. SubspaceAD Regime T 0-Shot Transductive, 256×256 Summary)

| Dataset | MRAD Model | MRAD Protocol | P-AUROC | PRO | I-AUROC | I-AP | SubspaceAD Protocol | SubspaceAD Source | SubspaceAD P-AUROC | SubspaceAD PRO | SubspaceAD I-AUROC | SubspaceAD I-AP |
|---|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|
| MVTec AD | MRAD-TF | 0-shot (cross-dataset) | 86.74 | 63.49 | 79.00 | 90.01 | 0-shot (Regime T, transductive) | `mvtec_regimeT_summary.csv (256x256, seed 0)` | 95.84 | 93.38 | 96.55 | 98.11 |
| MVTec AD | MRAD-FT | 0-shot (cross-dataset) | 92.47 | 73.42 | 92.42 | 96.69 | 0-shot (Regime T, transductive) | `mvtec_regimeT_summary.csv (256x256, seed 0)` | 95.84 | 93.38 | 96.55 | 98.11 |
| MVTec AD | MRAD-CLIP | 0-shot (cross-dataset) | 92.04 | 84.30 | 92.33 | 96.57 | 0-shot (Regime T, transductive) | `mvtec_regimeT_summary.csv (256x256, seed 0)` | 95.84 | 93.38 | 96.55 | 98.11 |
| VisA | MRAD-TF | 0-shot (cross-dataset) | 91.00 | 70.99 | 73.12 | 77.93 | 0-shot (Regime T, transductive) | `visa_regimeT_summary.csv (256x256, seed 0)` | 98.45 | 96.10 | 94.08 | 94.60 |
| VisA | MRAD-FT | 0-shot (cross-dataset) | 95.88 | 85.59 | 82.17 | 85.17 | 0-shot (Regime T, transductive) | `visa_regimeT_summary.csv (256x256, seed 0)` | 98.45 | 96.10 | 94.08 | 94.60 |
| VisA | MRAD-CLIP | 0-shot (cross-dataset) | 95.57 | 87.69 | 84.85 | 86.92 | 0-shot (Regime T, transductive) | `visa_regimeT_summary.csv (256x256, seed 0)` | 98.45 | 96.10 | 94.08 | 94.60 |
| MPDD | MRAD-TF | 0-shot (cross-dataset) | 92.69 | 76.23 | 67.88 | 73.78 | Not evaluated | `--` | -- | -- | -- | -- |
| MPDD | MRAD-FT | 0-shot (cross-dataset) | 97.81 | 63.02 | 80.43 | 82.93 | Not evaluated | `--` | -- | -- | -- | -- |
| MPDD | MRAD-CLIP | 0-shot (cross-dataset) | 97.55 | 89.76 | 79.89 | 81.41 | Not evaluated | `--` | -- | -- | -- | -- |
| BTAD | MRAD-TF | 0-shot (cross-dataset) | 80.48 | 36.33 | 86.30 | 90.34 | Not evaluated | `--` | -- | -- | -- | -- |
| BTAD | MRAD-FT | 0-shot (cross-dataset) | 95.89 | 55.59 | 92.66 | 96.17 | Not evaluated | `--` | -- | -- | -- | -- |
| BTAD | MRAD-CLIP | 0-shot (cross-dataset) | 95.11 | 71.24 | 92.22 | 94.65 | Not evaluated | `--` | -- | -- | -- | -- |
| DTD-Synthetic | MRAD-TF | 0-shot (cross-dataset) | 90.73 | 73.79 | 79.11 | 89.58 | Not evaluated | `--` | -- | -- | -- | -- |
| DTD-Synthetic | MRAD-FT | 0-shot (cross-dataset) | 97.93 | 70.65 | 94.53 | 97.67 | Not evaluated | `--` | -- | -- | -- | -- |
| DTD-Synthetic | MRAD-CLIP | 0-shot (cross-dataset) | 98.41 | 89.38 | 95.80 | 98.26 | Not evaluated | `--` | -- | -- | -- | -- |
| KSDD2 | MRAD-TF | 0-shot (cross-dataset) | 94.87 | 87.13 | 90.40 | 82.64 | Not evaluated | `--` | -- | -- | -- | -- |
| KSDD2 | MRAD-FT | 0-shot (cross-dataset) | 99.19 | 68.91 | 93.01 | 86.16 | Not evaluated | `--` | -- | -- | -- | -- |
| KSDD2 | MRAD-CLIP | 0-shot (cross-dataset) | 97.93 | 93.04 | 92.32 | 85.60 | Not evaluated | `--` | -- | -- | -- | -- |

---

## Table B — Protocol & Resolution Breakdown on MVTec AD and VisA (MRAD 0-Shot vs. SubspaceAD Regime T 0-Shot & Regime R 1/2/4-Shot at 256×256 and 672×672)

| Dataset | Method | Protocol | Eval Resolution & Seeds | Source File | P-AUROC | PRO (AUPRO@30%) | I-AUROC | I-AP |
|---|---|---|---|---|---:|---:|---:|---:|
| MVTec AD | MRAD-TF | 0-shot (inductive cross-dataset) | 518×518 (seed 111) | `master_table1_all_benchmarks.csv` | 86.74 | 63.49 | 79.00 | 90.01 |
| MVTec AD | MRAD-FT | 0-shot (inductive cross-dataset) | 518×518 (seed 111) | `master_table1_all_benchmarks.csv` | 92.47 | 73.42 | 92.42 | 96.69 |
| MVTec AD | MRAD-CLIP | 0-shot (inductive cross-dataset) | 518×518 (seed 111) | `master_table1_all_benchmarks.csv` | 92.04 | 84.30 | 92.33 | 96.57 |
| MVTec AD | SubspaceAD | 0-shot (Regime T, transductive) | 256×256 (seed 0) | `mvtec_regimeT_summary.csv` | 95.84 | 93.38 | 96.55 | 98.11 |
| MVTec AD | SubspaceAD | 0-shot (Regime T, transductive) | 672×672 (seed 0, pixel-only) | `eval672/eval256_vs_eval672_comparison.csv` | 95.82 | 93.41 | -- | -- |
| MVTec AD | SubspaceAD | 1-shot (Regime R, few-shot) | 256×256 (5-seed mean±std) | `mvtec_regimeR_summary.csv` | 97.38 ± 0.07 | 94.34 ± 0.09 | 95.84 ± 0.60 | 97.88 ± 0.47 |
| MVTec AD | SubspaceAD | 2-shot (Regime R, few-shot) | 256×256 (5-seed mean±std) | `mvtec_regimeR_summary.csv` | 97.68 ± 0.12 | 94.76 ± 0.13 | 96.55 ± 0.79 | 98.24 ± 0.52 |
| MVTec AD | SubspaceAD | 4-shot (Regime R, few-shot) | 256×256 (5-seed mean±std) | `mvtec_regimeR_summary.csv` | 97.90 ± 0.06 | 95.13 ± 0.15 | 97.99 ± 0.32 | 98.97 ± 0.33 |
| MVTec AD | SubspaceAD | 1-shot (Regime R, few-shot) | 672×672 (seed 0, pixel-only) | `eval672/eval256_vs_eval672_comparison.csv` | 97.33 | 94.34 | -- | -- |
| MVTec AD | SubspaceAD | 2-shot (Regime R, few-shot) | 672×672 (seed 0, pixel-only) | `eval672/eval256_vs_eval672_comparison.csv` | 97.48 | 94.62 | -- | -- |
| MVTec AD | SubspaceAD | 4-shot (Regime R, few-shot) | 672×672 (seed 0, pixel-only) | `eval672/eval256_vs_eval672_comparison.csv` | 97.83 | 95.02 | -- | -- |
| VisA | MRAD-TF | 0-shot (inductive cross-dataset) | 518×518 (seed 111) | `master_table1_all_benchmarks.csv` | 91.00 | 70.99 | 73.12 | 77.93 |
| VisA | MRAD-FT | 0-shot (inductive cross-dataset) | 518×518 (seed 111) | `master_table1_all_benchmarks.csv` | 95.88 | 85.59 | 82.17 | 85.17 |
| VisA | MRAD-CLIP | 0-shot (inductive cross-dataset) | 518×518 (seed 111) | `master_table1_all_benchmarks.csv` | 95.57 | 87.69 | 84.85 | 86.92 |
| VisA | SubspaceAD | 0-shot (Regime T, transductive) | 256×256 (seed 0) | `visa_regimeT_summary.csv` | 98.45 | 96.10 | 94.08 | 94.60 |
| VisA | SubspaceAD | 0-shot (Regime T, transductive) | 672×672 (seed 0, pixel-only) | `eval672/eval256_vs_eval672_comparison.csv` | 98.45 | 95.91 | -- | -- |
| VisA | SubspaceAD | 1-shot (Regime R, few-shot) | 256×256 (5-seed mean±std) | `visa_regimeR_summary.csv` | 98.19 ± 0.07 | 95.51 ± 0.06 | 92.74 ± 0.70 | 92.67 ± 0.91 |
| VisA | SubspaceAD | 2-shot (Regime R, few-shot) | 256×256 (5-seed mean±std) | `visa_regimeR_summary.csv` | 98.35 ± 0.05 | 95.92 ± 0.09 | 93.85 ± 0.54 | 93.60 ± 0.60 |
| VisA | SubspaceAD | 4-shot (Regime R, few-shot) | 256×256 (5-seed mean±std) | `visa_regimeR_summary.csv` | 98.46 ± 0.03 | 96.17 ± 0.07 | 94.75 ± 0.21 | 94.30 ± 0.44 |
| VisA | SubspaceAD | 1-shot (Regime R, few-shot) | 672×672 (seed 0, pixel-only) | `eval672/eval256_vs_eval672_comparison.csv` | 98.14 | 95.35 | -- | -- |
| VisA | SubspaceAD | 2-shot (Regime R, few-shot) | 672×672 (seed 0, pixel-only) | `eval672/eval256_vs_eval672_comparison.csv` | 98.33 | 95.68 | -- | -- |
| VisA | SubspaceAD | 4-shot (Regime R, few-shot) | 672×672 (seed 0, pixel-only) | `eval672/eval256_vs_eval672_comparison.csv` | 98.47 | 96.09 | -- | -- |
