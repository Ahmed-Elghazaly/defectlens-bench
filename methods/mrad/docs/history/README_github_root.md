# MRAD-CLIP v2 — Week 12 Update (18/18 Benchmarks + Phase 2 Improvements)

> **Latest Deliverables (`Week 12`):** Located in [`Week12_MRAD_v2/`](./Week12_MRAD_v2/) — builds directly on the Week 11 6-benchmark archive below.  
> **Trained Week 12 Weights & Memory Banks (Hugging Face):** https://huggingface.co/Ahmed03Ayman/mrad-clip-v2

## What Is New in Week 12 (`Week12_MRAD_v2/`)
- **Full `18/18` Zero-Shot Coverage (`14` Unified Team Metrics):** Expanded from 6 industrial datasets to all **8 industrial + 10 medical** benchmarks (`MRAD-TF`, `MRAD-FT+`, `MRAD-CLIP+`) with zero missing cells.
- **Phase 0–3 Forensic Audits & Causal Proof (`F4 -> F2`):** Proven root cause of the `MRAD-FT` `PRO@30` vs. continuous `AUPRO@30` gap, `35/35` pytest verification, and `0.0000` shared-backbone GPU equivalence gate diff.
- **Phase 2 Industrial Improvements (`50` Leakage-Free Wave 1 Ablations + Wave 2 Evaluation):** Locked `PAPER_EXACT` + Horizontal-Flip TTA (`0` extra parameters) improves **9/9 metrics** on the `6 MATCH_PAPER` macro mean for both `MRAD-FT+` and `MRAD-CLIP+` (`MRAD-CLIP+`: `90.34%` I-AUROC, `96.41%` P-AUROC, `87.19%` PRO@30, `89.22%` AUPRO@30) — surpassing published Paper Table 1 on `BTAD` (4/4), `DTD-Synthetic` (4/4), and `VisA PRO@30` (`88.21%`).
- **Medical Zero-Shot Transfer (`10/10`):** `MRAD-CLIP+` reaches `97.33%` Image AUROC on Med-3 (`HeadCT`, `BrainMRI`, `Br35H`) and `87.85%` Pixel AUROC on Med-5.

## Quick Links (`Week12_MRAD_v2/`)
- **Presentation, 3-Page Gaps & Extensions Report & Final 18-Dataset Benchmark Sheet:** [`Week12_MRAD_v2/01_docs_and_reports/`](./Week12_MRAD_v2/01_docs_and_reports/)
- **All Phase 0–3 Audits (`FINAL_SUBMISSION_REPORT.md`):** [`Week12_MRAD_v2/02_audits_all_phases/`](./Week12_MRAD_v2/02_audits_all_phases/)
- **All 14 Executed Notebooks & Kaggle/Colab Session Links:** [`Week12_MRAD_v2/03_notebooks_and_sessions/sessions_links.md`](./Week12_MRAD_v2/03_notebooks_and_sessions/sessions_links.md)
- **Phase 1 & Phase 2 Consolidated Metrics & Wave 1 Screening Logs:** [`Week12_MRAD_v2/04_phase1_and_phase2_outputs/`](./Week12_MRAD_v2/04_phase1_and_phase2_outputs/)
- **220-DPI Figures, True-RGB Heatmaps & Master Thesis Tables:** [`Week12_MRAD_v2/05_phase3_visuals_and_tables/`](./Week12_MRAD_v2/05_phase3_visuals_and_tables/)
- **Runnable Codebase (`src_v2/`, `tests_v2/`, `configs/`, `requirements_v2.txt`):** [`Week12_MRAD_v2/06_runnable_code/`](./Week12_MRAD_v2/06_runnable_code/)
- **Week 12 Weights & Memory Banks (Hugging Face + SHA-256 Metadata):** [Ahmed03Ayman/mrad-clip-v2](https://huggingface.co/Ahmed03Ayman/mrad-clip-v2) | [`Week12_MRAD_v2/07_checkpoints_and_banks/README.md`](./Week12_MRAD_v2/07_checkpoints_and_banks/README.md)

## Reproducing Unit Tests on a Fresh Machine

    cd Week12_MRAD_v2/06_runnable_code
    git clone https://github.com/CROVO1026/MRAD.git ref_repo_1fedf0e
    git -C ref_repo_1fedf0e checkout 1fedf0e613343bdfa525889c800454c41b0394f7
    pip install -r requirements_v2.txt
    python -B -m pytest tests_v2 -v -p no:cacheprovider

---
# MRAD: Zero-Shot Anomaly Detection with Memory-Driven Retrieval

Full **6-benchmark** reproduction, live gradient parameter audit, PRO discretization root-cause diagnostics, and direct comparison against **SubspaceAD** for our graduation project (**DefectLens**), based on the ICLR 2026 paper [MRAD (arXiv:2602.00522)](https://arxiv.org/abs/2602.00522) and official upstream repo [`CROVO1026/MRAD`](https://github.com/CROVO1026/MRAD) (pinned at commit `1fedf0e6`).

---

## Repository Structure

* **`docs/`** — Final 15-slide review presentation and reference ICLR 2026 paper PDF.
* **`All_benchmarks_master/`** — Complete audit-verified artifacts across all 6 industrial benchmarks (`executed_notebooks/`, `checkpoints_metadata/`, `results/tables/`, `results/figures/`, `results/heatmaps/`, `results/hardest/`, and `FINAL_AUDIT_REPORT.md`).
* **`cache/`, `checkpoints/`, `results/`, `MRAD_runipynb.ipynb`, `MRAD_kaggle_heatmaps (1).ipynb`, `huggingface_REPO.txt`** — Initial VisA → MVTec-AD baseline implementation, cached memory banks, checkpoints, heatmaps notebook, and Hugging Face repository link.

---

## Master Results Across All 6 Benchmarks (`PAPER_EXACT` Protocol)

All runs follow the strict paper text protocol (`LR = 5e-4`, `BCE` image loss, score fusion `k = 0.5`, `518×518` input, `seed = 111`, final epoch reporting). Values shown as **Ours (Paper)**.

| Dataset | Model | P-AUROC | PRO @ 30% | I-AUROC | I-AP |
|---|---|---:|---:|---:|---:|
| **MVTec AD** | MRAD-TF | 86.74 (86.7) | 63.49 (63.5) | 79.00 (79.0) | 90.01 (90.0) |
| **MVTec AD** | MRAD-FT | **92.47** (92.2) | 73.42 (85.4) | **92.42** (92.3) | **96.69** (96.6) |
| **MVTec AD** | MRAD-CLIP | 92.04 (93.0) | 84.30 (86.8) | 92.33 (94.0) | 96.57 (97.4) |
| **VisA** *(Reverse)* | MRAD-TF | 91.00 (91.0) | 70.99 (71.0) | 73.12 (75.0) | 77.93 (79.1) |
| **VisA** *(Reverse)* | MRAD-FT | 95.88 (95.9) | 85.59 (89.1) | 82.17 (85.5) | 85.17 (87.8) |
| **VisA** *(Reverse)* | MRAD-CLIP | 95.57 (95.9) | 87.69 (88.0) | 84.85 (85.7) | 86.92 (88.3) |
| **MPDD** | MRAD-TF | 92.69 (92.7) | 76.23 (76.2) | 67.88 (67.9) | 73.78 (73.8) |
| **MPDD** | MRAD-FT | **97.81** (97.4) | 63.02 (90.6) | **80.43** (79.9) | **82.93** (80.6) |
| **MPDD** | MRAD-CLIP | 97.55 (97.9) | 89.76 (90.6) | 79.89 (81.8) | 81.41 (83.4) |
| **BTAD** | MRAD-TF | 80.48 (80.5) | 36.33 (36.3) | 86.30 (86.3) | 90.34 (90.3) |
| **BTAD** | MRAD-FT | **95.89** (94.7) | 55.59 (74.3) | 92.66 (94.5) | 96.17 (97.7) |
| **BTAD** | MRAD-CLIP | 95.11 (95.4) | 71.24 (72.8) | 92.22 (92.8) | **94.65** (94.2) |
| **DTD-Synthetic** | MRAD-TF | 90.73 (90.7) | 73.79 (73.8) | 79.11 (79.1) | 89.58 (89.6) |
| **DTD-Synthetic** | MRAD-FT | **97.93** (97.2) | 70.65 (90.8) | **94.53** (94.1) | 97.67 (97.8) |
| **DTD-Synthetic** | MRAD-CLIP | **98.41** (98.1) | 89.38 (89.8) | 95.80 (96.0) | 98.26 (98.4) |
| **KSDD2** | MRAD-TF | 94.87 (94.9) | 87.13 (87.1) | 90.40 (90.4) | 82.64 (82.6) |
| **KSDD2** | MRAD-FT | **99.19** (98.8) | 68.91 (89.8) | **93.01** (92.9) | 86.16 (86.6) |
| **KSDD2** | MRAD-CLIP | 97.93 (98.9) | 93.04 (95.6) | 92.32 (95.1) | 85.60 (88.9) |

---

## Key Audit Findings

1. **MRAD-FT PRO Discretization Cliff (`30 / 78` audited rows):** Under BCE training, `95.8%–99.2%` of normal background pixels collapse below `0.01`, causing the official 200-step linear threshold grid (`Δt ≈ 0.005`) to integrate only up to `Fmax = 0.006–0.064` instead of `0.30`. Evaluating with negative-pixel quantile thresholds recovers `+11` to `+53` PRO points (e.g., MVTec `capsule`: `56.64 → 93.63`, DTD `Perforated_037`: `25.35 → 78.39`, KSDD2: `59.96 → 92.32`), proving localization quality is intact.
2. **Live Backpropagation Parameter Audit:** `MRAD-FT` matches Paper Table 4 (`2,755,584` active params, `100%`). For `MRAD-CLIP`, out of `14,214,400` architectural parameters (`9,491,968` reported in Table 4), exactly `3,979,776` (`28.0%`) receive non-zero gradients while `10.23M` `prompt_learner` weights remain dead; CLIP backbone (`428.8M`) and Stage 2 projections are verified frozen (`0` grads).
3. **Efficiency Profile (Kaggle T4, VisA Memory Bank = `18.46 MB`):** `MRAD-FT` trains in `1,297.2 s` (`5,192 MB` peak VRAM); `MRAD-CLIP` trains in `7,950.3 s` (`5,410 MB` peak VRAM); inference runs at `2,054–2,110 MB` VRAM.

---

## Direct Comparison: MRAD vs. SubspaceAD

| Dataset | Method | Protocol | P-AUROC | PRO @ 30% | I-AUROC | I-AP |
|---|---|---|---:|---:|---:|---:|
| **MVTec AD** | MRAD-CLIP (Ours) | 0-shot inductive (518px) | 92.04 | 84.30 | 92.33 | 96.57 |
| **MVTec AD** | SubspaceAD (Reg. T) | 0-shot transductive (256px) | 95.84 | 93.38 | 96.55 | 98.11 |
| **MVTec AD** | SubspaceAD (Reg. R) | 4-shot few-shot (256px, 5-seed) | 97.90 ± 0.06 | 95.13 ± 0.15 | 97.99 ± 0.32 | 98.97 ± 0.33 |
| **VisA** | MRAD-CLIP (Ours) | 0-shot inductive (518px) | 95.57 | 87.69 | 84.85 | 86.92 |
| **VisA** | SubspaceAD (Reg. T) | 0-shot transductive (256px) | 98.45 | 96.10 | 94.08 | 94.60 |
| **VisA** | SubspaceAD (Reg. R) | 4-shot few-shot (256px, 5-seed) | 98.46 ± 0.03 | 96.17 ± 0.07 | 94.75 ± 0.21 | 94.30 ± 0.44 |

*`MPDD`, `BTAD`, `DTD-Synthetic`, and `KSDD2` were evaluated by MRAD only (`--` for SubspaceAD). **DefectLens takeaway:** use **MRAD** for true single-image inductive 0-shot inspection on new product lines with zero target samples, and **SubspaceAD** when `1–4` normal target images or transductive batching are available for peak PRO (`93–96%`).*

---

## References & Quick Links

* **Presentation (PowerPoint):**
  * [Final 15-Slide Review Presentation (`docs/MRAD_Final_Presentation.pptx`)](docs/MRAD_Final_Presentation.pptx)
* **Paper & Official Upstream Code:**
  * [Reference Paper PDF (Local Copy)](docs/MRAD%20Zero-Shot%20Anomaly%20Detection%20with%20Memory-Driven%20Retrieval.pdf) · [arXiv:2602.00522 (ICLR 2026)](https://arxiv.org/abs/2602.00522)
  * [Official Upstream Repository (`CROVO1026/MRAD`, pinned commit `1fedf0e6`)](https://github.com/CROVO1026/MRAD)
* **6-Benchmark Suite, Tables, Visuals & Final Audit (`All_benchmarks_master/`):**
  * [Final End-to-End Audit Report (`FINAL_AUDIT_REPORT.md`)](All_benchmarks_master/FINAL_AUDIT_REPORT.md)
  * [Executed Kaggle & Colab A100 Notebooks (`executed_notebooks/`)](All_benchmarks_master/executed_notebooks/)
  * [Master Table 1 — All 6 Benchmarks (`master_table1_all_benchmarks.md`)](All_benchmarks_master/results/tables/master_table1_all_benchmarks.md)
  * [MRAD vs. SubspaceAD Full Comparison (`mrad_vs_subspacead_final.md`)](All_benchmarks_master/results/tables/mrad_vs_subspacead_final.md)
  * [PRO Discretization Diagnostics (`pro_diagnostics_table.md` & `pro_diagnostics_group_b.md`)](All_benchmarks_master/results/tables/)
  * [220-DPI Figures (`figures/`)](All_benchmarks_master/results/figures/) · [220-DPI RGB Heatmaps (`heatmaps/`)](All_benchmarks_master/results/heatmaps/) · [Checkpoints Metadata (`checkpoints_metadata/`)](All_benchmarks_master/checkpoints_metadata/)
* **Initial Baseline Implementation & Hosted Weights (Ezz Eldien Khaled):**
  * [Baseline Training & Evaluation Notebook (`MRAD_runipynb.ipynb`)](MRAD_runipynb.ipynb) · [Kaggle Heatmaps Notebook (`MRAD_kaggle_heatmaps (1).ipynb`)](MRAD_kaggle_heatmaps%20(1).ipynb)
  * [Baseline Cache (`cache/`)](cache/) · [Baseline Checkpoints (`checkpoints/`)](checkpoints/) · [Baseline Results (`results/`)](results/) · [Hugging Face Repo Pointer (`huggingface_REPO.txt`)](huggingface_REPO.txt)
  * [Hosted Trained Weights & Memory Banks on Hugging Face (`ezzkeleg/mrad-visa-to-mvtec`)](https://huggingface.co/ezzkeleg/mrad-visa-to-mvtec)

---

## Authors

**Ahmed Ayman** & **Ezz Eldien Khaled**  
*Computer and Communications Engineering, Faculty of Engineering, Alexandria University*

