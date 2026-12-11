# Phase 2 Wave 1 — Auxiliary Screening Audit & Config Freeze Decision Report

**Generated:** `2026-12-10`
**Raw Session Sources (Untouched):**
- `outputs/phase2_industrial_v2/sessions/2A_visa_ft/` (`NVIDIA L4 22.03 GB`, `16/16` complete, `budget_stopped: []`)
- `outputs/phase2_industrial_v2/sessions/2A_visa_clip/` (`NVIDIA A100-SXM4-80GB`, `9/9` complete, `budget_stopped: []`)
- `outputs/phase2_industrial_v2/sessions/2B_mvtec_all/` (`NVIDIA A100-SXM4-80GB`, `25/25` complete: `16` newly + `9` cached, `budget_stopped: []`)
**Consolidated Machine-Readable Artifacts:**
- [WAVE1_SCREENING_ALL_CANDIDATES.csv](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/audit_phase2_v2/WAVE1_SCREENING_ALL_CANDIDATES.csv) (`50` candidate rows across all `4` leaderboards)
- [WAVE1_SCREENING_SUMMARY.json](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/audit_phase2_v2/WAVE1_SCREENING_SUMMARY.json)
**Frozen Wave 2 Configs (`status: FROZEN_FOR_TARGET_EVAL`):**
- [final_ft_plus.yaml](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/configs/final_ft_plus.yaml) — SHA-256: `3f9cdfb5c473d0525458695f21f8553c7021ac3bc9f51ea3dc35c7575b4c3573`
- [final_clip_plus.yaml](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/configs/final_clip_plus.yaml) — SHA-256: `e2991a28995b6751a335c0b7fac06fe2613f1eada77d9982423f46b7dc75d0e7`

---

## 1. Leakage-Free Family-Level Split & Isolated Memory Bank Verification

| Session | Auxiliary Dataset | Hardware | Train Fold (Bank & Training ONLY) | Held-Out Val Fold (Selection ONLY) | Bank Shapes (`img` / `patch`) | Disjointness |
|---|---|---|---|---|---|---|
| `2A_visa_ft` | `visa` | NVIDIA L4 (`22.03 GB`) | `8` categories (`candle, capsules, cashew, chewinggum, fryum, macaroni1, macaroni2, pipe_fryum`): `560/800 = 1,360` | `4` PCB family (`pcb1..pcb4`): `402/400 = 802` | `[1360, 768]` / `[1907, 1024]` | **VERIFIED** (`0` cat/`sample_id` overlap) |
| `2A_visa_clip` | `visa` | NVIDIA A100 (`79.25 GB`) | Identical `8`-class split (`1,360`) | Identical `4`-class PCB family (`802`) | `[1360, 768]` / `[1907, 1024]` | **VERIFIED** (`0` overlap) |
| `2B_mvtec_all` | `mvtec` | NVIDIA A100 (`79.25 GB`) | `10` object classes (`bottle..zipper`): `308/856 = 1,164` | `5` texture family (`carpet, grid, leather, tile, wood`): `159/402 = 561` | `[1164, 768]` / `[1988, 1024]` | **VERIFIED** (`0` overlap) |

---

## 2. Complete Wave 1 Leaderboards (All 50 Candidates — Zero Metric Omissions)

Pre-registered 5-metric rule: `mean_5_delta = mean(ΔP-AUROC, ΔI-AUROC, ΔI-AP, ΔAUPRO@30, ΔPRO@30)`; non-degradation guardrail disqualifies any drop `> 0.50` pts on `{P-AUROC, I-AUROC, I-AP, AUPRO@30}` or `> 2.00` pts on `PRO@30` without documented `< 75%` 200-grid FPR coverage collapse; minimum meaningful gain threshold `0.15` pts.

### 2.1 VisA-Aux (`8 train -> 4 pcb val`) — `MRAD-FT` (`16/16` Complete, `6/16` Eligible)

| Rank | Candidate | Type | Elig. | `mean_5_Δ` | `P-AUROC` (`Δ`) | `I-AUROC` (`Δ`) | `I-AP` (`Δ`) | `AUPRO@30` (`Δ`) | `PRO@30` (`Δ`) | `AUPRO@5` | F2 Cov. | Cost | Disqualify / Note |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `ft_ablation_d_single_k07` | 1-Factor (d) | **True** | **+0.4685** | 91.93 (+0.00) | 75.11 (+1.38) | 76.90 (+0.96) | 81.80 (+0.00) | 81.13 (+0.00) | 50.46 | 96.33% | 1× | Per-aux #1 (image-only gain) |
| 2 | `ft_ablation_d_multiperc_k07` | 2-Factor (d) | **True** | +0.4605 | 91.93 (+0.00) | 75.05 (+1.32) | 76.93 (+0.99) | 81.80 (+0.00) | 81.13 (+0.00) | 50.46 | 96.33% | 1× | Image-only gain |
| 3 | **`ft_ablation_c_hflip_tta`** | 1-Factor (c) | **True** | **+0.4473** | **92.16 (+0.23)** | **74.07 (+0.34)** | **76.67 (+0.73)** | **82.39 (+0.59)** | **81.48 (+0.35)** | **51.62** | 95.32% | 2× | **ALL 5 metrics + AUPRO@5 positive** |
| 4 | `ft_ctrl_paper_exact` | Control | **True** | 0.0000 | 91.93 (0.00) | 73.73 (0.00) | 75.94 (0.00) | 81.80 (0.00) | 81.13 (0.00) | 50.46 | 96.33% | 1× | Baseline control (`seed=111`) |
| 5 | `ft_ablation_d_multiperc_k05` | 1-Factor (d) | **True** | -0.0068 | 91.93 (+0.00) | 73.70 (-0.03) | 75.94 (+0.00) | 81.80 (+0.00) | 81.13 (+0.00) | 50.46 | 96.33% | 1× | Neutral |
| 6 | `ft_ablation_a_no_cosine` | 1-Factor (a) F4 | **True** | -8.2940 | 91.49 (-0.44) | **78.76 (+5.02)** | **81.73 (+5.79)** | **83.76 (+1.96)** | 27.33 (-53.81) | **54.62** | **4.29%** | 1× | **F2/F4 proof:** grid collapse (`4.29%`) |
| 7 | `ft_ablation_a_s222_cosine` | Seed 222 (a) | False | -0.9432 | 91.08 (-0.85) | 74.37 (+0.64) | 76.22 (+0.28) | 79.41 (-2.39) | 78.74 (-2.39) | 47.70 | 96.95% | 1× | Disq: P-AUROC/AUPRO30/PRO30 drop |
| 8 | `ft_bundle_repo_default` | Bundle | False | -1.8890 | 91.14 (-0.79) | 72.96 (-0.77) | 75.12 (-0.82) | 78.48 (-3.32) | 77.38 (-3.75) | 46.46 | 94.85% | 1× | Disq: ALL 5 metrics dropped |
| 9 | `ft_ablation_b_warmup_ema` | 1-Factor (b) | False | -3.2362 | 90.46 (-1.47) | 72.44 (-1.29) | 74.53 (-1.41) | 75.64 (-6.16) | 75.28 (-5.85) | 42.95 | 98.50% | 1× | Disq: under-converged in 1 ep |
| 10 | `ft_ablation_a_s222_no_cosine` | Seed 222 (a) | False | -12.2752 | 90.30 (-1.63) | 77.80 (+4.07) | 80.25 (+4.31) | 81.62 (-0.19) | 13.20 (-67.93) | 52.77 | **0.72%** | 1× | Disq: P-AUROC drop; grid `0.72%` |
| 11 | `ft_ablation_e_infer_topm_256` | 1-Factor (e) | False | -12.4367 | 75.71 (-16.22) | 73.22 (-0.51) | 74.63 (-1.30) | 65.52 (-16.28) | 53.26 (-27.87) | 48.63 | 30.03% | 1× | Disq: ALL 5 dropped |
| 12 | `ft_ablation_e_infer_topm_128` | 1-Factor (e) | False | -12.7150 | 75.60 (-16.34) | 72.90 (-0.83) | 74.27 (-1.67) | 65.34 (-16.47) | 52.86 (-28.27) | 48.25 | 29.08% | 1× | Disq: ALL 5 dropped |
| 13 | `ft_ablation_e_infer_topm_64` | 1-Factor (e) | False | -12.8514 | 75.43 (-16.51) | 72.99 (-0.75) | 74.08 (-1.86) | 65.12 (-16.68) | 52.67 (-28.46) | 48.13 | 28.63% | 1× | Disq: ALL 5 dropped |
| 14 | `ft_ablation_e_matched_topm_64` | 1-Factor (e) | False | -36.8316 | 50.00 (-41.93) | 76.42 (+2.68) | 78.97 (+3.03) | 15.00 (-66.80) | `0.00*` (-81.13) | 2.50 | n/a | 1× | **Degenerate constant pixel map** |
| 15 | `ft_ablation_e_matched_topm_128` | 1-Factor (e) | False | -37.4095 | 50.00 (-41.93) | 75.24 (+1.50) | 77.25 (+1.31) | 15.00 (-66.80) | `0.00*` (-81.13) | 2.50 | n/a | 1× | **Degenerate constant pixel map** |
| 16 | `ft_ablation_e_matched_topm_256` | 1-Factor (e) | False | -37.6611 | 50.00 (-41.93) | 74.65 (+0.92) | 76.58 (+0.64) | 15.00 (-66.80) | `0.00*` (-81.13) | 2.50 | n/a | 1× | **Degenerate constant pixel map** |

### 2.2 VisA-Aux (`8 train -> 4 pcb val`) — `MRAD-CLIP` (`9/9` Complete, `4/9` Eligible)

| Rank | Candidate | Type | Elig. | `mean_5_Δ` | `P-AUROC` (`Δ`) | `I-AUROC` (`Δ`) | `I-AP` (`Δ`) | `AUPRO@30` (`Δ`) | `PRO@30` (`Δ`) | `AUPRO@5` | F2 Cov. | Cost | Disqualify / Note |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **`clip_ablation_c_hflip_tta`** | 1-Factor (c) | **True** | **+0.5714** | **91.93 (+0.35)** | **77.72 (+0.42)** | **79.77 (+0.66)** | **79.44 (+0.32)** | **77.56 (+1.11)** | **49.84** | 91.21% | 2× | **WINNER (ALL 5 positive)** |
| 2 | `clip_ablation_d_multiperc_k07` | 2-Factor (d) | **True** | +0.3754 | 91.57 (+0.00) | 78.18 (+0.87) | 80.12 (+1.00) | 79.12 (+0.00) | 76.44 (+0.00) | 49.25 | 87.25% | 1× | Image-only gain |
| 3 | `clip_ctrl_paper_exact` | Control | **True** | 0.0000 | 91.57 (0.00) | 77.31 (0.00) | 79.12 (0.00) | 79.12 (0.00) | 76.44 (0.00) | 49.25 | 87.25% | 1× | Baseline control (`seed=111`) |
| 4 | `clip_ablation_d_multiperc_k05` | 1-Factor (d) | **True** | -0.0072 | 91.57 (+0.00) | 77.27 (-0.03) | 79.11 (-0.00) | 79.12 (+0.00) | 76.44 (+0.00) | 49.25 | 87.25% | 1× | Neutral |
| 5 | `clip_ablation_b_warmup_ema` | 1-Factor (b) | False | +0.9142 | 92.29 (+0.72) | 76.76 (-0.55) | 78.76 (-0.36) | 80.98 (+1.86) | 79.34 (+2.90) | 49.90 | 90.83% | 1× | **Disq: I-AUROC -0.5465 > -0.50** |
| 6 | `clip_ablation_a_stage1_cosine` | 1-Factor (a) | False | -0.5989 | 92.61 (+1.04) | 75.93 (-1.38) | 75.95 (-3.17) | 79.51 (+0.39) | 76.56 (+0.12) | 50.65 | 87.15% | 1× | Disq: I-AUROC/I-AP drop |
| 7 | `clip_ablation_e_infer_topm_256` | 1-Factor (e) | False | -0.6400 | 91.68 (+0.11) | 75.98 (-1.33) | 77.78 (-1.33) | 79.00 (-0.12) | 75.92 (-0.53) | 48.76 | 85.53% | 1× | Disq: I-AUROC/I-AP drop |
| 8 | `clip_bundle_repo_default` | Bundle | False | -0.6784 | 91.16 (-0.42) | 76.71 (-0.59) | 78.24 (-0.88) | 78.25 (-0.87) | 75.80 (-0.64) | 46.95 | 89.12% | 1× | Disq: ALL 5 metrics dropped |
| 9 | `clip_ablation_e_infer_topm_128` | 1-Factor (e) | False | -0.8542 | 91.64 (+0.07) | 75.54 (-1.77) | 77.41 (-1.70) | 79.02 (-0.10) | 75.67 (-0.77) | 48.89 | 84.86% | 1× | Disq: I-AUROC/I-AP drop |

### 2.3 MVTec-Aux (`10 obj train -> 5 tex val`) — `MRAD-FT` (`16/16` Complete, `8/16` Eligible)

| Rank | Candidate | Type | Elig. | `mean_5_Δ` | `P-AUROC` (`Δ`) | `I-AUROC` (`Δ`) | `I-AP` (`Δ`) | `AUPRO@30` (`Δ`) | `PRO@30` (`Δ`) | `AUPRO@5` | F2 Cov. | Cost | Disqualify / Note |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **`ft_ablation_c_hflip_tta`** | 1-Factor (c) | **True** | **+0.2348** | **98.38 (+0.22)** | **99.71 (+0.07)** | **99.90 (+0.02)** | **95.72 (+0.48)** | **95.12 (+0.39)** | **80.12** | 86.43% | 2× | **WINNER (ALL 5 positive)** |
| 2 | `ft_ablation_a_s222_no_cosine` | Seed 222 (a) | **True** | +0.1467 | 98.09 (-0.07) | 99.48 (-0.17) | 99.82 (-0.06) | 95.40 (+0.16) | 95.60 (+0.87) | 81.05 | 84.74% | 1× | `< 0.15` threshold |
| 3 | `ft_ablation_a_s222_cosine` | Seed 222 (a) | **True** | +0.0734 | 98.26 (+0.10) | 99.72 (+0.07) | 99.90 (+0.02) | 95.45 (+0.21) | 94.70 (-0.03) | 79.36 | 82.72% | 1× | Seed sensitivity check |
| 4 | `ft_ablation_d_multiperc_k07` | 2-Factor (d) | **True** | +0.0228 | 98.16 (+0.00) | 99.73 (+0.08) | 99.91 (+0.03) | 95.24 (+0.00) | 94.73 (+0.00) | 79.44 | 88.69% | 1× | `< 0.15` threshold |
| 5 | `ft_ablation_d_single_k07` | 1-Factor (d) | **True** | +0.0161 | 98.16 (+0.00) | 99.71 (+0.06) | 99.90 (+0.02) | 95.24 (+0.00) | 94.73 (+0.00) | 79.44 | 88.69% | 1× | `< 0.15` threshold |
| 6 | `ft_ablation_d_multiperc_k05` | 1-Factor (d) | **True** | +0.0065 | 98.16 (+0.00) | 99.67 (+0.02) | 99.89 (+0.01) | 95.24 (+0.00) | 94.73 (+0.00) | 79.44 | 88.69% | 1× | Neutral |
| 7 | `ft_ctrl_paper_exact` | Control | **True** | 0.0000 | 98.16 (0.00) | 99.65 (0.00) | 99.88 (0.00) | 95.24 (0.00) | 94.73 (0.00) | 79.44 | 88.69% | 1× | Baseline control (`seed=111`) |
| 8 | `ft_ablation_a_no_cosine` | 1-Factor (a) F4 | **True** | -0.7135 | 98.02 (-0.14) | 99.56 (-0.09) | 99.85 (-0.03) | 95.21 (-0.03) | 91.45 (-3.28) | 80.36 | **40.76%** | 1× | Grid collapse (`40.76% < 75%`) |
| 9 | `ft_bundle_repo_default` | Bundle | False | -0.3420 | 97.92 (-0.24) | 99.48 (-0.17) | 99.83 (-0.05) | 94.54 (-0.70) | 94.18 (-0.55) | 78.33 | 92.01% | 1× | Disq: AUPRO@30 drop `-0.70` |
| 10 | `ft_ablation_b_warmup_ema` | 1-Factor (b) | False | -0.4727 | 97.81 (-0.35) | 99.50 (-0.15) | 99.83 (-0.04) | 94.24 (-1.00) | 93.91 (-0.82) | 77.74 | 94.01% | 1× | Disq: AUPRO@30 drop `-1.00` |
| 11–13 | `ft_ablation_e_infer_topm_{64,128,256}` | 1-Factor (e) | False | -1.86 to -1.90 | 96.74–96.79 (-1.4) | 99.34–99.54 | 99.78–99.84 | 92.96–93.02 (-2.2) | 88.95–89.56 (-5.5) | 80.9–81.4 | 30.4–31.3% | 1× | Disq: P-AUROC/AUPRO30/PRO30 drop |
| 14–16 | `ft_ablation_e_matched_topm_{128,64,256}` | 1-Factor (e) | False | -47.8 to -52.1 | 50.00 (-48.16) | 73.6–88.5 | 88.6–95.1 | 15.00 (-80.24) | `0.00*` (-94.73) | 2.50 | n/a | 1× | **Degenerate constant pixel map** |

### 2.4 MVTec-Aux (`10 obj train -> 5 tex val`) — `MRAD-CLIP` (`9/9` Complete, `9/9` Eligible)

| Rank | Candidate | Type | Elig. | `mean_5_Δ` | `P-AUROC` (`Δ`) | `I-AUROC` (`Δ`) | `I-AP` (`Δ`) | `AUPRO@30` (`Δ`) | `PRO@30` (`Δ`) | `AUPRO@5` | F2 Cov. | Cost | Note |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **`clip_ablation_c_hflip_tta`** | 1-Factor (c) | **True** | **+0.1508** | **98.51 (+0.11)** | **99.43 (+0.12)** | **99.81 (+0.04)** | **95.58 (+0.25)** | **95.33 (+0.24)** | **83.02** | 90.36% | 2× | **WINNER (ALL 5 positive, ≥0.15)** |
| 2 | `clip_ablation_d_multiperc_k07` | 2-Factor (d) | **True** | +0.0562 | 98.40 (+0.00) | 99.53 (+0.21) | 99.84 (+0.07) | 95.33 (+0.00) | 95.10 (+0.00) | 81.91 | 93.76% | 1× | `< 0.15` threshold |
| 3 | `clip_ablation_b_warmup_ema` | 1-Factor (b) | **True** | +0.0397 | 98.42 (+0.02) | 99.45 (+0.13) | 99.81 (+0.04) | 95.42 (+0.09) | 95.01 (-0.09) | 80.82 | 88.93% | 1× | `< 0.15` threshold |
| 4 | `clip_ablation_e_infer_topm_128` | 1-Factor (e) | **True** | +0.0066 | 98.35 (-0.05) | 99.40 (+0.08) | 99.80 (+0.03) | 95.27 (-0.05) | 95.12 (+0.03) | 82.19 | 94.88% | 1× | Noise |
| 5 | `clip_ablation_e_infer_topm_256` | 1-Factor (e) | **True** | +0.0014 | 98.37 (-0.02) | 99.31 (-0.01) | 99.77 (-0.00) | 95.31 (-0.02) | 95.15 (+0.06) | 82.05 | 92.46% | 1× | Noise |
| 6 | `clip_ctrl_paper_exact` | Control | **True** | 0.0000 | 98.40 (0.00) | 99.32 (0.00) | 99.77 (0.00) | 95.33 (0.00) | 95.10 (0.00) | 81.91 | 93.76% | 1× | Baseline control (`seed=111`) |
| 7 | `clip_ablation_d_multiperc_k05` | 1-Factor (d) | **True** | -0.0048 | 98.40 (+0.00) | 99.30 (-0.02) | 99.77 (-0.01) | 95.33 (+0.00) | 95.10 (+0.00) | 81.91 | 93.76% | 1× | Neutral |
| 8 | `clip_bundle_repo_default` | Bundle | **True** | -0.0988 | 98.25 (-0.15) | 99.50 (+0.18) | 99.83 (+0.06) | 95.04 (-0.29) | 94.80 (-0.30) | 81.37 | 91.34% | 1× | Worse than `PAPER_EXACT` |
| 9 | `clip_ablation_a_stage1_cosine` | 1-Factor (a) | **True** | -0.1468 | 98.44 (+0.04) | 99.10 (-0.22) | 99.70 (-0.07) | 95.17 (-0.16) | 94.77 (-0.32) | 80.21 | 91.63% | 1× | Worse image detection |

*\*`0.00*` denotes degenerate non-numeric `PRO @30%` (`'n/a (degenerate official PRO: constant anomaly map with 0 FPR points < 0.3)'`) safely mapped to `0.0` with `eligible=False`.*

---

## 3. Major Scientific Discoveries from Wave 1

1. **Controlled Causal Link Between `F4` (Scheduler) and `F2` (`MRAD-FT` 200-Grid PRO Collapse):**
   - Holding all 9 other factors identical inside `model_type="mrad-ft"`, disabling `CosineAnnealingLR` (`ft_ablation_a_no_cosine`) collapsed 200-grid FPR coverage from **`96.33%` → `4.29%`** on VisA-aux (`seed=111`), **`96.95%` → `0.72%`** on VisA-aux (`seed=222`), and **`88.69%` → `40.76%`** on MVTec-aux (`seed=111`), crashing official `PRO@30` by `-53.81`, `-67.93`, and `-3.28` pts respectively even while Continuous `AUPRO@30` improved (`+1.96` on VisA `seed=111`) or held flat (`-0.03` on MVTec). Constant LR pushes `patch_proj` logits to much sharper scales, proving why scheduler calibration directly drives the Phase 1 `F2` gap.
2. **Protocol-Bundle Verdict (`PAPER_EXACT` Decisively Beats `REPO_DEFAULT`):**
   - `REPO_DEFAULT` (`LR=4e-4, CE/0.07, k=0.7`) scored **below `PAPER_EXACT` on all 4 leaderboards** (`-1.8890`, `-0.6784`, `-0.3420`, `-0.0988`) and was disqualified on 3/4.
3. **Sparse `Top-M` Retrieval Negative Finding:**
   - Inference-only `Top-M` (`64/128/256`) severely degraded `MRAD-FT` (`-12.4` to `-12.9` on VisA, `-1.86` to `-1.90` on MVTec). `train_and_test_matched` `Top-M` suffered **complete spatial collapse (`P-AUROC = 50.00`, constant anomaly maps, degenerate PRO)** on all `6/6` runs across both VisA and MVTec because sparse truncation combined with `20%` similarity dropout starves `patch_proj` gradients of contrasting class prototypes.
4. **Honest Guardrail Enforcement on `clip_ablation_b_warmup_ema`:**
   - Although `clip_ablation_b_warmup_ema` produced a high VisA `mean_5_delta = +0.9142` (`PRO@30 +2.90`), it violated the pre-registered non-degradation guardrail (`Image AUROC -0.5465 > -0.50` limit) and was properly disqualified (`+0.0397` on MVTec-aux).

---

## 4. Cross-Auxiliary Reconciliation & Frozen Wave 2 Configs

### `MRAD-CLIP+` ([configs/final_clip_plus.yaml](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/configs/final_clip_plus.yaml), SHA-256 `e2991a28995b6751...`)
- **Unanimous Winner:** **`clip_ablation_c_hflip_tta`** ranked **#1 on BOTH** VisA-aux (`+0.5714`, all 5 metrics positive, `AUPRO@5 +0.59`) and MVTec-aux (`+0.1508`, all 5 metrics positive, `AUPRO@5 +1.11`).
- **Frozen Hyperparameters (`visa` and `mvtec`):** `protocol: paper_exact`, `learning_rate: 5e-4`, `cls_loss: bce`, `ft_epochs: 1`, `clip_epochs: 5`, `use_ft_scheduler: false`, `use_clip_scheduler: false`, `use_ema: false`, `top_m_train: null`, `top_m_infer: null`, **`use_hflip_tta: true` (`2.0×` declared cost)**, `top_percentiles: [0.01]`, `k: 0.5`, `seeds: [111]`.

### `MRAD-FT+` ([configs/final_ft_plus.yaml](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/configs/final_ft_plus.yaml), SHA-256 `3f9cdfb5c473d052...`)
- **Cross-Auxiliary Reconciliation (`ft_ablation_d_single_k07` vs `ft_ablation_c_hflip_tta`):**

| Candidate | VisA-Aux `mean_5_Δ` | MVTec-Aux `mean_5_Δ` | Cross-Aux Mean `mean_5_Δ` | Pixel Gains (`P-AUROC / AUPRO@30 / PRO@30 / AUPRO@5`) | Clears `≥ 0.15` on BOTH Aux? | Extra Backbone Cost w/ `CLIP+` |
|---|---:|---:|---:|---|---|---|
| `ft_ablation_d_single_k07` | **+0.4685** (#1) | +0.0161 (#5) | +0.2423 | `0.00 / 0.00 / 0.00 / 0.00` (zero pixel gain) | **No** (fails on MVTec) | `0%` |
| **`ft_ablation_c_hflip_tta`** | **+0.4473** (#3, `-0.021` of #1) | **+0.2348** (#1) | **+0.3411** (**+0.0988 higher**) | **Strictly positive on ALL 4 pixel metrics on BOTH aux** | **Yes** (`3×` on VisA, `1.6×` on MVTec) | **`~0%`** (shares `CLIP+` `shared_hflip`!) |

- **Frozen Decision:** Freeze unified **`ft_ablation_c_hflip_tta`** across both `visa` and `mvtec` (`protocol: paper_exact`, `learning_rate: 5e-4`, `cls_loss: bce`, `ft_epochs: 1`, `use_ft_scheduler: true`, `use_ema: false`, `top_m_train: null`, `top_m_infer: null`, **`use_hflip_tta: true` (`2.0×` declared cost)**, `top_percentiles: [0.01]`, `k: 0.5`, `seeds: [111, 222, 333]`). Zero untested hyperparameter combinations are introduced (we do NOT combine `k=0.7 + H-Flip TTA` without screening it first).
