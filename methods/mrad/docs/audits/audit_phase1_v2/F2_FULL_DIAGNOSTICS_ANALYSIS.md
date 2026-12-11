# Full-Set `F2` Diagnostics Analysis (`MRAD-FT` PRO vs. Continuous `AUPRO`)

**Generated:** `2026-12-09`
**Source Data:** [F2_FULL_DIAGNOSTICS_SUMMARY.csv](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/audit_phase1_v2/F2_FULL_DIAGNOSTICS_SUMMARY.csv), [F2_FULL_DIAGNOSTICS_SUMMARY.json](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/audit_phase1_v2/F2_FULL_DIAGNOSTICS_SUMMARY.json), [CONSOLIDATED_AUDIT_REPORT.json](file:///d:/Graduation%20Project/Week%2010/MRAD%20Clip/audit_phase1_v2/CONSOLIDATED_AUDIT_REPORT.json)
**Scope:** All **14 pixel-mask datasets** (`42` dataset × head rows: `11` `OFFICIAL_PAPER_MAIN` with `MATCH_PAPER` splits + `2` `OFFICIAL_PAPER_MAIN` with `DIFFERS_FROM_PAPER` splits [`sdd`, `dagm`] + `1` `EXPLORATORY_TEAM_PDF` [`tn3k`]).
**Notice on Guardrail (`F2 Diagnostic Interpretation Guardrail`):** Per `MRAD_V2_MASTER_SPEC.md`, `PRO @30% (MRAD 200-grid, logit-calibrated)` and continuous `AUPRO@30` / `AUPRO@5` are strictly diagnostic / multi-metric signals. They **do not** prove why our Phase 1 `MRAD-FT` (`LR=5e-4, BCE, k=0.5, no cosine`) produces narrower near-zero score distributions than the paper's reported PRO values, nor do they replace the official 200-grid `PRO @30%` on paper comparison tables.

---

## 1. Key Findings Across All 14 Pixel-Mask Datasets

1. **Zero Exact Float32 Ties Everywhere (`42/42` rows):**
   Across every single dataset and all 3 heads (`MRAD-TF`, `MRAD-FT`, `MRAD-CLIP`), the fraction of pixels equal to exact `0.0` (`frac_eq_0`) or exact `1.0` (`frac_eq_1`) in float32 sigmoid maps is strictly **`0.0`**. Float32 quantization at `0.0` or `1.0` is **not** the cause of `MRAD-FT`'s lower official PRO.
2. **Exact Rank Invariance Under Logit Inversion (`42/42` rows):**
   Computing `P-AUROC`, `P-AP`, and Continuous `AUPRO@30` before vs. after inverse-sigmoid (`logit`) transformation produces **`rank_invariance_max_abs_diff = 0.0`** on all `42` rows. The underlying spatial ordering of pixels from `MRAD-FT` is intact (`14-dataset` macro `P-AUROC = 92.5017%` vs. `MRAD-CLIP 91.9443%`; `11-dataset MATCH_PAPER` macro `P-AUROC = 92.6391%` vs. `MRAD-CLIP 92.3511%`).
3. **Sharp Domain Split Between Small-Defect Industrial / Thyroid Datasets vs. Medical Polyp / Skin Datasets:**
   The 200-grid threshold pathology on `MRAD-FT` occurs **exclusively** when `MRAD-FT`'s predicted probability maps are hyper-concentrated near zero (`0.0 < p < 0.005`), starving the uniform `[min, max]` 200-step grid inside the `[0, 0.30]` FPR window (`cal_pro_score` in `ref_repo_1fedf0e/utils/metrics.py`).

---

## 2. Quantitative Breakdown by Dataset Regime (`MRAD-FT` Focus)

### Group A — Hyper-Concentrated Industrial & Thyroid Ultrasound Datasets (`9` datasets where `gap_AUPRO30_minus_PRO200` is `+3.64` to `+37.53` pts)

| Dataset | Tier / Split | `P-AUROC` | `PRO@30` (200-grid) | `AUPRO@30` (Cont.) | `AUPRO@5` (Cont.) | `PRO@30` (Logit Diag.) | `AUPRO@30 - PRO@30` | `% px < 0.005` | `% px < 0.01` | Mean Median `p50` | 200-Grid `fpr_max` | 200-Grid FPR Cov. | Logit Grid FPR Cov. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dagm` | `OFFICIAL_PAPER_MAIN` (`DIFFERS`) | 97.7135 | 57.2470 | 94.7815 | 83.7598 | 94.5766 | **+37.5345** | 99.25% | 99.47% | `3.89e-5` | 0.00659 | **2.20%** | 94.72% |
| `mpdd` | `OFFICIAL_PAPER_MAIN` (`MATCH`) | 97.8073 | 63.0197 | 92.0767 | 66.8113 | 91.9049 | **+29.0570** | 95.36% | 96.65% | `1.73e-5` | 0.05150 | **17.17%** | 97.78% |
| `ksdd2` | `OFFICIAL_PAPER_MAIN` (`MATCH`) | 99.1846 | 68.8117 | 96.6806 | 90.1120 | 96.5794 | **+27.8689** | 99.21% | 99.34% | `4.10e-5` | 0.00503 | **1.68%** | 96.39% |
| `sdd` | `OFFICIAL_PAPER_MAIN` (`DIFFERS`) | 96.8515 | 48.2712 | 73.0269 | 56.2228 | 72.6376 | **+24.7557** | 97.48% | 98.16% | `3.77e-5` | 0.02462 | **8.21%** | 94.33% |
| `btad` | `OFFICIAL_PAPER_MAIN` (`MATCH`) | 95.8916 | 55.5907 | 77.8821 | 54.0342 | 77.6161 | **+22.2914** | 87.55% | 91.78% | `3.08e-4` | 0.10375 | **34.58%** | 98.39% |
| `dtd_synthetic` | `OFFICIAL_PAPER_MAIN` (`MATCH`) | 97.9341 | 70.6525 | 92.8143 | 80.3477 | 92.6137 | **+22.1618** | 95.52% | 96.61% | `1.31e-4` | 0.03588 | **11.96%** | 94.78% |
| `tn3k` | `EXPLORATORY_TEAM_PDF` (`N/R`) | 81.4295 | 40.6497 | 55.8694 | 21.3155 | 55.2651 | **+15.2197** | 78.50% | 82.56% | `2.71e-4` | 0.15442 | **51.47%** | 97.51% |
| `mvtec` | `OFFICIAL_PAPER_MAIN` (`MATCH`) | 92.4719 | 73.4204 | 87.1385 | 65.7745 | 86.9627 | **+13.7181** | 83.57% | 85.96% | `1.00e-3` | 0.12413 | **41.38%** | 97.67% |
| `visa` | `OFFICIAL_PAPER_MAIN` (`MATCH`) | 95.8758 | 85.5872 | 89.2229 | 63.6054 | 89.1225 | **+3.6357** | 74.28% | 79.55% | `8.28e-4` | 0.21356 | **71.19%** | 98.63% |

**Mechanism Observed in `cal_pro_score`:** Because `197–199` of the `200` linear probability steps `[min, max]` sit *above* the lowest `1%–5%` highest-scoring background pixels when `74.3%–99.3%` of pixels are `< 0.005`, almost all threshold points fall at tiny FPRs (`fpr_max` only reaches `0.00503` on `ksdd2` and `0.00659` on `dagm`, i.e., `1.68%` and `2.20%` of `[0, 0.30]`), and `new_fpr = rescale(fpr, min=0, max=1)` inside `cal_pro_score` stretches that tiny `[0, fpr_max]` interval across `[0, 1]` before integrating the AUROC over FPR. Under continuous `AUPRO@30` (exact connected-component sweep across `[0, 0.30]`), `MRAD-FT` matches or exceeds `MRAD-CLIP` on all 9 datasets (`92.08` vs `90.88` on `mpdd`, `96.68` vs `95.67` on `ksdd2`, `87.14` vs `86.82` on `mvtec`, `89.22` vs `88.94` on `visa`).

### Group B — Medical Polyp & Skin Lesion Datasets (`5` datasets where 200-Grid `PRO@30` & Continuous `AUPRO@30` Agree)

| Dataset | `P-AUROC` (`FT`) | `PRO@30` (`FT`, 200-grid) | `AUPRO@30` (`FT`, Cont.) | `AUPRO@30 - PRO@30` | Paper `PRO@30` (`FT`) | `% px < 0.005` | `% px < 0.01` | 200-Grid `fpr_max` | 200-Grid FPR Cov. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `isic` | 92.5720 | **84.5372** | 86.6147 | +2.0775 | 83.6 | 56.17% | 60.50% | 0.24896 | **82.99%** |
| `cvc_clinicdb` | 87.4051 | **74.2770** | 75.0446 | +0.7676 | 72.2 | 55.62% | 60.94% | 0.28625 | **95.42%** |
| `cvc_colondb` | 85.4406 | **76.4106** | 76.1371 | -0.2735 | 72.9 | 60.90% | 66.38% | 0.29660 | **98.87%** |
| `endo` | 88.6488 | **73.2608** | 72.6242 | -0.6366 | 70.0 | 46.87% | 51.97% | 0.29458 | **98.19%** |
| `kvasir` | 85.7981 | **53.8115** | 53.4595 | -0.3520 | 52.7 | 45.35% | 51.17% | 0.29671 | **98.90%** |

On dense medical lesion/polyp benchmarks (`isic`, `cvc_clinicdb`, `cvc_colondb`, `endo`, `kvasir`), background-probability density is less extreme (`45%–61%` `< 0.005`), so the 200-step probability grid achieves `82.99%–98.90%` FPR coverage, Continuous `AUPRO@30` and Official `PRO@30` agree within `<= 2.08` pts, and Phase 1 `MRAD-FT` outperforms the Paper Table 1 `PRO@30` on **all 5 datasets**.

### Summary Comparison Across All 3 Heads (`11 MATCH_PAPER` Official Pixel Benchmarks)

| Head | `P-AUROC` | `P-F1-max` | `P-AP` | `P-AUPR` | `PRO@30` (Official 200-grid) | `AUPRO@30` (Continuous) | `AUPRO@5` (Continuous) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `MRAD-TF` | 85.4448 | 36.0879 | 33.2308 | 33.2307 | 64.6340 | 64.8823 | 31.5531 |
| `MRAD-FT` | **92.6391** | 51.1770 | **50.4192** | **50.4189** | 70.8527 | **81.7905** | **56.2685** |
| `MRAD-CLIP` | 92.3511 | **51.4096** | 49.9865 | 49.9862 | **79.5973** | 81.0834 | 55.1426 |

---

## 3. Guardrail Conclusions for Phase 2 Model Selection
1. **Official benchmark reporting** will ALWAYS retain `PRO @30% (MRAD 200-grid)` unmodified for strict comparison to the MRAD paper.
2. **Calibration sensitivity note (`MRAD-FT`):** Why the paper's reported `MRAD-FT` achieved higher official 200-grid `PRO@30` on `MVTec` (`85.4`), `MPDD` (`90.6`), `DTD` (`90.8`), `KSDD2` (`89.8`), and `BTAD` (`74.3`) remains an **open causal hypothesis** between training protocol (`PAPER_EXACT` `no cosine + BCE` vs. `REPO_DEFAULT` `cosine + CE` / prompt margin / calibration) and threshold-grid behavior (`MRAD-FT` logit maps give `~87–97` 200-grid PRO vs. `~56–73` sigmoid 200-grid PRO). Phase 2 explicitly tests `PAPER_EXACT` vs. `REPO_DEFAULT` and isolated `(a)` scheduler (`F4`) on the held-out auxiliary validation split while reporting **all 5 selection metrics** (`P-AUROC`, `I-AUROC`, `I-AP`, Continuous `AUPRO@30`, Official `PRO@30`).
