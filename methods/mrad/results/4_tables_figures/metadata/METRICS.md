# MRAD v2 Unified Metrics Specification (`METRICS.md`)

This document formally specifies every metric implemented in `src_v2/unified_metrics.py`, matching the column list of `Anomaly Detection Training Results.pdf` (`14` metrics) plus strictly separated `DIAGNOSTIC ONLY` analyses required by `MRAD_V2_MASTER_SPEC.md` (Section 4.2 & Finding `F2`).

---

## 1. Aggregation, Compatibility & Missing-Metric Rules

- **Primary Aggregation (Paper Standard):** Arithmetic **macro mean across dataset categories** (`mean`), alongside category `std` across valid categories.
- **Secondary Aggregation (`pooled_micro`):** Always computed and logged in a separate `"pooled_micro"` JSON block by concatenating all valid test images / pixels across the dataset. Macro and pooled numbers are never mixed.
- **Unavailable Metrics (`"n/a (reason)"`, NEVER `"--"`):**
  - Image-only datasets (`HeadCT`, `BrainMRI`, `Br35H`, `Liver CT`; `has_pixel_masks=False`): all 8 pixel metrics emit `"n/a (image-only dataset: no pixel GT masks)"`.
  - Pixel-only datasets (`ISIC`, `CVC-ColonDB`, `CVC-ClinicDB`, `Kvasir`, `Endo`, `TN3K`; `0` normal test images): all 6 image metrics emit `"n/a (pixel-only dataset: 0 normal test images, single image class)"`.
  - Any category whose GT masks contain 0 positive components or 0 negative pixels is excluded cleanly (`"n/a (degenerate masks: ...)"`), never crashing.
- **Scale:** All percentages are reported on a `[0, 100]` scale (`metric * 100.0`).
- **Finite Input Guard:** Any `NaN` or `Inf` in image scores or pixel anomaly maps raises `ValueError` immediately.

---

## 2. Three Strictly Separated Pixel PRO / AUPRO Classes

### Class 1 — Official Paper-Compatible PRO: `PRO @30% (MRAD grid)`
- **Role:** Primary paper-comparable PRO metric (`Table 1`, `Table 14`, `Table 18`). Never replaced by Class 2 or Class 3 in headline paper comparisons.
- **Exact Reference Formula (`ref_repo_1fedf0e/utils/metrics.py:5-29` `cal_pro_score`):**
  1. Thresholds: `min_th = amaps.min()`, `max_th = amaps.max()`, `delta = (max_th - min_th) / 200.0`, `ths = np.arange(min_th, max_th, delta)` (`max_step = 200` uniformly spaced linear thresholds across `[min_th, max_th)`).
  2. Polarity & Normalization: Higher score = more anomalous (`amaps > th`). Zero min-max, quantile, or logit normalization is applied to `amaps`.
  3. Resolution & Masks: Evaluated on `518 × 518` resized anomaly maps and masks (bilinear mask resize + binarization `> 0.5`).
  4. Connected Components & Weighting: 2D 8-connectivity (`skimage.measure.label(mask)` or `scipy.ndimage.label(mask > 0, structure=np.ones((3,3)))`), unweighted arithmetic mean of `tp_pixels / region.area` across all positive connected components in the category.
  5. FPR Clipping & Rescaling: Keep ONLY thresholds with `fpr < 0.3` (`idxes = fprs < expect_fpr`). **No interpolation** at `FPR = 0.0` or `FPR = 0.30`. Rescale surviving FPR values via `fprs_norm = (fprs - fprs.min()) / (fprs.max() - fprs.min())`.
  6. Integration: Trapezoidal `sklearn.metrics.auc(fprs_norm, pros[idxes]) * 100.0`.
- **Fast Pre-Labeled Exact Variant (`cal_pro_official_prelabeled_exact`):** Labels masks once per category and counts `amaps > th` via `np.searchsorted(sorted_vals, ths, side="right")` at the exact `np.arange(min_th, max_th, delta)` grid. Mathematically bit-equivalent (`max_abs_diff < 1e-12` vs `cal_pro_score`, verified in `tests_v2/` and on a runtime canary).

### Class 2 — Mathematically Defined Continuous `AUPRO @30%` and `AUPRO @5%`
- **Role:** Exact discretization-free region localization curves for `TABLE_FILL_MATRIX` (`AUPRO @30%`, `AUPRO @5%`) and multi-metric auxiliary validation (Phase 2).
- **Exact Mathematical Definition:**
  1. **Connectivity & Weighting:** 2D 8-connectivity across each image mask (`R` total connected components with areas `A_1, ..., A_R`); `N_neg` total negative pixels (`mask == 0`).
  2. **Exact Finite Threshold Domain:** Every unique finite score value `t ∈ {amaps}` defines a step vertex `(FPR(t), PRO(t))` where `FPR(t) = #{neg > t} / N_neg` and `PRO(t) = (1/R) ∑_r #{reg_r > t} / A_r`, with left endpoint `(0.0, 0.0)` at `t = +∞` and right endpoint `(1.0, 1.0)` at `t = -∞`. Exact score ties are grouped per unique score before cumulative summation.
  3. **Piecewise-Linear Interpolation, Clipping & Exact Normalization:** Sort vertices by ascending `FPR`. For clipping boundary `alpha ∈ {0.30, 0.05}`, keep all vertices with `FPR <= alpha`. When `max(kept FPR) < alpha`, linearly interpolate `PRO(alpha)` along the segment connecting the last vertex `<= alpha` and the first vertex `> alpha`. Integrate via trapezoidal rule `auc(FPR_clip, PRO_clip)` over `[0, alpha]` and divide by **exact `alpha`**:
     `AUPRO @alpha = (1 / alpha) * ∫_0^alpha PRO(f) df * 100.0`.
  4. **Degenerate Cases:** If `R == 0` or `N_neg == 0`, return `"n/a (degenerate masks: ...)"`. If `amaps.max() == amaps.min()` (every pixel tied at one constant), `(0, 0) -> (1, 1)` gives `PRO(f) = f`, so `AUPRO @alpha = 50.0 * alpha` (`15.0%` for `@30%`, `2.5%` for `@5%`).
  5. **Analytical 10×10 Reference Test (`tests_v2/`):** `80` negative pixels with scores `1..80`, `2` positive regions of `10` pixels each with exact scores `[90..99]` and `[5, 15, 25, 35, 45, 55, 65, 75, 85, 95]` -> exact closed-form rational values `AUPRO @30% = 95.833333...%` (`2300/24`) and `AUPRO @5% = 75.0%`, asserted to `< 1e-6`.
- **Non-Comparability Warning:** Teammates' `SubspaceAD` / `AnomalyVFM` `AUPRO @30%` / `AUPRO @5%` values from `Anomaly Detection Training Results.pdf` were produced by external scripts whose exact threshold/tie/interpolation conventions are unverified against our continuous implementation. Never assume threshold equivalence across baselines without code verification.

### Class 3 — `DIAGNOSTIC ONLY`: `PRO @30% (MRAD 200-grid, logit-calibrated)`
- **Role:** Strictly diagnostic metric (`F2` saturation analysis). NEVER placed into headline paper-comparison cells or `TABLE_FILL_MATRIX` Official/Continuous columns.
- **Procedure:**
  1. First record raw `float32` score diagnostics: `frac_eq_0`, `frac_eq_1`, `frac_lt_0p005`, `frac_lt_0p01`, `frac_gt_0p99`, quantiles (`min, p01, p05, p25, p50, p75, p90, p95, p99, p999, max`), and Class 1 200-grid `n_valid_pts`, `fpr_min`, `fpr_max`, `fpr_coverage_ratio = fpr_max / 0.30`.
  2. When `float32` exact `0.0`/`1.0` ties exist during live inference, compute `logit(amap_f64)` from un-underflowed `float64` retrieval probabilities; otherwise (post-hoc) apply `scipy.special.logit(np.clip(amap_f64, 1e-7, 1.0 - 1e-7))`.
  3. Compute 200-grid PRO on the logit map and verify monotone rank invariance (`invariance_max_abs_diff` of `Pixel AUROC`, `Pixel AP`, and `AUPRO @30%`).
- **F2 Diagnostic Interpretation Guardrail:** Disagreement between continuous `AUPRO @30%` (or logit-calibrated 200-grid PRO) and official 200-grid `PRO @30% (MRAD grid)` demonstrates **metric-protocol sensitivity** under our trained maps — it does NOT by itself prove what caused the original paper vs. local `MRAD-FT` PRO difference, because the published paper achieved high `MRAD-FT` PRO using the same official 200-grid `cal_pro_score`.

---

## 3. Precision-Recall, F1-Max & Operating-Point Definitions

| Metric | Library & Exact Formula | Convention / Naming Safeguard |
|---|---|---|
| **`Image AUROC`** | `sklearn.metrics.roc_auc_score(y_img, s_img) * 100.0` | Macro mean over categories |
| **`Pixel AUROC`** | `sklearn.metrics.roc_auc_score(gt_px.ravel(), amap.ravel()) * 100.0` | Macro mean over categories |
| **`Image AP`** | `sklearn.metrics.average_precision_score(y_img, s_img) * 100.0` | Stepwise right-Riemann PR sum `∑ (R_n - R_{n-1}) P_n`. Distinct from trapezoidal `AUPR`. |
| **`Pixel AP`** | `sklearn.metrics.average_precision_score(gt_px.ravel(), amap.ravel()) * 100.0` | Stepwise right-Riemann PR sum (`SubspaceAD` convention). Distinct from `Pixel AUPR` and `adeval`. |
| **`Image AUPR`** | `p, r, _ = precision_recall_curve(y_img, s_img); auc(r[::-1], p[::-1]) * 100.0` | Trapezoidal AUC over Recall `[0, 1]` (`sklearn.metrics.auc` on descending-threshold curve). |
| **`Pixel AUPR`** | `p, r, _ = precision_recall_curve(gt_px.ravel(), amap.ravel()); auc(r[::-1], p[::-1]) * 100.0` | Trapezoidal AUC over Recall `[0, 1]` (`AdaptCLIP` convention). |
| **`Pixel PR area (adeval)`** | Uses native `adeval` package if installed (`adeval_backend = "adeval_native"`); otherwise uses explicit `compute_adeval_style_binned_pr_area` (`1024`-bin histogram trapezoidal PR-AUC, tagged `adeval_backend = "binned_1024_fallback_unverified_vs_adeval_pkg"`). | Never silently aliased to `Pixel AP` or `Pixel AUPR`; never claimed equivalent to `adeval` package unless `adeval_native` is active. |
| **`Image F1-max (Oracle F1 — descriptive)`** | `p, r, _ = precision_recall_curve(y_img, s_img); max(2*p*r / (p + r)) * 100.0` (`0` where `p+r == 0`) | Strictly descriptive post-hoc metric; optimal threshold is NEVER returned, tuned, or used for model selection/deployment. |
| **`Pixel F1-max (Oracle F1 — descriptive)`** | `p, r, _ = precision_recall_curve(gt_px.ravel(), amap.ravel()); max(2*p*r / (p + r)) * 100.0` | Strictly descriptive post-hoc metric; never used for selection/deployment. |
| **`Image TPR @1% FPR`** | `fpr, tpr, _ = roc_curve(y_img, s_img, drop_intermediate=False); max(tpr[fpr <= 0.01]) * 100.0` | Exact achievable step-function TPR at `FPR <= 1%` (matches `_subspacead_ref` convention). |
| **`Image TPR @5% FPR`** | `fpr, tpr, _ = roc_curve(y_img, s_img, drop_intermediate=False); max(tpr[fpr <= 0.05]) * 100.0` | Exact achievable step-function TPR at `FPR <= 5%`. |
