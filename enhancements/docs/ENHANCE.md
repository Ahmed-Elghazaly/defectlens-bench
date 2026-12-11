# Enhancements to beat the state of the art (design brief v1, 2026-12-08)

Purpose: the owner's request of 2026-12-08: design large, meaningful enhancements to the strongest detectors (AdaptCLIP,
AnomalyVFM, MRAD, SubspaceAD, or others) that can beat the state of the art, thought out from scratch and not anchored on earlier
improvement lists.
Labels: **reported** = a paper's own number (mixed protocols, not checked by us); **model** = arithmetic from a stated assumption;
**hypothesis** = untested expectation. Nothing here has been run. Sources: the four method papers, their reported results, and an arXiv check on 2026-12-08 (abstracts only; §6).

## 0. Bottom line
- 🔴 Small changes to SubspaceAD-style scoring are already taken: six papers in six weeks (local subspaces, position debiasing,
  flow-matching recovery, whitening, common-mode suppression, decision-model refinement; §6). Shift calibration is taken too
  (SPARC, Renormaly). We do not compete there.
- 🟢 Open and large: the best zero-shot model (AnomalyVFM) never looks at the product's good photos, and the best few-shot models
  (SubspaceAD and successors) know nothing about what defects look like. Joining them correctly (E1, then E2) is the biggest gain
  available: on VisA 1-shot, 93.6 and 93.2 (reported) could become 95-97 if their errors differ (model, §3 E1).
- 🟢 Zero-shot masks are poor (AnomalyVFM pixel F1-max 44.3 on average; KSDD 10.1 with pixel AUROC 99.0, reported) because its
  training masks are 14-pixel blocks. Pixel-exact synthetic masks at higher resolution (E3) attack the cause.
- 🟢 Two mathematical tools not yet used in visual anomaly detection (arXiv check): Higher Criticism for the image score (E5) and
  unbalanced optimal transport for missing or extra parts (E6).
- 🟡 Every gain is a hypothesis. The first test (T0) costs $0 and decides the main bet.

## 1. Targets (best reported values; mixed protocols, so our re-runs will differ)
| Regime (image AUROC unless stated) | MVTec AD | VisA | MPDD | Real-IAD | MVTec AD 2 |
|---|---|---|---|---|---|
| Z, zero-shot | 94.9 AnomalyVFM | 93.6 AnomalyVFM | 85.5 AnomalyVFM | 88.0 AnomalyVFM | SegF1 42.6 BALM |
| R1, one good photo | 97.8 UniVAD; 97.8 Flownomaly* | 95.3 Flownomaly* | 84.6 April-GAN | 81.8 AdaptCLIP | none |
| R4, four good photos | 98.0 SubspaceAD | 96.4 INP-Former | 87.2 PromptAD | 83.9 AdaptCLIP | 70.9 SubspaceAD, k=8 (85.8 with SPARC lot calibration) |
| A, full-shot | 99.6 (saturated) | 98.9 INP-Former | 97.3 CS-Flow | 92.1 INP-Former (one model per class) | SegF1 57.4 / 58.3 (VAND 2026 winners) |

\* Abstract claim (arXiv 2610.32964), not yet checked in the paper text. Pixel precision is weak everywhere: zero-shot pixel AP about 31
(VisA), 48 (MVTec AD), 30 (Real-IAD), reported.

## 2. The four models: biggest weakness and the fix
**AnomalyVFM (zero-shot leader).** RADIO ViT-L (frozen) + LoRA + a small decoder, trained about 2 h on 10,000 FLUX-generated pairs
(a normal photo and the same photo with an inpainted defect); the training mask is where DINOv2 features of the pair differ
(threshold 0.3). Test: one photo in, map and score out.
- It never uses good photos: its few-shot mode fine-tunes 50 steps on them and barely helps (VisA 93.6 → 93.8 at 1-shot;
  INP-Former wins at 2 and 4 shots; reported). → E1, E2.
- Coarse masks (14-pixel blocks) give blurry maps: pixel F1-max 44.3 average (reported). → E3.
- Defects are local rectangles on the foreground only: no missing, extra or moved parts. → E4.
- Data scaling stopped at 10,000 images while still rising (I/P-AUROC 93.3/93.0 → 94.1/96.9 from 100 to 10,000, plot reading).
  → scaling as an ablation of E3.

**SubspaceAD (training-free few-shot).** DINOv2-G patch features of the good photos plus 30 rotations → PCA keeps 99% of the
variance → a test patch's score is its squared distance to that subspace; image score = mean of the top 1% of patches.
- It models only normality, so unseen normal variation is flagged: Macaroni2 1-shot I-AUROC 80.4 with pixel AUROC 99.7; Capsule
  88.1 ± 11.3 (reported). → E1.
- The top-1% mean suits one defect size: tiny defects are diluted, large ones saturate. → E5.
- Patches are judged one by one, so a missing part (nothing there) or a duplicated part (each copy looks normal) is invisible
  (its App. F). → E6.
- Taken by others, not ours: local subspaces, position debiasing, whitening, flow matching (§6).

**AdaptCLIP (few-shot leader on Real-IAD).** CLIP patch features are blurry, and its training uses MVTec AD / VisA test images.
Its own ablation shows the value of a defect prior plus references: the zero-shot branches add +6.1 / +3.1 I-AUROC to the
reference branch (MVTec AD / VisA 1-shot, Table 5, reported). → Its reference idea moves into E2 on RADIO with synthetic training;
AdaptCLIP stays a baseline.

**MRAD (zero-shot, labelled-memory retrieval).** CLIP backbone; the memory is built from VisA test images with masks; crude
synthetic anomalies cannot replace real ones (MRAD-CLIP 94.0 → 76.1 MVTec AD I-AUROC, reported). → E7 (low priority).

## 3. The enhancements
### E1. Bayes fusion of a zero-shot defect prior with few-shot normality (main bet; training-free)
In plain words: the zero-shot model knows what defects look like in general; the few-shot model knows what this product looks
like. The correct combination adds their log-odds plus one correction term.
- For a patch feature f of product c with label y (1 = defect), the optimal decision statistic is
  L_c(f) = log[p_c(f|1) π_c] − log[p_c(f|0)(1 − π_c)].
- The zero-shot model, trained on a mix S of synthetic products, outputs s_Z(f) = log[p_S(f|1) π_S] − log[p_S(f|0)(1 − π_S)].
- Assumption A1 (the premise of zero-shot AD): defects look alike across products, p_c(f|1) = p_S(f|1). Then
  **L_c(f) = s_Z(f) + [log p_S(f|0) − log p_c(f|0)] + const.**
- The bracket is all that the good photos add: how typical the patch is for products in general versus for this product.
  Positive for a patch that is ordinary in general but wrong here (a normal part in the wrong product or place); negative for a
  patch that is unusual in general but normal here (macaroni texture, PCB parts), which removes zero-shot false alarms.
- −log p_c(f|0) from the references: probabilistic PCA (Tipping and Bishop 1999) gives ½[Σ_{i≤r} z_i²/λ_i + ‖e‖²/σ²] + const;
  SubspaceAD keeps only ‖e‖². log p_S(f|0): the same model fitted once on synthetic normal photos.
- Practical form: L̂ = a·s_Z + b_k·n_c(f) − g·n_S(f) + d (n = negative log density), fitted once by logistic regression on
  development data from other datasets. Falsifiable predictions: a, b, g > 0 and b_k grows with the number of good photos k.
- Expected size (model, not a result). If both scores are Gaussian with equal variance, AUROC A ↔ d′ = √2·Φ⁻¹(A), and the best
  combination has d′² = (d₁² + d₂² − 2ρd₁d₂)/(1 − ρ²), with ρ the within-class correlation of the two scores. VisA 1-shot with
  AnomalyVFM 93.6 and SubspaceAD 93.2 (reported): ρ = 0.9 → 93.9; 0.7 → 94.9; 0.5 → 95.9; 0.3 → 96.9; 0 → 98.3. At ρ ≤ 0.5 the
  fusion passes the best 1-shot claim (95.3). T0 measures ρ.
- Cost $0. Novelty medium: earlier mixes of zero- and few-shot (WinCLIP+, AdaptCLIP, UniVAD, MetaUAS*+) use CLIP text scores;
  none joins a vision-only synthetic-trained prior with subspace normality or derives the correction term (§6, moderate confidence).

### E2. One AnomalyVFM that also reads good photos (learned, any k, synthetic data only)
- Input: test photo plus 0 to k good photos of the same product. Output: map and score. Frozen: RADIO ViT-L. Trained: LoRA (as in
  AnomalyVFM), a reference module and the decoder.
- Reference module, per test patch q on the adapted features: (i) soft alignment a(q) = Σ_j softmax(q·r_j/τ) r_j over reference
  patches, giving [q, |q − a(q)|] (AdaptCLIP's best-supported idea: residual plus context; residual alone collapses to 62.6 on
  MVTec AD, reported); (ii) E1's statistic n_c(q) on the same features, made differentiable with a soft ridge residual
  ‖(I − U diag(λ_i/(λ_i + λ)) Uᵀ)(q − μ)‖² instead of a hard rank cut; (iii) a learned "no reference" token when k = 0.
- Training data: each generated object gets low-strength image-to-image variants (sibling instances) and nuisance copies
  (rotation, shift, scale, lighting); defects are inpainted on the test copy. k is drawn from {0, 1, 2, 4} at every step
  (reference dropout), so one checkpoint serves zero-shot and few-shot.
- Why it should beat E1: the network learns when to distrust a reference (pose mismatch, instance variation) instead of using
  one fixed weight. Clean protocol: no MVTec AD or VisA images in training, unlike AdaptCLIP and MRAD.
- Cost about $30-60 (estimate). Novelty medium-high.

### E3. Pixel-exact synthetic masks at higher resolution (fixes zero-shot masks)
- Draw the defect shape first (thin curves for scratches and cracks, blobs for stains, small holes), inpaint only inside it, then
  keep the pixels that really changed: mask = drawn shape ∩ {changed in DINO features or in colour}. The shape is exact by
  construction; the intersection drops parts the generator left normal.
- For whole-part edits (E4), compare the edited photo with the VAE round trip of the original: this cancels the generator's global
  drift, so only the edit remains.
- Train and test at 1024 instead of 768; the decoder also reads an early, high-resolution RADIO layer.
- Evidence that labels are the lever (reported, AnomalyVFM Table 5): removing the filter costs 18.7 pixel F1-max; whole-image
  placement costs 12.3. Expected (hypothesis): the largest gain in zero-shot pixel F1, AP and AU-PRO. Cost $20-50.

### E4. Defects beyond local stains: missing, extra, moved and recoloured parts
- Instruction editing ("remove one screw", "add a second label", "shift the chip", "make the cable red"), masks from E3's
  VAE-corrected difference, then the E3 consistency filter and a hand check of 100 samples.
- Targets the documented failures (missing Transistor parts, cable swap, PCB components). Cost $20-40. Risk: edits hallucinate.

### E5. Higher Criticism image score (training-free)
- Problem: on a 48 × 48 grid the top-1% mean averages 23 patches, so a 3-patch defect is diluted about 8 times, and scattered
  false-alarm patches on a good photo can look like one defect.
- Fix: patch p-values against normal patches (leave one good photo out; for k = 1, two halves of the photo), sorted
  p₍₁₎ ≤ … ≤ p₍ₙ₎, and HC = max_{i ≤ n/2} √n (i/n − p₍ᵢ₎) / √(p₍ᵢ₎(1 − p₍ᵢ₎)).
- Why: HC reaches the optimal detection boundary for sparse signals (Donoho and Jin 2004); it chooses by itself how many patches
  to combine. Caveat: neighbouring patches are correlated, so we use unsmoothed patch scores and treat HC as a ranking score.
- Expected: image AUROC on tiny or unstable categories (Capsule, Macaroni2, Real-IAD). Cost $0 on saved maps.

### E6. Unbalanced optimal transport: seeing missing and extra parts (few-shot logic)
- In plain words: kNN lets every test patch pick its own closest good patch, so three screws look as normal as four. Transport
  forces every part of the good photo to be used up: a part with nowhere to go is missing; a leftover test region is extra.
- Test patches (f_i, x_i) with mass a_i; reference patches (g_j, y_j) with mass b_j; cost C_ij = ‖f_i − g_j‖² + γ‖x_i − T(y_j)‖²
  with T a global alignment. Entropic unbalanced OT (Chizat et al. 2018):
  min_π ⟨C, π⟩ + εH(π) + ρ·KL(π1 ‖ a) + ρ·KL(πᵀ1 ‖ b), solved by Sinkhorn iterations.
- Maps: surplus s_i = a_i − (π1)_i (extra or foreign material); deficit d_j = b_j − (πᵀ1)_j painted at T(y_j) (missing part);
  transport cost per test patch (structural damage).
- Made-up example: the good photo has 4 screws × 6 patches = 24 units of "screw" mass; the test photo has 18. About 6 units stay
  unmatched on the reference side, painted where the fourth screw belongs. kNN gives all 18 test patches distance ≈ 0: no alarm.
- Targets MVTec LOCO few-shot (best reported 71-86 I-AUROC at 1-shot), Transistor and PCB missing parts. Novelty high (no
  mass-deficit anomaly detector found). Cost $0-5.

### E7. MRAD with a synthetic memory on RADIO (low priority)
Rebuild MRAD's labelled memory from realistic FLUX pairs on RADIO features. Tests whether retrieval works without real defects
(its DRAEM-style synthetic memory lost 17.9 points). Cost $5-15.

### E8. MVTec AD 2 push (separate track, regime A, hidden-label server)
A native-resolution DINOv3 patch memory (as the winner SuperADD) plus: a light refinement head trained with E3 defects pasted on
the category's own normal photos (allowed: training only on that category's normals); photometric copies in the memory for the
lighting-shift split; the SegF1 threshold chosen with synthetic defects pasted into validation normals (no test labels). Bar:
57.4 / 58.3 SegF1 on TEST_priv. Cost $20-60, after the phase 2 re-runs.

## 4. Ranking
| # | Enhancement | Main target (hypothesis) | Cost | Novelty | Main risk | First test |
|---|---|---|---|---|---|---|
| 1 | E1 fusion | few-shot I-AUROC: VisA, MPDD, Real-IAD | $0 | medium | the two scores err on the same photos | T0 |
| 2 | E2 reference path | one model for Z and R; few-shot state of the art | $30-60 | medium-high | synthetic references unlike real ones | T4 |
| 3 | E3 exact masks | zero-shot pixel F1, AP, AU-PRO | $20-50 | medium | generation quality | T3 |
| 4 | E5 Higher Criticism | image AUROC, tiny defects | $0 | high in AD | correlated patches | T1 |
| 5 | E6 optimal transport | missing and extra parts (LOCO) | $0-5 | high | alignment of non-rigid items | T2 |
| 6 | E4 part edits | structural failures | $20-40 | medium | hallucinated edits | after T3 |
| 7 | E8 AD 2 push | SegF1 on the hidden server | $20-60 | low-medium | winners already strong | after phase 2 |
| 8 | E7 MRAD memory | clean zero-shot retrieval | $5-15 | medium | may fail like DRAEM data | optional |

## 5. Trials, cheapest decisive first (exploratory; development data only; rules written before running)
- Owner 2026-12-08: run T0, T1 and T2 first and choose the main bet from the measurements; compute on Kaggle's free GPU notebooks
  where it fits; money only after T0; Real-IAD later.
- **T0 ($0, Kaggle free GPU; code `experiments/enhance/t0_fusion/`, registry EXP-T0-fusion), fixed 2026-12-08 before any
  result:** zero-shot Z = AnomalyVFM's released checkpoint, scores and maps reused from the owner's AnomalyVFM-Repro run P7-gpu8-v1
  (hash-checked). Few-shot R = SubspaceAD's official 1-shot recipe (commit ef56d5c: DINOv2-G with registers, 672 px, hidden states
  -12..-18 averaged, 1 good photo + 30 rotations, PCA 99%, top-1% image score) plus kNN on the same features; 5 draws (seeds
  42-46). DINOv2-G replaces the B/L variants first planned because it is SubspaceAD's own setting and matches the team comparison.
  R is put on a common scale with a reference-only null (fit on half of the 31 reference views, score the other half).
  **F1 (primary)** = logistic regression on [logit Z, null-scaled R] fitted on the other dataset (MPDD <-> VisA), so no label of the
  evaluated dataset is used; F3 (secondary) = per-class rank average over the unlabelled test set (transductive). Also reported:
  within-class correlation ρ, the Gaussian-model prediction, the best-of-two oracle, pixel metrics for seed 42.
  Kill rule (on F1 with PCA): F1 must beat the better single model by ≥ 1.0 image AUROC (dataset mean of class AUROCs, mean of 5
  draws) on at least one dataset and lose nowhere by > 0.5; otherwise E1 and E2 stop being the main bet.
- **T0 result (2026-12-08, Kaggle run defectlens-t0-fusion v3, commit 3fe2814, 74 min; exploratory; outputs/enhance/t0/full-v3/):**
  **kill rule FAILED** (F1_pca gain vs the better single model: VisA +1.29, MPDD −11.42; rule needs ≥ −0.5 everywhere).
  Image AUROC, dataset mean of classes, mean ± SD over 5 draws: MPDD Z 85.73, R_pca 70.44 ± 2.19, F1_pca 74.31, F1_knn 79.82,
  F3_pca 80.91 (transductive), best-of-two oracle 87.31, ρ 0.17; VisA Z 92.89, R_pca 92.56 ± 0.68, F1_pca 94.18, F1_knn 94.92,
  F3_pca 95.78, oracle 94.50, ρ 0.37 (Gaussian prediction 96.09). R_pca is close to the team's SubspaceAD 1-shot (70.60, 92.74) but not equal: −0.16 / −0.18 with different good photos (corrected 2026-12-10 after an independent review; T0b MVTec AD 95.67 vs 95.84, BTAD 97.36 vs 97.12).
  Cause: SubspaceAD is below chance on MPDD bracket_white (36.5) and weak on bracket_black (58.9); weights fitted on VisA trust it
  there (bracket_white Z 88.0 → F1 45.4). Fixed weights cannot tell when the good-photo evidence is unreliable. Secondary, pixel
  (draw 42): fusion beats the better single map on both datasets (P-AP MPDD 39.4 vs 34.9, VisA 39.9 vs 36.5; P-F1max 41.3 vs
  36.8, 46.6 vs 44.3; AU-PRO@30 95.7 vs 94.5, 96.5 vs 96.2). Consequence: E1 (fixed fusion) is not the main bet; V1, the
  owner's chosen tweak, learns the combination and is judged by its own rule (decided 2026-12-08).
- **T0 diagnosis (2026-12-08, Mac, `experiments/enhance/t0_fusion/diagnose.py` on outputs/enhance/t0/full-v3; exploratory):**
  no bug (independent sklearn recomputation equals T0 to 1e-14; weights re-fit identically). Cause: on MPDD brackets the 1-shot
  score is miscalibrated and sometimes anti-informative: normal test photos sit 8-12 null-SDs above the rotation null (VisA
  1.4-4.9), bracket_white ranks normal photos above defective ones (R 36.5). Each dataset's own best weights disagree (MPDD
  trusts R 0.04 relative to Z, VisA 0.49), so cross-fitted weights fail both ways (MPDD over-trusts R, VisA under-trusts it).
  Ceilings using test labels (not results): one weight pair per dataset MPDD 85.61 / VisA 95.24; best mix per class 87.66 /
  96.21. Label-free fix designed AFTER seeing these data (transductive; proof needs untouched datasets): trust R by the rank
  agreement of Z and R over the unlabelled test photos (gate = max(0, Spearman)); agreement-gated rank fusion MPDD 86.12 (+0.39
  vs Z), VisA 95.59 (+2.70); gated z-sum 85.47 / 95.82. The gate is 0 on bracket_brown and bracket_white (Spearman -0.11, -0.24).
- **T0b result (2026-12-08, Kaggle run defectlens-t0b-gated v3, commit ca0cda1, 80 min; exploratory; outputs/enhance/t0b/full-v3/):**
  **kill rule FAILED** (G1 gain vs the better single model: MVTec AD +1.24, BTAD −0.82; the rule needs ≥ −0.5 on both).
  Image AUROC, dataset mean of classes, mean of 5 draws (SD ≤ 0.51, except R_pca on MVTec AD 0.95): MVTec AD Z 96.45 (= P7),
  R_pca 95.67, G1 97.69, F3 97.79, G2 97.72, G3 97.79, R_boot 97.96, B_F3 98.29, B_G1 98.02; BTAD Z 93.62 (= P7), R_pca 97.36,
  G1 96.53, F3 96.70, G2 97.05, G3 96.71, R_boot 95.66, B_F3 95.44, B_G1 95.32. Every fusion gains on MVTec AD (+1.2 to +1.8 over
  Z) and loses on BTAD (−0.3 to −2.0 vs R_pca). G2 would clear the same bar (+1.27 / −0.30) but is one of 7 secondaries read
  after the data, so it is not promoted. Pixel, draw 42 (P-AUROC / P-AP / AU-PRO@30): on BTAD R_pca alone is best on all five
  metrics (98.6 / 72.0 / 90.6; fused PG 97.9 / 56.9 / 87.7, PB 98.0 / 65.4 / 86.1); on MVTec AD mixed (PB P-AP 59.7 vs R_pca
  58.1, AU-PRO@30 93.6 vs 94.8). AnomalyVFM's own maps trail SubspaceAD 1-shot by 7.3 (MVTec AD) and 28.4 (BTAD) AU-PRO@30.
- **T0b diagnosis (2026-12-08, Mac, on outputs/enhance/t0b/full-v3; exploratory):** no bug (Z equals P7's released dataset
  means to every printed digit; hashes pass; no errors). Two causes. (1) **The gate is one-sided:** G1 keeps Z at full weight
  and scales R by the agreement, but disagreement says one model is wrong, not which. Where Z is the weak one it hurts:
  MVTec transistor (Z 79.1, R 93.7, gate 0.46, G1 87.1), BTAD 02 (Z 85.1, R 93.0, G1 90.5). Two detectors cannot settle this
  without labels: under conditional independence the off-diagonal of the detectors' covariance is rank-one and its leading
  eigenvector is proportional to their balanced accuracies (spectral meta-learner, arXiv 1303.3257, abstract read); with two
  detectors that is one number for two unknowns, so a third detector is needed (our inference). (2) **Pseudo-normal
  contamination by construction:** benchmark test sets are defect-heavy (MVTec AD classes 16-60% good, BTAD 02 13%), so a fixed
  20% pseudo-normal set is larger than the number of good photos in 4 of 18 classes (BTAD 02, capsule, pill, metal_nut).
  BTAD 02's set was 31 of 46 defective, and R_boot fell from 93.0 to 87.2 there, which is BTAD's whole R_boot loss (01 ±0,
  03 +0.7). Where Z is strong R_boot repairs SubspaceAD (capsule 78.5 → 90.6, screw 86.0 → 93.3, toothbrush 93.8 → 99.9;
  MVTec AD +2.29 over R_pca). Consequence (decided 2026-12-08): two-detector label-free fusion stops; A8 and
  A9 (§8) are designed before any run and confirmed on untouched data with headroom. Released-Z datasets left: KSDD 96.5 and
  KSDD2 97.3 qualify; DAGM 99.9 and DTD-Synthetic 99.6 are at the ceiling; every object dataset with released Z maps is used.
- **T1 ($0):** E5 on T0's saved maps. Keep if ≥ +0.5 image AUROC on average and no dataset drops > 0.5.
- **T2 ($0-5):** E6 on MVTec LOCO, 1-shot, DINOv2-B. Keep if logical-subset I-AUROC rises ≥ 3 over kNN on the same features.
- **T3 (Kaggle if it fits, else $20-50 after T0):** E3 masks on a 2,000-image pilot; train AnomalyVFM twice (original vs exact masks); compare
  pixel F1-max and AP on MPDD and VisA.
- **T4 (Kaggle if it fits, else $30-60 after T0):** E2, only if T0 passes. Then a go/no-go decision.
- Registry: `experiments/registry.yaml` (created 2026-12-08 with EXP-T0-fusion).

## 6. Pre-emption watch (arXiv, abstracts read 2026-12-08; claims unverified)
| arXiv id | Date | Idea | Consequence for us |
|---|---|---|---|
| 2611.32424 LocalSubspaceAD | 2026-11-24 | k-means, one subspace per cluster | local subspaces taken |
| 2611.35541 DPLM-AD | 2026-11-26 | position-debiased local affine subspaces on DINOv3 | taken |
| 2610.32964 Flownomaly | 2026-10-23 | flow matching, one-step normal recovery; VisA 1-shot 95.3, MVTec AD 97.8 | new few-shot bar |
| 2611.38044 | 2026-11-25 | common-mode suppression on DINOv2; up to 98.9 MVTec AD | taken |
| 2612.03160 PRESS-AD | 2026-12-02 | PCA residual supervises LoRA (needs target defect masks) | different regime (S) |
| 2611.02654 VerdictAD | 2026-11-02 | decision model refines any detector | complementary baseline |
| 2611.41558 ReTTT-AD | 2026-11-30 | zero-shot test-time neighbourhood prediction | context prediction taken |
| 2610.40580 RADIOlogy | 2026-10-29 | training-free zero-shot with RADIO | baseline to add |
| 2608.29112 Renormaly | 2026-08-29 | nuisance directions from perturbations; shift | shift lane taken |
| 2606.29714 UniVAD v2 | 2026-06-29 | support-conditioned boundaries | read before the final design |
| 2605.28428 ANoCo | 2026-05-27 | training-free graph-Laplacian non-conformity on DINOv3 (added 12-10) | MVTec AD bar 97.9 / 98.4 / 98.7 |
| 2608.23723 DriftAD, 2608.05743 ConceptADapt, 2603.15300 GATE-AD | 2026 | CLIP text drift; concept reconstruction; GAT on DINO tokens (tables read 12-10) | below the bars (MVTec AD 1-shot 97.2 / 97.4 / 97.1) |
Searches with no hit for our ideas: Higher Criticism in visual AD; optimal-transport mass deficit for logical anomalies; a
synthetic-trained vision-only prior fused with reference normality. Re-run these searches before the final design and before writing.

## 7. Model tweaks v2 (owner 2026-12-08: E1-E8 "a bit bland"; wants changes inside the models; crowding is no filter)
Status: V1 measured (below); V2 queued on Kaggle; S1 not run. Owner 2026-12-08: build V1, then V2 with V3, then S1, one at a time; a transductive track (all unlabelled test photos of a product visible) is accepted as its own labelled track. Numbers marked *team* are from the owner's team comparison
(`~/Downloads/Comparison/outputs/01a23c4e-…/Anomaly Detection Training Results.md`, each method's own evaluator, not this repo).
Enabler: the owner's AnomalyVFM-Repro retrains AnomalyVFM on Kaggle's free 2×T4 in 145 min (code config, 200 steps; its run
B2-gpu2-v1-code) and matches the released checkpoint within 0.22 points, so one change at a time can be measured at $0.
Where the points are lost (*team*): AnomalyVFM zero-shot leads image AUROC (MVTec AD 96.5, VisA 92.9, MPDD 85.8) but its maps are
weak (pixel AUROC 92.0 MVTec AD vs SubspaceAD 1-shot 97.4; BTAD AU-PRO 61.9 vs 88.3). SubspaceAD 1-shot leads maps but fails on
MPDD (image AUROC 70.6).
| id | Model | What changes inside | Aimed at | First test |
|---|---|---|---|---|
| V1 | AnomalyVFM | Good-photo path: a block between encoder and decoder matches every query token to the k good photos' tokens and passes the difference to the decoder (k=0 allowed). Trained on the FLUX pairs: the normal twin, randomly rotated / shifted / recoloured, or another normal image of the same object tag, as the good photo; no photo 30% of the time. | few-shot image and pixel; one model for Z and R | retrain on Kaggle (~3 h) |
| V2 | AnomalyVFM | Sharper map head: decoder reads 4 RADIO layers (DPT-style fusion) plus a small CNN on the RGB image at 1/4 resolution, instead of the last layer only. | zero-shot pixel AUROC, AU-PRO, F1 | retrain (~3 h) |
| V3 | AnomalyVFM | Pixel-exact masks from the pixel difference of each FLUX pair (both photos exist) instead of 14-px feature-difference blocks; Dice term added to L1 + focal. | pixel F1 and AP | CPU mask job + retrain |
| V4 | AnomalyVFM | 3× more of the released synthetic data (training sees 6,400 of 56,406 samples); paper's scaling plot still rising at 10,000. | all metrics | retrain (~7 h) |
| V5 | AnomalyVFM + SubspaceAD | Unlabelled-photo normality (transductive Z-T): the model's lowest-scored 20% of a product's test photos become good photos for a SubspaceAD score, fused with the zero-shot score; the prior keeps repeated defects out (MuSc's "consistent anomalies" failure, arXiv 2510.10456). | zero-shot image AUROC (Z-T track) | training-free (<1 h) |
| S1 | SubspaceAD | Run the subspace on AnomalyVFM's tuned RADIO layers instead of raw DINOv2-G (features trained to separate defects). | 1-shot image AUROC, MPDD | training-free (<1 h) |
| S2 | SubspaceAD | Generated good siblings: 30 low-strength image-to-image variations of the good photo instead of 30 rotations (covers lighting and small pose changes). | 1-shot MPDD, VisA | training-free; generator download may be ≥ 5 GB (ask) |
| A1 | AdaptCLIP | DINOv2 / RADIO features in the reference branch (PQA), CLIP kept for the text branches. | 1-shot maps and image AUROC | retrain (AdaptCLIP-Repro pipeline) |
**V1 result (2026-12-08, Kaggle defectlens-v1-goodphoto v3, commit fd8212d, 187 min of which training 153; exploratory;
outputs/enhance/v1/full-v3/; rule applied by `experiments/enhance/v1_goodphoto/verdict.py`):** **primary rule PASSED.** V1
with one good photo vs the better single model (AnomalyVFM on both): MPDD 88.23 vs 85.73 (+2.51, class-bootstrap 95% CI
+0.96 to +3.99), VisA 93.97 vs 92.89 (+1.08, +0.36 to +1.85). **Zero-shot guard FAILED as written**, by 0.03 on the high
side: V1 with no photo MPDD 86.26 (+0.53 vs the released model; limit ±0.5), VisA 92.65 (−0.24). Same-weights photo effect
(k=1 minus k=0): MPDD +1.98, VisA +1.32; more photos keep helping (k = 0/1/2/4: MPDD 86.26 / 88.23 / 88.86 / 89.81, VisA
92.65 / 93.97 / 94.37 / 94.60). Retraining alone does not explain it: the same-recipe retrain B2 matches the released model
within 0.06 (MPDD 85.79, VisA 92.86; P7 `code`). Per class (k=1 minus better): MPDD all ≥ 0 (bracket_brown +5.2,
metal_plate +4.3, tubes 0.0); VisA 9 of 12 up (candle −0.3, macaroni1 −0.03, pcb3 −0.8). Secondary, vs T0's fusions: F1_pca
MPDD +13.9 / VisA −0.2, F1_knn +8.4 / −1.0, transductive F3_pca +7.3 / −1.8. Pixel (draw 42; same evaluator as T0): the
photo sharpens V1's own maps (P-AP k=1 minus k=0: MPDD +6.7, VisA +4.1); on MPDD V1's P-AP 40.4 beats AnomalyVFM 34.9,
SubspaceAD 34.5 and T0 fusion 39.4, but AU-PRO@30 93.0 trails SubspaceAD 94.5; on VisA V1's maps stay far below
SubspaceAD's (P-AP 30.0 vs 36.5, AU-PRO@30 92.7 vs 96.2), the gap V2 targets. Training: 200 steps, no NaN, loss 2.256 →
0.169, 46 s/step (stop rule 2×), compare-block output weight 0 → 1.13. Caveats: one training seed (12); development data
only; held-out confirmation pending (promotion rule; decided 2026-12-08).
**V1b result (2026-12-09, Kaggle defectlens-v1b-confirm v2, 35 min, evaluation only; outputs/enhance/v1b_full/; same
rule, verdict.py):** **held-out confirmation FAILED.** V1(k=1) vs the better single model: MVTec AD 96.62 vs AnomalyVFM
96.45 (+0.17, CI −0.12 to +0.47; below +1.0); BTAD 94.93 vs SubspaceAD 1-shot 97.36 (−2.43, CI −3.56 to −1.58; loses by
more than 0.5). Zero-shot guard passed (k=0 within +0.15). Same-weights photo effect (k=1 minus k=0): MVTec AD +0.07,
BTAD +1.15; k = 0/1/2/4: MVTec AD 96.56 / 96.62 / 96.81 / 97.00, BTAD 93.77 / 94.93 / 94.75 / 94.92. Parity gate OK, 90
references = T0b's. **Diagnosis:** V1's image logit is predictor(summary) + w · [top-1% mean z, max z], and w ended
training at [0.0093, 0.0076]: zero start, 200 Adam steps of lr 1e-4, still growing in a straight line (train_log). So the
photo evidence moves the image score by a fraction of a logit; the compare block mostly sharpened the decoder's maps
(output weight 0 → 1.13), which the image score never reads. Next (exploratory, no retrain): the pack run saves the
logit parts per photo, and `pack/analyse.py --scores` picks one global weight on MPDD + VisA and reports MVTec AD + BTAD
at it; a retrain with a properly scaled image head follows if the re-weighting helps (decided 2026-12-09).
**V2 results so far (Kaggle defectlens-v2-<flag>, 200 steps each, k = 0, MPDD + VisA; exploratory; outputs/enhance/v2/;
rule of EXP-V2-maps: pixel AP +1.0 on one dataset, ≤ 0.5 loss on the other, image AUROC ≤ 0.5 loss):** `base` (control,
2026-12-09, 141 min) P-AP MPDD 34.86 / VisA 26.51, P-AUROC 96.77 / 95.72, AU-PRO@30 89.93 / 90.41, I-AUROC 85.88 / 92.88;
the same-recipe retrain B2 is within 0.15 P-AP (34.79 / 26.36), so the training-noise floor is small. `layers` (RADIO
blocks 6, 12, 18 added to the decoder input; 150 min) **failed, worse maps:** P-AP 28.12 / 25.68 (−6.74 / −0.83), P-AUROC
−2.62 / −2.40, AU-PRO@30 −9.98 / −6.19, image AUROC +0.19 / −0.10. 15 of 18 classes lose P-AP (MPDD connector −16.8,
bracket_white −12.7, metal_plate −12.1; VisA pcb1 P-AUROC 92.2 -> 78.2); gains only on bracket_brown +5.1, candle +8.2,
chewinggum +2.4. The training loss matched base (last 20 steps mask loss 0.107 vs 0.109), so the extra layers did not fit
the synthetic masks better and hurt on real photos; cause not investigated. `edge` (a small CNN on the RGB photo added
to the decoder; 155 min) **failed, no change:** P-AP −0.30 / +0.31, AU-PRO@30 −1.78 / −0.64, image AUROC −0.02 / +0.01.
`mask` (training masks refined from each synthetic pair's pixel difference; 151 min) **missed the bar by 0.11 but moved
almost every pixel metric up:** P-AP +0.89 / −0.16, P-F1max +1.60 / +0.33, AU-PRO@30 +0.90 / +1.08, AU-PRO@5 +2.35 / +3.09,
P-AUROC +0.21 / +0.16, image AUROC +0.17 / −0.03 (noise floor ~0.15 P-AP): kept as a candidate to combine (owner
2026-12-09: a missed rule no longer stops an idea). `dice` (a soft Dice term, weight 1.0, added to the mask loss; 148
min) **failed badly:** P-AUROC −19.00 / −17.26, P-AP −9.26 / −4.33, AU-PRO@30 −28.01 / −18.45, image AUROC −4.44 / −6.00;
its loss swung between ~0.35 and ~1.2 to the end (the Dice term is ~1 on micro-batches without defects, which pushes every
pixel towards "normal"). **V2 closed:** no flag passed; `mask` is the only candidate, to go into V1's next retrain as its own
ablation; no mask + dice run.
Prior art checked 2026-12-08 (abstracts): MetaUAS (arXiv 2505.09265) already trains a compare-with-one-photo model on synthetic
changes, reported 1-shot MVTec AD 90.7 / VisA 81.2 image AUROC, below AnomalyVFM with no photo; AdaptCLIP's PQA compares on CLIP
features trained on real test sets. No hit for a good-photo path on the synthetic-trained zero-shot leader.
Selection rule as §5: development datasets only, one change at a time, final numbers on held-out data.

## 8. Idea map after T0 (2026-12-08; owner: "think about all other ideas … be perfect and smart")
Every idea that could raise numbers, with today's evidence. Status: ✅ done, 🔄 running, ⏭ queued, 💡 new, ❌ failed.
Targets in the transductive track (reported; mixed protocols): MuSc / MuSc-V2 / SubspaceAD-T: MVTec AD 98.1,
VisA 94.1, BTAD 96.5, MPDD 79.0. Our measured AnomalyVFM alone already gives MPDD 85.7 (T0).
| # | Idea | Status and evidence | Next test (cost) |
|---|---|---|---|
| A1 | Fixed-weight fusion (E1, T0 F1) | ❌ MPDD −11.4, VisA +1.3 | none (kept as a baseline) |
| A2 | Agreement gate, pseudo-label gate (G1-G3) | ❌ T0b: G1 MVTec AD +1.24, BTAD −0.82 (rule failed); the gate cannot tell which model is wrong | none (kept as a baseline) |
| A3 | Bootstrapped normality: AnomalyVFM's most normal 20% of test photos become extra good photos (R_boot) | 🟡 T0b: MVTec AD +1.51 over Z (+2.29 over R_pca), BTAD −1.69 (BTAD 02 pseudo set 31/46 defective) | replaced by A9 |
| A4 | 💡 Iterated bootstrapping: fuse, re-pick pseudo-normals by the fused score, refit (2-3 rounds) | on hold: needs a clean pseudo-normal set first (A9) | with A9 |
| A5 | Pixel-level fusion of maps | 🟡 T0 (draw 42): P-AP +4.5 MPDD, +3.3 VisA; T0b: below R_pca on BTAD on all 5 metrics, mixed on MVTec AD | none; one model with good maps instead (V1, V2) |
| A6 | 💡 Reliability from ≥ 2 good photos: score each good photo with a subspace fitted on the others (real instance variation, not rotations), gate R with it | non-transductive answer to MPDD; T0's rotation null missed it (normal photos 8-12 null-SDs out) | Kaggle, k = 2/4, MPDD + VisA (~1 h) |
| A7 | Learned combination inside AnomalyVFM (V1) | 🟡 dev rule passed (k=1: MPDD +2.51, VisA +1.08 vs the better single model); held-out ❌ (V1b: MVTec AD +0.17, BTAD −2.43); re-weighting its photo evidence does not fix it (§9 "P3 + P7 result") | P2, P1 retrains (§9) |
| A8 | 💡 Three-detector label-free weighting: add a third, different detector (e.g. MuSc-style mutual scoring or AdaptCLIP zero-shot) and weight each by its accuracy estimated from unlabelled covariances (SML arXiv 1303.3257; SUMMA arXiv 1802.04684 for ranked scores, full text to read before building) | the only label-free way to tell which model is wrong; T0b's failures are all "who is wrong" cases | design + registry first; confirm on KSDD, KSDD2 + one new object set |
| A9 | 💡 Contamination-robust transductive normality: pseudo-normal set sized from the data (low mode of Z's scores, agreeing with R's low scores) or patch-level mutual scoring (MuSc, ICLR 2024; its consistent-anomaly failure, arXiv 2510.10456) | T0b: a fixed 20% exceeds the good photos in 4 of 18 classes | with A8 |
| B1 | 💡 Photometric views for SubspaceAD (brightness, contrast, gamma, specular-like highlights) next to rotations | targets the bracket failure without the test set | Kaggle, MPDD + VisA, 1-shot (~1 h) |
| B2 | SubspaceAD on AnomalyVFM's tuned features (S1, owner's 3rd choice) | ⏭ | Kaggle (~1 h) |
| B3 | Generated good siblings (S2, img2img) | ⏭ needs a generator (download may be ≥ 5 GB: ask) | later |
| B4 | 💡 Foreground-only image score (object mask from AnomalyVFM's own map or DINOv2's first PCA component) | MPDD/BTAD backgrounds vary; untested | add to B1 run |
| C1 | V2 sharper AnomalyVFM maps: multi-layer decoder + edge branch | ❌ 2026-12-09: `layers` P-AP MPDD −6.74, VisA −0.83; `edge` −0.30 / +0.31 (§7 "V2 results") | none |
| C2 | V3 pixel-exact masks + Dice term | 🟡 `mask` P-AP +0.89 / −0.16, AU-PRO@30 +0.90 / +1.08 (bar +1.0 missed by 0.11); `dice` ❌ (P-AUROC −19 / −17) | `mask` as its own ablation in V1's next retrain |
| C3 | V4 more synthetic data, longer training (6,400 of 56,406 samples used) | ⏭ | ~7 h retrain |
| C4 | AnomalyVFM image score from its own map (top-1% of the map + the summary-token score) | ❌ measured 2026-12-09 on P7 maps (`experiments/enhance/c4_mapscore/`): score / map max / score+max: MVTec AD 96.45 / 91.63 / 95.12, VisA 92.89 / 81.89 / 90.14, MPDD 85.73 / 74.08 / 82.14, BTAD 93.62 / 81.47 / 94.27, KSDD2 97.26 / 94.47 / 97.48: the maps are too noisy to rank photos | none |
| C5 | 💡 Test-time augmentation for AnomalyVFM (flips, 768 + 1024 px; RADIO is multi-resolution) | 🟡 measured on V1 with no photo (P3 size2, k = 0): MPDD +0.07, VisA +0.60, MVTec AD −0.10, BTAD +0.36; with photos it fails (§9) | only if a zero-shot entry needs +0.2 |
| C6 | Newer backbone (C-RADIOv4 is listed in RADIO's repo; DINOv3) | unverified availability and licence | docs check, then retrain |
| D1 | Higher Criticism image score (T1) | ⏭ on T0's saved patch maps | Kaggle CPU |
| D2 | Optimal transport for missing/extra parts (T2, MVTec LOCO) | ⏭ | Kaggle |
| E1 | AdaptCLIP: DINO/RADIO features in its reference branch (A1) | ⏭ | AdaptCLIP-Repro pipeline |
| E2 | MRAD memory on RADIO with synthetic anomalies (E7) | low priority | later |
Process lessons (apply everywhere): the Kaggle account runs at most 2 GPU notebooks at once; a stuck QUEUED run holds a
slot, the CLI cannot cancel it (the owner cancels in the browser; a re-push gets a fresh queue entry); every rule is
fixed in the registry before its data is seen, and any rule designed after seeing data is confirmed on untouched
datasets (T0 -> T0b pattern); smoke on real files first, then full.
Order after T0b (2026-12-08 21:30; T0b closed two-detector fusion; V2 smoke running since 21:12): V2 flags (owner's
order, 2 at a time), S1; A6 + B1 + B4 in one Kaggle run (the standard few-shot answer to MPDD); C4 + C5 (free, released
weights); A8 + A9 designed together, registry first, confirmed on untouched data with headroom.

## 9. Results-first plan (owner 2026-12-09: "actual meaningful enhances that actually improve results"; test data allowed)
Owner decision (2026-12-09): develop on the standard benchmark test sets, no pass/fail gates blocking ideas. Kept,
because it makes the gains believable, not because it limits them: one setting for every dataset (no per-class tuning),
honest reporting of the protocol, MVTec AD 2's hidden-label server as the final proof. Where the points are (V1, k=1, our
evaluator): MPDD bracket_brown 54.5 (all 51 defects are "parts mismatch" / "bend and parts mismatch": every patch looks
normal, only the shape differs; AnomalyVFM 44.0 on parts_mismatch, SubspaceAD 51.5); VisA pcb2 86.3, pcb3 86.4, macaroni2
87.1, pcb1 87.9 (SubspaceAD with mid-level DINOv2-G layers beats V1 on pcb1 89.7, pcb2 89.3, cashew 97.8). Root cause shared
by V1, SubspaceAD and PatchCore-style methods: each test patch is matched to its nearest patch anywhere in the good photo, so a
missing, moved, swapped or bent part (whose patches all look normal) is invisible. Bars to beat (§1, reported): R1 VisA 95.3,
MVTec AD 97.8, MPDD 84.6; R4 VisA 96.4, MVTec AD 98.0, MPDD 87.2. V1 today: R1 VisA 93.97, MPDD 88.23; R4 94.60, 89.81.
| # | Change (model) | Why it should work (our evidence) | Expected (estimate) | Cost |
|---|---|---|---|---|
| P1 | Position-aware comparison in V1: each query patch is also compared with the good photo's patch at the same place after a global alignment (best of rotated/flipped views, small search window), next to today's match-anywhere residual; trained with synthetic defects that only a good photo reveals (swapped, moved, duplicated, flipped or removed parts cut from the FLUX normal twins, exact masks) | the weakest classes are arrangement/shape defects that match-anywhere cannot see (bracket_brown at chance, PCB missing parts, transistor misplaced, cable swap, metal_nut flip) | largest upside: MPDD +2 to +5, VisA +1 to +2; uncertain | code + 1-2 retrains (3 h each) |
| P2 | Multi-level and whole-object comparison in V1: residuals at mid RADIO layers (e.g. blocks 12, 18) and between the summary tokens of the photo and the good photo (InCTRL's two ingredients, here trained on synthetic data only) | SubspaceAD's mid-layer features win on pcb1/pcb2/cashew; InCTRL uses both | VisA +0.5 to +1.5 | 1 retrain |
| P3 | Test-time pack for V1: more good-photo views (12-24 rotations + flips instead of 4), two input sizes (768 + 1024 px), k up to 8/16 | SubspaceAD uses 30 rotations; V1's gain keeps rising with k (MPDD 88.2 -> 89.8 from 1 to 4 photos) | +0.3 to +1 | evaluation only (~1.5 h) |
| P4 | Three training seeds of the best V1 and their average | needed anyway for headline numbers; seed averaging usually helps | +0.3 to +1 | 2 extra retrains |
| P5 | Longer training on more of the 56,406 synthetic pairs (today 6,400) | AnomalyVFM's scaling plot still rising at 10,000 (§2) | +0.3 to +1 | 1 long retrain (6-8 h) |
| P6 | Sharper maps (V2 flags; the winners go into V1) | AnomalyVFM's maps are noisy (C4) and weak (BTAD AU-PRO 62) | pixel AP/F1 +1 to +3 | queued |
| P7 | V1 with test photos as references (zero-shot transductive track): the most normal-looking test photos (by AnomalyVFM) serve as good photos, the photo itself excluded | V1's photo effect (+1.3 to +2.0) without any real good photo; match-anywhere is robust to a few defective patches | +0.5 to +1.5 in the Z-T track | evaluation only |
| P8 | Ensemble with SubspaceAD weighted by how well each model scores the other good photos (k >= 2, leave one out) | the two win on different classes (per-class table above); the weight comes from the good photos, not the test set | VisA +0.5 to +1 | evaluation only |
| P9 | Other models: AdaptCLIP with DINOv2/RADIO features in its reference branch; SubspaceAD with lighting views (B1) and RADIO features (S1) | CLIP patch features are blurry; SubspaceAD fails on shiny MPDD brackets | per model +0.5 to +2 | retrain / evaluation |
Dropped after measurement: fixed and gated fusion (T0, T0b), map-based image score (C4), P3's extra rotations and second
input size (below). Order: P2 then P1 (one retrain each, then together), P4 + P5 on the winner, P6 merged, P8, P9.

**P3 + P7 result (2026-12-09, Kaggle defectlens-v1c-pack v2, 126 min, evaluation only on V1's weights; exploratory;
outputs/enhance/v1c/full-v2/; rules of EXP-V1c-pack applied by `v1_goodphoto/pack/analyse.py` -> decision.json):** parity
exact (base rows = V1 run v3 on MPDD + VisA and = V1b on MVTec AD + BTAD; 288 + 288 rows, max difference 0.0). Image AUROC,
class mean, mean of 5 draws, MPDD / VisA / MVTec AD / BTAD:
- **P3 pack: no gain, pack = base.** 12 views per good photo instead of 4 (rot12): −0.13 to +0.08 per dataset at k = 1, 2, 4
  (dev −0.03 to −0.07). 768 + 1024 px averaged (size2): VisA +0.36 to +0.40, BTAD +0.37 to +0.50, but MPDD −0.25 to −0.52,
  MVTec AD −0.07 to −0.13 at k = 1-4 (dev +0.08 / −0.05 / −0.07: rule failed); 1024 px alone loses at k ≥ 1 (dev −0.45 to
  −0.66); at k = 0 (outside the rule) size2 gives +0.07 / +0.60 / −0.10 / +0.36. More real good photos keep helping where
  there is room: k = 0/1/2/4/8/16 MPDD 86.26 / 88.23 / 88.86 / 89.81 / 90.59 / 91.40, VisA 92.65 / 93.97 / 94.37 / 94.60 /
  94.92 / 95.14, MVTec AD 96.56 / 96.62 / 96.81 / 97.00 / 97.06 / 97.09, BTAD 93.77 / 94.93 / 94.75 / 94.92 / 94.91 / 94.72.
- **P7 zt: enters the Z-T track (k = 8, chosen on MPDD + VisA).** vs V1 with no photo: MPDD +3.48, VisA +2.04 (dev +2.76,
  class-bootstrap 95% CI +1.70 to +3.92), MVTec AD +0.19, BTAD +0.02; absolute 89.73 / 94.70 / 96.75 / 93.79, i.e. vs
  AnomalyVFM +4.00 / +1.81 / +0.30 / +0.17. On MPDD and VisA, 8 test photos that V1 itself finds most normal are worth about
  4 real good photos (89.81 / 94.60). 6.7-12.5% of those 8 photos are defective. Reported transductive targets (§8, mixed
  protocols) 79.0 / 94.1 / 98.1 / 96.5: ahead on MPDD and VisA, behind on MVTec AD (−1.35) and BTAD (−2.71).
- **Re-weighting V1's photo evidence: no held-out gain.** One weight λ on V1's extra logit, chosen on MPDD + VisA (base,
  k = 1 and 4): λ = 2 (1 = V1 as trained). At λ = 2, MVTec AD −0.24 / −0.10 / −0.02 and BTAD +0.13 / +0.34 / +0.25 at k =
  1 / 4 / 16, so V1b stays failed (k = 1: MVTec AD 96.38 vs AnomalyVFM 96.45; BTAD 95.06 vs SubspaceAD 97.36). Why: the
  photo evidence alone (max z) ranks photos poorly with one photo (77.0 / 86.0 / 78.6 / 78.1) and improves with more
  (k = 16: 92.5 / 91.4 / 86.2 / 83.1); a larger weight helps only MPDD at k ≥ 2 (+0.89 / +1.40 / +2.34 at k = 2 / 4 / 16).
  The small learned weight (§7) was not the main cause of V1b's failure; the evidence itself is weak at k = 1.
- **Where V1 loses on held-out (k = 1 vs the better single model, per class):** MVTec AD transistor 79.2 vs SubspaceAD
  93.7 (−14.5, about 1 point of the dataset mean), flat with more photos (80.3 at k = 16). By defect type (draw 42): bent_lead
  90.2, cut_lead 95.2, damaged_case 100.0, **misplaced 29.9** (k = 0: 36.1; k = 16: 31.7): photos with the transistor
  missing or moved score as more normal than good photos, and the good photo does not change that. BTAD 01 −2.7, 02 −3.6,
  03 −1.0; MVTec AD capsule −1.2 at k = 1 (+1.0 at k = 4). With MPDD bracket_brown (parts mismatch; 54.5 at k = 1, 62.1 at
  k = 16), the largest losses are missing or moved parts, which matching each patch to its nearest patch anywhere cannot see.
- **Decision (2026-12-09):** drop P3's rotations and second size; keep zt (k = 8) as V1's Z-T
  entry; P2 no longer rests on re-weighting: it adds whole-image evidence (the residual between the summary tokens of the
  photo and the good photo, aimed at missing parts) with an image-head weight that can move within 200 steps (V1's stayed
  near 0.009); P1 (position-aware comparison) follows; success for both is read first on transistor misplaced and
  bracket_brown.

**Probe result (2026-12-09, Kaggle defectlens-v1p-probe v2, 67 min, training-free on V1's weights; exploratory;
outputs/enhance/v1p/full-v2/v1p/decision.json; rule of EXP-V1p-probe applied by `probe/analyse.py`):** V1's scores equal
the pack run's on all 50,860 photo-settings (max difference 0.0). Image AUROC, class mean, mean of 5 draws, k = 1 / 4:
| Signal (alone) | MPDD | VisA | MVTec AD | BTAD | transistor 'misplaced' (k = 1) |
|---|---|---|---|---|---|
| V1 | 88.23 / 89.81 | 93.97 / 94.60 | 96.62 / 97.00 | 94.93 / 94.92 | ~30 |
| any (final layer, nearest token anywhere) | 78.36 / 89.18 | 91.06 / 93.02 | 96.41 / **98.56** | 94.91 / 95.89 | 77.8 |
| mid12_any | 72.91 / 81.95 | 90.33 / 92.79 | 95.66 / 97.33 | 96.38 / 96.66 | 94.6 |
| mid18_any | 77.38 / 88.39 | 92.93 / 94.69 | 96.60 / 98.37 | 95.84 / 96.58 | 80.4 |
| pos (same place) | 56.98 / 63.05 | 81.17 / 86.56 | 87.54 / 93.53 | 93.27 / 95.59 | 91.8 |
| sum (whole image) | 67.89 / 76.49 | 87.00 / 89.72 | 94.54 / 96.74 | 86.68 / 91.46 | 89.3 |
Registered rule: lam chosen on MPDD + VisA = 0.5 for any / sum / mid12_any / mid18_any and 0 for every same-place signal;
rule (a) passed for any, mid12_any, mid18_any (fused gains at lam 0.5: VisA +0.47 to +0.88, MVTec AD +0.39 to +0.68,
BTAD +0.60 to +1.00, MPDD −0.22 to +1.63; dev 95% CI at k = 1 still spans 0, e.g. mid18_any −0.87 to +1.28); rule (b) passed
for all eight (each alone sees 'misplaced' at 78-95 vs V1's ~30), so all are carried. Findings: (1) **V1 under-uses its
own comparison**: the raw nearest-token residual it already computes is a strong normality score on its own (MVTec AD k = 4
98.56, above every reported 4-shot value), but V1 feeds it to the image score only as a per-photo robust z (which removes
its level) through a head whose weights can move at most ~0.02 in training (§10.3), while the useful weight is 1-5 in
logit units. (2) **Same-place comparison sees misplaced parts but fails where objects move** (MPDD 57-63), so it adds
nothing as a global term (lam 0); it is only useful with an alignment check. (3) The whole-image summary distance is weak.
Exploratory, chosen after seeing data (not the registered rule): one global lam for the four datasets (best four-dataset
mean) gives V1 + 1 x mid12_any = MPDD 87.20 / 90.57, VisA 95.09 / 95.83, MVTec AD 97.54 / 98.08, BTAD 96.43 / 96.39; V1 + 5 x
mid18_any reaches MVTec AD 98.80 and VisA 96.26 at k = 4 but costs MPDD 5.6 at k = 1. Per class (mid12_any, lam 1, k = 1):
toothbrush +5.9, pcb3 +5.8, transistor +4.9 (misplaced 30.8 -> 47.4: still V1's prior dominates), BTAD 02 +2.7, metal_nut
+1.8 (100.0); losses where the good photo does not represent normal variation: MPDD bracket_white −6.3, bracket_black −4.8,
capsule −1.8. **Decision (2026-12-09):** W1 = V1's image head reads the raw residual statistics
(final layer and blocks 12, 18) at their own scale, with per-photo reliability features (the residual's median and spread,
and the alignment score for same-place evidence), a learning rate that lets their weights reach O(1), trained on synthetic
pairs only, so the weight is never chosen on a test set.

## 10. Plan to beat the best reported results (owner 2026-12-09: "I must beat highest results"; verify every failure)
**10.1 Scoreboard** (image AUROC. Reported = each paper's main result, mixed protocols
(2026-11-27) and arXiv abstracts read 2026-12-09; ours = measured, exploratory, one training seed, choices on test sets.)
| Setting | MVTec AD | VisA | MPDD | BTAD |
|---|---|---|---|---|
| R1 best reported | 97.8 UniVAD, Flownomaly | 95.3 Flownomaly (abstract) | 84.6 April-GAN | 93.4 AdaptCLIP |
| R1 V1 | 96.62 (−1.18) | 93.97 (−1.33) | 88.23 (+3.63) | 94.93 (+1.53; our SubspaceAD re-run 97.36) |
| R2 best / V1 | 98.4 Flownomaly / 96.81 | 96.1 Flownomaly / 94.37 | 86.6 MultiADS / 88.86 | 93.4 / 94.75 |
| R4 best / V1 | 98.5 Flownomaly / 97.00 | 96.4 INP-Former (Flownomaly 96.3) / 94.60 | 87.2 PromptAD / 89.81 | 93.3 / 94.92 |
| Z best / V1 k=0 | 94.9 AnomalyVFM / 96.56 | 93.6 / 92.65 | 85.5 / 86.26 | 96.3 Crane+ / 93.77 |
| Z-T best / V1 zt k=8 | 97.8 MuSc / 96.75 | 94.1 SubspaceAD-T / 94.70 | 79.0 MuSc-V2 / 89.73 | 94.8 MuSc / 93.79 |
Flownomaly's values are from its README (read 2026-12-09; 3 seeds, ± 0.3-0.9; WACV 2027; Apache-2.0 code, uv, DINOv2,
1/2/4 shots on MVTec AD, VisA, Real-IAD); not yet checked in the paper text. Gaps to beat at 1/2/4 shots: MVTec AD 1.2 / 1.6 /
1.5, VisA 1.3 / 1.7 / 1.8 points; MPDD is already ahead (+2.3 to +3.6), BTAD only against reported numbers.
Notes. (1) Our evaluation of AnomalyVFM's own released checkpoint differs from its paper (MVTec AD 96.45 vs 94.9, BTAD 93.62
vs 96.0), so a claim must compare baselines re-run under one protocol, not reported numbers. (2) 2611.38044
(training-free, DINOv2, common-mode suppression; Table 2 read 2026-12-09, 3 seeds) reaches 98.91 on MVTec AD only at
16 shots; at 1 shot it reports MVTec AD 96.35 and VisA 93.04, so it does not raise the R1-R4 bars. It targets our weak spot
("a defective component locally normal in appearance yet violating pose or layout"): removing each mid-layer token's
attended context ("spatial CM") added +0.90 I-AUROC at 1 shot on MVTec AD (95.35 -> 96.25), a cheap trick for W1. (3) Correction to §8: its transductive line used an ablation row of MuSc (98.1,
Table 3, r = {1, 3}) and a BTAD value (96.5) not found in its main tables; the main results are 97.8 and 94.8. (4) arXiv search
2026-12-01..09 (few/zero-shot, MVTec/VisA): no newer claim (PRESS-AD is anomaly-supervised; 2612.03819 is a review).
**10.1b W0c, checked bars (2026-12-10; supersedes the "best reported" rows above; every value read in the paper's own
table: `fewshot_bars_2026-12-10.csv` next to this file).** Image AUROC at 1 / 2 / 4 shots, best overall (best
without a large judge model): MVTec AD 98.1 / 98.6 / 98.9 VerdictAD + a detector, 9B decision model (97.9 ANoCo / 98.4
Flownomaly, ANoCo / 98.8 DictAS); VisA 95.9 / 96.5 / 96.9 VerdictAD (95.3 / 96.1 Flownomaly / 96.4 INP-Former); MPDD
84.7 GraphCore (quoted) / 86.6 MultiADS / 88.0 PromptAD (DictAS re-run); BTAD 96.2 / 95.6 / 96.5 DictAS. Our best
exploratory score (probe, V1 + 1 x mid12_any, k = 1 / 4): MVTec AD 97.54 / 98.08 (-0.56 / -0.82 overall; -0.36 / -0.72
without a judge), VisA 95.09 / 95.83 (-0.81 / -1.07; -0.21 / -0.57), MPDD 87.20 / 90.57 (+2.5 / +2.6), BTAD 96.43 /
96.39 (+0.23 / -0.11). Corrections: SubspaceAD's 1-shot MVTec AD 98.1 in the reported-results list is its tau-ablation table (main
table 97.1). Re-runs by other groups land 1-2 below several reported values (LocalSubspaceAD's re-runs: SubspaceAD 96.04,
UniVAD 96.06 vs 97.1 / 97.8 reported), so the gap under one protocol needs W0. VerdictAD is a plug-in on any detector
(code public): V1 + VerdictAD is a candidate, and a fair comparison must say which results use a 9B judge.
**10.2 Ceilings (label-based selection, not results).** Better of V1 and SubspaceAD per class at 1 shot: MVTec AD 97.98,
VisA 94.63, MPDD 88.76, BTAD 97.36. Per-photo fusion went higher than per-class selection (T0 VisA cross-fitted F1_knn
94.92, transductive F3 95.78; T0b MVTec AD B_F3 98.29). So the best reported numbers on MVTec AD and VisA are reachable
only by combining V1's knowledge of defects with a strong normality model photo by photo; picking a model per class is not
enough on VisA.
**10.3 Failure audit** (each re-checked 2026-12-09).
| Run | Bug ruled out by | Cause | A version that could still work | Verdict |
|---|---|---|---|---|
| T0 fixed fusion | sklearn recomputation equal to 1e-14 | SubspaceAD anti-informative on MPDD brackets; fixed weights cannot know | fusion learned inside V1 with a reliability signal (W2) | fixed weights retired |
| T0b gated fusion | Z equals P7 to every digit; hashes | two detectors cannot tell which is wrong; 20% pseudo-normals contaminated | 3-detector weighting, data-sized pseudo-normals (W5) | idea alive (W5) |
| C4 map score | released maps | maps too noisy | only with much better maps | retired |
| V1b held-out | parity gate; references = T0b's | photo evidence weak at k = 1 (max z alone 77-86); blind to missing/moved parts (transistor misplaced 29.9) | stronger evidence (W1) or normality branch (W2) | V1 as trained retired; family alive |
| P3 rot12 | parity exact | V1's 4 views already cover the right angles; nothing new | none | retired |
| P3 1024 px | parity exact | model tuned at 768; untrained 1024 shifts features (MPDD −0.5) | train at 1024 (~1.8x compute) | low priority |
| Re-weighting | logit parts rebuild V1 exactly | the evidence is weak, not under-weighted | none | retired |
| V2 layers | taps loaded and used (maps changed); training loss = base | raw mid-level features did not help the synthetic task and hurt real maps (shortcut on inpainting artefacts suspected, unverified) | mid-level comparison residuals (probe) | raw version retired |
| V2 edge | trained weights read | branch was on (median logit shift 0.23) but its largest weights hit Adam's step limit (0.018 of lr x steps = 0.020): cut short | 10x learning rate for new parts | retry only inside W1/W4 |
| V2 dice | formula read (`soft_dice`) | Dice over a whole micro-batch with normal photos (empty masks) is ~1 − 1/(sum p + 1): pushes every pixel to 0; weight 1.0 dominated | per-image Dice on defective photos, weight 0.1-0.5 | retry (W4) |
General finding: in the 200-step recipe a new zero-initialised weight can move at most ~0.02 (Adam, lr 1e-4); V1's image
head reached 0.0093, V2 edge 0.018. Every later retrain gives new parts a higher learning rate and logs their weights.
**10.4 What it takes.** The leaders on MVTec AD and VisA are normality models on frozen DINOv2 (Flownomaly, SubspaceAD,
INP-Former, UniVAD); they fail where normal photos vary (SubspaceAD MPDD 70.4) and know nothing about defects. V1 knows
defects (AnomalyVFM) but its use of the good photo is weak (1.2-1.8 points behind on MVTec AD and VisA). Per-photo
combination of the two kinds beat both in T0/T0b (§10.2), and fixed weights failed only where the normality model is
unreliable (MPDD). So the main bet is one model that has a strong normality branch, a defect prior, and learns from
synthetic data when to trust each; transistor 'misplaced' and BTAD are fixed by the normality branch (SubspaceAD
transistor 96.6 reported, 93.7 ours; BTAD 97.36 ours).
**10.5 Workstreams** (gains are estimates; every run gets a registry entry and rule first; free Kaggle unless stated).
| # | Work | Why (evidence) | Est. gain | Cost |
|---|---|---|---|---|
| W0 | Re-run the leaders under our evaluator, saving per-photo scores and maps: Flownomaly (Apache-2.0, uv; our V1 good photos, draws 42-46; 1/2/4 shots; MVTec AD, VisA, MPDD, BTAD), then MuSc, INP-Former, UniVAD where code runs | a claim needs one protocol (AnomalyVFM's own checkpoint differs by up to 2.4 between paper and our evaluator); the per-photo outputs feed W2 | none (truth) | 1-2 sessions per method |
| W1 | V1 retrain: the image head reads raw residuals (final, blocks 12 and 18) at their own scale plus per-photo reliability features (median, spread, alignment score), new parts at a learning rate that can reach O(1) weights; spatial context removal (2611.38044) and `mask` as separate flags | probe (§9): V1 + 1 x mid12_any training-free = MVTec AD 97.54 / 98.08, VisA 95.09 / 95.83 at k = 1 / 4 | to the level of the best reported (±0.5) without test-set weights | 1-2 retrains of 3 h |
| W2 | **V1-N: normality branch inside V1.** A frozen DINOv2 normality residual (SubspaceAD or Flownomaly style, from the good photos and their augmented views) enters V1's compare block and image head as maps; trained on the FLUX pairs with photometric and pose changes of the good photo so the model learns when the residual is unreliable (global mismatch) and when it marks a defect | §10.2 ceilings; T0/T0b per-photo fusion > both; T0 failure was reliability | VisA +1.5 to +3, MVTec AD +1 to +2, BTAD to ~97 (est.) | DINOv2 feature cache (1 session) + 1-2 retrains |
| W2a | Before W2, offline on the Mac: per-photo fusion of V1 and W0's Flownomaly scores with one global weight chosen on MPDD + VisA, plus a support-only reliability signal (score spread of augmented good-photo views) | answers in minutes whether W2's ceiling clears the bars | decides W2 | CPU minutes |
| W3 | Seeds and data on the winner (P4, P5): 3 training seeds (needed for headline numbers), 2-3x synthetic data | AnomalyVFM scaling still rising | +0.3 to +1 | 3-4 retrains |
| W4 | Pixel track: V1-N maps; per-image Dice on defective photos (weight 0.1-0.5); `mask` | V1's photo maps (+6.7 P-AP MPDD); dice failure was the formula | pixel AUROC/AU-PRO towards Flownomaly's 98.0 / 98.7 | inside W2 runs |
| W5 | Transductive tracks: zt + data-sized pseudo-normal sets (A9) + 3-detector label-free weighting (A8: V1, a normality model, MuSc-style mutual scoring) | T0b B_F3 98.29 on MVTec AD; contamination diagnosed | Z-T MVTec AD >= 97.8, BTAD >= 94.8 (est.) | Mac + 1 session |
| W6 | Final proof: MVTec AD 2 hidden-label server (ask the owner before submitting), Real-IAD later | owner rule | - | later |
**10.5b Added 2026-12-10 (owner: "add both"; "best final results, meaningful, verify everything to the max").**
| # | Work | Why (evidence) | Est. gain | Cost |
|---|---|---|---|---|
| W0c | **Rebuild the scoreboard first**: every method, MVTec AD / VisA / MPDD / BTAD at 1/2/4 shots, main configuration only, each top number checked against the paper's own text (table, protocol, auxiliary data, resolution, seeds); ablations and mislabelled settings excluded with a reason | the 2026-12-09 table missed DictAS (DictAS paper, Tables 12-14, aux VisA, 5 runs: BTAD 96.2 / 95.6 / 96.5, MVTec AD 96.1 / 97.4 / **98.8**; paper text re-check pending): BTAD is NOT ahead (V1 94.93 < 96.2) and the MVTec AD 4-shot bar is 98.8, not 98.5. Cause: the earlier table kept only each paper's main rows, and some papers' own rows were filed as comparisons | none (truth) | Mac, 1 session |
| W0c' | **Review the team's code and numbers before they enter the scoreboard** (owner 2026-12-10): ~/Downloads/Comparison — SubspaceAD notebooks (official recipe; 6-dataset benchmark with per-class results and fingerprints), MRAD-CLIP notebooks (baseline, reverse VisA, extra datasets, KSDD2) with their FINAL_AUDIT_REPORT.md; check against the official code and paper, test sets and masks, k-shot sampling and seeds, metric code, leakage; re-derive a sample of numbers from their saved outputs; an independent second review. Latest code (checked 2026-12-10): 6 PUBLIC Kaggle notebooks of ahmed03aymann (mrad-baseline-gpu, mrad-reverse-visa-gpu, mrad-extra-datasets-groupb-gpu, mrad-analysis-visuals-cpu, subspacead-official-final, subspacead-official-visual-eval672-and-impl; `kaggle kernels pull`), public HF model ezzkeleg/mrad-visa-to-mvtec; no GitHub repos of theirs found (only upstream MRAD, SubspaceAD, MPDD, VisA links); the 6-dataset SubspaceAD benchmark notebooks are not on a Kaggle account we found (ask the owner). Our own SubspaceAD 1-shot re-run (T0/T0b R_pca, our good photos) is within 0.16-0.23 of theirs on all four datasets (70.44/92.56/95.67/97.36 vs 70.60/92.74/95.84/97.12), not equal (corrected 2026-12-10). INDEPENDENT REVIEW DONE 2026-12-10 (each major item still checked by hand): SubspaceAD both suites usable with caveats (official recipe; test ids/labels = our P7; own 5 support draws, fp16 features; their '0-shot' rows are TRANSDUCTIVE, regime T; medical rows not usable); MRAD-CLIP/FT usable with caveats for image metrics (team retrain with paper-text settings, not release weights); MRAD PRO not comparable (official PRO code flawed: recompute with fullmetrics); AdaptCLIP and AnomalyVFM workbook rows not usable until traced to their repro runs | team baselines are only as good as their code; the owner notes it may be outdated | none (truth) | Mac, part of W0c |
| W0b | **AnomalyVFM's own few-shot version as a baseline**: 50 extra training iterations on the k good photos of each product, no new parts (anomalyvfm-2026 §5.5, Table 4: MVTec AD 97.2 / 97.9 / 98.2, VisA 93.8 / 94.2 / 94.5). Its code is not released and the paper leaves the objective and trained parts unspecified, so we rebuild our best reading of it and label it so | the same base model; the closest competitor to V1 | none (truth) | per product and draw, Kaggle |
| W7 | **V1 + per-product fine-tuning** on the good photos (W0b's step applied to V1 / W1): AnomalyVFM's own adaptation gains +2.3 / +3.0 / +3.3 over its zero-shot on MVTec AD (paper) where V1 gains +0.2 / +0.4 / +0.6 (ours); V1 gains more on VisA (+1.1 / +1.5 / +1.7 vs +0.2 / +0.6 / +0.9). Combining the two could keep both | MVTec AD +1 to +2.5 (est., from the paper's adaptation gain) | test after W1; GPU per product and draw |
What counts as meaningful (the bar every idea is judged by): beat the best reported few-shot results on the four benchmarks under one protocol, with the strongest competitors re-run by us (Flownomaly, SubspaceAD, AnomalyVFM's few-shot, DictAS if its code runs), 3 training seeds, paired bootstrap intervals, held-out confirmation and the MVTec AD 2 hidden-label server; one model for 0-4 good photos; robustness where the leaders fail (MPDD pose).
**W1 result, rawrel (2026-12-10, Kaggle hamadacghcvg/defectlens-v1d-rawrel v1, 5.26 h, exploratory; rule by
w1/analyse.py, outputs/enhance/v1d/rawrel/decision.json): FAILED, cause measured.** Four-dataset image AUROC W1 vs V1:
k=0 85.51 vs 92.31 (stop rule: every dataset off by >1), k=1 89.54 vs 93.44, k=2 91.75 vs 93.70, k=4 93.11 vs 94.08
(MPDD 92.80 vs 89.81 and VisA 94.99 vs 94.60 up; MVTec AD 95.19 vs 97.00 and BTAD 89.45 vs 94.92 down). Cause (from the
saved logit parts): the original image predictor got weaker (k=0 alone 85.51 vs V1's 92.31: MPDD 77.87, VisA 81.53) while the
mask loss stayed identical to V1 (0.108 vs 0.108) and the image loss fell (0.050 vs 0.053): the fast head (lr 2e-2) took
over the image decision on training photos with a good photo, so the predictor stopped learning (co-adaptation). The head
itself carries signal: alone at k=4 MPDD 91.67, VisA 94.46 (k=1: 81.14 / 91.94); transistor 'misplaced' +15 to +27.
V1's own logit + W1's head (untuned sum, exploratory): k=4 94.73 (+0.65; MPDD 93.50, VisA 96.15, MVTec AD 96.68, BTAD 92.59),
k=1 92.29 (-1.15). Pixel metrics fell slightly (decoder unchanged by design; BTAD P-AP -4.6 at k=1). Head weights reached
0.43 (max |w|), i.e. the learning-rate fix worked. NEXT (W1b): decouple - the predictor and compare block train exactly as
in V1 (their own loss), the head trains on top of the detached V1 logit (loss on p.detach() + extra.detach() + head), so
k=0 equals V1 and the head adds only what is missing; then check BTAD (the head over-trusts perfectly aligned synthetic
twins) - candidate fixes: misaligned/relit twins for the head, the head's weight gated by the median/MAD reliability.
**W1b result (2026-12-10, Kaggle hamadacghcvg/defectlens-v1d-w1b, 3.39 h, EXP-V1e-w1b, exploratory; rule by
w1/analyse.py, outputs/enhance/v1e/full/decision.json): NOT PROMOTED, cause measured.** Four-dataset image AUROC W1b vs V1
(paired class bootstrap 95% CI): k=0 92.31 = 92.31 (exact, every dataset: V1 untouched), k=1 91.26 vs 93.44 (-2.18
[-3.30, -1.12]; MPDD 81.79 vs 88.23, below the reported 84.6), k=2 92.92 vs 93.70 (-0.78 [-1.73, 0.12]), k=4 94.15 vs
94.08 (+0.07 [-0.72, 0.86]; BTAD +0.71 [0.17, 1.73]); transistor 'misplaced' +8 to +9 at k=1-4. Cause (analyse.py
"signals": each input's own test AUROC from the saved per-photo features): every one of the 6 inputs ranks the test
photos well on its own (four-dataset k=4: final_top1 94.17, block18_top1 94.51, block18_max 94.19, all >= V1's 94.08;
MVTec AD final_top1 98.56 vs V1 97.00; k=1 88.3-90.7, below V1 because of MPDD 72.9-79.6), but the trained head alone
scores only 73.39 / 79.62 / 84.37 at k=1/2/4: it gave negative weights to inputs that all rank positively (final
[-0.269, 0.051], block12 [-0.181, 0.241], block18 [-0.050, 0.275]; weight sum 0.07). Training log: V1 frozen already fits
its training pairs (W1b's loss 0.048 at step 0, ~0.04 at the end; V1's own image loss ended at 0.053), so the head gets
little signal; its weights wandered (all positive at steps 50-100, sums 0.67-0.76; mixed signs by step 199). Reading:
a second-stage model trained on the pairs its base model already fits learns contrasts of the synthetic pairs, not "more
residual = more anomalous" (standard stacking lesson: train the stacker on data the base did not train on; hypothesis,
not yet tested). W1's joint head (sum 0.63) transferred better: V1 + rawhead's head 93.45 / 94.78 / 95.52. Caution: the
per-input test table has now been seen, so choosing an input or weight from it is test-informed; W2 must fix such
choices a priori (sign constraint, equal weights, or out-of-sample pairs) and confirm on data not yet looked at.
W1 is closed: rawrel failed, rawhead and W1b not promoted. Candidate W2 designs from this: (a) head weights
>= 0 (a larger residual is never evidence of normality), (b) head trained on FLUX pairs outside V1's 6,400-draw sample (pool size and fetch cost not yet checked),
(c) no training: V1's logit + a fixed-weight residual score; the owner sees the design first (2026-12-10).
**Step 2 = EXP-V1f-cal (owner 2026-12-10 "do the steps in order"; design fixed before data, registry).**
Training-free: V1 + lam x s / mu, where s is a test photo's raw residual (block12_top1 primary) and mu is the same residual
measured between the GOOD photos only - leave-one-out among the k good photos (k >= 2) or 4 nuisance copies of each
(rotation within 10 degrees, centre crop 0.86, brightness and contrast 0.8-1.2; any k). A class whose good photos already
differ a lot (MPDD brackets) gets a small weight, one whose good photos agree gets a large one; no test photo or label is
used. GPU part (w1.py TRAIN = 'calib', ~0.5 h, eval only) computes only the good-photo statistics; the fusion runs on the
Mac from W1b's saved scores (w1/cal_analyse.py; reproduces the probe's V1 + 1 x mid12_any exactly). Baseline U = the
probe's plain fusion with its lam chosen the same way (MPDD + VisA). Results go below when the run ends.
**Step 2 result (2026-12-10, Kaggle hamadacghcvg/defectlens-v1d-cal v1, 24 min, 7,380 good-photo rows, self check
0.0003; rule by w1/cal_analyse.py, outputs/enhance/v1f/full/decision.json; exploratory): PROMOTED by the registered rule,
but SMALL, and not by the expected mechanism.** Four-dataset image AUROC, mean over k (primary block12_top1, lam chosen on
MPDD + VisA): V1 93.74; U (lam 0.5) 94.46; C_aug (lam 0.25) 94.60 (+0.14 vs U, CI four [-0.09, 0.36], held-out +0.28
[0.13, 0.45], worst dataset-k -0.41); C_loo (k = 2, 4; lam 0.25) +0.13 vs U [0.06, 0.21]. Second view (one lam over all
four datasets, owner rule 12-09; global_lam_view.json): C_aug -0.06 vs U (no gain), C_loo +0.07 [-0.03, 0.16] (held-out
+0.16 [0.07, 0.25]). So leave-one-out calibration is a small, consistent gain at k >= 2; nuisance-copy calibration is not
robust. Expected mechanism NOT confirmed: the MPDD brackets got worse with C_aug at k = 1 (bracket_black 88.4 -> 86.5,
bracket_white 85.3 -> 83.4); the gains come from MVTec AD, BTAD and VisA. Best exploratory numbers so far (signal and lam
picked after seeing test data): block18_top1 C_loo, one lam: k = 2 / 4 MVTec AD 98.19 / 98.73, VisA 95.97 / 96.28, BTAD
96.52 / 96.77, MPDD 88.97 / 91.24; k = 1 (U, block12, lam 1): 97.54 / 95.09 / 96.43 / 87.20. Against the checked bars
(10.1b): MVTec AD k = 4 98.73 vs 98.9 (VerdictAD, 9B judge) / 98.8 DictAS / 98.7 ANoCo; VisA k = 4 96.28 vs 96.9 / 96.4;
BTAD and MPDD ahead. Carried forward: C_loo at k >= 2 (consistent in both views); C_aug not adopted as a default.
**Step 2b = EXP-V1g-scorers (owner 2026-12-10 "run it before step 3").** One evaluation-only pass over V1's
tokens (final, blocks 12, 18) comparing training-free few-shot scorers: nearest match (ours), SubspaceAD PCA residual,
LocalSubspaceAD (k-means + one PCA per cluster), ANoCo graph energy; banks with V1's 4 views and with SubspaceAD's 30
rotations; each alone and fused with V1's logit (lam on MPDD + VisA). Why: on DINO features these beat nearest match by
1-2 points in their papers; on V1's defect-tuned tokens the gain is unknown (our nearest match alone already reaches MVTec
AD 98.56 at k = 4). Registry and rule written before any code.
**Step 2b result, stage 1 (2026-12-10, Kaggle hamadacghcvg/defectlens-v1d-sc v1, 2.93 h, draw 42, 36 classes x 24
combinations x 2 statistics; rule by w1/scorers_analyse.py, outputs/enhance/v1g/stage1/decision.json; exploratory): NO
SCORER BEATS NEAREST MATCH once fused with V1.** Four-dataset image AUROC, mean over k = 1, 2, 4 (V1 alone 93.57): best knn
(mid-layer average, V4 views, max) fused 94.61; LocalSubspaceAD (block 18, v4, top-1%) 94.61 (+0.00, CI [-0.31, 0.31]);
ANoCo (mid, v4) 94.25 (-0.36 [-0.91, 0.09]); SubspaceAD PCA (block 18, v4) 93.93 (-0.68 [-1.40, -0.03], held-out
significantly worse). ALONE (without V1) the statistical scorers are better than knn: LocalSubspaceAD 92.25, ANoCo 92.11 vs
best knn alone 91.74, consistent in sign with their papers but small, and the edge vanishes after fusion with V1 (V1's logit
already carries what they add). SubspaceAD's 30 rotations never helped (v4 >= r30 for every scorer). The middle-layer
average (blocks 9-15) is the best knn layer for fusion. Reading: on V1's defect-tuned tokens the choice of normality scorer
is not where the gap to the leaders is. Stage 2 (5-draw confirmation) dropped: no candidate has a plausible gain (best
upper bound +0.31); the ~2 GPU hours go to step 3. Limit: ANoCo was run without its 25 paired test-time augmentations.
**Quick check #3 result (EXP-V1j-zt-addon, 2026-12-10/11, Kaggle hamadacghcvg/defectlens-v1d-zt v2, 0.69 h, all 36
classes; rule by w1/zt_analyse.py, outputs/enhance/v1j/decision.json; exploratory): PROMOTED.** The add-on (knn residual
against the references, block 12 top-1%, lam 0.5 chosen on MPDD + VisA) on top of V1 zt (test photos as references, no real
good photo): four-dataset gain +0.46 (paired class-cluster bootstrap 95% CI [+0.07, +0.77]), held-out pair +0.67 [+0.38,
+0.94], worst dataset x k -0.82 (limit -1.0). k = 8: MVTec AD 97.17 (V1 zt 96.75), VisA 95.40 (94.70), MPDD 89.82 (89.73),
BTAD 94.71 (93.79). Against the reported transductive bests (§8, mixed protocols, not re-read): VisA +1.3 (94.1), MPDD +10.8
(79.0), BTAD -0.09 (94.8), MVTec AD -0.63 (97.8). Six of the eight registered signals pass the rule; the last-layer ones do
not (CIs touch 0). Full v1 had run out of host RAM on BTAD 03 (fix: chunks of 64, bit-identical).
**10.6 Order.** Kaggle slot A: W0 Flownomaly smoke, then full. Slot B: W1 retrain (design from the probe). Then W2a on
the Mac with W0's scores; W2 if W2a clears the bars; W3 on the winner; W4 inside W2; W5 in parallel on the Mac; W6 last.
Not pursued, with reasons in §10.3: fixed fusion weights, C4, rot12, re-weighting, raw mid-level decoder features.
