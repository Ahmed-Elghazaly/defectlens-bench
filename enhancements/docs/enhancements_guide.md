# DefectLens enhancements: a detailed guide (7 chosen topics)

Purpose: the owner's own guide to the enhancements chosen on 2026-12-10 (topics 1, 2, 4, 6, 9, 10, 15 of the list in chat),
written to be understood without the rest of the project. Every number below comes from a recorded run (sources at the end of
each section). All results are **exploratory**: one training seed, development on the standard test sets (owner rule
2026-12-09), and not yet confirmed on fresh data.

Story order (the order we did them): **T0 fusion (10) → map score (15) → V1 (1) → test-time pack (9) → transductive
references (4) → residual add-on (2) → sharper training masks (6).**

---

## 0. Words and the base model, once

**Good photo.** A photo of a normal (defect-free) part of the same product, given to the model as a reference. **k** = how many
good photos (k = 0 means none: "zero-shot"; k = 1, 2, 4: "1-shot", "2-shot", "4-shot").
**Draw.** Which good photos are picked: we repeat every test with 5 different random picks (seeds 42-46) and average.
**Datasets.** MVTec AD (15 products), VisA (12), MPDD (6 metal parts, varied poses), BTAD (3). "Dev" = MPDD + VisA (used to
choose settings); "held-out" = MVTec AD + BTAD.
**Image AUROC** (the main number). For one product: the chance that a random defective photo gets a higher score than a random
normal photo (100 = perfect ranking, 50 = coin flip). We average it over the products of a dataset ("class mean").
**Pixel metrics** (where the defect is): pixel AP (precision of the defect map), pixel F1-max, AU-PRO@30 (how well each defect
region is covered before 30% of normal pixels are falsely flagged).
**Logit / score.** The model's raw anomaly number before it is turned into a probability; higher = more defective.

**AnomalyVFM (our base model, CVPR 2026).** Input: one photo resized to 768 × 768.
1. **Encoder:** RADIO ViT-Large (24 transformer blocks). It cuts the photo into a 48 × 48 grid of 16 × 16-pixel squares
   (2,304 squares) and turns each into a **token**: a list of 1,024 numbers describing that square. It also makes 3
   "summary" tokens for the whole photo. The original encoder weights are frozen; small **DoRA adapters** inside it are trained.
2. **Decoder:** turns the 2,304 tokens into a **defect map** (where).
3. **Predictor:** a small linear head on the 3 summary tokens → the **image score** (whether).
4. **Training:** on synthetic photos (made by an image generator, FLUX): each has a fake defect painted in and a mask of where
   it is. Code configuration: 6,400 samples, 200 steps of 32, AdamW, learning rate 1e-4.
5. **No good photos at all:** it judges every photo alone.

Its measured zero-shot image AUROC (our evaluator): MVTec AD 96.45, VisA 92.89, MPDD 85.73, BTAD 93.62.

---

## 10. T0: mixing AnomalyVFM with SubspaceAD using fixed weights ❌

**The idea in one line.** Two very different models make different mistakes; add their scores with fixed weights and the sum
should beat both.

**Why we tried it.** AnomalyVFM knows what defects look like but never sees a good photo. SubspaceAD (CVPR 2026, few-shot) knows
only what *normal* looks like, from the good photo. On VisA they are about equally good, so a mix looked promising.

**How it works.**
1. **Z** = AnomalyVFM's zero-shot score (released checkpoint).
2. **R** = SubspaceAD's 1-shot score, official recipe: DINOv2-G encoder at 672 px, middle layers averaged; the 1 good photo
   plus 30 rotated copies → fit a PCA "shape of normal" (99% of the variance); a test square's score = its distance from that
   shape; image score = mean of the worst 1% of squares.
3. The two scores live on different scales, so R is first put on a common scale with a "null" built from the good photo
   alone: fit on half of its 31 views, score the other half; R is expressed as "how many null standard deviations above
   normal".
4. **F1 (the main test)** = a logistic regression on [Z, scaled R] whose 2 weights are fitted on the *other* dataset (weights
   learned on VisA are used on MPDD and vice versa), so no label of the tested dataset is used.
5. Also reported: F3 = average of each photo's rank under Z and under R within its product (transductive: uses the unlabelled
   test set).

**Made-up example.** A normal bracket photo: Z says 0.2 (normal), R says "+11 SDs" (very abnormal: this bracket sits at a new
angle). F1, with weights learned on VisA where R is reliable, trusts R → the normal bracket gets a high score → ranked above
real defects.

**What ran.** Kaggle `defectlens-t0-fusion` v3, 74 min, MPDD + VisA, 5 draws. No training (scores reused, R computed).
Kill rule written before: F1 must beat the better single model by ≥ 1.0 on one dataset and lose nowhere by > 0.5.

**Results (image AUROC, mean of 5 draws).**

| | Z (AnomalyVFM) | R (SubspaceAD 1-shot) | F1 fixed mix | F3 rank mix (transductive) | best of the two, per photo (oracle) |
|---|---|---|---|---|---|
| MPDD | 85.73 | 70.44 ± 2.19 | **74.31** (−11.42) | 80.91 | 87.31 |
| VisA | 92.89 | 92.56 ± 0.68 | **94.18** (+1.29) | 95.78 | 94.50 |

Pixel maps (draw 42) did improve with fusion: pixel AP MPDD 39.4 vs 34.9, VisA 39.9 vs 36.5; AU-PRO@30 95.7 vs 94.5 and 96.5
vs 96.2.

**Why it failed (measured).** On MPDD's shiny brackets SubspaceAD is *worse than a coin flip*: bracket_white 36.5 (it ranks
normal photos above defective ones), bracket_black 58.9. Normal MPDD test photos sit 8-12 null-SDs above the good photo's own
null (VisA: 1.4-4.9), because a single good photo cannot show how much a loosely placed metal part varies. The two datasets
want opposite weights (MPDD trusts R 0.04 relative to Z, VisA 0.49), so any fixed weights fail one of them: bracket_white went
from Z 88.0 to F1 45.4. No bug: an independent re-computation matched to 1e-14.

**Lesson kept.** Fixed weights cannot know *when* the good-photo evidence is unreliable. This led to V1 (let a model learn the
combination) and much later to calibration by the good photos' own variation.
Source: ENHANCE.md §5 "T0 result" and "T0 diagnosis"; outputs/enhance/t0/full-v3/.

---

## 15. C4: scoring the whole image from AnomalyVFM's own defect map ❌

**The idea.** AnomalyVFM decides "defective or not" from its 3 summary tokens only; its defect map is used just for
localisation. A tiny defect (a PCB pin, a screw thread) lights up a few map pixels but may be diluted in a global summary.
Other methods (MRAD, AdaptCLIP) add the map's peak to their image score. Maybe AnomalyVFM should too.

**How it works (no training, no GPU).** For each test photo, from AnomalyVFM's saved outputs (scores and 256 × 256 maps):
- **score** = its normal image score;
- **map max** = the hottest pixel of its defect map;
- **score + max** = both added (both are in [0, 1], so no weight to fit).
(The script also computed the mean of the map's top 1% and a rank average; our record lists the three above.)

**Made-up example.** A normal capsule with a reflection: score 0.10 (correctly normal), but the reflection makes one map pixel
0.95 → map max ranks this normal photo above a real crack whose map peaks at 0.80.

**Results (image AUROC; released AnomalyVFM, zero-shot).**

| Dataset | score | map max | score + max |
|---|---|---|---|
| MVTec AD | **96.45** | 91.63 | 95.12 |
| VisA | **92.89** | 81.89 | 90.14 |
| MPDD | **85.73** | 74.08 | 82.14 |
| BTAD | 93.62 | 81.47 | **94.27** |
| KSDD2 | 97.26 | 94.47 | **97.48** |

**Why it failed.** AnomalyVFM's maps are noisy: normal photos also get hot pixels (reflections, edges, textures), so the map's
peak ranks photos much worse than the summary score, and adding it drags the score down on the three main datasets. It only
helps slightly where defects are big and backgrounds clean (BTAD +0.65, KSDD2 +0.22). AnomalyVFM's own map quality confirms
this (our benchmark: pixel AUROC 92.05 on MVTec AD, AU-PRO@30 62.17 on BTAD, both weak).

**Lesson kept.** Use the map for the image score only once the maps are much better; this is one reason we later tried
sharper maps (topic 6).
Source: ENHANCE.md §8 row C4; experiments/enhance/c4_mapscore/.

---

## 1. V1: letting AnomalyVFM look at good photos 🟡 (works on dev, failed its held-out check)

**The idea.** Give AnomalyVFM what a human inspector has: a good photo of the same product to compare against, inside the
model, and train the model to use it. One model for k = 0 (no photo) up to any k.

**How it works at test time.**
1. Take k good photos; each is also turned 90°, 180°, 270° (4 views), so parts can match even if rotated.
2. Encode every view with the same encoder → the **bank**: k × 4 × 2,304 tokens.
3. Encode the test photo → 2,304 tokens q.
4. **Compare block** (new, trained), for each test token q:
   - find the most similar bank token r* anywhere in the bank (cosine similarity);
   - **residual** s = 1 − cos(q, r*) (0 = identical);
   - z = s rescaled within this photo: (s − median s) / (1.4826 × MAD s), i.e. "how unusual is this square *relative to the
     rest of this photo*";
   - correction c = W2 · GELU(W1 · [q − r*; z]) (a small 2-layer network, 1025 → 256 → 1024); the decoder reads q + c.
5. Image score = predictor(summary tokens) + w₁ · (mean of the top 1% of z) + w₂ · (largest z).
6. With k = 0 the block is skipped (c = 0, no extra term): V1 = AnomalyVFM.
**Zero start:** W2, w₁, w₂ start at exactly 0, so before training V1 is AnomalyVFM, and it only uses the comparison where
training finds it useful.

**How it was trained.**
- Data: the same 6,400 synthetic samples as AnomalyVFM, same order, same loss, same seed (12).
- Good photo of a defective training image = its **clean twin** (the same picture before the defect was painted); of a normal
  image = **itself**. In both cases it is randomly rotated (any angle half the time, otherwise ±10°), cropped (70-100% of the
  area), recoloured and blurred, so it never matches pixel by pixel, like a real, different good photo.
- 30% of the time no good photo, so k = 0 keeps working.
- Trained: compare block, DoRA adapters, decoder, predictor. Frozen: RADIO's original weights.
- 200 steps of 32 on 2 × T4 (Kaggle), 153 min of training (46 s/step); loss 2.256 → 0.169; the compare block's output weight
  grew 0 → 1.13.

**Made-up example.** A bottle with a chip: 2,300 squares match the good bottle well (s ≈ 0.05); the 4 chip squares match
nothing (s ≈ 0.4) → z of those squares is huge → the decoder's map lights up at the chip, and the image score rises a bit.

**Results, development (MPDD + VisA; rule written before: beat the better single model at k = 1 with a confidence interval
above 0).**

| | AnomalyVFM | V1 k=0 | V1 k=1 | V1 k=2 | V1 k=4 |
|---|---|---|---|---|---|
| MPDD | 85.73 | 86.26 | **88.23** (+2.51, CI +0.96 to +3.99) | 88.86 | 89.81 |
| VisA | 92.89 | 92.65 | **93.97** (+1.08, CI +0.36 to +1.85) | 94.37 | 94.60 |

- Not explained by retraining: the same recipe retrained without the block gives 85.79 / 92.86.
- The photo also sharpens maps: pixel AP k=1 minus k=0 = MPDD +6.7, VisA +4.1 (MPDD pixel AP 40.4 vs AnomalyVFM 34.9).
- Per class at k=1: all 6 MPDD products ≥ 0 (bracket_brown +5.2, metal_plate +4.3); 9 of 12 VisA products up.

**Results, held-out check (V1b; MVTec AD + BTAD; same rule; evaluation only, 35 min) → FAILED.**

| | better single model | V1 k=1 | V1 k = 0 / 1 / 2 / 4 |
|---|---|---|---|
| MVTec AD | AnomalyVFM 96.45 | 96.62 (+0.17, CI −0.12 to +0.47; needed +1.0) | 96.56 / 96.62 / 96.81 / 97.00 |
| BTAD | SubspaceAD 1-shot 97.36 | 94.93 (−2.43, CI −3.56 to −1.58) | 93.77 / 94.93 / 94.75 / 94.92 |

**Why (measured).**
1. The image score barely reads the photo: w₁, w₂ ended training at **0.0093 and 0.0076** (zero start, Adam with learning
   rate 1e-4 moves a weight at most ~0.0001 per step → at most ~0.02 in 200 steps). The block mostly sharpened the *maps*,
   which the image score never reads.
2. Even the photo evidence itself (largest z alone) is weak with 1 photo (MPDD 77.0, VisA 86.0, MVTec AD 78.6, BTAD 78.1),
   because z throws away "how different is the photo overall".
3. Matching each square to its nearest square *anywhere* cannot see missing or moved parts: MVTec AD transistor "misplaced"
   defects score 29.9 (more normal than good photos), flat with more photos.

**Lesson kept.** V1's comparison is real but under-used; this diagnosis led directly to the residual add-on (topic 2).
Source: ENHANCE.md §7 "V1 result", "V1b result", §9 "P3 + P7 result"; experiments/enhance/v1_goodphoto/README.md.

---

## 9. The test-time pack: more views and bigger images, no retraining ❌ (tiny gains only without photos)

**The idea.** Free improvements at test time: (a) **rot12** = 12 rotated views of each good photo instead of 4 (SubspaceAD uses
30 rotations); (b) **s1024** = run V1 at 1024 px instead of 768 (64 × 64 squares instead of 48 × 48, so small defects cover more
squares); (c) **size2** = average V1's scores and maps at 768 and 1024 px. (We did not test flips.)

**How it works.** Same V1 weights; only the inputs change. size2 needs no extra model pass beyond s1024: it averages the two
variants' probabilities photo by photo (and their maps).

**What ran.** Kaggle `defectlens-v1c-pack` v2, 126 min, evaluation only, all four datasets, 5 draws, k = 1, 2, 4 (and 8, 16
for the base). Parity check first: the base rows equal V1's earlier runs exactly (difference 0.0 on 576 rows).

**Results (image AUROC change vs V1 base, k = 1-4).**
- rot12: −0.13 to +0.08 per dataset → nothing (V1's 4 right-angle views already cover rotations).
- size2: VisA +0.36 to +0.40, BTAD +0.37 to +0.50, but MPDD −0.25 to −0.52, MVTec AD −0.07 to −0.13 → dev mean +0.08 / −0.05 /
  −0.07 at k = 1 / 2 / 4: rule failed.
- s1024 alone: loses at every k ≥ 1 (dev −0.45 to −0.66): the model was trained at 768 px, and its tokens shift at 1024.
- Without good photos (k = 0, outside the rule) size2 gives MPDD +0.07, VisA +0.60, MVTec AD −0.10, BTAD +0.36.
- Useful side result: **more real good photos keep helping** where there is room: k = 0/1/2/4/8/16 → MPDD 86.26 / 88.23 / 88.86
  / 89.81 / 90.59 / 91.40, VisA 92.65 / 93.97 / 94.37 / 94.60 / 94.92 / 95.14 (MVTec AD and BTAD flatten after k = 4).

**Why it failed.** Rotations add nothing new; a second size helps where defects are tiny (VisA, BTAD) but hurts where the
model's 768-px training matters (MPDD, MVTec AD), so the average is about zero.
**Lesson kept.** Drop rotations and the second size; train at 1024 px only if ever worth ~1.8× the compute.
Source: ENHANCE.md §9 "P3 + P7 result"; experiments/enhance/v1_goodphoto/pack/.

---

## 4. Transductive references: the test set's most normal-looking photos as good photos ✅ (its own category)

**The idea.** In the "zero-shot transductive" setting no good photo is given, but all of a product's unlabelled test photos
are visible together (a recognised setting: MuSc, SubspaceAD's "batched 0-shot"). Most test photos are normal, so let V1
itself pick the ones it finds most normal and use them as good photos.

**How it works.**
1. Score every test photo of the product with V1 at k = 0 (zero-shot).
2. Sort them, most normal first.
3. For test photo i: references = the first k photos of that list, **excluding i itself** (a photo must never be compared with
   itself). Each reference in 4 right-angle views, exactly like real good photos.
4. Score photo i with V1 at that k. Nothing is trained.

**Made-up example.** A product has 100 test photos, 60 normal. V1 at k = 0 ranks 8 normal ones lowest (very normal); they
become the "good photos" for everyone else. If one of those 8 is secretly defective, its defect only matters if a test photo
has the same defect in the same spot.

**What ran.** Same pack run as topic 9 (`zt` variant), k = 1, 2, 4, 8; k = 8 chosen on MPDD + VisA.

**Results (image AUROC, k = 8).**

| | V1, no photo | V1 zt (k = 8) | change | for comparison: V1 with 4 real good photos |
|---|---|---|---|---|
| MPDD | 86.26 | **89.73** | +3.48 | 89.81 |
| VisA | 92.65 | **94.70** | +2.04 | 94.60 |
| MVTec AD | 96.56 | 96.75 | +0.19 | 97.00 |
| BTAD | 93.77 | 93.79 | +0.02 | 94.92 |

- MPDD + VisA together: +2.76 on average (class-bootstrap 95% CI +1.70 to +3.92).
- On MPDD and VisA, 8 test photos that V1 finds most normal are worth about **4 real good photos**.
- 6.7-12.5% of those 8 photos were actually defective, and it still worked.
- Best reported transductive results (our §10.1 scoreboard, not yet re-read in the papers' own tables): MuSc 97.8 (MVTec AD),
  SubspaceAD batched 94.1 (VisA), MuSc-V2 79.0 (MPDD), MuSc 94.8 (BTAD). **V1 zt is ahead on VisA (+0.6) and MPDD (+10.7)**,
  behind on MVTec AD (−1.05) and BTAD (−1.0).

**Status.** Kept as V1's entry in this category. In progress (2026-12-10): adding the residual add-on (topic 2) on top of these
references (registry EXP-V1j-zt-addon; smoke run queued).
Source: ENHANCE.md §9 "P3 + P7 result", §10.1; experiments/enhance/v1_goodphoto/pack/pack.py (zt).

---

## 2. The residual add-on: actually using V1's comparison ✅ (the biggest win)

**The idea.** V1 already computes, for every square, how different it is from the closest good-photo square (the residual s),
but (topic 1) it feeds only the *rescaled* z to the image score, through weights stuck near 0.01. Instead, take the *raw*
residual, summarise it as one number per photo, and add it to V1's score with a real weight. No training.

**How it works (per test photo).**
1. Run V1 as usual (its score = V1 logit).
2. While the encoder runs on the test photo and the good photos, also record the tokens of a **middle layer** (RADIO block 12
   or 18 of 24; each token centred and normalised). Middle layers keep more local detail than the last layer.
3. For each of the 2,304 test squares: residual = 1 − best cosine similarity to any square of the good photos' 4 views.
4. **r** = mean of the worst 1% of squares (23 squares).
5. **Final score = V1 logit + λ × r**, one λ for every product (λ = 0.5 when chosen on MPDD + VisA only; 1 when chosen on all
   four).

**Made-up example.**

| Photo | V1 logit | r (block 12) | final (λ = 1) |
|---|---|---|---|
| normal bottle | 0.30 | 0.20 | 0.50 |
| bottle with a tiny chip | 0.10 | 0.45 | **0.55** ✓ now ranked as more anomalous |

**What ran.** Kaggle `defectlens-v1p-probe` v2, 67 min, training-free on V1's weights, all four datasets, 5 draws, k = 1 and 4.
Parity: V1's scores reproduced exactly on 50,860 photo-settings.

**Each signal alone (image AUROC, k = 1 / 4).**

| Signal | MPDD | VisA | MVTec AD | BTAD | transistor "misplaced", k=1 |
|---|---|---|---|---|---|
| V1 | 88.23 / 89.81 | 93.97 / 94.60 | 96.62 / 97.00 | 94.93 / 94.92 | ~30 |
| residual, last layer | 78.36 / 89.18 | 91.06 / 93.02 | 96.41 / **98.56** | 94.91 / 95.89 | 77.8 |
| residual, block 12 | 72.91 / 81.95 | 90.33 / 92.79 | 95.66 / 97.33 | 96.38 / 96.66 | **94.6** |
| residual, block 18 | 77.38 / 88.39 | 92.93 / 94.69 | 96.60 / 98.37 | 95.84 / 96.58 | 80.4 |
| same-place comparison | 56.98 / 63.05 | 81.17 / 86.56 | 87.54 / 93.53 | 93.27 / 95.59 | 91.8 |
| whole-image summary distance | 67.89 / 76.49 | 87.00 / 89.72 | 94.54 / 96.74 | 86.68 / 91.46 | 89.3 |

The raw residual alone reaches MVTec AD **98.56** at k = 4, above every reported 4-shot value we knew then.

**Added to V1.**
- Registered rule (λ = 0.5 chosen on MPDD + VisA): passed for the last-layer, block-12 and block-18 residuals: VisA +0.47 to
  +0.88, MVTec AD +0.39 to +0.68, BTAD +0.60 to +1.00, MPDD −0.22 to +1.63.
- Exploratory (one λ = 1 chosen on all four), V1 + 1 × block-12 residual, k = 1 / 2 / 4:

| | V1 | V1 + add-on | change |
|---|---|---|---|
| MPDD | 88.23 / 88.86 / 89.81 | 87.20 / 89.09 / 90.57 | −1.0 / +0.2 / +0.8 |
| VisA | 93.97 / 94.37 / 94.60 | 95.09 / 95.53 / 95.83 | +1.1 / +1.2 / +1.2 |
| MVTec AD | 96.62 / 96.81 / 97.00 | 97.54 / 97.84 / 98.08 | +0.9 / +1.0 / +1.1 |
| BTAD | 94.93 / 94.75 / 94.92 | 96.43 / 96.36 / 96.39 | +1.5 / +1.6 / +1.5 |

Four-dataset average over k = 1 and 4: **93.76 → 94.64 (+0.9)**.
- Biggest per-product gains (block 12, k = 1): toothbrush +5.9, pcb3 +5.8, transistor +4.9 (misplaced 30.8 → 47.4), BTAD 02
  +2.7. Losses where one good photo does not show the product's normal variation: MPDD bracket_white −6.3, bracket_black −4.8,
  capsule −1.8.

**Why it works.** V1's own path kept only "which square stands out within this photo" (z) and could not learn a large enough
weight; the add-on keeps the absolute difference from the good photo and gives it a real weight. The middle layer also sees
missing or moved small parts better (transistor misplaced 94.6 alone).

**What came after (for context).** Learning this weighting inside V1 failed twice (W1: the fast new head took over V1's
training; W1b: trained on the synthetic pairs it learned wrong-sign weights). Weighting it by how much the good photos differ
from each other added +0.07 to +0.13. A bake-off of other papers' scorers (SubspaceAD, LocalSubspaceAD, ANoCo) found plain
nearest match as good as any once added to V1. Best exploratory numbers so far (4 good photos): MVTec AD 98.73, VisA 96.28,
BTAD 96.77, MPDD 91.24.
Source: ENHANCE.md §9 "Probe result", "W1b result", "Step 2 result", "Step 2b result"; DECISIONS 2026-12-09 "Probe result".

---

## 6. Sharper training masks 🟡 (better maps, just missed its bar)

**The idea.** AnomalyVFM learns to draw defect maps from the masks that came with its synthetic photos. Those masks are coarse:
blocky regions derived from feature differences. Each synthetic defective photo has a clean twin, so the *pixel difference*
between them shows exactly where the defect was painted. Train on sharper masks → sharper maps.

**How it works (data change only; same model and training).** For each synthetic defect mask:
1. Compute the pixel difference between the defective photo and its clean twin; blur it slightly (σ = 1.5 px at 1024 px).
2. Threshold it automatically with Otsu's method, but **only inside the original mask widened by 33 × 33 px**: the generator
   repaints a whole rectangle, so the raw difference alone would mark the entire rectangle, not just the defect.
3. Safety: if the refined area is under 0.1× or over 3× the original, keep the original mask (counted in the log).
Then retrain exactly as AnomalyVFM (200 steps, seed 12), zero-shot (k = 0).

**Made-up example.** The original mask marks a 40 × 40-pixel block around a thin 3-pixel scratch; the refined mask marks only
the ~120 scratch pixels. The model is no longer taught that the clean area around the scratch is "defective", so its maps get
tighter.

**What ran.** Kaggle `defectlens-v2-mask`, 151 min, MPDD + VisA, k = 0, against a control retrain with no change (`base`;
training noise: the same recipe differs by about 0.15 pixel AP). Rule written before: pixel AP +1.0 on one dataset, at most
−0.5 on the other, image AUROC at most −0.5.

**Results (change vs the control; MPDD / VisA).**

| Metric | control (absolute) | mask (change) |
|---|---|---|
| Pixel AP | 34.86 / 26.51 | **+0.89** / −0.16 |
| Pixel F1-max | — | +1.60 / +0.33 |
| AU-PRO@30 | 89.93 / 90.41 | +0.90 / +1.08 |
| AU-PRO@5 | — | +2.35 / +3.09 |
| Pixel AUROC | 96.77 / 95.72 | +0.21 / +0.16 |
| Image AUROC | 85.88 / 92.88 | +0.17 / −0.03 |

**Verdict.** Missed the bar by 0.11 (pixel AP +0.89 vs +1.0) but moved almost every pixel metric up, and did not hurt image
AUROC. Kept as a candidate for V1's next retrain (as its own switch). Its sibling, a Dice loss added in the same round, failed
badly (pixel AUROC −19 / −17) because it was computed over whole batches that include normal photos with empty masks.
Source: ENHANCE.md §7 "V2 results"; experiments/enhance/v2_maps/README.md.

---

## Summary

| # | Topic | Outcome | Key numbers |
|---|---|---|---|
| 10 | Fixed mix with SubspaceAD (T0) | ❌ | VisA +1.29, MPDD −11.42 (brackets mislead SubspaceAD) |
| 15 | Image score from the defect map (C4) | ❌ | map max: MVTec AD 91.63 vs 96.45 (maps too noisy) |
| 1 | V1: good photos inside AnomalyVFM | 🟡 | dev k=1 MPDD +2.51, VisA +1.08; held-out MVTec AD +0.17, BTAD −2.43 (image weight ~0.01) |
| 9 | Test-time pack (rotations, 1024 px) | ❌ | −0.5 to +0.5 per dataset; k=0 VisA +0.60 |
| 4 | Test photos as references (zt) | ✅ category | MPDD 89.73, VisA 94.70 (≈ 4 real good photos) |
| 2 | Residual add-on | ✅ | average +0.9; MVTec AD 97.54 / 98.08, VisA 95.09 / 95.83 at k = 1 / 4 |
| 6 | Sharper training masks | 🟡 | pixel AP +0.89 / −0.16, AU-PRO@5 +2.35 / +3.09 |

**Three lessons across all of them.** (1) A good photo only helps if the final score actually reads the comparison (topics 1
→ 2). (2) Fixed recipes fail where one good photo cannot show a product's normal variation (MPDD brackets: topics 10, 2).
(3) Test-time tricks that the model was not trained for rarely help (topics 9, 15).
