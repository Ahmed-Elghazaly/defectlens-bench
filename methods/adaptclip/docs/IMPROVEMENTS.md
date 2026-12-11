# Phase 6 — improvement candidates (for the owner to choose; nothing here has run)

Purpose: the candidate list PLAN Phase 6 asks to agree on before any improvement run. Rules (PLAN v1.1): each
variant is chosen **without looking at MVTec AD / VisA test numbers** (from how the code works, first principles,
or tuned on a third dataset such as BTAD or MPDD), is reported **next to** the baseline, per class, all six
metrics, same seeds. Costs are estimates [E] from measured timings (KNOWLEDGE §4: one full single-pass
evaluation of a direction ≈ 37.5 min on one T4; training ≈ 1.3 s per image per epoch).

## A. Engineering: same method, less compute (expected to leave the numbers unchanged or within noise)

### A1. Cache the frozen CLIP features for training  ★ recommended first
- **Why:** CLIP's image encoder is frozen and run under `torch.no_grad()` in train.py, and training uses no data
  augmentation, so every epoch recomputes exactly the same image features for the same images. Training is
  dominated by these forwards (2 images per sample: query + reference).
- **What:** compute the 4-layer features of every training query image (MVTec test split 1,725 / VisA 2,162) and
  every possible reference (train normals 3,629 / 8,659) once, store them on the session's local disk (fp32,
  ~16.8 MB per image → ~90 GB for MVTec, ~180 GB for VisA; /tmp had 2.5 TB free), then train the adapters from
  the cache. The text encoder (learned prompts) still runs every step, as in the original.
- **Expected effect:** training ~5-10× faster [E] (one encoder pass instead of 15); numbers equal within float
  noise (batch-size-dependent kernels can change the last bits; training is already non-deterministic on GPU).
- **Proof before use:** features from the cache equal live features on a sample; a 2-epoch rehearsal gives the
  same losses as the official loop within GPU noise.
- **Cost:** ~2 h to build and test on the Mac; on Kaggle ~1 h per dataset for the cache, then each retraining
  ~1-2 h instead of 7-12 h [E]. **This makes A3, B3 and B4 affordable.**

### A2. Mixed precision (fp16 autocast) for evaluation, then training
- **Why:** T4 tensor cores are ~8× faster in fp16 than fp32 [E]; the paper's code is fp32 only.
- **Expected effect:** evaluation ~2-3× faster [E]; small number changes (fp16 rounding). Measured, not assumed:
  run the Step A evaluation in fp16 and report the difference to fp32 per class. Adopted only if every dataset
  mean moves by ≤ 0.1 point.
- **Cost:** ~1 h to build; ~1.3 GPU-hours to measure (both directions).

## B. Method changes (may change the numbers; reported as "ours", next to the baseline)

### B1. Few-shot references drawn without replacement
- **Why:** the official sampler uses `torch.randint`, so a 2- or 4-shot run can pick the **same** reference image
  twice (KNOWLEDGE §1.2), i.e. fewer distinct examples than the shot count says. Drawing distinct images is what
  "k-shot" means; no parameter to tune.
- **Measured (replay of the official sampler, verified against the 9 saved VisA reference lists of run gpu1-v2):**
  VisA (≈720 normal training images per class) has **no** repeated reference in any setting. MVTec AD has repeats
  only with **seed 30**: at 2-shot in 3 of 15 classes (metal_nut, screw, tile), at 4-shot in **7 of 15** (bottle,
  carpet, grid, metal_nut, screw, tile, toothbrush). The code resets the generator to the same seed for every
  class, so all classes get the same pattern of draws, which is why the repeats cluster in one seed.
- **Expected effect:** none on VisA (nothing changes there); on MVTec AD only the seed-30 2/4-shot settings change,
  each of those classes gaining one or more genuinely new examples. The paper's MVTec few-shot means include these
  reduced seed-30 runs.
- **Cost:** ~30 min to build; only VisA→MVTec seed-30 settings differ: ~0.3 GPU-hours (single pass).

### B2. Test-time flip augmentation
- **Why:** averaging the maps of an image and its horizontal mirror is a standard, parameter-free way to reduce
  noise in dense predictions; AdaptCLIP's patch tokens are not mirror-invariant.
- **Expected effect:** unknown sign, likely small; costs 2× the forward.
- **Cost:** ~1 h to build; ~2.5 GPU-hours.

### B3. Training seeds 10 / 20 / 30 (variance, not a change)
- **Why:** the paper reports one training run; the owner said "maybe more seeds later". Three seeds tell how much
  of any Step B gap is just training luck — needed to judge Step B fairly.
- **Cost:** 2 more trainings per direction: ~30-45 GPU-hours as is, **~4-8 GPU-hours with A1** [E].

### B4. The paper's description vs the code (two documented differences, KNOWLEDGE §2.2)
- **Why:** the code's prompt-query decoder starts with a 3×3 convolution (the paper says 1×1) and pools
  (mean + top-10 mean)/2 (the paper says (avg + max)/2). Training the paper's version tells whether these
  undocumented choices matter. An ablation that explains the method, not a tuning.
- **Cost:** one retraining per variant and direction: ~1-2 GPU-hours each **with A1**.

## Recommended order (owner to confirm)
1. **A1** (feature cache) — unlocks everything that needs training, at a fraction of the cost.
2. **B1** (distinct references; only MVTec seed 30 changes, ~0.3 GPU-hours) and **A2** (fp16 measurement) —
   cheap, evaluation only.
3. **B3** (training seeds) — makes the Step B comparison fair.
4. **B4**, then **B2**, if time allows.
Estimated total with A1: ~15 GPU-hours, inside one week's 30 h quota [E].
