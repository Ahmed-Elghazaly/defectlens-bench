# AdaptCLIP reproduction — a guide from scratch

Purpose: explain this project to someone who knows nothing about it: what problem AdaptCLIP solves, how the
model works, how it is trained and tested, what we ran, what we changed in the official code, and what numbers we
got next to the published ones. It covers **Step A** (the authors' released weights) and **Step B** (training our
own weights with the authors' recipe). Improvements (Phase 6) are deliberately left out.

Every number here comes from a recorded run (run ids in `ledgers/RUNS.csv`, values in `ledgers/RESULTS.csv`, full
tables in `docs/REPORT.md`) or is labelled "the paper reports". Written 2026-11-24.

---

## Contents
1. The problem in one page
2. The building block: CLIP
3. AdaptCLIP: what is frozen, what is learned, and how a picture becomes a score
4. The two datasets
5. The protocol: train on one dataset, test on another
6. How training works
7. How evaluation works, and what the numbers mean
8. What we actually did (Kaggle, the code, our changes, the checks)
9. Results, Step A: the authors' weights
10. Results, Step B: our own weights
11. Example pictures
12. What it cost
13. What this does not show
14. Glossary
15. Where everything is

---

## 1. The problem in one page

A factory photographs every product (a bottle, a screw, a circuit board) and wants a computer to say:
- **Is this item defective?** This is the *image-level* question. The answer is one number per image, the
  **anomaly score**: high means "probably defective".
- **Where is the defect?** This is the *pixel-level* question. The answer is a heat map the size of the image, the
  **anomaly map**, with a score for every pixel. A scratch should light up and the rest should stay dark.

The hard part is that defects are rare and varied. You may have thousands of photos of good bottles but only a
handful of broken ones, and next month a new kind of crack appears. So the useful settings are:
- **Zero-shot:** the model has **never seen a single image of this product** and must still find defects.
- **Few-shot (k-shot):** the model is given **k normal (good) example images** of the product, with k = 1, 2 or
  4, and nothing else. No re-training happens: the examples are only looked at, at test time. These examples are
  called **reference images** (or "prompts" in the code).

AdaptCLIP is a method for exactly these two settings. It was published as *AdaptCLIP: Adapting CLIP for Universal
Visual Anomaly Detection* by Bin-Bin Gao et al. (arXiv 2505.09926, May 2025; the official README lists it as AAAI
2026). The authors released their code on GitHub (`gaobb/AdaptCLIP`) and two trained weight files on Hugging Face.

**Our goal:** reproduce the paper honestly.
- **Step A:** run the authors' released weights with their code and check that we get their numbers.
- **Step B:** train new weights ourselves with their recipe, then check how close those come.

## 2. The building block: CLIP

**CLIP** is a large neural network from OpenAI, trained on hundreds of millions of image–caption pairs from the
internet. It has two halves:
- an **image encoder** that turns a picture into a list of numbers (a *feature vector*, here 768 numbers);
- a **text encoder** that turns a sentence into a vector of the same size.

It was trained so that a picture and a sentence that describe the same thing get **similar vectors**. Similarity
is measured with the *cosine similarity*: 1 means pointing the same way, 0 means unrelated. So with no extra
training, CLIP can compare a photo of a bottle with the sentences "a photo of a flawless bottle" and "a photo of a
damaged bottle", and the closer sentence wins.

The image encoder also gives **patch features**. It cuts the image into a grid of small squares and produces one
vector per square. AdaptCLIP feeds CLIP a 518 × 518 image with 14 × 14 squares, so the grid is 37 × 37 = 1,369
patches, plus one extra "summary" vector for the whole image (the *class token*). Comparing each patch's vector with
the "damaged" sentence gives a coarse map of where damage might be.

AdaptCLIP uses the version called **ViT-L/14@336px**: a vision transformer, "Large" size, 14-pixel patches,
originally trained at 336 px. AdaptCLIP runs it at 518 px. The weight file is 934 MB. Its 24 layers each produce
patch features; AdaptCLIP reads the patch features of **layers 6, 12, 18 and 24**. Early layers see fine texture,
late layers see meaning, and the mix helps find small defects.

**CLIP itself is never trained in this project. It is frozen.** Plain CLIP is only so-so at anomaly detection:
it was never taught what "defect" means at the pixel level. AdaptCLIP adds three small trainable pieces around it.

## 3. AdaptCLIP: what is frozen, what is learned, and how a picture becomes a score

### 3.1 The parts

| Part | Frozen or learned | What it does |
|---|---|---|
| CLIP image encoder | **frozen** | Turns the test image (the **query**) and any reference images into a summary vector + patch vectors (layers 6/12/18/24) |
| CLIP text encoder | **frozen** | Turns sentences or learned prompt vectors into text vectors |
| **Visual adapter (VA)** | learned | Small networks that adjust CLIP's *image* features, which are then compared with **fixed** text vectors for "normal" and "anomalous" |
| **Textual adapter (TA)** | learned | Learned "prompt words" (12 learned vectors each for "normal" and "anomalous") passed through the frozen text encoder; the resulting text vectors are compared with **fixed** image features |
| **Prompt-query adapter (PQA)** | learned | Few-shot only: compares the query with the normal reference image(s), patch by patch, and turns the differences into a map and a score |

All three learned adapters together fit in a **7.5 MB file** (`epoch_15.pth`, 7,520,074 bytes). That is roughly
1.9 million numbers, against CLIP's 934 MB. Training them is cheap compared with training CLIP.

The paper calls the VA/TA pairing **"alternating learning"**: each branch learns one modality while the other is
held fixed. In the code both are trained **in the same step with one summed loss**. The author confirmed on GitHub
(issue #15) that "alternating" describes the idea, not a training schedule.

The official code also changes the attention (the way image squares share information) in the last 19 of the
image encoder's 24 layers to a different form, called "DPAM" in the code, taken from earlier anomaly-detection
code. The paper does not describe this, but it is part of the released code, so we keep it.

### 3.2 Zero-shot: no reference image

For a test image, VA and TA each produce:
- an **image score**: probability "anomalous" from comparing the summary vector with "normal" vs "anomalous"; and
- a **pixel map**: the same comparison for every patch, enlarged to 518 × 518.

They are combined like this:
1. Pixel map = average of the VA map and the TA map, then blurred slightly (a Gaussian blur with σ = 4 pixels) to
   remove speckle.
2. Image score = average of (VA image score, TA image score, the highest value in the blurred map).

### 3.3 Few-shot: with k normal reference images (PQA)

PQA works on a simple idea: **a defect is something the normal example does not have**.

1. Encode the k reference images with frozen CLIP. All their patches go into one pool (k × 1,369 patches per layer).
2. For **each patch of the query**, find the **most similar patch in the pool** (nearest neighbour by cosine
   similarity). This handles small shifts and rotations: the matching patch does not have to be at the same position.
3. Compute the **difference** between the query patch and its best match. PQA's input is "query feature + |query −
   best match|": the feature itself plus how much it differs from the closest normal patch.
4. A small learned decoder turns these into a pixel map, and a small learned network into an image score. This is
   done for each of the 4 layers, and the 4 results are averaged.
5. Separately, how far each query patch is from its best match (no learning involved) gives an **alignment map**.

The final few-shot outputs:
- pixel map = harmonic mean of (average of VA, TA and PQA maps, and the alignment map), then the σ = 4 blur;
- image score = harmonic mean of (average of VA, TA and PQA image scores, and the highest value in the map).

**A worked example (made-up numbers).** Take a bottle with a chip on its rim, and one patch on that chip:
- VA says 0.70 "anomalous", TA says 0.60, PQA says 0.90. Their average is 0.73.
- The nearest normal patch is quite different, so the alignment value is 0.80.
- Harmonic mean of 0.73 and 0.80 = 2 × 0.73 × 0.80 / (0.73 + 0.80) ≈ 0.76. That patch glows red.
- On a clean patch of the same bottle: VA 0.20, TA 0.25, PQA 0.05 (average 0.17), and alignment 0.10 because a
  near-identical normal patch exists. The harmonic mean is ≈ 0.13, so that patch stays blue.

A harmonic mean is pulled towards the smaller of its inputs. A patch therefore only scores high if the learned
adapters **and** the plain "no normal patch looks like this" signal both agree.

## 4. The two datasets

| | MVTec AD | VisA |
|---|---|---|
| What | 15 kinds of objects and textures (bottle, cable, capsule, carpet, grid, hazelnut, leather, metal nut, pill, screw, tile, toothbrush, transistor, wood, zipper) | 12 kinds (candle, capsules, cashew, chewing gum, fryum, macaroni 1 and 2, PCB 1-4, pipe fryum); several objects per image, more complex scenes |
| Train split | 3,629 images, **all normal** | 8,659 images, all normal |
| Test split | 1,725 images: 467 normal + 1,258 defective, each defective one with a **pixel mask** (white where the defect is) | 2,162 images: 962 normal + 1,200 defective, with masks |
| Licence | CC BY-NC-SA 4.0 (non-commercial; download after a form) | CC BY 4.0 |

These counts are what we measured after download, and they equal the paper's Table 7. The class lists come from
the datasets' own folders. Both datasets are kept in **private** Kaggle storage, never made public.

## 5. The protocol: train on one dataset, test on another

The adapters must learn the general idea of "what a defect looks like to CLIP", not the specific products of the
test set. So the paper trains and tests on **different** datasets:
- **To test on VisA:** train the adapters on the **MVTec AD test split** (its 1,725 images, with defect masks).
- **To test on MVTec AD:** train on the **VisA test split** (2,162 images).

This is why there are **two weight files**, "trained on MVTec" and "trained on VisA". We call the two directions
**MVTec → VisA** and **VisA → MVTec**. When the model is tested on VisA it has never seen a VisA image during
training. That is what makes the result "zero-shot": no target-domain training, only (in few-shot) k normal
references looked at during the test.

Training uses the *test* split because only the test split has defective images and masks; the train split is
normal only.

## 6. How training works

The recipe, read directly from the official `train.py` and the authors' script:

| Setting | Value |
|---|---|
| What is trained | The three adapters (VA, TA, PQA), all at once |
| Training images | The other dataset's test split: 1,725 (MVTec AD) or 2,162 (VisA) per epoch, shuffled |
| One training example | A query image + its mask + **one normal reference** of the same class, drawn at random from that dataset's train split, fresh each time |
| Batch | 8 examples per step |
| Epochs | 15 (one epoch = one pass over all training images) |
| Optimizer | Adam, learning rate 0.001, betas (0.5, 0.999), no schedule, no weight decay |
| Precision | 32-bit floating point everywhere |
| Random seed | 10 |
| Saved | `epoch_1.pth` … `epoch_15.pth`; evaluation uses `epoch_15.pth` |

**One training step, in plain words:**
1. Take 8 query images and their 8 random normal references. Run them through frozen CLIP (no learning there).
2. Run VA, TA and PQA to get each branch's image score and pixel map.
3. Measure how wrong they are, using the true labels (defective or not) and masks:
   - **image loss:** *cross-entropy*, which is large when the model says "normal" for a defective image or the
     reverse;
   - **pixel losses:** *focal loss*, a per-pixel error that focuses on hard pixels, plus *Dice loss* twice, which
     measures how well the predicted defect region overlaps the true one, for the "defect" channel and for the
     "normal" channel.
   - Every branch gets all of these, PQA once for each of its 4 layers, and everything is added into one number.
4. Nudge every adapter weight slightly in the direction that lowers that number (back-propagation + Adam).

Repeat about 216 steps per epoch on MVTec (1,725 / 8) or 271 on VisA, for 15 epochs. The loss goes down as the
adapters learn. Two of our measured checkpoints along the way (run gpu2-v1 / gpu3-v1, "global" = image part, mean
over the epoch):

| Epoch | 1 | 5 | 10 | 15 |
|---|---|---|---|---|
| Trained on MVTec AD, image loss | 2.98 | 2.16 | 1.80 | 1.76 |
| Trained on VisA, image loss | 3.70 | 2.69 | 2.42 | 2.16 |

## 7. How evaluation works, and what the numbers mean

### 7.1 The ten settings per direction
For each direction, the official protocol evaluates:
- **0-shot** once (seed 10);
- **1-shot, 2-shot and 4-shot**, each three times with different random reference images (seeds 10, 20 and 30).

That makes 1 + 3 × 3 = **10 evaluations per direction**. A few-shot number in the paper is the **mean over the
three seeds**. The reference images come from the test dataset's **train split** (normal images), k per class.
The official sampler draws them with replacement, so a 2-shot run can occasionally pick the same image twice. We
measured this: it never happens on VisA, and on MVTec AD only with seed 30. We kept the official sampler as it is.

### 7.2 The six metrics
Every metric is computed **per class** (for example bottle only), scaled to 0-100, and then **averaged over the
classes** to give the dataset number.

| Name | Level | Plain meaning |
|---|---|---|
| **I-AUROC** | image | Pick one defective and one normal image at random: how often does the defective one get the higher score? 100 = always, 50 = coin toss |
| **I-AUPR** | image | Area under the precision–recall curve: rewards ranking all defective images above all normal ones, and focuses on the defective ones |
| **I-F1max** | image | The best F1 score over all possible thresholds (F1 balances "of the images flagged, how many were truly defective" with "of the defective images, how many were flagged") |
| **P-AUROC** | pixel | AUROC over all pixels of the class: defective pixels vs normal pixels |
| **P-AUPR** | pixel | AUPR over all pixels. **This is the hardest one**, because defects cover a tiny fraction of the pixels |
| **P-F1max** | pixel | Best F1 over all thresholds, over all pixels |

The paper's headline metrics are **I-AUROC** (is it defective?) and **P-AUPR** (did it outline the defect?).

**Why P-AUPR numbers look low (26-57) while P-AUROC looks high (91-97).** Suppose defects cover 1 % of the pixels.
A map can rank almost all defect pixels above almost all normal pixels, which gives a high AUROC. But among the
pixels it flags most strongly, many are still normal, simply because normal pixels outnumber defect pixels 99 to 1.
That keeps precision, and so AUPR, low. AUPR is the stricter test of a clean, tight heat map.

**A detail that matters for matching the paper.** The paper's "AUPR" is computed in the code as the area under
the precision–recall curve by the trapezoid rule. That is not the "average precision" of the common `scikit-learn`
library: on a toy example the two give 0.75 vs 0.83 (we checked this in a test). We use the authors' code for
every metric, so like is compared with like.

**How the authors round.** Their script rounds each seed's table to one decimal, then averages the rounded values.
Our pass/fail verdicts use exactly that arithmetic. The tables below show our unrounded means, which can differ
from the authors' arithmetic by 0.1.

## 8. What we actually did

### 8.1 Where it ran
- **Kaggle notebooks** (a free cloud service with GPUs). Each session gets **two NVIDIA T4 GPUs** (16 GB each),
  4 CPU cores and a 12-hour limit. The weekly quota is 30 GPU-hours, and a session with two GPUs counts once.
  The authors used a different, faster GPU (V100), so tiny numerical differences are expected.
- **Nothing heavy runs on the Mac.** The Mac only writes code, runs fast tests with tiny fake images, and
  prepares the files Kaggle needs.
- Software: Python 3.12, PyTorch 2.7.1 (CUDA 12.6), the authors' package versions locked with hashes. Two pins
  could not be installed as the authors wrote them, so they were changed (§8.3).
- Data and code reach Kaggle as **private** Kaggle datasets:
  - a data notebook downloaded VisA, MVTec AD and the CLIP weights, and checked sizes, counts and checksums;
  - a "code bundle" holds our code, the untouched official code and the authors' two weight files (with their
    published checksums verified).

### 8.2 The official code stays untouched
The authors' repository is included exactly at commit `354d9e3` (verified file by file with checksums). Every
change we make is a separate **patch file** applied to a fresh copy at run time, so it is always clear what is
theirs and what is ours.

### 8.3 What we changed, and why none of it changes a number

| Change | Why | Proof it changes no result |
|---|---|---|
| **Patch 0001**: the evaluator resets its metric objects around every call | The official evaluator keeps every pixel it has scored inside the metric objects and never clears them, so memory grows class after class (a 16 GB T4 risks running out). The returned values never depended on that stored data | Mac tests: identical values on random data; GPU check (the "gate", §8.5): identical outputs with and without it, both directions |
| **Patch 0002**: the test script also writes full-precision tables, per-image scores and run information | So that every number we report can be traced, per image | It only adds lines that write files; it removes none |
| **Patch 0003**: adds one missing line (`from pathlib import Path`) to the authors' mean ± std script | The script crashed when imported | It only adds an import |
| **Patch 0004**: the training script also saves the optimizer and random-number state after every epoch, can resume from them, and logs losses, time and memory | A Kaggle session stops at 12 h and VisA training needs ~11.6 h on a T4, so training must survive a restart and continue exactly | Without resuming nothing changes; resuming was tested on the GPU, and VisA training really did continue from epoch 13 in a new session |
| **Environment:** `opencv-python-headless` 4.12.0.88 → 4.11.0.86; `setuptools` pinned to 80.9.0 | The authors' list cannot be installed: their OpenCV needs numpy 2 while they pin numpy 1.26; newer setuptools removed a module their code imports | Both are needed just to run; Step A then matched the paper |

We also wrote our own **runner** (it builds the exact official commands, with explicit train/test pairs) and a
**single-pass evaluator**. The official test script recomputes the frozen CLIP features of every test image for
each of the 10 settings, although those features are the same each time. Ours computes them once and reuses them.
It uses the authors' own functions for everything else. This is a speed-up, not a method change, and it was
**proven byte-for-byte identical** to the official script on the GPU before any result was taken from it (§8.5).

### 8.4 Bugs and traps we found in the official release (handled, not "fixed" in a way that changes results)
- Their test script's second block ("test on MVTec, trained on VisA") still says "trained on MVTec, test on
  VisA", so it repeats the first block. Our runner always passes the pair explicitly.
- Their training script saves the MVTec run to a "-debug" folder that the test script does not read.
- The metric memory growth (patch 0001), the missing import (patch 0003) and the uninstallable pins (above).
- Tables 5 and 6 of the paper print other one-shot numbers for the full model (94.2 / 52.5 on MVTec AD, 92.0 /
  38.8 on VisA) than Tables 1-2 (94.5 / 53.7 and 90.5 / 38.9). The paper does not say why. The released weights
  reproduce **Tables 1-2**.

### 8.5 The checks before trusting a number
- **The gate (G2), run at the start of every GPU session:** on a small subset (one class, 8 test images) and for
  both directions:
  - (a) our single-pass evaluator vs the official test script, all 10 settings;
  - (b) the official evaluator with and without patch 0001.
  - Pass = every output file byte-identical. It passed in all three sessions.
- **The resume check (G3):** two short trainings, one interrupted and resumed. Same structure, weights equal up to
  the GPU's normal run-to-run noise (largest difference 0.0011).
- **The determinism check:** one evaluation repeated in a later session (zero-shot MVTec → VisA, run gpu3-v1 vs
  gpu1-v2). Every output was byte-identical.
- **Rules fixed before running:** each experiment's pass/fail rule was written down before it ran
  (`experiments/registry.yaml`). For Step A: the dataset means of I-AUROC and P-AUPR within 1.0 point of the
  paper's Tables 1-2, for every shot count. Step B has no pass/fail: its gap to the paper is reported, never tuned
  away. One slip: the Step B entry was written after its first run had started. The procedure itself was fixed
  in the plan beforehand, and nothing depended on the results.

### 8.6 The runs

| Run | What it did | Duration |
|---|---|---|
| D1-data-v1 (CPU) | Downloaded and checked both datasets and the CLIP weights | 5 min |
| gpu1-v2 | Gate; resume check; **Step A, MVTec → VisA** (all 10 settings) | 50 min |
| gpu2-v1 | Gate; **Step A, VisA → MVTec**; **Step B training on both datasets** (one per GPU); Step B test of the MVTec-trained weights. VisA stopped after epoch 13 (time limit) | 10.8 h |
| gpu3-v1 | Gate; VisA training epochs 14-15 (resumed); **Step B test of the VisA-trained weights**; determinism check | 2.1 h |

(An earlier attempt, gpu1-v1, stopped at its first step after 47 seconds; nothing was computed.)

## 9. Results, Step A: the authors' weights

**Verdict: PASS in both directions.** All eight headline numbers are within 0.2 point of the paper. The VisA →
MVTec ones are exactly equal.

The headline metrics, ours / paper (the paper's few-shot values are means over the three seeds; so are ours):

| Direction | Shots | I-AUROC | P-AUPR |
|---|---|---|---|
| MVTec → VisA (run gpu1-v2) | 0 | 85.0 / 84.8 | 26.2 / 26.1 |
| | 1 | 90.5 / 90.5 | 39.0 / 38.9 |
| | 2 | 92.3 / 92.2 | 40.8 / 40.7 |
| | 4 | 93.1 / 93.1 | 41.9 / 41.8 |
| VisA → MVTec (run gpu2-v1) | 0 | 93.5 / 93.5 | 38.3 / 38.3 |
| | 1 | 94.5 / 94.5 | 53.7 / 53.7 |
| | 2 | 95.7 / 95.7 | 55.1 / 55.1 |
| | 4 | 96.6 / 96.6 | 57.2 / 57.2 |

All six metrics, ours / paper (unrounded means):

| Direction | Shots | I-AUROC | I-AUPR | I-F1max | P-AUROC | P-AUPR | P-F1max |
|---|---|---|---|---|---|---|---|
| MVTec → VisA | 0 | 85.0/84.8 | 87.7/87.6 | 82.9/83.0 | 95.7/95.7 | 26.2/26.1 | 32.8/32.6 |
| | 1 | 90.5/90.5 | 92.3/92.3 | 86.4/86.5 | 96.9/96.8 | 39.0/38.9 | 44.7/44.6 |
| | 2 | 92.3/92.2 | 93.6/93.6 | 87.9/88.0 | 97.1/97.1 | 40.8/40.7 | 46.2/46.1 |
| | 4 | 93.1/93.1 | 94.3/94.3 | 88.6/88.5 | 97.3/97.3 | 41.9/41.8 | 47.3/47.2 |
| VisA → MVTec | 0 | 93.5/93.5 | 96.7/96.7 | 93.7/93.7 | 90.9/90.9 | 38.3/38.3 | 43.2/43.2 |
| | 1 | 94.5/94.5 | 97.4/97.5 | 95.0/95.0 | 94.3/94.3 | 53.7/53.7 | 54.0/54.0 |
| | 2 | 95.7/95.7 | 97.8/97.9 | 95.4/95.4 | 94.5/94.5 | 55.1/55.1 | 55.0/55.0 |
| | 4 | 96.6/96.6 | 98.2/98.4 | 96.1/96.0 | 94.8/94.8 | 57.2/57.2 | 56.8/56.8 |

**Per class**, the differences are also small:
- MVTec → VisA: largest macaroni2 zero-shot I-AUROC +1.6 and pcb2 +1.5; everything else within about 1.
- VisA → MVTec: largest 0.4.

So the evaluation code, the data and our environment reproduce the published numbers. Anything that differs in
Step B cannot be blamed on them. Every class's numbers are in `docs/REPORT.md`, section A.

**What Step A tells you about the method**, using the paper's own numbers, which we now confirmed:
- A single normal example helps a lot: on VisA, I-AUROC goes 85.0 → 90.5 and P-AUPR 26.2 → 39.0.
- More examples help a little more each time.
- VisA is harder than MVTec AD.

## 10. Results, Step B: our own weights

We trained both weight files from scratch with the official recipe (§6): seed 10, 15 epochs, one training run per
dataset. Then we evaluated them exactly as in Step A.

Retrained / authors' weights / paper, on the headline metrics:

| Direction | Shots | I-AUROC | P-AUPR |
|---|---|---|---|
| MVTec → VisA (run gpu2-v1) | 0 | 85.2 / 85.0 / 84.8 | 25.6 / 26.2 / 26.1 |
| | 1 | 90.2 / 90.5 / 90.5 | 37.3 / 39.0 / 38.9 |
| | 2 | 91.9 / 92.3 / 92.2 | 39.4 / 40.8 / 40.7 |
| | 4 | 92.8 / 93.1 / 93.1 | 40.6 / 41.9 / 41.8 |
| VisA → MVTec (run gpu3-v1) | 0 | 92.5 / 93.5 / 93.5 | 38.4 / 38.3 / 38.3 |
| | 1 | 94.9 / 94.5 / 94.5 | 54.5 / 53.7 / 53.7 |
| | 2 | 95.9 / 95.7 / 95.7 | 55.7 / 55.1 / 55.1 |
| | 4 | 96.9 / 96.6 / 96.6 | 57.7 / 57.2 / 57.2 |

All six metrics of the retrained weights, ours / paper:

| Direction | Shots | I-AUROC | I-AUPR | I-F1max | P-AUROC | P-AUPR | P-F1max |
|---|---|---|---|---|---|---|---|
| MVTec → VisA | 0 | 85.2/84.8 | 87.9/87.6 | 82.5/83.0 | 95.4/95.7 | 25.6/26.1 | 31.3/32.6 |
| | 1 | 90.2/90.5 | 92.0/92.3 | 86.2/86.5 | 97.1/96.8 | 37.3/38.9 | 43.3/44.6 |
| | 2 | 91.9/92.2 | 93.3/93.6 | 87.4/88.0 | 97.4/97.1 | 39.4/40.7 | 45.1/46.1 |
| | 4 | 92.8/93.1 | 94.0/94.3 | 88.4/88.5 | 97.5/97.3 | 40.6/41.8 | 46.2/47.2 |
| VisA → MVTec | 0 | 92.5/93.5 | 96.3/96.7 | 92.9/93.7 | 91.1/90.9 | 38.4/38.3 | 43.6/43.2 |
| | 1 | 94.9/94.5 | 97.5/97.5 | 95.1/95.0 | 94.4/94.3 | 54.5/53.7 | 55.0/54.0 |
| | 2 | 95.9/95.7 | 97.9/97.9 | 95.4/95.4 | 94.6/94.5 | 55.7/55.1 | 56.0/55.0 |
| | 4 | 96.9/96.6 | 98.4/98.4 | 96.2/96.0 | 94.9/94.8 | 57.7/57.2 | 57.6/56.8 |

**In plain words:**
- 🟢 **Finding defective images (I-AUROC):** our weights are within 0.4 point of the paper in 7 of 8 cases. The
  exception is VisA-trained zero-shot, 1.0 below.
- 🟡 **Outlining defects (P-AUPR):** the two directions go opposite ways.
  - MVTec-trained, tested on VisA: 0.5-1.6 points **below** the paper.
  - VisA-trained, tested on MVTec AD: 0.1-0.8 points **above** the paper.
- The differences sit in a few classes. Compared with the authors' weights:
  - VisA pcb1: pixel metrics 7-11 points lower;
  - MVTec capsule: zero-shot I-AUROC 8.8 lower;
  - MVTec pill and toothbrush: pixel metrics about 5 higher.
  - Most other classes are close.

**What the gaps may mean (hypotheses, not findings), most likely first:**
1. **Training luck.** One training run per dataset, and GPU training is not bit-for-bit repeatable (our resume
   check saw weight differences of up to 0.0011 between two identical runs). Gaps in both directions, concentrated
   in single classes, look like run-to-run spread. Training with several seeds would measure that spread. It was
   planned as a follow-up and is not part of this guide.
2. **Different hardware and library versions** (T4 + PyTorch 2.7.1 here, V100 + unknown versions for the
   authors). They move evaluation by at most 0.2 (Step A). Small differences can grow over 15 epochs of training.
3. **The released weights may come from a run that differs from the released script in some detail** (seed, which
   epoch, code version). This is unverified and cannot be tested from the release.

## 11. Example pictures

These pictures come from a short separate run (viz1, 5.6 min on Kaggle). It used the same evaluation code as the
measured runs, on the first normal and first two defective test images of four classes per dataset, in dataset
order, not hand-picked. No number is taken from it.

How to read them:
- **Columns 1-2:** the input image as the model sees it (squeezed to a square), then the true defect outlined in
  green. A normal image has no outline.
- **Columns 3-6:** heat maps from the authors' weights and from ours, zero-shot and one-shot (seed 10). The colour
  runs from blue (0) to red (1) on the same scale in every picture, and the image score is written under each one.

**VisA-trained weights tested on MVTec AD** (bottle, hazelnut, metal nut, screw):

![Example anomaly maps on MVTec AD](figures/visa2mvtec_examples.jpg)

**MVTec-trained weights tested on VisA** (candle, capsules, pcb1, fryum):

![Example anomaly maps on VisA](figures/mvtec2visa_examples.jpg)

What they show:
- **The maps land on the defects:** the bottle chip, the hazelnut's printed marks, the candle spot, the fryum
  defect.
- **The authors' weights and ours give nearly the same maps**, matching the close numbers of Step B.
- **Zero-shot maps are brighter and noisier;** they also light up harmless detail such as a bottle's rim.
  **One-shot maps are fainter but tighter**, with fewer false spots. Their scores are lower overall, but only the
  order of scores within a class matters for the metrics.
- **Hard cases are visible too.** Small defects (screw, bent pcb1 pins, single capsules) are barely marked by
  either checkpoint. The metal nut's defect type here (a nut flipped over) covers the whole object, so it cannot
  look like a local spot.
- **pcb1 hints at the Step B gap.** Zero-shot, the round sensor parts light up even on the normal board, a little
  more with our weights than with the authors' (normal-board score 0.69 vs 0.59). That fits the larger pcb1 pixel
  gap in §10, but it is a handful of pictures, not a proof.

Licences: MVTec AD images are CC BY-NC-SA 4.0 (MVTec Software GmbH), VisA images CC BY 4.0 (Amazon). The figures
stay in this private repository.

## 12. What it cost

Kaggle GPU time for Steps A and B: about **13.7 hours** of the 30-hour weekly quota (sum of the run durations
above; two GPUs in one session count once).
- Measured speeds on one T4:
  - one training epoch: ~2,000 s on MVTec AD and ~2,450-2,770 s on VisA (slower when the other GPU was busy too:
    the 4 CPU cores are shared);
  - one full evaluation of a direction (all 10 settings, single pass): 28-35 minutes.
- Peak GPU memory: 5.9 GB in training, 9.5-12 GB in evaluation.

## 13. What this does not show
- One training run per dataset. Without several seeds we cannot say how much of the Step B gap is luck.
- Only MVTec AD and VisA. The paper also reports other industrial and medical datasets.
- Our GPU (T4) and software versions differ from the authors' (V100, versions not stated).
- The paper's ± values have no stated statistical meaning. We compare means only.

## 14. Glossary
- **Anomaly / defect:** anything that differs from a normal, good product.
- **Anomaly score:** one number per image; higher = more likely defective.
- **Anomaly map:** one number per pixel; shows where the model thinks the defect is.
- **Adapter:** a small trainable network attached to a big frozen one.
- **Checkpoint / weights:** the saved learned numbers of the adapters (`epoch_15.pth`).
- **Class:** one product type (bottle, candle…). Metrics are computed per class, then averaged.
- **Epoch:** one pass of training over every training image.
- **Frozen:** used but never changed by training.
- **k-shot:** k normal reference images of the product are available at test time (k = 0, 1, 2, 4).
- **Query image:** the image being tested.
- **Reference (prompt) image:** a normal example image shown to the model.
- **Seed:** the number that fixes the random choices (which reference images, training order). Same seed → same
  choices.
- **Split:** a part of a dataset (train = normal images only; test = normal + defective with masks).
- **T4 / V100:** two NVIDIA GPU models (ours / the authors').
- **AUROC, AUPR, F1max:** see §7.2.

## 15. Where everything is
| What | Where |
|---|---|
| Every result next to the paper, per class | `docs/REPORT.md` (sections A-C, generated from `ledgers/RESULTS.csv`) |
| Every run, its code version, environment, duration | `ledgers/RUNS.csv`; outputs in `outputs/<run id>/` |
| Every fact about the paper, code, data and Kaggle, with sources | `docs/KNOWLEDGE.md` |
| The experiments' rules, written before running | `experiments/registry.yaml` |
| Decisions and why | `DECISIONS.md` |
| Our patches to the official code | `patches/0001-0004` (each file starts with what / why / why it changes no number) |
| Our code and its tests | `src/adaptclip_repro/`, `tests/` |
| The official code (untouched) | `third_party/AdaptCLIP` at commit `354d9e3` |
| The authors' weights | https://huggingface.co/csgaobb/AdaptCLIP |
| Our retrained weights (Step B, seed 10) | https://huggingface.co/NanoPhotonic/adaptclip-repro (private; same folder layout as the authors', checksums in `ledgers/DATA.csv`) |
