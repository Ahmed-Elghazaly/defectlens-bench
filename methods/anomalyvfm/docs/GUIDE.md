# GUIDE — AnomalyVFM and our reproduction, explained from the start

Purpose: the owner asked (2026-12-01) for one guide that explains how the model works, how the official code and our
code work, exactly what we did to reproduce it, every headline number, and everything that differs from the paper.
This file explains; it adds no new facts. The sources it summarises win if they ever disagree with it:
facts `docs/KNOWLEDGE.md` (cited K§n), results `docs/REPORT.md` (generated from `ledgers/RESULTS.csv`), choices
`DECISIONS.md`, plan `PLAN.md`. Written at commit 68d241a, after Phase 4's medical part.

**Labels used below**
- **measured (run id)**: we ran it; the value is in `ledgers/RESULTS.csv`, the run in `ledgers/RUNS.csv`.
- **reported by the paper**: printed in the paper (arXiv 2601.20524v2).
- **authors' files**: the authors' own per-class results, `third_party/AnomalyVFM/results/<backbone>/.../result.csv`.
- **code**: read in the official code at the pinned commit (file:line).
- **arithmetic**: worked out by hand from the code or from measured values, for this guide.
- **hypothesis** / **estimate** / **unverified**: what they say.
- **pp** = percentage points: 92.0 % and 91.5 % differ by 0.5 pp.

## Contents
0. The short version
1. The problem the paper solves
2. How the model works
3. How results are measured (the metrics)
4. The official code, file by file
5. What we did, step by step
6. Our own code
7. All the headline numbers
8. Every difference between us and the paper, and what it means
9. Mistakes we made and how they were caught
10. What is not done or not verified
11. Where everything is
- Appendix A: glossary

---

## 0. The short version

- **The paper**: AnomalyVFM (CVPR 2026) turns a large pretrained image model into a defect detector that works on
  products it has never seen ("zero-shot"). It trains small add-on parts on AI-generated images with fake defects.
- **What we set out to do** (owner, 2026-11-29): (A) check that the authors' released models give the authors'
  published numbers; (B) retrain the main model ourselves, once with the released code's settings and once with the
  paper's stated settings; then extend to more datasets.
- 🟢 **Step A, reproduced**: the released checkpoints (trained models) give the authors' per-class results within
  0.07 pp on every dataset average (4 backbones on MVTec AD and VisA; RADIO on 13 more datasets) [measured].
- 🟢 **Step B, released code: reproduced**: our own training run, with the released code, the released data and the
  same seed, gives a model equal to the authors' released one within 0.22 pp on every dataset average and metric,
  except one threshold metric on MPDD (+0.61) [measured]. So the released checkpoint can be rebuilt from scratch.
- 🔴 **Step B, paper settings: not reproduced**: with the settings the paper states, deciding *whether* an image is
  defective comes close to the paper (11 of the 18 image-level numbers within 1.5 pp; KSDD worst), but *where* the
  defect is (the pixel map) is far below
  the paper on all 12 pixel-level datasets we measured: pixel F1-max 1.3 to 28.4 pp lower [measured]. Our leading
  explanation (a hypothesis, not tested) is one training detail, the L1 clip, explained in §2.4 and §8.2.
- 🟡 **The paper's own tables do not come from the released model**: the authors' released model differs from the
  paper's printed numbers by up to about 10 pp on single datasets (BTAD pixel F1-max), as the authors' README warns
  ("a more stable hyperparameter configuration"). Their results files agree with our runs, not with the table.
- **Datasets measured**: 15 of the paper's 18 (6 of 9 industrial, all 9 medical). Not yet: KSDD2, DAGM, Real-IAD,
  so the paper's 9-industrial-dataset average cannot be formed yet.
- **Cost**: about 12.2 Kaggle GPU hours (elapsed session times), free tier; nothing heavy ran on the Mac.

---

## 1. The problem the paper solves

### 1.1 Anomaly detection
A factory photographs every product. Most are fine; a few have a defect: a scratch on a screw, a crack in a
capsule, a missing transistor leg. An anomaly detector answers two questions for each photo:
1. **Image level: is this product defective?** The model gives one number per image, the *anomaly score* (here 0
   to 1). High means "probably defective".
2. **Pixel level: where is the defect?** The model gives an *anomaly map*: one score per pixel, like a heat map.
   This is called *localisation* or *segmentation*.

The same idea is used in medicine: a brain scan with a tumour, a skin photo with a lesion, a colon image with a polyp
are "anomalous" compared with healthy tissue.

### 1.2 What "zero-shot" means here
Classic detectors (for example PatchCore) first collect a few hundred *normal* photos of the exact product, then
flag anything that looks different. AnomalyVFM does not: one model is trained once, on synthetic images, and then
used as it is on any product, without seeing a single real image of that product. That is "zero-shot". The paper
also has a few-shot variant (a little extra training on 1-4 normal images, Table 4), which we did not reproduce.

### 1.3 The idea in one sentence
Take a big pretrained vision model (a "vision foundation model", VFM), insert small trainable parts into it, train
only those parts on AI-generated photos with AI-generated defects (and masks saying where the defect is), and then
use it on real products as it is.

---

## 2. How the model works

### 2.1 The frozen backbone: RADIO
A *vision transformer* (ViT) cuts an image into small squares (*patches*) and turns each into a list of numbers (a
*token*, here 1,024 numbers). Then a stack of *transformer blocks* lets every token look at every other token
(*attention*), so each token ends up describing its patch in the context of the whole image.

AnomalyVFM's default backbone is **RADIOv2.5-L** from NVIDIA [code: `models/radio.py`]:
- A ViT-Large: 24 transformer blocks, tokens of 1,024 numbers, patches of 16 × 16 pixels; about 320 million numbers
  (parameters) in its blocks and patch/position embedding [counted from the pinned base checkpoint, 2026-12-01].
- RADIO was itself trained to imitate several other big models ("teachers"); for this checkpoint the teachers are a
  CLIP model (DFN ViT-H/14), SigLIP (SO400M), DINOv2 (ViT-g/14) and SAM (ViT-H) [read in the checkpoint's stored
  training arguments, 2026-12-01]. That mix is why it knows both "what is in the image" and "where the edges are".
- Input: the image resized to 768 × 768 pixels (no cropping, no colour normalisation outside the model; RADIO
  normalises inside) [code: `models/radio.py:26-32`]. 768 / 16 = 48, so the image becomes a **48 × 48 grid of
  2,304 patch tokens**.
- Output, two parts:
  - **summary**: 3 special tokens that describe the whole image, 3 × 1,024 = 3,072 numbers [code: `train.py:152-153`,
    "RADIO has 3 CLS tokens"]. (Which teachers they belong to is our inference: the checkpoint's arguments give
    summaries for CLIP, SigLIP and DINOv2, not for SAM.)
  - **features**: the 2,304 patch tokens, one 1,024-number vector per patch.
- **Frozen**: all ~320 million backbone numbers stay exactly as NVIDIA trained them. Only the added parts below learn.

### 2.2 The trainable parts
Three small parts are added and trained together.

**(a) Adapters inside every attention layer (LoRA or DoRA).** In each block, attention multiplies every token by
weight matrices called Q (query), K (key), V (value) and an output projection ("proj"); each is 1,024 × 1,024
numbers. An adapter adds a small learned correction to a matrix without touching the original:
- **LoRA** (the paper): output = W·x + (1/64)·B·A·x, where A is 64 × 1,024 and B is 1,024 × 64 ("rank 64"). A
  starts as small random numbers and B as zeros, so at the start the correction is exactly zero and the model
  behaves exactly like plain RADIO [code: `peft_local/lora.py`].
- **DoRA** (the released code's default): the same correction, and then each row of the corrected matrix is split
  into a *direction* and a *length*; the length is a separate learned number, initialised to the original row's
  length, so it also starts exactly as plain RADIO [code: `peft_local/dora.py`].
- Where: Q, V and the output projection of every block; K is left alone [code: `peft_local/peft_func.py:6-29`].
- Size [arithmetic from the layer shapes]: each adapted matrix gets 64 × 1,024 + 1,024 × 64 = 131,072 trainable
  numbers, 3 per block, 24 blocks: about 9.4 million (DoRA adds 3,072 lengths per block: about 9.5 million). That is
  about 3 % of the frozen backbone.

**(b) The decoder: features → anomaly map.** [code: `decoder.py`]
1. The 2,304 patch tokens are put back into their grid: 48 × 48 positions × 1,024 channels.
2. A "bottleneck": two 3 × 3 convolutions (each looks at a position and its 8 neighbours), each followed by
   GroupNorm (rescales numbers within each image, independent of the other images in the batch) and ReLU (sets
   negatives to zero).
3. Up-blocks: each doubles the grid size (48 → 96 → 192) by copying each value into a 2 × 2 square (*nearest*
   upsampling; the class is named `DecoderBlockBilinear`, but `nn.Upsample(scale_factor=2)` defaults to nearest),
   halves the channels, and applies two more convolution + GroupNorm + ReLU steps. **The released code uses 1
   up-block (map 96 × 96); the paper says 2 (map 192 × 192).**
4. Two final 1 × 1 convolutions give two maps: the **anomaly map** (one number per position; after a sigmoid, 0 to
   1) and the **confidence map** c (used only during training, §2.4).
- Size [arithmetic]: about 26.0 million numbers with 1 up-block, 27.7 million with 2.

**(c) The image-score head.** One linear layer: 3,072 summary numbers → 1 number; a sigmoid turns it into the image
score between 0 and 1 [code: `decoder.py:62-70`, `test.py:203`]. Note: the image score does *not* come from the
anomaly map (e.g. not "the maximum pixel"); it is a separate head on the summary tokens.

```
 image (any size)
   │ resize to 768 × 768
   ▼
 RADIOv2.5-L, 24 blocks, frozen ── adapters (LoRA/DoRA) in Q, V, proj of every block: trainable
   │                                       │
   │ summary: 3 × 1,024                    │ features: 48 × 48 grid × 1,024
   ▼                                       ▼
 linear 3,072 → 1 → sigmoid            bottleneck (2 × conv 3×3)
   │                                   up-block ×2 → 96 × 96   (released code: 1 block)
   ▼                                   [up-block ×2 → 192 × 192] (paper: 2 blocks)
 IMAGE SCORE (0..1)                       ├─ 1×1 conv → sigmoid → ANOMALY MAP (0..1 per position)
                                          └─ 1×1 conv → confidence c (training only)
```

### 2.3 The training data: synthetic defects
The paper builds its own training images [reported by the paper, §3]:
1. An image generator (FLUX) draws a normal product from a text prompt such as "A close-up photo of [object] for
   industrial visual inspection. Top-down view. Centered. [texture] background." (1,024 × 1,024 pixels).
2. A foreground finder (IS-Net) finds the object; a random rectangle (50-350 pixels wide and high) is placed on it.
3. The generator repaints only that rectangle with a defect description ("a scratched ...", "a cracked ...").
4. The mask (which pixels are defective) is computed by comparing DINOv2 features of the before and after images;
   if the largest difference is ≤ 0.3, the pair is thrown away as a failed defect (about 30 % are rejected).

**Two different datasets matter here:**
- **Paper**: 10,000 images, FLUX + DINOv2 filter. Not among the released files; the authors say generation settings
  changed (K§1.2).
- **Released** (Hugging Face `MaticFuc/AnomalyVFM_Synthetic_Dataset`, one 94 GB zip): 28,203 normal images
  (`train/ok/`), 28,203 defective ones (`train/bad/`) and 28,203 masks, made with FLUX.1-krea-dev and a DINOv3
  filter (K§3.2). An open GitHub issue (#2) reports that some released masks do not line up with their images.
  We used this released set for both training runs; we did not generate data ourselves.

The training loader [code: `aux_dataset.py`] lists all 56,406 images (28,203 ok + 28,203 bad), resizes each to
768 × 768, and gives: label 1 and the mask (resized to the decoder's map size, then 0/1 at > 0.5) for "bad"; label 0
and an all-zero mask for "ok".

### 2.4 How it learns: the losses
One training **step** = 32 images, processed as 4 *micro-batches* of 8 (the gradients of the 4 are added; this is
"gradient accumulation", it saves memory) [code: `train.py:193-244`]. For each micro-batch:

1. **Image loss**: focal loss between the image score and the label (0 or 1). Focal loss is like the usual
   "cross-entropy" but shrinks the loss of examples the model already gets right, so training focuses on the hard
   ones (torchvision's defaults: alpha 0.25, gamma 2).
2. **Mask base loss L, per pixel**: `5 × focal(map, target) + L1`, where L1 = |p − target| and p is the map value
   after the sigmoid. **Released code: p is first clipped to [0.1, 0.9]**; the paper's equation has no clip
   [code: `train.py:225-229`; the code comment says the clip "makes the training extremely more stable"].
3. **Confidence weighting**: the decoder's second map gives c per pixel; C = 1 + exp(c), so C > 1 always. The pixel
   loss becomes `L × C − 0.1 × log(C)`; then the mean over all pixels [code: `train.py:231-236`; paper Eq. 4].
4. Total = image loss + mask loss, divided by 4 (for the 4 micro-batches), back-propagated. After the 4th
   micro-batch the optimiser (AdamW, learning rate 1e-4, weight decay 1e-2) updates the trainable parts.

**What the confidence term does, with numbers [arithmetic].** For a pixel with base loss L, the best C (the one
that makes `L × C − 0.1 log C` smallest) is C = 0.1 / L, but C can never go below 1.
- *Easy background pixel*: target 0, the model says p = 0.02.
  - **With the clip (released code)**: p is clipped up to 0.1, so L1 = 0.1 and L ≈ 0.10003 (the focal part is
    tiny here). Best C = 0.1 / 0.10003 < 1, so C sits at its floor, about 1; pixel loss ≈ 0.100. Because every
    target is exactly 0 or 1 and the clipped p is between 0.1 and 0.9, L1 is **never below 0.1** on any pixel, so
    the best C is always about 1: **the clip switches the confidence weighting off** (K§1.3).
  - **Without the clip (paper)**: L1 = 0.02, L ≈ 0.02003. Best C ≈ 5.0; pixel loss = 0.02003 × 5.0 − 0.1 × ln 5.0
    ≈ 0.100 − 0.161 = **−0.061**. The loss is negative, and the closer p gets to 0, the bigger C gets and the more
    negative the loss: it has no floor. The model is rewarded for making easy pixels even easier.
  - Measured in our runs: the code run's mask loss went 0.201 → 0.108 (steps 0-24 → 175-199); the paper run's went
    0.006 → −0.366 (steps 0-49 → 450-499), not steadily [measured B2-gpu2-v1-code, -paper].
- *Hard defect pixel*: target 1, p = 0.3: L1 = 0.7, focal part ≈ 0.74, L ≈ 1.44, best C = 1 either way.

This is the leading hypothesis for why our paper-config model localises badly (§8.2). It is **not tested** yet.

### 2.5 Using the trained model (inference)
For each test image: one pass through backbone, decoder and head, in half precision (fp16) [code: `test.py:195`];
image score = sigmoid of the head; anomaly map = sigmoid of the map, then smoothed with a 5 × 5 mean filter
(each value replaced by the average of its 5 × 5 neighbourhood; a comment at `train.py:79` says this "stabilizes
the pixel-level metrics") [code: `test.py:181-214`]. No reference images, no prompts, no per-product training. The
paper reports 20.5 ms per image on an A100 GPU [reported by the paper, Table 6]; we did not measure that.

---

## 3. How results are measured (the metrics)

Every dataset has *classes* (MVTec AD has 15: bottle, cable, ...; a medical set usually has 1). The code computes
each metric per class, then the **dataset value = the plain average over its classes**, and the paper's
"Average" rows = the plain average over datasets [code: `test.py:316-379`].

**Image-level metrics** (one score per image):
- **I-AUROC**: the chance that a random defective image gets a higher score than a random normal image. 100 % =
  perfect ranking, 50 % = coin flip. *Example*: normal images score 0.1 and 0.4, defective ones 0.3 and 0.8. Of the
  4 (defective, normal) pairs, 3 are ranked correctly (0.3 > 0.1, 0.8 > 0.1, 0.8 > 0.4; not 0.3 > 0.4): 75 %.
- **I-F1-max**: pick a threshold; images above it are called defective. F1 balances *precision* (of those called
  defective, how many are) and *recall* (of the defective ones, how many were caught). F1-max tries every threshold
  and keeps the best. *Same example*: threshold 0.3 calls 3 images defective, 2 truly are: precision 2/3, recall
  2/2, F1 = 0.8; no other threshold does better, so F1-max = 80 %. Note: the best threshold is chosen on the test
  set itself, so this metric is optimistic and jumps when a single image changes side on small sets.
- **I-AP** (average precision): the area under the precision-recall curve.

**Pixel-level metrics** (every pixel of every image is one "item"; 96 × 96 or 192 × 192 values per image):
- **P-AUROC, P-F1-max, P-AP**: the same three ideas, over pixels. Defects are tiny (often < 3 % of pixels), so
  P-AUROC is usually high and P-F1-max much lower and harder.
- **AUPRO-0.3**: for each separate defect region, the share of it that is found, averaged while allowing up to 30 %
  false-positive rate on normal pixels. Small defects count as much as big ones.

**The paper prints only AUROC and F1-max.** The authors' files and our runs have all 7. How the code computes them
[code: `test.py:227-262`]: I-AUROC, I-AP, I-F1-max and P-F1-max with scikit-learn; P-AUROC, P-AP and AUPRO with the
ADEval library (200 bins). Masks are scored at the decoder's size: 96 × 96 for 1 up-block, 192 × 192 for 2
[code: `test.py:414-418`].

Medical sets: HeadCT, BrainMRI and BR35H have image labels only, so only image metrics; ISIC, ClinicDB, ColonDB,
Kvasir, Endo and TN3K are scored on pixels only (every image there has a lesion) [code: `test.py:303-311`]. The
paper's **Medical-I3** = average of the 3 image sets, **Medical-P6** = average of the 6 pixel sets.

---

## 4. The official code, file by file

Repository `github.com/MaticFuc/AnomalyVFM`, pinned at commit **4da96b4** (2026-04-21, the newest; no licence
file, so private use only) (K§2). It sits untouched in `third_party/AnomalyVFM/`.

| File | What it does |
|---|---|
| `train.py` | Training (walkthrough below). |
| `test.py` | Evaluation: loads a `model.pkl`, runs every class of every requested dataset, writes `results.csv` (per class) and `results_dataset.csv` (averages) at full precision. |
| `models/model.py`, `models/radio.py` | Builds the backbone; RADIO comes from `torch.hub.load("NVlabs/RADIO", ...)`, i.e. NVIDIA's GitHub *at run time* (unpinned). |
| `peft_local/` | The adapters: `lora.py`, `dora.py`, and `peft_func.py`, which finds every `qkv` and `proj` layer and wraps it. |
| `decoder.py` | `SimpleDecoder` (bottleneck + up-blocks + two 1×1 heads) and `SimplePredictor` (the linear image head). |
| `aux_dataset.py` | The synthetic training set loader. |
| `datasets/*.py`, `datasets/dataset.py` | One loader per test set; `dataset.py` lists each set's folder under `./data/` and its classes. |
| `utils.py` | Optimiser, scheduler, and `torch_seed` (seeds Python, NumPy, PyTorch CPU and GPU). |
| `results/` | The authors' per-class results for every backbone and dataset: our Step A yardstick. |
| `hf_model.py`, `hubconf.py` | Hugging Face loading path (runs in bf16, which a T4 GPU lacks): not used for our numbers. |
| `flux/`, `flux2/`, `generate_dataset.py`, ... | Synthetic data generation: not used (we use the released data). |

### 4.1 `train.py` in order
1. `torch_seed(12)` (line 132): fixes all random generators.
2. Builds RADIO (downloads the code from GitHub and the base weights from Hugging Face), freezes it, adds adapters
   (DoRA rank 64 by default) (lines 133-142).
3. `num_up_layers = 1` is **hard-coded** (line 148); builds the decoder and the image head (3 × 1,024 inputs for
   RADIO) (lines 150-157).
4. AdamW, learning rate 1e-4, weight decay 1e-2; no learning-rate schedule (lines 167-181).
5. The data loader: batches of 32 / 4 = 8, **shuffled**, 4 worker processes (lines 191-195). Over 200 steps × 4 it
   serves 800 batches = 6,400 images, all from the first pass through the shuffled 56,406, so each image is used
   at most once and only the shuffle order decides which 6,400 (K§2.2).
6. The loop (lines 208-244): the losses of §2.4, 4 micro-batches per step, one optimiser step per step.
7. `--evaluate` is on by default and would test on 18 datasets every 100 steps; the README passes `--no-evaluate`.
8. Saves only the final `model.pkl` (adapters, decoder and head plus the frozen backbone) (lines 313-321).
Training is in full precision (fp32); the README command is
`python train.py --model radio --image-size 768 --train-steps 200 --seed 12 --no-evaluate` (K§2.2).

### 4.2 `test.py` in order
1. Rebuilds the network **from its own command-line flags** (`--peft-type`, `--peft-rank`, image size; and the
   hard-coded 1 up-block), then loads the weights strictly: any name or shape that does not fit stops it (lines
   384-402). So a model must be evaluated with the flags it was trained with.
2. Per class: batches of 16, fp16, map and score as in §2.5; the masks are resized to the map size and turned into
   0/1 at > 0.5 (lines 152-225).
3. Metrics per class (lines 227-280), averages per dataset and over datasets (lines 340-379).

### 4.3 Things in the code that are easy to miss (each affected our work)
| Detail | Why it matters | Where |
|---|---|---|
| Labels come from words in the file path: "bad" in the path = defective (training); "good" in the path = normal (most test sets); the mask path is made by replacing every "train" / "test" in the path | A data folder whose name contains "test", "good", "bad" or "train" silently mislabels images or loses every mask. Our notebooks refuse such paths. | `aux_dataset.py:25-29`, `datasets/mvtec_ad.py` (K§2.1, K§3.3) |
| RADIO is fetched from GitHub's latest version at run time | The model's code could change under us | `models/radio.py:17-19` |
| `num_up_layers = 1` and the L1 clip are hard-coded | The paper config (2 up-blocks, no clip) cannot be run without a change | `train.py:148, 229`; `test.py:391` |
| `-k/--mean-kernel-size` in test.py has no type | Any value typed on the command line breaks; only the default 5 works | `test.py:107` |
| The training shuffle depends on the list of *all* 56,406 files | Having only the needed files on disk changes the shuffle | `aux_dataset.py:17` |
| RADIO in training mode randomly drops the position information of ~10 % of images | Splitting a batch of 8 differently changes which images (K§2.2) | RADIO `pos_dropout` 0.1 |
| The decoder's "Bilinear" block upsamples with *nearest* | The paper text says bilinear; the code (which we run) does nearest | `decoder.py:30` |
| With 2 up-blocks, test.py also scores masks at 192 × 192 | The paper-config model is scored at a finer grid than the released one | `test.py:414-418` |

### 4.4 Paper settings vs released code: the two configurations we trained
The authors' README says the release uses "a more stable hyperparameter configuration ... The changes will be
presented in a follow-up paper." The differences (K§1.2):

| Item | Paper (stated) | Released code (defaults) |
|---|---|---|
| Adapter | LoRA rank 64 on Q, V, output projection | **DoRA** rank 64 on the same |
| Training steps | 500 × batch 32 (16,000 images) | **200** × batch 32 (6,400 images) |
| Decoder up-blocks | 2 (map 192 × 192) | **1** (map 96 × 96) |
| L1 term | plain | on the sigmoid **clipped to [0.1, 0.9]** |
| Training data | 10,000 images, FLUX + DINOv2 filter (not among the released files) | released 56,406 images (FLUX.1-krea-dev + DINOv3 filter) |
| Optimiser | AdamW, lr 1e-4 | AdamW, lr 1e-4, weight decay 1e-2 |
| Seed, map smoothing, image-score source | not stated | seed 12; 5 × 5 mean filter; 3 RADIO summary tokens |

---

## 5. What we did, step by step

### 5.1 The goal and the order (owner decisions, DECISIONS 2026-11-29)
- **Code first, then paper settings.** Step A: evaluate the released checkpoints and compare with the authors'
  files. Step B: retrain RADIO with the released code's settings ("code config") and with the paper's settings
  ("paper config"), both on the released data; compare with the released model and with the paper's tables.
- **Backbones**: RADIO evaluated and retrained; DINOv2, CLIP and SigLIP2 evaluated only.
- **Data**: the authors' exact training sample (§5.6), MVTec AD and VisA first; later (Phase 4, owner's choices)
  BTAD, MPDD, KSDD, DTD-Synthetic ("4 ready datasets") and the 9 medical sets ("Medical sets first").

### 5.2 The rules we worked by (AGENTS.md, PLAN.md)
1. **Faithful first**: the official code is never edited in place; every change is a *patch file* with a header
   saying what, why, and either the proof that it cannot move a number or a *name* for the change if it can.
2. **Pass/fail rule written before each run** (`experiments/registry.yaml`), so results cannot bend the rule. Step
   A's rule: "matches" if every dataset average is within 0.2 pp of the authors' files.
3. **No tuning on test data**; gaps are reported per class, never retuned away.
4. **Every number has a run**: `ledgers/RUNS.csv` (how each run was made: commits, environment hash, GPU, seed,
   time, memory) → `ledgers/RESULTS.csv` (every measured value next to its reference) → `docs/REPORT.md`
   (generated from RESULTS.csv by code, so numbers are never typed by hand).
5. **Self-checking notebooks**: each Kaggle notebook re-checks every input by hash and stops a step when a check
   fails, with the reason in `STATUS.json`.

### 5.3 Where things ran
- **Mac (M1, 8 GB)**: writing code, tests, small CPU tools (e.g. the shuffle replay). Never model training.
- **Kaggle (free)**: CPU notebooks for downloads and data preparation (no GPU quota) and GPU sessions with **2 ×
  Tesla T4** (16 GB each), 12-hour limit per session, 30 GPU-hours per week shared with AdaptCLIP-Repro (K§4).
  Everything on Kaggle is private. The authors used an A100 (training "about 2 hours", reported by the paper).

### 5.4 Pinning everything (so the run cannot drift)
| What | Pin |
|---|---|
| AnomalyVFM code | commit 4da96b4 (submodule, SHA-256 manifest of every file) |
| RADIO code | commit fbd19ec (2026-02-11, the newest before the AnomalyVFM pin; later versions build the same model) |
| DINOv2 code, CLIP and SigLIP2 base models | GitHub 7b187bd, HF revisions ce19dc91, cc24074f (only for Step A of those backbones) |
| Python packages | `uv.lock`: Python 3.10, torch 2.10.0 (+CUDA 12.8), the authors' versions; nothing newer than 2026-04-21 except a security fix (certifi) |
| Weights | every file's size and SHA-256 recorded (`ledgers/DATA.csv`), re-checked in every session |
| Training data | Hugging Face dataset revision 0187207a; every pulled file CRC-checked |
| Test data | archives' SHA-256 recorded and re-checked; per-file hashes in manifests |

### 5.5 Our patches to the official code (`patches/AnomalyVFM/`)
Each is off by default: with no new flag, the patched code computes exactly what the official code does (tested).

| Patch | What it adds | Can it move a number? |
|---|---|---|
| 0001 | Test-data folder from an environment variable | No (only where files are read from) |
| 0002 | `--num-up-layers` and `--l1-clip/--no-l1-clip` flags | No at the defaults; using them = the named change "paper config" |
| 0003 | `--mean-kernel-size` typed as a number | No (fixes a crash) |
| 0004 | RADIO built from our pinned copy, not GitHub | No (same model, same random draws; K§3.1) |
| 0005 | Training: the full file list instead of a folder scan, gradient checkpointing, a log of every image served, checkpoints, resume, micro-batch split | No for what we used (file list, checkpointing, log); the micro-batch split would be a named change and was not needed |
| 0006 | test.py writes per-image scores and time/memory | No (proved byte-identical) |
| 0007 | test.py loads Hugging Face `.safetensors` files | No (same tensors, strict load) |
| 0008 | DINOv2 / CLIP / SigLIP2 base models pinned | No (the checkpoint overwrites every backbone number) |
| 0009 | One training run split over 2 GPUs | Same arithmetic; only the GPU's normal tiny noise (§5.9) |

Proof on the real model: the patched test.py and the unchanged official test.py gave **byte-identical** results
files on the full RADIO run over MVTec AD and VisA [measured G2-gpu1-v2].

### 5.6 Getting the authors' exact training sample (the "replay")
Problem: the 94 GB training zip holds 56,406 images; a run uses 6,400 (code config) or 16,000 (paper config), picked
by a shuffle. Which ones?

Think of a deck of 56,406 cards. The loader shuffles it with PyTorch's random-number generator, which `torch_seed(12)`
starts from a fixed point. Before the shuffle, building the model also draws random numbers (initial values of
RADIO's layers before its weights are loaded, the adapters' A matrices, the decoder, the head), always the same ones
in the same order. So **running the authors' own script, unchanged, up to the moment it shuffles** (with the same
torch 2.10.0, the same RADIO code and the same config) reproduces the same shuffle, without a GPU and without the
images. Our tool `replay.py` does that on the CPU and writes down the first 800 batches (6,400 names) or 2,000
batches (16,000 names; the paper config's 2-block decoder draws more random numbers first, so its order differs).

Checks: two replays are byte-identical; the Mac and Kaggle replays are byte-identical; the real training runs logged
every image they were served, and those logs equal the replay lists, in order [measured S5, D2, B2]. List hashes:
code fcf08793..., paper 109ae2ed.... Limit: the authors' run itself cannot be observed; the strongest evidence that
we trained on the same images is indirect: our code-config model equals their released model (§7.2).

### 5.7 Pulling only those files (`zipfetch.py`)
A zip file ends with a table of contents listing where each file starts and its checksum (CRC-32). We read that table
over the internet (12 MB), then fetched only the needed files with HTTP *range requests* (asking for bytes X to Y of
the 94 GB file), unpacked each and checked its CRC-32. Code config: 9,601 files (6,400 images + 3,201 masks), 10.7 GB
in 244 s on Kaggle [measured D2-sample-v2]. Paper config: 24,014 files pulled inside the training session.

### 5.8 Test data, and the checks that it is the authors'
| Group | Datasets (test images: normal / defective) | Where from |
|---|---|---|
| Main | MVTec AD (467 / 1,258), VisA (962 / 1,200) | Official archives already on Kaggle from AdaptCLIP-Repro (read-only, hashes re-checked); VisA re-arranged with spot-diff's own script into the layout the loader reads |
| Industrial, Phase 4 | BTAD (451 / 290), MPDD (176 / 282), KSDD (347 / 52), DTD-Synthetic (357 / 947) | AdaptCLIP-Repro's data2 output (original sources, hashes re-checked) |
| Medical, image level | HeadCT (100 / 100), BrainMRI (98 / 155), BR35H (1,500 / 1,500) | Kaggle copies published by each dataset's own authors |
| Medical, pixel level | ISIC 379, ClinicDB 612, ColonDB 380, Kvasir 1,000, Endo 200, TN3K 614 (all images have a lesion) | ISIC 2016 official; ColonDB from PraNet's TestDataset; ClinicDB and Kvasir from the figshare "Polyp DataSet" (owner's browser download); EndoTect 2020 test set; TN3K |

Two checks before any number counts:
1. **Data check** (`setcheck.py`): the official loaders are run over our copy; they must return every image on disk
   with the expected normal/defective counts.
2. **The released model as a ruler**: if the released checkpoint gives the authors' numbers on our copy (A1 rule,
   0.2 pp), our copy is the one they used. This caught a real mistake (§9: ClinicDB and Kvasir).

### 5.9 Training on Kaggle's T4s
- **Memory**: batch 8 at 768 × 768 in full precision ran out of memory on a 16 GB T4 (15.37 GB at failure). Fix:
  *gradient checkpointing* (keep less in memory, recompute it during the backward pass): same numbers, more compute.
  Peak 7.00 GB (code config), 10.07 GB (paper config) [measured G3-gpu1-v2].
- **Time**: one step took 76-80 s on one T4, so the paper config's 500 steps would need about 11 h, too close to the
  12 h limit. Fix: **split each step's 4 micro-batches over the 2 T4s** (patch 0009): each GPU computes 2, the
  gradients are added in the same order as on one GPU, and GPU random numbers are positioned exactly where a one-GPU
  run would have them. On the CPU this is bit-identical to one process (tested).
- **The gate before the real runs** (B1): two ordinary one-GPU runs of 4 steps already differ slightly (largest
  difference in any weight 4.95e-6, because GPU arithmetic is not exactly repeatable); the split run differed from
  run A by 5.01e-6, the same size: pass [measured B1-gpu2-v1-gate].
- **The real runs**: code config 200 steps in 144.6 min (43.4 s/step), paper config 500 steps in 370.6 min
  (44.5 s/step); both served logs equal their replay lists [measured B2-gpu2-v1-code, -paper].
- **Evaluation is exactly repeatable**: the same model evaluated in another session on another machine gave
  byte-identical result files [measured B3-gpu3-v1-repeat].

### 5.10 Kaggle machinery
- **Code bundle**: a private Kaggle dataset with a snapshot of our repo at a clean commit plus both pinned upstream
  trees, and a manifest of every file's SHA-256. Each notebook proves it runs exactly that code.
- **Each GPU notebook**: unpack the bundle → build the Python environment from the hashed lock file → check the
  upstream trees and apply the patches → check the 2 GPUs → re-check every input by hash → prepare data → data
  check → evaluate (one model per GPU at a time) → `STATUS.json` with the verdict of every step.
- Afterwards the small outputs (CSV, JSON, logs) are copied into `outputs/<run>/` and committed; rows go into the
  ledgers; `REPORT.md` is regenerated.

### 5.11 Timeline of every session
| When | Session | Elapsed | What it did | Outcome |
|---|---|---|---|---|
| 11-29 | Mac (S1-S6) | — | pins, environment, patches, replay, zip tool, bundle, tests | done |
| 11-29 | CPU D1 (v1, v2) | 6.0 + 4.9 min | download 9 weight files, compare Hugging Face vs Google Drive copies | v1 our bug; v2 pass |
| 11-29 | CPU D2 (v1, v2) | 16.4 + 7.5 min | replay on Kaggle; pull the code-config sample | v1 rate-limited; v2 pass |
| 11-29 | CPU D3 | 8.2 min | MVTec AD + VisA test sets | pass |
| 11-29/30 | GPU 1 (v1, v2) | 2.1 + 67.1 min | GPU probe; G2 equality gate; G3 training rehearsal; A1 four backbones | v1 our bug; v2 pass |
| 11-30 | GPU 2 | 545.3 min | B1 gate; B2 training of both configs; B3 code-model evaluation | all pass except the paper-model evaluation (our bug, no numbers) |
| 11-30 | GPU 3 | 33.1 min | paper-model evaluation; determinism repeat | pass |
| 11-30 | GPU 4 | 26.7 min | BTAD, MPDD, KSDD, DTD-Synthetic × 3 models | pass |
| 12-01 | CPU M-data | — | the medical copies | pass |
| 12-01 | GPU 5 | 43.3 min | 9 medical sets × 3 models | 7 of 9 match; ClinicDB, Kvasir were subsets |
| 12-01 | GPU 6 | 15.6 min | ClinicDB 612 + Kvasir 1,000 (whole sets) × 3 models | pass |

GPU time: about 12.2 h in all (elapsed session times; Kaggle's own counter was not read).

---

## 6. Our own code

Everything in `src/anomalyvfm_repro/` (each file starts with a plain-language header):

| Module | Job |
|---|---|
| `assets.py` | The table of weight files (sources, sizes, hashes) and downloads that check them |
| `weights_check.py` | Compares Hugging Face vs Drive checkpoints tensor by tensor; checks test.py can load each; the DINOv2 fix (§8.1) |
| `hfcache.py` | Pre-fetches Hugging Face models at pinned revisions and checks their hashes |
| `upstream.py` | Checks a copy of the upstream code against its SHA-256 manifest, then applies the patches |
| `bundle.py` | Builds and verifies the private code bundle for Kaggle |
| `replay.py` | The shuffle replay (§5.6) |
| `zipfetch.py` | Pulls single files out of the 94 GB zip (§5.7) |
| `evalsets.py`, `visa.py` | MVTec AD and VisA test sets in the loaders' layout; refuses dangerous folder names |
| `medsets.py` | The medical copies: sources, sizes, hashes, the figshare polyp file checks |
| `setcheck.py` | The data check with the official loaders (§5.8) |
| `configs.py` | The two configs' training and evaluation flags, from one place (§9, mistake 4) |
| `trainrun.py`, `splitrun.py`, `splitgate.py` | Measuring a training run; starting a 2-GPU split run; the B1 gate rule |
| `notebook.py` | Building blocks shared by the Kaggle notebooks; `STATUS.json` |
| `compare.py`, `report.py` | Results vs references → RESULTS.csv rows; RESULTS.csv → REPORT.md sections A and B |

Kaggle notebooks (`kaggle/`): `d1_weights`, `d2_sample`, `d3_evalsets` (CPU), `g1_session` (GPU 1), `b_session`
(GPU 2), `b3_eval` (GPU 3), `p4_eval` (GPU 4), `m_data` (CPU), `m_eval` (GPU 5), `m_polyp_eval` (GPU 6).
Tests: 21 test files in `tests/` (the safety-hook tests in `tests/hooks/` run separately); the full suite passed
(448 tests, 1 network test skipped) at commit 3a62ea9. They
include official-vs-patched equality tests run on a tiny stand-in model on the CPU.

---

## 7. All the headline numbers

Per-class tables and all 7 metrics: `docs/REPORT.md`. Here: dataset averages, in percent.
Columns: **Paper** = the paper's Table 2 (industrial) or Table 3 (medical) [reported by the paper];
**Released** = the authors' released RADIO checkpoint, our run; **Code** = our code-config retrain; **Paper cfg** =
our paper-config retrain, with its difference from the paper's number in brackets. Released, Code and Paper cfg
are measured (runs A1-gpu1-v2-radio, B3-gpu2-v1-code, B3-gpu3-v1-paper for MVTec AD and VisA; P4-gpu4-v1-* for
BTAD to DTD-Synthetic; M-gpu5-v1-* and, for ClinicDB and Kvasir, M-gpu6-v1-*). The Medical-I3 / -P6 rows are plain
averages of the rows above them; the Code averages were computed for this guide from the same ledger rows.

### 7.1 Image level
| Dataset | Paper I-AUROC | Released | Code | Paper cfg (Δ) | Paper I-F1-max | Released | Code | Paper cfg (Δ) |
|---|---|---|---|---|---|---|---|---|
| MVTec AD | 94.9 | 96.45 | 96.46 | 93.82 (−1.08) | 94.1 | 95.20 | 95.21 | 94.13 (+0.03) |
| VisA | 93.6 | 92.89 | 92.86 | 93.16 (−0.44) | 90.1 | 88.87 | 88.84 | 89.73 (−0.37) |
| BTAD | 96.0 | 93.62 | 93.61 | 92.98 (−3.02) | 91.0 | 91.65 | 91.51 | 92.28 (+1.28) |
| MPDD | 85.5 | 85.73 | 85.79 | 84.07 (−1.43) | 87.8 | 87.12 | 87.73 | 87.77 (−0.03) |
| KSDD | 92.5 | 96.54 | 96.55 | 86.39 (−6.11) | 69.7 | 76.40 | 76.40 | 53.61 (−16.09) |
| DTD-Synthetic | 99.4 | 99.59 | 99.59 | 98.82 (−0.58) | 99.0 | 99.27 | 99.27 | 98.58 (−0.42) |
| HeadCT | 94.8 | 94.03 | 94.05 | 90.16 (−4.64) | 90.5 | 88.89 | 88.89 | 87.44 (−3.06) |
| BrainMRI | 92.9 | 93.38 | 93.43 | 91.82 (−1.08) | 92.5 | 91.08 | 91.08 | 88.68 (−3.82) |
| BR35H | 94.4 | 95.12 | 95.15 | 93.14 (−1.26) | 90.2 | 89.41 | 89.58 | 86.23 (−3.97) |
| **Medical-I3** | 94.0 | 94.17 | 94.21 | 91.71 (−2.29) | 91.1 | 89.79 | 89.85 | 87.45 (−3.65) |

### 7.2 Pixel level
| Dataset | Paper P-AUROC | Released | Code | Paper cfg (Δ) | Paper P-F1-max | Released | Code | Paper cfg (Δ) |
|---|---|---|---|---|---|---|---|---|
| MVTec AD | 92.7 | 92.04 | 92.01 | 87.67 (−5.03) | 45.2 | 49.23 | 49.15 | 33.62 (−11.58) |
| VisA | 96.2 | 95.75 | 95.74 | 92.35 (−3.85) | 31.2 | 31.96 | 31.88 | 14.88 (−16.32) |
| BTAD | 92.3 | 89.46 | 89.37 | 88.95 (−3.35) | 49.7 | 39.64 | 39.43 | 36.73 (−12.97) |
| MPDD | 97.0 | 96.83 | 96.80 | 94.09 (−2.91) | 38.1 | 37.49 | 37.37 | 19.12 (−18.98) |
| KSDD | 99.0 | 98.41 | 98.39 | 90.60 (−8.40) | 10.1 | 4.79 | 4.74 | 2.79 (−7.31) |
| DTD-Synthetic | 99.4 | 99.49 | 99.49 | 97.63 (−1.77) | 66.5 | 71.00 | 70.99 | 38.15 (−28.35) |
| ISIC | 90.8 | 90.49 | 90.48 | 84.27 (−6.53) | 74.4 | 75.66 | 75.62 | 73.12 (−1.28) |
| ClinicDB | 92.0 | 91.65 | 91.68 | 86.86 (−5.14) | 57.6 | 59.67 | 59.83 | 50.56 (−7.04) |
| ColonDB | 85.6 | 83.89 | 83.92 | 77.95 (−7.65) | 42.8 | 46.09 | 46.23 | 37.30 (−5.50) |
| Kvasir | 90.6 | 88.24 | 88.24 | 79.29 (−11.31) | 63.2 | 60.91 | 60.89 | 51.39 (−11.81) |
| Endo | 92.2 | 90.61 | 90.60 | 82.14 (−10.06) | 64.4 | 62.85 | 62.85 | 52.29 (−12.11) |
| TN3K | 89.0 | 88.15 | 88.11 | 78.67 (−10.33) | 55.6 | 53.59 | 53.55 | 45.30 (−10.30) |
| **Medical-P6** | 90.0 | 88.84 | 88.84 | 81.53 (−8.47) | 59.7 | 59.80 | 59.83 | 51.66 (−8.04) |

### 7.3 How to read these tables
1. **Released vs the authors' files (Step A)** — not in the tables above because they are equal: on all 15 datasets
   the released RADIO checkpoint is within 0.032 pp of the authors' files on every average (largest: KSDD I-AP;
   75 averages compared), and the other three
   backbones within 0.07 pp on MVTec AD and VisA (REPORT A). Only 5 of about 1,500 class × metric values on MVTec
   AD and VisA differ by more than 0.2 pp, the largest −0.63 pp (DINOv2, VisA pcb3, I-F1-max, a threshold metric)
   (K§1.3). 🟢
2. **Code vs Released (Step B, released code)**: within 0.22 pp on every dataset average and all 7 metrics, except
   MPDD I-F1-max +0.61 (one class, connector, +3.2 pp: 44 images, so one image changing side moves it by points)
   (REPORT C.1, C.4, C.5). 🟢
3. **Paper cfg vs Paper (Step B, paper settings)**: image level within 1.5 pp on MVTec AD, VisA, MPDD and
   DTD-Synthetic, further on BTAD (−3.02), KSDD (−6.11 / −16.09) and the medical image sets (−1.08 to −4.64);
   pixel level below on all 12 sets: P-AUROC −1.77 to −11.31, P-F1-max −1.28 to −28.35. 🔴
4. **Released vs Paper (the paper's own table vs the authors' own model)** [arithmetic on the rows above]: equal on
   average for Medical-P6 F1 (59.80 vs 59.7) but different on single datasets, in both directions: BTAD P-F1-max
   −10.06, KSDD P-F1-max −5.31, BTAD I-AUROC −2.38; KSDD I-F1-max +6.70, DTD-Synthetic P-F1-max +4.50, KSDD
   I-AUROC +4.04, MVTec AD P-F1-max +4.03. So the paper's tables were not made with the released checkpoint. 🟡

### 7.4 Other measured facts
- Training losses: §2.4. Training times and memory: §5.9.
- Evaluation of one model on MVTec AD + VisA takes about 12 min on a T4 (RADIO 11.9 min, peak 3.9 GB) [measured
  A1-gpu1-v2, G2-gpu1-v2].
- GPU training is not bit-repeatable (two identical runs differ by up to 4.95e-6 in a weight); evaluation is
  (byte-identical files) [measured B1-gpu2-v1-gate, B3-gpu3-v1-repeat].

---

## 8. Every difference between us and the paper, and what it means

### 8.1 Differences in how the runs were made
| Item | Paper | Our code-config run | Our paper-config run | Could it matter? |
|---|---|---|---|---|
| Training images | 10,000 (FLUX + DINOv2 filter), not released | released set: the exact 6,400 the README command draws | released set: the exact 16,000 this config draws | Yes, for the paper config (cannot be tested without their data) |
| Adapter | LoRA | DoRA (code) | LoRA | — (as stated) |
| Steps | 500 | 200 (code) | 500 | — |
| Decoder up-blocks | 2, "bilinear" | 1, nearest (code) | 2, **nearest** (the code's decoder; we did not change it) | Small; unknown |
| L1 clip | none | clip (code) | none | Leading hypothesis (§8.2) |
| Weight decay | not stated | 1e-2 (code) | 1e-2 (code default) | Unknown |
| Seed | not stated | 12 (README) | 12 | One run each; spread unknown |
| GPU | A100 | 2 × T4, fp32, gradient checkpointing, 2-GPU split | same | Tiny: the largest weight difference between two identical T4 runs is ~5e-6; the code run still matches the released model |
| Map smoothing, scoring grid | not stated | 5 × 5 mean, 96 × 96 | 5 × 5 mean, **192 × 192** | Possible for pixel F1 (§8.2, item 3) |
| Datasets | 9 industrial + 9 medical | 6 + 9 | 6 + 9 | The 9-industrial average cannot be formed yet |

And for Step A of DINOv2 only: the Google Drive DINOv2 file holds 48 duplicate tensors that the current code does
not expect. We dropped them after proving each equals the frozen pretrained tensor, so no value changed (named
change "dinov2 checkpoint reconciled", DECISIONS 2026-11-29); the result matches the authors' files.

### 8.2 Why the paper-config model localises badly: the hypotheses (REPORT C.2; none tested)
The pattern is the same on all 15 datasets: the image score (from the summary tokens) trained fine, the anomaly map
did not. Possible causes, most likely first in our judgement:
1. **The unclipped confidence-weighted loss** (§2.4): without the clip the mask loss has no floor and rewards making
   easy background pixels ever more certain; it went negative in our run (−0.366). The authors' own comment says the
   clip makes training "extremely more stable". *Test*: retrain the paper config with only the clip switched back on
   (about 7 GPU-hours, estimate).
2. **Different training data**: the paper's 10,000 images are not released; the released set has reported mask
   misalignments (issue #2), which hurt pixel learning more than image learning. Cannot be tested.
3. **Scoring grid**: 2 up-blocks means scoring at 192 × 192, where the fixed 5 × 5 smoothing covers a quarter of the
   area it covers at 96 × 96. The paper states neither. Re-scoring at 96 × 96 would be choosing the evaluation after
   seeing results, so it could only ever be a labelled diagnostic, never a reported number.
4. **One run**: the authors also trained each model once; the seed-to-seed spread is unknown. Gaps of 11-16 pp
   seem too large for seed noise alone (estimate).
5. **Table 2 may not come from exactly these settings** (unverified): the authors' own released model differs from
   their table too (§7.3 item 4).

### 8.3 KSDD labels depend on the map size
KSDD's loader calls an image defective if its mask, after resizing to the map size, still has a pixel above 0.5.
At 96 × 96 (released and code models) 2 of the 52 defective images become "normal" because their defect is tiny; at
192 × 192 (paper-config model) all 52 count [measured, data check]. So the paper-config KSDD numbers use slightly
different labels. The authors' released-model KSDD numbers were made with the 96 × 96 labels too (ours match theirs).

### 8.4 The ClinicDB and Kvasir story (REPORT C.5)
Session 5 used PraNet's "TestDataset", whose ClinicDB and Kvasir folders hold only PraNet's test splits (62 and 100
images). The released model then missed the authors' numbers on these two sets only (ClinicDB pixel F1-max −6.11
pp). The benchmark uses the whole sets (612 and 1,000). The owner downloaded the figshare "Polyp DataSet" (583 MB;
figshare blocks scripts) in a browser; we checked its size and MD5 against figshare's record, stored it privately on
Kaggle unchanged, and in session 6 the released model matched the authors on both sets within 0.003 pp. So the
subsets were the whole cause [measured]. Session 5's rows stay in RESULTS.csv and are marked replaced in the report.

---

## 9. Mistakes we made and how they were caught
None produced a wrong recorded number; each was stopped by a check and fixed before results were used.
1. **D1 v1**: the weights notebook crashed at its comparison step (a folder not created). Fixed; v2 passed.
2. **D2 v1**: Hugging Face rate-limited our 12 requests/s (432 of 9,601 files refused). Fixed by fetching from the
   download server's direct link (no limit); v2 pulled all files in 4 min.
3. **GPU 1 v1**: a `.gitignore` rule hid a manifest from git, so the notebook's input check failed. Fixed, with a
   test that tracked manifests are really in git.
4. **GPU 2, paper-model evaluation**: evaluated with test.py's default flags (DoRA, 1 up-block) instead of the
   training flags; the strict load refused the model, so no numbers were produced. Fixed by `configs.py` (one source
   for both scripts' flags, with a test) and re-run in GPU session 3.
5. **Session 5, ClinicDB and Kvasir**: copies chosen by folder names without checking image counts. Caught by the
   released-model rule (§8.4), fixed with the owner's download.
6. **Open oddity, not a mistake**: the reconciled DINOv2 file has a different SHA-256 on Kaggle than on the Mac
   although the source bytes are the same; the cause was not found. Step A's DINOv2 match does not depend on it.

---

## 10. What is not done or not verified
- **Not measured**: KSDD2, DAGM, Real-IAD (so no 9-industrial average); the few-shot results (Table 4); the
  ablations (Tables 1, 5, supplementary); inference speed (Table 6); retraining of DINOv2, CLIP or SigLIP2; DINOv3
  (needs gated weights); generating synthetic data.
- **Not verified**: why the paper config localises badly (§8.2, untested); the seed-to-seed spread (one run per
  config, as the authors); that our training sample is the authors' (indirect evidence only, §5.6); the cause of the
  run-to-run GPU noise (a hypothesis about attention's backward pass, unconfirmed); whether figshare's polyp masks have
  the same pixels as PraNet's (bytes differ, pixels not compared; ColonDB matched anyway); the DINOv2 hash oddity;
  the mask misalignment reported in issue #2 (not audited).
- **Possible next steps (owner decides)**: KSDD2 + DAGM (then Real-IAD); the paper config with the clip back on
  (tests hypothesis 1, about 7 GPU-h); a second seed; MVTec 3D-AD.

---

## 11. Where everything is
| Want | Look in |
|---|---|
| Current status, next steps | `STATE.md` |
| Every fact, with source and date | `docs/KNOWLEDGE.md` |
| Every result, per class, all 7 metrics | `docs/REPORT.md` (sections A, B generated; C hand-written) |
| Why each choice was made | `DECISIONS.md` |
| Each run's settings and environment | `ledgers/RUNS.csv` |
| Each measured value and its reference | `ledgers/RESULTS.csv` |
| Each file we downloaded, with hashes | `ledgers/DATA.csv` |
| Pass rules written before each run | `experiments/registry.yaml` |
| Raw outputs of every run | `outputs/<run>/` (STATUS.json, logs, results CSVs) |
| The paper's numbers, all 737 | `reference/paper_numbers.csv`; full note `reference/anomalyvfm-2026_note.md` |
| Day-by-day log | `docs/journal/` |
| Rules for AI agents in this repo | `AGENTS.md`, `CLAUDE.md` |

Regenerate the report: `uv run python -m anomalyvfm_repro.report`. Tests: `uv run pytest -q -m "not slow"`
(about 2.5 min) or `uv run pytest -q` (about 25 min).

---

## Appendix A: glossary
- **Adapter / PEFT**: a small trainable add-on inside a frozen network (parameter-efficient fine-tuning).
- **AdamW**: the optimiser (the rule that turns gradients into weight updates); "weight decay" pulls weights slightly
  toward zero each step.
- **Backbone**: the big pretrained network that turns an image into features (here RADIO).
- **Batch / micro-batch / gradient accumulation**: images processed together; a batch of 32 done as 4 groups of 8
  whose gradients are added before one update.
- **bf16 / fp16 / fp32**: number formats; fp32 = full precision (training), fp16 = half precision (evaluation, the
  code's default), bf16 = another half format a T4 does not support natively.
- **Checkpoint**: a saved trained model (`model.pkl` or `.safetensors`).
- **CLS / summary token**: extra tokens a ViT uses to describe the whole image.
- **Convolution (3 × 3, 1 × 1)**: a small filter slid over a grid; 3 × 3 looks at neighbours, 1 × 1 mixes channels
  at one position.
- **CRC-32 / MD5 / SHA-256**: checksums; equal checksums mean equal bytes (SHA-256 is the strongest).
- **Focal loss**: a classification loss that down-weights easy examples.
- **Gradient checkpointing**: saving memory by recomputing parts of the forward pass during the backward pass.
- **GroupNorm**: rescales numbers within each image (per group of channels), independent of other images.
- **Kaggle**: free cloud notebooks with GPUs (here 2 × T4, 12 h per session, 30 h per week).
- **L1 loss**: the absolute difference |prediction − target|.
- **LoRA / DoRA**: low-rank adapters (§2.2).
- **Patch / token**: a 16 × 16-pixel square of the image / the 1,024 numbers that describe it.
- **Seed**: the starting point of the random-number generator; same seed, same code, same random numbers.
- **Sigmoid**: squashes any number into 0..1.
- **T4**: an NVIDIA GPU with 16 GB memory (older and slower than the authors' A100).
- **ViT (vision transformer)**: an image network built from attention blocks over patch tokens.
- **Zero-shot**: used on a new product without any training images of it.
