# DECISIONS (append-only)

Template:
```
## YYYY-MM-DD <title>
Source: owner | technical   Supersedes: <entry or none>
Context / Options / Decision / Evidence / Consequences
```

## 2026-11-29 Project scope and set-up (owner answers in the DefectLens chat)
Source: owner   Supersedes: none
Context: the owner asked for a folder and repo to recreate AnomalyVFM on Kaggle, feasible and in the least time,
reusing AdaptCLIP-Repro's code where useful.
Decisions (owner, Claude's recommendation first in each question):
- Target: **released code first, then the paper's settings** — (1) evaluate the released checkpoints against the
  authors' per-class results files, (2) retrain with the released code and data, (3) one training with the paper's
  settings (LoRA, 500 steps, 2 decoder blocks) on the same released data, compared with Table 2.
- Backbones: **RADIO evaluated and retrained; DINOv2, CLIP and SigLIP2 evaluated only** (released checkpoints).
- Kaggle: **standing approval** for this project's private notebooks and datasets (as in AdaptCLIP-Repro).
- Training data: **the authors' exact sample**, found by replaying their script's shuffle (seed 12), then only
  those files pulled from the 94 GB zip.
Carried over without asking (same owner choices in AdaptCLIP-Repro, 2026-11-22): private GitHub repo
`Ahmed-Elghazaly/anomalyvfm-repro`; Kaggle CLI from the Mac; MVTec AD + VisA first, other datasets later; one
training seed; slim standalone rules.

## 2026-11-29 Reuse the AdaptCLIP-Repro Kaggle test data read-only
Source: technical   Supersedes: none
Options: (a) attach `nanonanite/adaptclip-repro-data` v1 (MVTec/VisA archives) as a kernel source with hash
checks; (b) download the archives again into a new data notebook.
Decision: (a): the files are byte-identical official archives with recorded SHA-256 (K§3.3); no second MVTec
form or download. Each run re-checks the hashes, so a changed source cannot go unnoticed.
Consequences: if that output is ever deleted, D3 falls back to (b) with the same hashes.

## 2026-11-29 Pull only the needed synthetic images by HTTP range requests
Source: technical   Supersedes: none
Evidence: the zip's directory lists offsets and CRC-32 of all 84,615 files (`reference/synthetic_zip_index.csv`);
3 files were fetched and CRC-checked from the Mac on 2026-11-29 (K§3.2).
Decision: code config's 6,400 files go into a CPU notebook's output (~10.7 GB, under 20 GB); the paper config's
16,000 (~26.7 GB) are pulled into `/tmp` inside the GPU session. Every file is CRC-checked.

## 2026-11-29 S1: pin RADIO at the last commit before the AnomalyVFM pin; Step A evaluation path
Source: technical   Supersedes: none
Context: `models/radio.py` loads RADIO from unpinned GitHub main; the authors' run used whatever main was then.
Options (RADIO pin): (a) `fbd19ec` (2026-02-11), the newest commit on or before the AnomalyVFM pin date
2026-04-21; (b) current main `4ffaf15` (2026-10-06).
Decision: (a). Same rule as the package date limit (no code newer than the authors' release). Evidence: the diffs
`056609d`→`fbd19ec`→`4ffaf15` add no module or parameter on the `radio_v2.5-l` no-adaptor path (K§3.1), so (a)
and (b) build the same model with the same random draws; the choice cannot move the replayed sample or a number.
Step A path (K§4.1): numbers come from test.py's fp16 path; the Drive `.pkl` through unmodified test.py is the
reference; HF safetensors are loaded into the same test.py model (their 532 tensors hold the same three parts,
K§3.1); `hf_model.py`'s bf16 autocast is not used for numbers (T4 lacks native bf16).
Consequences: S2 pins `third_party/RADIO` at `fbd19ec1e68483482d7d96a59cb639880a8b33ed`; S4(d) loads it with
`source="local"`; bundles keep RADIO's LICENSE (non-commercial research use, K§3.1).

## 2026-11-29 S3: environment = official pins minus contrib-opencv and diffusers; date limit; Mac wheel target
Source: technical   Supersedes: PLAN S3's "drop the duplicate `opencv_python`" (same intent, other copy)
Context: the official list installs two packages that both provide `cv2`, and one generation-only package.
Options (cv2): (a) drop `opencv_python` 4.11.0.86 (PLAN v1.0); (b) drop `opencv_contrib_python` 4.12.0.88.
Decision: (b). ADEval requires `opencv-python` by name, so under (a) the resolver pulled an unpinned 4.13.0.92 and
two `cv2` copies again (measured on the Mac: `cv2.__version__` = 4.13.0). (b) leaves exactly one, an official pin.
cv2 is used only by `--save-images`, so neither choice can move a number. `diffusers` dropped: imported only by
`image_gen_models/`. Unpinned packages limited to 2026-04-21T06:54:29Z (the pinned commit), certifi to 2026-11-29
(GHSA-6q48-6c7w-9gw2). Mac only: sync with `--python-platform aarch64-apple-darwin` + `MACOSX_DEPLOYMENT_TARGET=13.0`
so scipy's loadable macOS-12 wheel is used (same version).
Evidence: K§4.1 (import audit, advisory, wheel lists, PyTorch build script, scipy load test).
Consequences: `tests/test_env.py` guards the list, the lock export and the single cv2. Kaggle installs
`env/requirements.lock.txt` with `--require-hashes`; G1 records the torch wheel build tag and `get_arch_list()`.

## 2026-11-29 S4: memory fix order for training on a T4; HF checkpoints through test.py
Source: technical   Supersedes: PLAN v1.0 G3 "choose the largest micro-batch that fits (neutral)"
Context: batch 8 at 768² may not fit 16 GB. RADIO's patch generator has pos_dropout 0.1 and, in train mode,
draws one GPU random number per image per forward (K§2.2).
Options: (a) micro-batch split of each batch of 8; (b) gradient checkpointing (timm, non-reentrant, RNG kept).
Decision: (b) first: same values, only more compute (tested on a tiny timm ViT). (a) only if (b) at batch 8 still
does not fit, recorded as a named change ("statistically equivalent, not bit-identical": per-micro-batch dropout
draws). Both are in patch 0005, off by default. G3 measures memory for batch 8 with and without (b).
Also: patch 0007 lets test.py load the HF `model.safetensors` (strict loads), implementing DECISIONS S1's Step A
path; whether the HF names match test.py's hub-built RADIO is checked on the real file in D1 (CPU).

## 2026-11-29 Owner: correctness over usage pacing in this session
Source: owner   Supersedes: CLAUDE.md "stop at about 85% of the 5-hour limit" (for session 1 only)
Owner, mid-session: "Ignore the 85% just be perfect in everything pls". Work continues past 85% of the 5-hour
window; every step is checked before the next relies on it. The plan's hard limits still apply.

## 2026-11-29 Base-backbone pins for the Step A evaluation of DINOv2, CLIP and SigLIP2
Source: technical   Supersedes: none
Context: models/dinov2.py, clip.py and siglip2.py fetch their base backbones unpinned at run time (K§4.1).
Decision: the RADIO rule (newest commit/revision on or before the AnomalyVFM pin, 2026-04-21): DINOv2 GitHub
`7b187bd4`, CLIP HF `ce19dc91`, SigLIP2 HF `cc24074f` (K§3.1). For CLIP and SigLIP2 these equal today's main
(last changed 2022 and 2025), so the choice is moot; for DINOv2 two later commits exist. The released checkpoints
overwrite every backbone tensor (test.py loads strict), so the base weights only need to construct the modules.
Consequences: patch 0008 before A1 (DINOv2 from a local pinned clone; HF revisions passed explicitly); the three
base files are fetched with size (and, for HF, SHA-256) checks.

## 2026-11-29 DINOv2 released checkpoint: reconcile the Drive file (named change "dinov2 checkpoint reconciled")
Source: technical   Supersedes: A1 plan "DINOv2 from the HF safetensors"
Context (CPU dry run on the Mac, 2026-11-29): with the pinned code (DoRA wrappers of 2026-04-20) the DINOv2 model
expects `blocks.N.attn.proj.layer.bias`. The HF file names it `proj.bias` (strict load: 24 missing keys); the Drive
.pkl (2026-04-08) has `proj.layer.bias` and also `proj.weight` / `proj.bias` (48 unexpected keys). All 296 Drive
tensors that exist in the pretrained DINOv2 are bit-equal to it (frozen), and HF == Drive on all 560 common tensors.
Options: (a) load non-strict (silent: rejected); (b) rename the HF bias key; (c) drop the Drive file's 48 extra
tensors after proving each equals the frozen pretrained tensor of the same name, and require no missing key.
Decision: (c), `weights_check.reconcile`: no tensor value changes, test.py stays unchanged and loads strict. Proven
on the Mac: 48 dropped (all equal pretrained), 560 kept, test.py's own loading code accepts it. The GPU session
rebuilds the file and checks its SHA-256 against the Mac's (99fa7157…1350, 1,359,579,823 B).
Consequences: A1 reports DINOv2 under this named change. RADIO, CLIP and SigLIP2 need no reconciliation (D1).

## 2026-11-30 Step B in one 2×T4 session, each run split across both GPUs (named change "two-GPU accumulation split", patch 0009)
Source: owner + technical   Supersedes: PLAN B2 "code config on T4 #0, paper config on T4 #1"
Context: measured on a T4 (G3-gpu1-v2): batch 8 at 768² needs gradient checkpointing; 76.4 / 79.6 s per step, so
code config 200 steps ≈ 4.2 h and paper config 500 steps ≈ 11.0 h [E]. Kaggle: "the entire Notebook must execute
within 12 hours" to save [V kaggle.com/docs/notebooks, 2026-11-30], so an 11 h run risks losing everything. The
owner asked to choose one vs two sessions ourselves and for any speed-up that keeps the results exact.
Options: (a) one session, paper config on one T4 with checkpoints and a self-stop, resume if stopped;
(b) two sessions of 250 paper steps (always one resume); (c) split each step's 4 micro-batches over the 2 T4s;
(d) fp16 autocast for training (rejected: changes the numerics; the code trains in fp32); (e) checkpoint only
some ViT blocks (neutral, ~5-10% [E]; not needed once (c) fits); (f) DDP with DistributedSampler (rejected:
changes the sample order and the random draws).
Decision: (c), with (a) as the in-session fallback if its gate fails. Why it is exact: the official step already
adds 4 independent micro-batch gradients (decoder uses GroupNorm, no batch statistics); each rank iterates the same
DataLoader and skips the micro-batches it does not own; the CUDA generator offset is set where a one-GPU run
stands before each micro-batch (PyTorch v2.10.0 CUDAGeneratorImpl: fixed advance per op [V source 2026-11-30]),
and checked; gradients are added in the one-GPU order with the same float32 adds; parameters are checked equal
on every rank every step. CPU: bit-identical to the one-process run for 2 and 4 ranks (tests). GPU: gated by
B1-split-gate against two one-GPU runs (the GPU's own noise).
Consequences: one session ≈ 8.5 h [E] (gate ~10 min, code ~2.2 h, paper ~5.7 h, evaluation ~0.3 h), ≈ 3 GPU-h
less than (a)/(b); no resume needed if the gate passes; training deadline 10.5 h, evaluation only before 11.0 h.

## 2026-11-30 Paper model evaluation: a session-3 evaluation with the training flags, plus the determinism repeat
Source: technical (a bug in our GPU session 2 notebook; the owner's standing approval covers private Kaggle runs)
Context: GPU session 2 (B-gpu2 v1, 9.1 h) passed the split gate and trained both configs to the end (code 200
steps in 2.41 h, paper 500 steps in 6.18 h; served logs equal their lists), and evaluated the code model. Its
paper-model evaluation called test.py without --peft-type lora --num-up-layers 2: test.py builds the network from
its own flags (default DoRA, 1 up layer), so load_state_dict refused the LoRA model (missing DoRA magnitude keys);
the registry's B3-eval command had the same gap. No number was produced, so nothing wrong was recorded.
Options: (a) a short evaluation-only session that attaches session 2's output (the model.pkl files are kept there);
(b) retrain the paper config (6+ h; pointless, the model exists).
Decision: (a). Both training and evaluation flags now come from anomalyvfm_repro.configs; a test parses the patched
train.py and test.py and requires the same network values for each config. The second T4 repeats the code-model
evaluation as Phase 3's determinism check (registry B3-repeat, byte-identical rule).
Consequences: about 0.5 GPU-h; Step B results complete after session 3.

## 2026-11-30 Phase 4 starts with BTAD, MPDD, KSDD and DTD-Synthetic, data from AdaptCLIP-Repro's Kaggle output
Source: owner ("4 ready datasets", 2026-11-30) + technical
Context: the paper evaluates on 9 industrial and 9 medical datasets; we have measured MVTec AD and VisA. AdaptCLIP-
Repro's data2 notebook already holds BTAD, MPDD, KolektorSDD (original zip) and DTD-Synthetic, fetched from the
original sources with SHA-256 and counts recorded; AnomalyVFM's loaders read exactly those layouts.
Options: (a) attach that output read-only (AGENTS.md allows attaching AdaptCLIP-Repro's data output); (b) download
again from the sources in a notebook of our own (same bytes, more work and load on the sources).
Decision: (a), with the archives' SHA-256 re-checked in-session against a committed copy of its manifest. KSDD is
used as AnomalyVFM's loader expects it (the original 399 images, label from the mask), not AdaptCLIP's strips.
Evaluated: the released RADIO checkpoint (the A1 rule doubles as the check of our data copy) and our two retrained
models; a data check (P4-data-check) runs the official loaders over the copies before any evaluation.
Consequences: about 1 GPU-h [E]; 6 of the paper's 9 industrial sets measured afterwards (KSDD2, DAGM, Real-IAD left).

## 2026-12-01 Phase 4, medical part: which copy of each of the nine medical test sets
Source: owner ("Medical sets first", 2026-12-01) + technical
Context: the paper's Table 3 has nine medical sets; the authors' results files cover all nine (results/radio/
medical_image, medical_pixel), so the released RADIO checkpoint can check our data copies as in Phase 4 part 1.
AnomalyVFM's loaders name folders that identify the copies: isbi/skin/test/ISBI2016_ISIC_Part1_Test_Data (ISIC
2016), polyp/CVC-ClinicDB, CVC-ColonDB, Kvasir (PraNet's TestDataset), EndoTect_2020_Segmentation_Test_Dataset
(exactly the Google Drive file AnomalyCLIP's README links), thyro/tn3k/test-image (TN3K's own layout); HeadCT,
BrainMRI and Br35H are published on Kaggle by their authors. AdaCLIP's processed copies were not used (prefer
original sources). The EndoTect organisers' Kaggle copy stores test masks as .jpg, which the loader cannot read.
Decision: the copies listed in anomalyvfm_repro.medsets, fetched and pinned by a CPU notebook (M-data); HeadCT is
re-arranged into test/good and test/hemorrhage from its labels.csv in the GPU session (the loader reads
test/<label>/*.png and calls an image normal when "good" is in its path). If the released checkpoint does not
match the authors' files on a set, that set's numbers are reported with the caveat, never adjusted.
Consequences: about 1.1 GB of data on Kaggle, none on the Mac; one CPU notebook, then one GPU session.

## 2026-12-01 ClinicDB and Kvasir: our copies are subsets; reported with the caveat, the whole sets need the owner
Source: technical (M-gpu5-v1) + the rule decided before the run (2026-12-01 "medical test sets": a set where the
released checkpoint does not match is reported with the caveat, never adjusted)
Context: the released RADIO checkpoint matches the authors' files on 7 of 9 medical sets but not on ClinicDB and
Kvasir. PraNet's TestDataset, which I chose by the loaders' folder names, holds only PraNet's test splits (62 and
100 images); AnomalyCLIP's and AdaCLIP's dataset tables give 612 and 1,000 (K§3.4). My earlier choice checked the
folder names but not the image counts: a mistake, caught by the released-checkpoint check as designed.
Options: (a) report ClinicDB and Kvasir as subsets and stop; (b) fetch the copy AnomalyCLIP's README links (figshare
"Polyp DataSet", 583 MB, MD5 published), which a script cannot download (bot check), so the owner downloads it in a
browser; then a private Kaggle dataset and a short GPU session on the two sets; (c) rebuild the whole sets from other
copies (Kaggle CVC-ClinicDB, simula Kvasir-SEG .jpg converted to .png): not the authors' copy, conversion choices
of our own.
Decision: (a) now; (b) proposed to the owner (NEEDS OWNER); (c) not taken. The count rule for these two sets
becomes 612 and 1,000 for any later run; nothing is re-scored or re-chosen by looking at results.
Consequences: Medical-P6 is not formed; ClinicDB and Kvasir numbers carry the "subset" caveat in REPORT C.5.

## 2026-12-01 ClinicDB and Kvasir: the whole sets from the owner's figshare download (outcome of the entry above)
Source: owner ("I'll download it myself", 2026-12-01) + technical (M-gpu6-v1)
Context: option (b) of the previous entry. The owner downloaded figshare DataSet.zip in a browser; its size and MD5
equal figshare's record and its folders are exactly what AnomalyVFM's loaders read (polyp/CVC-ClinicDB/images ...).
Decision: keep the file unchanged as a private Kaggle dataset (DataSet.zip.raw, because Kaggle unpacks archives),
re-check size, MD5 and SHA-256 in the GPU session, count rule 612 / 1,000 (setcheck), and let session 6's rows
replace session 5's for these two sets in the report only (report.SUPERSEDED; the old rows stay in RESULTS.csv).
Result: the released checkpoint matches the authors' files on both (≤ 0.003 pp), so the copy is the authors' and
Medical-P6 can be formed. Consequences: about 0.26 GPU-h; Phase 4's medical part is complete.

## 2026-12-03 Slide pictures: repeat recorded evaluations with --save-images (GPU session 7)
Source: owner ("a small simple presentation ... real images from dataset and model output", 2026-12-03) + technical
Context: no test image or anomaly map was ever saved: every run kept only scores (outputs/**/*.png are not
committed, and test.py's --save-images was never used). Models run only on Kaggle (AGENTS.md §2).
Options: (a) repeat the recorded evaluations on Kaggle with test.py's own --save-images, and accept the pictures
only if every result row and image score equals the recorded run's (evaluation is deterministic,
B3-gpu3-v1-repeat); (b) a new script that runs the models on a few images (new code; batch size and order differ,
so its maps could not be proven equal to the measured runs'); (c) CPU inference on the Mac (against AGENTS.md §2).
Decision: (a), on MVTec AD and Kvasir (one industrial and one medical set with masks; about 0.5 GPU-h [E]). Images
are picked by a fixed rule written in the registry before the run (V-viz), not by how their maps look. Training
examples come from the released synthetic data on the Mac (a few files by range request, zipfetch).

## 2026-12-03 Slide pictures cancelled
Source: owner ("just stop kaggle notebook and remove its slides", 2026-12-03)   Supersedes: 2026-12-03 "Slide pictures"
Context: GPU session 7 (registry V-viz) waited about 2.5 h in Kaggle's queue without starting.
Decision: cancel it. The Kaggle CLI has no cancel, so the private notebook nanonanite/anomalyvfm-repro-gpu7 was deleted
(owner's yes; it had never run, no outputs). The two heat-map slides were removed from the deck. The picture tooling
(viz.py, figures.py, kaggle/v_viz, their tests) was removed as unused code; it is in git history (commit 74f6b6c).
Consequences: no GPU time used; the deck shows only the released training example images, no model outputs.

## 2026-12-07 Phase 7: one shared 10-metric evaluator, both models, 17 datasets, saved maps
Source: owner (chat, 2026-12-07; same entry in AdaptCLIP-Repro DECISIONS.md)   Supersedes: none
Decision: (1) datasets: MVTec AD, VisA, BTAD, MPDD, KSDD, DTD-Synthetic, Br35H, HeadCT, BrainMRI, ISIC, CVC-ClinicDB
(612), CVC-ColonDB, Kvasir (1000), Endo, TN3K, plus KSDD2 and DAGM (new downloads; source/licence/size checked
first; owner asked if >= 5 GB); not Real-IAD, not MVTec 3D-AD. (2) One shared evaluator for both models, written in
AdaptCLIP-Repro (src/adaptclip_repro/fullmetrics.py) and vendored here byte-identically with a hash test, 10 metrics:
I-AUROC, I-AP, I-F1max, P-AUROC, P-AP, P-F1max, AUPRO@30%, AUPRO@5%, image TPR@1% FPR, TPR@5% FPR; image-only /
pixel-only sets report what applies (K§3.4); binned GPU AUPRO tested against an exact reference. Parity gate: the
metrics this repo already recorded must come out equal (within the earlier tolerance) to ledgers/RESULTS.csv; a
mismatch stops and is reported. (3) Checkpoints here: our code-config retrain (seed 12) and the released RADIO
weights; zero-shot only. (5) Save 256x256 float16 maps + per-image scores + file ids for every run, private Kaggle
output, never on the Mac; later metrics computable on CPU from them.

## 2026-12-07 KSDD2 and DAGM sources (Phase 7)
Source: owner (AskUserQuestion 2026-12-07: DAGM copy "Use it (Recommended)"; DAGM shots "All 10 (Recommended)")
Facts [V 2026-12-07]: KSDD2 = https://go.vicos.si/kolektorsdd2 -> data.vicos.si/datasets/KSDD/KolektorSDD2.zip,
853,126,555 B (HTTP Content-Length), CC BY-NC-SA 4.0 (vicos.si page; commercial use by request), test 110 defective +
894 normal, train 246 + 2,085, ~230x630 px. DAGM 2007 = Kaggle dataset
mhskjelvareid/dagm-2007-competition-dataset-optical-inspection (5,900,015,222 B, licence shown on Kaggle: Community
Data License Agreement - Sharing 1.0; layout DAGM_KaggleUpload/Class<n>/{Train,Test}/NNNN.PNG + Label/); its
description: classes 1-6 have 1000 normal + 150 defective images, classes 7-10 2000 + 300, split 50/50 into Train and
Test, so the test set is 8,050 images [count to be checked file by file on Kaggle]; masks are weak ellipses. The
original page (hci.iwr.uni-heidelberg.de) answered HTTP 500.
Decision: DAGM from that Kaggle copy, attached read-only in private notebooks only (never downloaded to the Mac);
AdaptCLIP evaluates all 10 shot/seed settings on DAGM (~2.7 GPU-h on one T4 [E]). KSDD2 from vicos.si (a Kaggle data
notebook downloads it). Few-shot references: KSDD2 and DAGM from their own Train normal images.

## 2026-12-07 — P7 parity miss accepted as an evaluator difference (after a check)
Source: owner (AskUserQuestion 2026-12-07: "Check, then accept (Recommended)").
Facts: P7-gpu8-v1 parity 29/30 (model x set). Miss: released RADIO, MPDD bracket_white AUPRO-0.3 recorded 88.407
(P4-gpu4-v1-released, ADEval 1.1.0, 200 strips) vs 88.200 (fullmetrics), -0.207 pp, tolerance 0.2 [M P7-gpu8-v1].
Over all 15 sets and both models AUROC-IMG, AP-IMG, F1-IMG and F1-PIXEL (exact in both evaluators) differ by 0.0, so
image scores and pixel maps are the same as in the earlier runs; only the three ADEval-binned metrics move.
Check on the saved 256x256 maps of that class (Mac, CPU; ADEval's CPU EvalAccumulator, same 200-strip code as the
CUDA one; maps sha256 05e1f019... = manifest): fullmetrics AUPRO@30 88.117 = exact reference (aupro_exact) 88.117;
ADEval 88.170 (+0.053); P-AP fullmetrics 13.429 vs ADEval 13.083 (-0.346); our code model: AUPRO 88.010 = exact vs
ADEval 87.962 [M, this check]. So ADEval's binning moves these metrics by amounts of the size seen; the exact
-0.207 cannot be reproduced (native-resolution maps not kept).
Decision: accept; the fullmetrics value is the exact one. RESULTS rows are written with the reference value and delta
on every compared row (the miss stays visible). The registry tolerance is NOT changed; no retuning.
