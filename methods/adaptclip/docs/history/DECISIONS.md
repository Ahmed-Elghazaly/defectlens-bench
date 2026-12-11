# DECISIONS (append-only)

Template:
```
## YYYY-MM-DD <title>
Source: owner | technical   Supersedes: <entry or none>
Context / Options / Decision / Evidence / Consequences
```

## 2026-11-22 Project scope and set-up (owner answers in the DefectLens chat)
Source: owner   Supersedes: none
Context: the owner wants AdaptCLIP recreated as a side project, separate from DefectLens, on Kaggle compute.
Decisions (owner, chosen from options with Claude's recommendation first):
- Goal: **both** — first evaluate the authors' released checkpoints and match the paper, then retrain both
  checkpoints ourselves with the same recipe (options rejected: weights only; own clean reimplementation).
- Datasets: **MVTec AD + VisA first**, then BTAD, MPDD, MVTec3D-RGB, DTD-Synthetic, KSDD, the four medical
  sets, and Real-IAD last if it fits.
- Repo: local folder `~/Downloads/AdaptCLIP-Repro` + a **private** GitHub repo `Ahmed-Elghazaly/adaptclip-repro`.
- Kaggle flow: **Kaggle CLI from the Mac** (owner creates the token; Claude pushes notebooks and pulls outputs;
  the owner approves each GPU run).
- Data source: **official sources**, stored as **private** Kaggle datasets with checksums.
- Training seeds: **1 seed for now** (seed 10, the authors' default); "maybe we can do more later".
- Rules: a **slim standalone copy** of the owner's DefectLens working rules (AGENTS.md, CLAUDE.md).
Consequences: PLAN.md v1.0.

## 2026-11-22 Run the official code, pinned, with patch files
Source: technical   Supersedes: none
Options: (a) official code at a pinned commit + small reviewed patches; (b) a rewrite.
Decision: (a). Upstream as a git submodule at `354d9e3`; every change is a `.patch` with its reason, and any
change that could move a number must first be shown to leave outputs identical on a subset.
Evidence: owner goal "faithful"; official code read in full on 2026-11-22 (KNOWLEDGE §2).
Consequences: the evaluator memory fix and the script bugs (KNOWLEDGE §2.4) are handled by patches/runner.

## 2026-11-22 Separate Python 3.12 environment inside Kaggle
Source: technical   Supersedes: none
Context: Kaggle's image is Python 3.13 (KNOWLEDGE §4); several official pins have no Python 3.13 wheels.
Options: (a) Kaggle's preinstalled packages; (b) loosen pins for 3.13; (c) a uv-made Python 3.12 venv with the
official pins, locked with hashes.
Decision: (c), dropping only `gradio` (unused, conflicts with pillow 11.3) and `opencv-python` (duplicate of
`opencv-python-headless`). (c) is chosen for faithfulness and for stability against Kaggle's two-weekly image
updates, so it holds even if (a) or (b) happened to install.
Consequences: each Kaggle session spends a few minutes building the venv (measure in G1; cache if slow).

## 2026-11-22 Prefer T4 × 2 over P100
Source: technical   Supersedes: none
Decision: use the 2 × T4 accelerator; run the two directions (MVTec→VisA, VisA→MVTec) in parallel, one per GPU.
Evidence: KNOWLEDGE §4: same 16 GB per GPU, two GPUs per session; Pascal support in newer CUDA builds is shaky.
Consequences: data loading shares 4 CPU cores between two jobs; check GPU utilisation in G2.

## 2026-11-22 Environment lock: two forced deviations from the official pins (S4)
Source: technical   Supersedes: none (refines "Separate Python 3.12 environment inside Kaggle")
Context: the official `requirements.txt` cannot be installed as written (KNOWLEDGE §2.4 items 12–13).
Options: (a) opencv-python-headless 4.11.0.86 (official opencv-python version, headless build) + setuptools 80.9.0;
(b) numpy 2.x to satisfy opencv 4.12 (changes the core numeric library; numba 0.59.1/scipy 1.13.1 pins would also
break); (c) drop OpenCV (AUPRO CPU path and visualisation import cv2).
Decision: (a). cv2 is used only for CPU connected components and visualisation; the GPU metric path uses kornia, so
the OpenCV version cannot move a reported number. setuptools only provides `pkg_resources.packaging.version`.
Also: the environment is defined in `pyproject.toml` + `uv.lock` (so `uv run pytest` works on the Mac) and exported
with hashes to `env/requirements.lock.txt` for Kaggle, instead of the PLAN's `env/requirements.txt` +
`uv pip compile` (same content, one source of truth).
Consequences: KNOWLEDGE §4.1; the lock hash recorded per run is the SHA-256 of `env/requirements.lock.txt`.

## 2026-11-22 Useful additions to the official code are allowed
Source: owner (session 1 request: "we can edit official code or add things to it if it'll make things better or
give us more numbers we need ... given they are actually useful")   Supersedes: PLAN principle 1 "No improvements"
Decision: additions are allowed when they are useful, stay patch files with a header, and never change a reported
number unless the change is separately named and its effect shown. Used so far: patch 0002 (full-precision CSV,
per-image branch scores, timing/memory) and patch 0004 (resume); 0001 and 0003 are bug fixes.

## 2026-11-22 Date-limited lock; Kaggle CLI from pinned main; one Kaggle credential
Source: owner (answers to 4 questions, Claude's recommendation chosen each time)   Supersedes: none
Decisions: (1) packages not pinned by upstream are resolved as of 2025-12-18 (`exclude-newer`), certifi as of
2026-11-22. Reason: known-compatible versions for the pinned libraries, no brand-new majors; not number-changing.
(2) Kaggle CLI = Kaggle/kaggle-api main @ ad776d4d + kagglesdk 0.1.38 via `scripts/kaggle.sh`, because release
2.2.5 crashes (six) and reports success on rejected pushes; move to the next release once it contains #1239/#1243.
(3) The owner revokes and deletes the legacy `kaggle.json`; only `access_token` remains (no silent fallback).
(4) Keep `setuptools==80.9.0` rather than patching the two `pkg_resources` imports (official code untouched).
Evidence: KNOWLEDGE §4.1 and §5.

## 2026-11-22 Best code and results, compute-efficient; improvement phase; legacy key gone
Source: owner (session 1)   Supersedes: none (adds to "Useful additions to the official code are allowed")
Context: the owner wants the best, clearest code and the best results, with little compute: things must work the
first time and compute must be used fully. The owner does not need the authors' exact numbers.
Decisions: (1) keep the faithful baseline first (it is the yardstick that makes "better" measurable), then a new
Phase 6 for improvements under the rules in PLAN v1.1; (2) compute principle 6 in PLAN (self-gating notebooks,
features computed once for all settings = unit S7, both T4s busy, CPU work in CPU notebooks); (3) Claude deleted
`~/.kaggle/kaggle.json` at the owner's request (CLI still works with `access_token`); the key stays valid on
Kaggle until revoked at kaggle.com/settings/api; (4) Kaggle CLI stays `scripts/kaggle.sh`: Homebrew has no Kaggle
formula (`brew search kaggle`, 2026-11-22), and PyPI's 2.2.5 lacks the needed fixes; (5) owner states the Kaggle
account is phone-verified.
Consequences: PLAN v1.1 (S7, session layout, Phase 6).

## 2026-11-22 Single-pass evaluation engine is the default, behind a GPU equality gate (S7)
Source: technical (owner principle: compute is scarce, nothing computed twice)   Supersedes: none
Options: (a) official test.py once per setting (10 CLIP passes per direction); (b) one CLIP pass shared by all 10
settings, official code reused, per-batch maths copied from test.py.
Decision: (b) as the runner default, used for full runs only after the G2 gate shows it byte-identical to (a) on
the GPU for every setting; (a) stays available (`--engine official`) and is what the gate compares against.
Consequences: evaluation GPU time is expected to drop several-fold [E]; G2 measures it.

## 2026-11-22 Full evaluations compute the paper's six metrics (P-AUPRO skipped)
Source: technical (owner principle: scarce compute)   Supersedes: PLAN A3 "+ AUPRO for our record"
Context: test.py's default list adds P-AUPRO, which the paper does not report; its implementation loops over every
defect region of every class per setting and is by far the slowest metric (estimate, not measured).
Decision: full runs pass `--metrics I-AUROC I-AP I-F1max P-AUROC P-AP P-F1max`; the G2 gate still uses all seven
(equality checks stay complete). Each metric is computed independently, so the six values are unchanged.
Consequences: no AUPRO in our results; it can be added later for one setting if wanted.

## 2026-11-22 Reference memory on the CPU in the single-pass engine (after the gpu1-v2 OOM)
Source: technical   Supersedes: none
Context: run gpu1-v2: VisA->MVTec single pass ran out of GPU memory; all 9 few-shot settings' reference features
were on the GPU at once (~5 GB for MVTec's 15 classes) plus 3.4 GB allocator fragmentation.
Decision: memories stay on the CPU; only the current batch's classes are copied to the GPU (exact copies);
child processes set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (allocator only). The G2 gate re-proves
equality with official test.py before the next full run. MVTec->VisA results of gpu1-v2 stand (gate passed for
that code; the change only moves where tensors are stored).

## 2026-11-22 Standing approval for Kaggle runs
Source: owner ("yh u can run what u want")   Supersedes: AGENTS.md §2 "ask first: every Kaggle GPU run / dataset
create or version" for this project's private Kaggle notebooks and datasets
Decision: Claude may push this project's private Kaggle notebooks and upload versions of its private datasets
without asking each time. Still required: private only; registry entry and pass rule before each experiment; the
self-checking gates; tell the owner what was started and what it found; stay within the weekly GPU quota and
ask before anything costing money, anything public, or new accounts/tokens.

## 2026-11-22 Phase 6 order agreed
Source: owner ("Yes, that order")   Supersedes: none
Decision: Phase 6 runs in the order of docs/IMPROVEMENTS.md: A1 training feature cache -> B1 distinct references
and A2 fp16 measurement -> B3 training seeds 10/20/30 -> B4 paper-vs-code variants, then B2 flip averaging.
Each still gets its registry entry and proof step before it runs; Step A/B baselines are finished first.

## 2026-11-23 A1 feature cache design
Source: Claude (within the agreed Phase 6 order; owner: "useful additions allowed")   Supersedes: none
Decision: cache the frozen encoder's outputs in float32 (the model runs in fp32; fp16 storage would change
numbers), one row per image of the dataset's test and train splits, built with batch 8 as in training. train.py
(patch 0005) still loads the images so its data pipeline and every random draw stay as in the official run; only
the two encode_image calls are replaced. A1 is proved before any Phase 6 training relies on it: the GPU check of
cached vs live features, then a full seed-10 retraining with the cache compared with the uncached Step B runs
(registry A1-proof). Step B itself stays on the uncached official code (owner question 2026-11-22).

## 2026-11-23 Training seeds share the A1 session
Source: Claude (compute principle: do things together)   Supersedes: the order of "Phase 6 order agreed" for B3 only
Decision: Phase 6 B3 (training seeds 10/20/30) runs in the same GPU session as the A1 proof (kaggle/gpu4), right
after the A1 checks pass, because the feature cache (~90 + 180 GB) exists only inside one session and rebuilding
it costs ~1-1.5 GPU-hours. B1 and A2 (evaluation only, no cache needed) follow. Seed results count only if
A1-proof (c) passes (registry).

## 2026-11-24 Our Step B weights on Hugging Face (private)
Source: owner (asked for the upload and a link at the end of the deck; chose private, repo name, licence)   Supersedes: none
Decision: the two seed-10 epoch_15.pth files from gpu2-v1 / gpu3-v1 go to the **private** Hugging Face model repo
`NanoPhotonic/adaptclip-repro`, in the authors' folder layout, with a model card (recipe, measured results, SHA-256),
licence GPL-2.0 like the authors' weights, and a note that the MVTec-trained file was trained on CC BY-NC-SA 4.0
data. Uploaded with a write token the owner created and stored (`uvx hf auth login --force`). Making the
repo public stays the owner's call. The deck gains a last slide with both Hugging Face links.

## 2026-11-30 Phase 5 starts: small industrial datasets, our weights, original sources
Source: owner (AskUserQuestion 2026-11-30: "Small industrial"; "Just ours for now, then later we do authors (bec we
found that their checkpoints are same as paper results nearly anyway)"; MVTec 3D-AD "Later"; "Original first, just
make sure kaggle has enough space pls"); owner allowed reading the Defect Detection folder (read only)
Decision: BTAD, MPDD, KSDD and DTD-Synthetic, each from its original publisher (MPDD via its authors' OneDrive guest
link and SharePoint's file API; DTD-Synthetic from the authors' Google Drive folder named in their paper). Only our
Step B MVTec-trained checkpoint is evaluated now (the paper tests all non-MVTec datasets with the MVTec-trained
model); the authors' checkpoint follows later. KSDD is cut into strips as AdaCLIP's sdd-pre.py does (that is where
the paper's counts come from), walking files in sorted order. Space: data2 output ~3.6 GB of Kaggle's 20 GB.
Registry: P5-industrial-data, P5-industrial-ours.

## 2026-11-30 Evaluator memory fix; BTAD and MPDD rerun alone
Source: measured (gpu5-v1: CUDA out of memory on BTAD class 03, 441 test images)
Decision: the single-pass evaluator keeps each setting's pixel maps in host memory while a class is collected and
moves one setting's maps to the GPU only while its metrics run (what the official test.py holds for its single
setting). The values are exact copies, so no number can change; the G2 gate re-checks identity with test.py.
gpu5-v2 evaluates only BTAD and MPDD; DTD and KSDD keep their gpu5-v1 results (gate passed, run complete).
compare.py: a one-class dataset (KSDD) has no 'Avg' row, so its class row is its dataset mean (as in the paper,
Table 1 = Table 21).

## 2026-11-30 Phase 5 verdicts (authors' weights, gpu6-v1)
Source: measured (gpu6-v1), pass rule fixed in advance (registry P5-industrial-authors)
BTAD, MPDD and DTD-Synthetic PASS: every dataset mean I-AUROC and P-AUPR within 0.1 of Tables 1-2, so our data
preparation of those three is the paper's. KSDD: I-AUROC within 0.6, P-AUPR off by -0.9 (0-shot) and +1.5 to +2.3
(few-shot). Under the exception written before the run this is reported, not a failure: our KSDD normal split
cannot be the authors' (sdd-pre.py walks in file-system order). Both checkpoints show the same KSDD pattern (ours:
+2.2/+1.6/+2.4 few-shot P-AUPR), which points at the data split, not the weights (interpretation, unproven).

## 2026-12-01 Medical verdicts (gpu7-v2): zero-shot PASS, few-shot FAIL
Source: measured (gpu7-v2), pass rule fixed in advance (registry P5-medical)
Authors' weights, zero-shot: Br35H I-AUROC 94.9 (paper 94.8), Kvasir P-AUPR 45.2 (45.3), Endo P-AUPR 52.0 (52.0):
PASS, so the data copies and the model match the paper. Few-shot: FAIL on all three (Br35H I-AUROC -8.3 to -13.1;
Kvasir P-AUPR -4.0 to -5.4; Endo -3.8 to -5.4); our weights show the same pattern. Cause on Br35H (verified from
the saved reference lists): meta.json has no train split, so dataset.py draws references from the whole test split,
tumour images included; every 1-shot reference (seeds 10/20/30) was a tumour scan, 9 of 12 4-shot references too.
The paper speaks of normal image prompts and allows anomalous ones only for Kvasir/Endo; AdaCLIP's Br35H writer
(data_preprocess/br35h.py at b762ac4) reads train/ and test/ folders with a 'good' normal class, so the authors'
copy may have had a normal train split (unverified: needs AdaCLIP's processed Br35H). Kvasir/Endo references are
anomalous by necessity; which images are drawn depends on meta.json order (ours sorted, the authors' unknown);
cause of the gap unproven. Not retuned: any rerun with other references needs the owner's decision first.
Bug fixed before this run: our image-mode check refused Br35H's 3 RGBA + 1 palette images that test.py converts to
RGB (gpu7-v1 stopped in the data phase, 7 min).

## 2026-12-01 Br35H rerun with normal-only references
Source: owner ("Yes, rerun Br35H", answering whether to rerun Br35H few-shot with only normal scans as references)
Decision: meta.json gets a "train" list = Br35H's 1,500 normal test scans in test order; the official sampler then
draws only from normal scans (the same picks as the anomaly == 0 filter the authors recommend in issue #14). No
upstream change. Both checkpoints, all 10 settings: zero-shot must equal gpu7-v2 exactly. This choice was made
after seeing gpu7-v2 and is reported as a diagnosis next to the official-code result, not in place of it.
Registry P5-medical-br35h-normal-refs (pass rule fixed before the run).

## 2026-12-01 Br35H verdict with normal-only references (gpu8-v1)
Source: measured (gpu8-v1), pass rule fixed in advance (registry P5-medical-br35h-normal-refs)
With references drawn only from the 1,500 normal scans, the authors' few-shot I-AUROC is 93.0/94.6/94.6 against
the paper's 93.7/94.0/93.7 (1/2/4-shot): PASS. I-AUPR and I-F1max are within 0.9 and 1.4. Zero-shot result files
are byte-identical to gpu7-v2 (determinism check for this phase). Our weights: 92.8/94.5/94.3. So the gpu7-v2 gap
came from tumour scans used as references; the paper's Br35H numbers are reachable with normal references (which
images the authors used stays unknown). Both results stay in RESULTS.csv: gpu7-v2 = the official code on a
train-less meta.json, gpu8-v1 = normal reference pool. Kvasir and Endo (anomalous references by necessity) keep
their unexplained few-shot gap of about -4 to -5 P-AUPR.

## 2026-12-07 Phase 7: one shared 10-metric evaluator, both models, 17 datasets, saved maps
Source: owner (chat, 2026-12-07, relayed by the session that started this one; recorded verbatim in substance)   Supersedes: 2026-11-22 "six metrics, no AUPRO" for this phase only
Decision:
1. Datasets (17): MVTec AD, VisA, BTAD, MPDD, KSDD, DTD-Synthetic, Br35H, HeadCT, BrainMRI, ISIC, CVC-ClinicDB (612,
   whole set), CVC-ColonDB, Kvasir (1000, whole set), Endo, TN3K, plus KSDD2 and DAGM (new public downloads; source,
   licence and size checked first; ask the owner if any is >= 5 GB). Not included: Real-IAD (gated, huge), MVTec 3D-AD
   (owner form).
2. Metrics: one shared evaluator for both models (src/adaptclip_repro/fullmetrics.py, vendored byte-identically into
   AnomalyVFM-Repro with a hash test in both), 10 metrics: I-AUROC, I-AP (average precision), I-F1max, P-AUROC,
   P-AP, P-F1max, AUPRO@30% FPR, AUPRO@5% FPR, image TPR@1% FPR, image TPR@5% FPR. Image-only / pixel-only sets
   report what applies (each benchmark's convention, AnomalyVFM K§3.4). AUPRO is computed binned on the GPU and
   tested against an exact reference on toy cases. Parity gate: on every dataset already measured, the metrics each
   repo already recorded must come out equal (within the earlier tolerance) to that repo's ledgers/RESULTS.csv; any
   mismatch stops and is reported.
3. Checkpoints: our retrained AdaptCLIP (MVTec-trained for all sets, VisA-trained for MVTec AD; seed 10, epoch 15);
   our code-config AnomalyVFM retrain (seed 12) and the released AnomalyVFM RADIO weights. Not AdaptCLIP's released
   weights.
4. AdaptCLIP shots: 0-shot everywhere; 1/2/4-shot with seeds 10/20/30 only where normal images exist (MVTec, VisA,
   BTAD, MPDD, KSDD, DTD, KSDD2, DAGM, HeadCT, BrainMRI, Br35H), with normal-only references as in gpu8-v1.
   Zero-shot only on ISIC, ClinicDB, ColonDB, TN3K, Kvasir, Endo. AnomalyVFM is zero-shot only.
5. Heat maps: 256x256 float16 maps + per-image scores + file ids for every zero-shot run of both models and for
   AdaptCLIP seed 10 at 1/2/4 shots; kept as private Kaggle output (~12 GB [E], under the 20 GB limit), never on the
   Mac. Later metrics must be computable from them on CPU without GPU reruns.
Budget given to the owner [E]: ~6 h Claude work, ~8-9 Kaggle GPU-h (AdaptCLIP ~6, AnomalyVFM ~1.5), 2-3 days.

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

## 2026-12-07 — Phase 7 table extras: seed spread and image-level 95% intervals
Source: owner (AskUserQuestion 2026-12-07: "Add both (Recommended)"); AnomalyVFM parity miss: owner "Check, then
accept (Recommended)", checked and accepted (AnomalyVFM-Repro DECISIONS 2026-12-07: ADEval 200-strip binning).
Decision: docs/PHASE7_TABLE.md few-shot cells show mean over seeds 10/20/30 ± sample standard deviation (ddof=1,
points); a second table gives zero-shot image-level 95% percentile-bootstrap intervals (1,000 resamples of the test
images within each class, normal and anomalous separately so counts stay fixed, seed 0) for AdaptCLIP and both
AnomalyVFM models. Computed on the Mac from saved score files (no Kaggle time); no pixel-level intervals (maps stay
on Kaggle). These are reporting additions only; no metric, threshold or hyper-parameter changes.
