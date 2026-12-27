# DECISIONS (append-only)

## 2026-12-11 One repo for all reproduction and enhancement work
Source: owner   Supersedes: none
Context: four methods were reproduced in separate places (AnomalyVFM and AdaptCLIP by Ahmed Tamer; MRAD and SubspaceAD
  by Ahmed Ayman and Ezz Khaled), with notebooks on five Kaggle accounts, Colab, Hugging Face and Google Drive.
Decision (owner answers, 2026-12-11):
  - Home: private repo `defectlens-bench` on Ahmed-Elghazaly's GitHub account; the friends are invited later by the owner.
  - Big files: private Hugging Face dataset repo under NanoPhotonic, linked from `ledgers/ARTIFACTS.csv`.
  - Standardization: one shared evaluator and dataset manifests, then re-score every method from saved outputs; current
    numbers and code are NOT removed until that evaluator has run.
  - Scope: all reproduction and enhancement code, notebooks, results, papers and documents, and nothing else.
  - History: a fresh repo; every imported file has a provenance row (source repo, commit, SHA-256); the old repos stay
    untouched as archives.
Consequences: per-method folders with one layout and per-method pinned environments (AGENTS.md §3).

## 2026-12-11 One complete version per method (owner: "I want everything clean and perfect")
Source: owner   Supersedes: none
Context: the teammates' repositories kept generations side by side (MRAD v0 / v1 / v2; SubspaceAD official /
6-dataset / all-metrics). The owner asked for one clean, most complete form per method.
Decision: keep one version per method, checked by content before any removal (tools/consolidate_*.py hold the
evidence): SubspaceAD = industrial 6 / medical 9 / KSDD2 + DAGM (older generations contained in it, 0 value
differences); MRAD = one pipeline in four stages (v1 is stage 1 because v2 re-scores its models; v0 removed). Every
removed file is in ledgers/REMOVED.csv with its reason and what replaces it; the Hugging Face store was synced the same
way (its history keeps the old files). Paper-note sections and pointers about the separate research were trimmed
(ledgers/ADAPTATIONS.csv); provenance keeps the source paths and commits of the two files derived from it.
Consequences: SubspaceAD's KSDD2 exists in two data copies with different numbers; the shared evaluator must fix one.

## 2026-12-13 Shared evaluator and benchmark protocol (owner: "do the shared evaluator and everything next")
Source: owner (request) + technical (definitions below)   Supersedes: none
Context: four methods were scored by three implementations (fullmetrics.py 10 metrics; MRAD unified_metrics.py 14;
SubspaceAD's notebook 14) that differ in AUPR point order, the adeval PR area, AUPRO thresholds; test sets differ for
KSDD (whole images vs strips) and KSDD2 (official vs resized copy); few-shot references were each method's own.
Decision: one evaluator (src/defectlens_bench/eval, v1.0.0) with the 14 team metrics, each exact and tested against
its reference (benchmark/README.md section 1). Maps compared at 256 x 256 float16 (the compact format AnomalyVFM and
AdaptCLIP already saved). Canonical test sets from AnomalyVFM's verified loaders; KSDD = 399 whole images; KSDD2 =
official release; few-shot canonical only on the 7 sets with a training pool, with AdaptCLIP's recorded Phase-7
reference lists as the standard draws (benchmark/draws.csv, seeds 10/20/30). Recorded numbers in the method folders
are never edited; the benchmark adds rows that say whether their test set is canonical.
Evidence: tests/eval (parity with scikit-learn, adeval 1.1.0, MRAD, fullmetrics, SubspaceAD); KSDD2 copies have the
same 1,004 test ids; AdaptCLIP's KSDD = 340 strips (methods/adaptclip/docs/PHASE7_TABLE.md).
Consequences: methods whose maps were not saved (SubspaceAD few-shot, MRAD, AdaptCLIP seeds 20/30) need re-runs for
pixel metrics; SubspaceAD's and the enhancements' few-shot runs need re-runs with the standard draws.

## 2026-12-13 Canonical masks; MRAD's missing stage-1 models
Source: technical (masks) + owner (MRAD)   Supersedes: none
Context: each method's saved masks were resized its own way (AnomalyVFM from 96 px, AdaptCLIP from 518 px; 15% of
BTAD 01 defect pixels differ), so pixel metrics used different ground truth. MRAD's MVTec-trained stage-1 models
(used on 17 datasets) are not public.
Decision: one canonical 256 px mask per image, made from the original mask with the maps' own resize (bilinear,
antialiased when shrinking, > 0.5) by the official loaders on our verified copies (benchmark/canonical_masks);
every method's pixel metrics use them (score.MaskStore; rows record mask_source). MRAD: the owner asks Ahmed Ayman
for those checkpoints; meanwhile MRAD runs where public weights exist.
Evidence: masks job inputs all verified against the recorded manifests; ids and labels equal the canonical test
sets; with canonical masks AdaptCLIP's 256 px numbers come within 0.05 of its native-resolution ones on MVTec AD.
Consequences: 23 anomalous images (tiny defects in VisA macaroni1/2, chewinggum, MPDD bracket_white) have no defect
pixel at 256 px; pixel metrics there count them as normal pixels only (image metrics unaffected).

## 2026-12-14 Correction: which MRAD models are missing (none)
Source: technical   Supersedes: the MRAD part of "2026-12-13 Canonical masks; MRAD's missing stage-1 models"
Context: the earlier entry said MRAD's MVTec-trained stage-1 models were used on 17 datasets and were not public, and
the owner was asked to request them from Ahmed Ayman. MRAD's own adapters (src_v2/datasets/adapters.py aux_dataset)
and its recorded checkpoint hashes show the opposite: VisA-trained models for MVTec AD and 16 more sets (public on
Hugging Face ezzkeleg/mrad-visa-to-mvtec and in the public output of Kaggle ahmed03aymann/mrad-baseline-gpu), MVTec-
trained only for VisA (public output of ahmed03aymann/mrad-reverse-visa-gpu).
Decision: re-run MRAD from those public outputs (checkpoint SHA-256 checked against stage 2's records); nothing is
needed from Ahmed Ayman. methods/mrad/README.md and the image-score adapter's note corrected.

## 2026-12-14 Evaluator 1.1.0: image scores kept at float64; re-run imports and parity checks
Source: technical   Supersedes: the "float32 scores" line of compact.py (v1.0.0)
Context: checking the benchmark evaluator against MRAD's own recorded per-class metrics showed I-AP differences up to
0.021 points (DAGM Class3). Cause: compact.save rounded image scores to float32, which turned near-equal MRAD scores
into ties (574 -> 572 distinct scores); MRAD's float64 scores give exactly MRAD's own value (71.1264 vs 71.1059).
Options: keep float32 and document the drift; store float64 (8 bytes per image).
Decision: compact files keep float64 scores; EVALUATOR_VERSION 1.1.0; rows carry their version and summary rows list
the versions they average. results/image_scores re-scored (28 MRAD values changed, all others identical); the MRAD
Kaggle re-run (started under 1.0.0) gets its image metrics from MRAD's own float64 score files at import, after
checking they cover the row's images and labels and round to the class file's scores (benchmark/import_run.py).
P7 rows (AdaptCLIP / AnomalyVFM float32 scores) are unchanged under 1.1.0 and keep their 1.0.0 label until re-scored.
Evidence: tests/eval (float64 round trip; a float32 tie changes I-AUROC); after the fix the benchmark evaluator equals
MRAD's own recorded image metrics within 0.0001 points (70 classes x 6 metrics, stages 1 and 3); the recorded
checkpoint SHA-256 of every MRAD metric file equals the re-run's pins.
Consequences: the eval-code bundle is rebuilt before SubspaceAD v2 and the enhancement job are pushed. MRAD's own
metric files written inside the re-run use empty masks (the runner gives MRAD's loader no mask paths; the benchmark
scores pixels on the canonical masks), so only the recorded ones serve as MRAD's own reference
(benchmark/check_parity.py). Also recorded: the D1 archive fix (MVTec AD is .tar.xz; SubspaceAD v1 failed after 39
GPU minutes) and the CPU preflight that now runs every GPU runner on the real inputs before a GPU push.

## 2026-12-14 Kaggle runner fixes after the MRAD v1 failure; the friend's account; ground truth from the bundle only
Source: technical + owner ("u have 2 kaggle accounts that u can use"; "u can always change anything and fix any
mistakes")   Supersedes: none
Context: MRAD v1 crashed after 2.5 GPU h at its first saved map: os.replace from /tmp to /kaggle/working fails (two
disks on Kaggle); SubspaceAD v2 has the same line. MRAD's own evaluator also computed pixel metrics on the empty masks
of our meta.json, which on mask datasets takes most of the run (its recorded runs: 2.5-4 s per image vs 0.7 s on
image-only sets) and holds the GPU loop through a bounded queue. rescore-p7 v5 scored with test lists it built from
AnomalyVFM's files, whose KSDD labels miss 2 defects.
Decision: shutil.move between folders (a test forbids cross-folder os.replace); MRAD's evaluator gets the scores only;
MRAD's image-only sets (HeadCT, BrainMRI, Br35H) are not re-run (same checkpoints: their recorded image scores stand,
marked as recorded); the CPU preflight writes to /kaggle/working so moves between the disks are exercised; every
scoring runner reads benchmark/testsets from the bundle (tested). Runs: MRAD v2 on nanonanite; the enhancement job and
SubspaceAD on hamadacghcvg (owner 12-09 and 12-14) with private copies there of the eval-code bundle 5b50634 and the
canonical masks (every file checked against its manifest; nanonanite's other inputs were already shared with it).
SubspaceAD v2 on nanonanite will fail the same way and cannot be cancelled from the CLI; v5 of rescore-p7 is not
imported (v6 re-scores with the canonical lists).
Evidence: MRAD v1 logs (OSError 18, invalid cross-device link); v5 testsets/ksdd.csv vs benchmark/testsets/ksdd.csv
(kos01_Part5, kos09_Part6); pulled kernel sources equal the committed files (SHA-256).
Consequences: about 3.1 GPU h lost (MRAD v1 2.5 h, SubspaceAD v2 ~0.6 h); quota left 24 h (nanonanite) + 30 h.

## 2026-12-14 Liver CT scored with its masks and a training pool (evaluator 1.3.0)
Source: technical (owner: "make everything perfect and 100% correct")   Supersedes: the image-only treatment of Liver CT
Context: Liver CT was in the benchmark as image-only and zero-shot, scored by MRAD alone (its paper evaluates it at
image level). The copy MRAD used (Kaggle duongkaiba/bmad-aaclip, Liver_AD/hist_DIY; BMAD, CC BY-NC-SA, BTCV + LiTS)
has a label mask for every test image, 1,542 normal training images and a validation split.
Decision: Liver CT has masks and a training pool in the protocol (FEW_SHOT_DATASETS: 8 sets). benchmark/kaggle/
liver_prep (CPU) recorded the copy (4,860 files, SHA-256), checked the test set against the canonical list, checked
the masks and made canonical 256 px masks with the store's rule (added to the mask store; ADAPTATIONS.csv). Standard
draws: AdaptCLIP's own sampler (torch.manual_seed(seed), torch.randint) on the sorted training list, seeds 10/20/30,
so an AdaptCLIP run given that list picks the same images. Every method is run on it (gap-filling runs; MRAD's
recorded image-level rows stay, marked as recorded). Also in 1.3.0: the reason column no longer calls a mask dataset
scored without maps mask-less ("maps not saved").
Evidence: liver_prep v1 REPORT.json (833 + 660 test images = canonical; masks binary 0/255, 512 px, none empty on a
defective image and none non-empty on a normal one; 10 defects vanish at 256 px); draws nested (1 and 2 = prefixes of
4); image-only rows re-scored: no value changed.
Consequences: the few-shot group gains a set (group means stay incomplete until the Liver runs land); RESULTS.md
groups follow the protocol's flags.

## 2026-12-14 AUPRO depends on the scoring resolution on some sets (finding; protocol unchanged)
Source: technical   Supersedes: none
Context: MRAD's re-run at 256 px gave AUPRO@30 13-16 points above MRAD's own recorded 518 px values on Kvasir and
TN3K; AdaptCLIP shows the same (native 47.7 / 44.0 vs 64.8 / 61.6) with masks from the same verified copies.
Options: score at each method's native resolution (not comparable across methods: 96 to 518 px); score at 256 px
(the benchmark's rule) and report the sensitivity; filter mask regions (would change ground truth).
Decision: keep 256 px for every method and report the sensitivity with its evidence (benchmark/README.md section 2).
Evidence: kaggle/mask_components run_v1 (regions per mask unchanged by the resize on TN3K; VisA has 55 % tiny native
regions yet a small gap), so the mask hypothesis is refuted; MRAD's gap depends on the head (TF small, FT / CLIP large)
on identical masks, pointing to the maps (downsampling smooths noisy 518 px maps). Not measured: AUPRO on native maps
with canonical masks (native maps were not saved).
Consequences: absolute AUPRO on Kvasir / TN3K is not comparable with papers that score at other resolutions.

## 2026-12-14 Significance of differences: paired cluster bootstrap over the RESULTS.md columns
Source: technical (owner: "verified to the max possible")   Supersedes: none
Context: RESULTS.md shows means; a gap between two columns may be sampling noise of the test set.
Options: per-class or per-seed SDs only (mix noise sources; not paired); DeLong tests (one class at a time, no
dataset mean); a paired bootstrap over test images (chosen).
Decision: benchmark/bootstrap_run.py writes BOOTSTRAP.csv: every pair of columns of each I-AUROC table, per dataset;
B = 1000, the image is the cluster, normal and defective images resampled separately within each class (I-AUROC stays
defined), the same draw for both methods; dataset value = mean over classes, as the evaluator. Few-shot cells pair
the three standard seeds and share one image resample across them (the seeds score the same images; separate
resamples would understate the noise); the interval holds image noise only, seed noise is the table's SD. Inputs
are verified: each row's per-image scores must give back the row's I-AUROC (1e-5) with the labels the evaluator
used; rows that do not are left out and counted. RESULTS.md marks a row's best I-AUROC cell ◆ only when it is above
every other filled column with an interval excluding 0 and the bootstrap values equal the cells (0.001).
Evidence: tests (one run = paired_diff exactly; two identical runs = one run; reordering invariance; refusals);
local run 2026-12-14: 40 pairs, 0 rows failing the I-AUROC check, 80 cells equal to the table within 5e-5.
Consequences: pixel metrics carry no intervals (maps of most runs stay on Kaggle); pairs without per-image scores on
both sides are listed with the reason rather than guessed.

## 2026-12-14 ◆ compares methods, not variants of one method
Source: technical   Supersedes: the ◆ rule in "Significance of differences" (same day)
Context: with every other column required to lose beyond noise, rows were left unmarked only because of a sibling
column of the best method: AnomalyVFM's released vs retrained checkpoint (within 0.1 everywhere), MRAD's FT vs CLIP
heads, V1 with vs without the add-on (interim BOOTSTRAP.csv, 424 pairs).
Decision: ◆ needs the best canonical cell to beat every canonical cell of the other methods (column source) in the
row beyond noise; columns of its own method do not block it. Their differences stay in BOOTSTRAP.csv (e.g. the
add-on's effect). V1 and AnomalyVFM are different methods, so V1 must still beat its base model to be marked.
Evidence: interim run: 9 marked rows (was 2); tests in tests/benchmark/test_make_results.py.
Consequences: a mark means "this method is ahead of the other methods on this test set", not "this column is ahead
of every column".

## 2026-12-15 SubspaceAD's rotation angles: seeded from the runner's path key (kept); Liver CT angle sensitivity
Source: technical (finding)   Supersedes: none
Context: SubspaceAD draws n_aug rotation angles per reference image from zlib.crc32 of a key; its own notebook keys
on "{dataset}/{category}/{path inside the dataset}" (_stat_key; machine-independent). benchmark/kaggle/subspacead
keys on "{ds}/{class}/{absolute path without the leading /}" (os.path.relpath(p, "/")). The scores re-run
(subspacead_scores, 2026-12-14) equals v3 byte for byte on the 7 industrial sets (531 class files; their data sit
in fixed working folders) and differs on Liver CT, which is read from Kaggle's input mount, whose path format had
changed between the two runs. The re-run's two copies (nanonanite, hamadacghcvg) are byte-identical on all 540 files.
Options: switch to SubspaceAD's key (every R-standard-draws value changes; v3 no longer reproducible) or keep it.
Decision: keep the key. The angles follow SubspaceAD's distribution (uniform 0-345 degrees, one fixed draw per
image), only the draw differs from the one its own key would give: a different augmentation seed, not another
method. The recorded Liver CT rows (subspacead_liver v1) stay the benchmark's; the re-run's Liver CT values are a
second angle draw.
Evidence: PARITY.csv (subspacead_scores rows): 0.0000 on all 14 metrics on btad, dagm, dtd_synthetic, ksdd2, mpdd,
mvtec, visa; Liver CT mean I-AUROC -0.32 (largest image metric 3.03, pixel 1.04) with the same test images.
Consequences: SubspaceAD's few-shot Liver CT values carry about +-1 point of augmentation-angle noise; its Liver CT
seeds 20/30 have no per-image scores matching their rows, so those bootstrap pairs are not computed (the I-AUROC
check refuses the re-run's scores). A future SubspaceAD run on a mounted dataset should copy it to a fixed folder.

## 2026-12-15 Pixel-AUROC intervals: per-method draws under a resample fixed by the class
Source: technical (owner: "do all of it")   Supersedes: none
Context: pixel metrics had no intervals; the maps behind the cells sit in two places (581 class files only in
Kaggle outputs, 142 here: gap runs and enhancement raw files), too large (~20 GB) to bring together.
Decision: benchmark/pixel_draws.py computes, wherever a file is, the pixel AUROC of its class for B = 1000 image
resamples fixed by the class name alone (numpy's legacy RandomState, whose stream is frozen across versions;
canonical id order; defective and normal images resampled separately), so draws made in different places pair.
Per draw, pixel AUROC comes from per-image histograms over 4,096 quantile bins of that method's class map values
(ties in a bin count one half) through a pair table (defective images x images), exactly equal to the pooled
histogram; the binned point must be within 0.02 of the row's exact P-AUROC before a draw is used. Pairs and marks:
BOOTSTRAP_PIXEL.csv, RESULTS.md ◆ on the zero-shot and transductive P-AUROC tables. Few-shot is not resampled
(maps of seeds 20/30 were not kept for SubspaceAD and the enhancement); AUPRO and the PR metrics are not resampled.
Evidence: tests (binned = exact sklearn within 0.01 on noise maps, = exact with one bin per value; pair table =
pooled histogram to 1e-10; the resample is fixed by the class and stratified).
Consequences: the V1 + add-on column shares V1's maps (its pixel values are V1's), so their pixel difference is 0
and not listed.

## 2026-12-15 SubspaceAD runner proven equal to SubspaceAD's own few-shot code
Source: technical (finding)   Supersedes: none (adds evidence to "SubspaceAD's rotation angles", same day)
Evidence: kaggle/gap/subspacead_parity v1 (REFS = "own": SubspaceAD's recorded references per setting and its own
rotation key, from its run's meta.json files): 720 / 720 PCA ranks equal; 720 / 720 rows equal SubspaceAD's
recorded image metrics to 0.0000 on MVTec AD, VisA, MPDD, BTAD, DTD-Synthetic (PARITY.csv, R-own-draws-rerun).
Consequences: the only difference between the benchmark's SubspaceAD standard-draw rows and SubspaceAD's own code
given the same draws is the rotation key (which random angles are drawn).

## 2026-12-15 MRAD-FT+ training-seed spread (finding)
Source: technical (finding)   Supersedes: none
Context: MRAD's team trained FT+ with seeds 111, 222, 333 (one epoch each, same code commit, similar final training
loss) and evaluated seed 111 only; no validation or test score of seeds 222 / 333 was recorded.
Evidence: results/mrad_seeds (pinned checkpoints; the same runner path that reproduces MRAD's recorded seed-111
values within 0.24): I-AUROC seed 111 / 222 / 333 on BTAD 93.44 / 83.63 / 93.59, MPDD 80.63 / 74.62 / 81.71,
MVTec AD 92.74 / 89.24 / 92.85 (RESULTS.md, MRAD-FT+ training seeds).
Consequences: a single training seed of a trained zero-shot head can move a dataset's I-AUROC by up to ~10 points;
the benchmark's other trained models (AdaptCLIP retrain, AnomalyVFM retrain, V1) have one training seed each, so
their comparisons carry this unmeasured source of variation (bootstrap intervals cover test-image noise only).
MRAD-FT+'s column keeps seed 111 (MRAD's own evaluation); the 3-seed mean is shown beside it.

## 2026-12-17 SubspaceAD standard draws with its own rotation key (imported); bootstrap index fix
Source: technical   Supersedes: the R-standard-draws rows as the SubspaceAD few-shot column (kept, second choice)
Context: owner 12-15 "Yes, rerun it": the SubspaceAD runner had seeded its rotation angles from a key built on the data
path, which Kaggle's mount changed (Liver CT scores of the earlier run did not give back their rows' I-AUROC).
Decision: RESULTS.md's few-shot SubspaceAD column takes `R-standard-draws-ownkey` (results/subspacead_ownkey, Kaggle
hamadacghcvg/defectlens-bench-subspacead-ownkey v1); bootstrap_run.py skips an INDEX.csv that is not a score index
(the pixel-draws index, imported after the last bootstrap run, stopped it with a KeyError; regression test added).
Evidence: 540 of 540 rows equal their score files (PARITY.csv); dataset means vs the earlier key: at most 0.55 I-AUROC
points (MPDD k = 1: 72.16 -> 71.61) and 0.05 P-AUROC; core few-shot mean I-AUROC 92.07 -> 91.94 (k = 1). Bootstrap:
552 comparisons, 144 skipped (was 153: the 9 Liver CT pairs are now computed); with one good photo V1 + add-on stays
significantly best on MVTec AD, VisA, MPDD (and DAGM); SubspaceAD on BTAD and now Liver CT.
Consequences: the run cost about 10 GPU-session hours of the friend's quota (more than the 171-min scores run);
the thesis tables, figures and deck were regenerated from these files.

## 2026-12-25 Add-on settings chosen again on MVTec AD + VisA only (EXP-S1)
Source: owner ("do all runs and everything", after the supervisor's review, comment 4.11)   Supersedes: the add-on
settings of EXP-V1f / EXP-V1j (chosen on MPDD + VisA after all four datasets had been looked at)
Context: the add-on's layer, statistic and weight had been picked with test results of the reported datasets in view.
Options: disclose only; or choose again by a rule written first, on two datasets, and report the others as untouched.
Decision: the second. Rule in enhancements/experiments/registry.yaml (EXP-S1, committed before it was applied), applied
once: image logit + 4.0 x block18_top1 at every k (no calibration); transductive + 4.0 x mid_top1 with 8 references.
Evidence: enhancements/outputs/enhance/s1/decision.json. Selection sets 97.02 (earlier settings 96.39, no add-on 95.56).
Benchmark draws, I-AUROC, no add-on / earlier / new: core six 94.81 / 95.37 / 94.90 (k = 1), 95.37 / 95.61 / 95.85
(k = 2), 95.60 / 96.46 / 96.58 (k = 4); the four core sets outside the choice 94.59 / 95.07 / 94.31, 95.31 / 95.34 /
95.27, 95.52 / 96.25 / 96.06. Transductive: core six 95.38 / 95.78 / 95.87; KolektorSDD 96.77 / 95.86 / 90.42, BrainMRI
91.69 / 91.42 / 87.02 (worse).
Consequences: the claim "the add-on helps at every k" no longer holds outside the selection sets: it helps at k = 4 and
not at k = 1. MPDD at k = 1 falls from 87.98 to 84.84. No second selection is allowed. All saved add-on rows were
recomputed (benchmark/reapply_addon.py); tables, bootstrap, thesis and deck follow.

## 2026-12-25 The add-on on the original AnomalyVFM (EXP-A1): our training gives no image-level gain
Source: technical (finding; supervisor comment 4.12)   Supersedes: the reading that V1's training raises I-AUROC
Context: V1 = AnomalyVFM retrained with a compare block; its learned image weights ended near 0.01.
Evidence: benchmark/ABLATION.csv, ABLATION_MAPS.csv, ABLATION_BOOTSTRAP.csv. Core mean I-AUROC over k = 1, 2, 4: V1 + add-on
95.77, original AnomalyVFM + add-on 95.76, difference +0.02 [-0.07, +0.10]. Maps at k = 1: AUPRO 87.15 -> 89.73 (higher in
48 of 49 classes), P-AP 48.58 -> 52.90; at k = 0 V1's maps are slightly below (AUPRO 86.17).
Decision: by the rule written before the run, no text claims an image-level gain from the training. Thesis and slides say:
the add-on improves the image score, the training improves the maps.

## 2026-12-26 Three training seeds of V1 (EXP-A3)
Source: technical (finding; supervisor comment 4.3)   Supersedes: "V1 has one training seed" (2026-12-15 entry)
Context: seeds 13 and 14 trained with V1's recipe on the same 6,400 synthetic photos, scored on the six core sets with the
add-on settings chosen on seed 12 (Kaggle hamadacghcvg, 5.3 and 5.6 h).
Evidence: benchmark/SEEDS.csv. Core mean I-AUROC, seeds 12 / 13 / 14: k = 0 94.33 / 92.90 / 92.30; with the add-on
94.90 / 94.55 / 94.30 (k = 1), 95.85 / 95.66 / 95.47 (k = 2), 96.58 / 96.27 / 96.22 (k = 4).
Consequences: the few-shot lead over AdaptCLIP and SubspaceAD is stable (all three seeds). "Keeps AnomalyVFM's zero-shot
strength" is not: only seed 12 reaches it. Seed 12, the one in the benchmark tables, is the best of the three; the thesis
says so and gives the three-seed means. Seed 12 stays in the tables: it was fixed before any result, and the other seeds
have no runs on the extended and medical sets.

## 2026-12-26 Choices inside the compare block (EXP-A2); cost of every method
Source: technical (finding; supervisor comments 4.12, 4.16)   Supersedes: none
Evidence: benchmark/ABLATION*.csv, SPEED.csv. Without the median / MAD normalisation the retrained block hardly uses the
references (AUPRO at k = 1 87.63 against 89.73). With a reference in every training sample the k = 0 maps get weaker (AUPRO
84.85 against 86.17) and k >= 1 stays within the seed spread. One view instead of four: small mean change, pcb1 loses 4.6.
All four models trained with seed 12 (also AnomalyVFM without the block) reach 94.17-94.33 at k = 0, seeds 13 and 14 do not:
the zero-shot level seems to follow the seed, not the block. T4, one image: Ref + add-on 163 ms (k = 1), SubspaceAD 316,
MRAD-FT 565 and AdaptCLIP 585 (both 32-bit in their released code).
Consequences: no setting is changed (rule of EXP-A2). Thesis (70 pages), Overleaf zip and the online deck (34 slides,
version 1798241888-9242) carry all results.

## 2026-12-26 Private sharing with the team
Source: owner   Supersedes: the Hugging Face address in the 2026-12-11 entry
Context: the team needs one place to reach every result, notebook and dataset of the project.
Decision: Hugging Face organization DefectDetectionMainOrg holds defectlens-bench-artifacts (moved, same content, old address
redirects), adaptclip-repro (moved) and kaggle-backup-project (project part of the Kaggle backup, 9,225 files, 24.17 GB). The
Kaggle group defectdetectiongroup has view access to the 64 project notebooks and 5 datasets of nanonanite,
and to 21 notebooks and 3 datasets of hamadacghcvg.
Consequences: rows in ledgers/ARTIFACTS.csv keep the address used at upload time; it still resolves. New notebooks and
datasets have to be shared with the group one by one. All of it stays private.

## 2026-12-27 Final first-term thesis and Black White Green presentation delivery (thesis/final-delivery)
Source: team final approval   Supersedes: 70-page draft and 34-slide claude.ai web deck as the current submission
Context: after completing all supervisor review revisions and independent verification, the approved first-term
deliverables consist of an 83-page compiled thesis (`DefectLens_Thesis_Revised.pdf`), a self-contained Overleaf source
archive (`DefectLens_Thesis_Source.zip`), and a 39-slide Black White Green PowerPoint deck with speaker notes
(`DefectLens_Black_White_Green.pptx` and `.pdf`).
Decision: publish the LaTeX sources, verified tables, diagrams, supplementary 9-metric dataset, safeguarded build
helpers, and portable PowerPoint generator (`thesis/presentation/build_bwg_deck.py`) on a dedicated branch
`thesis/final-delivery` branched from `runs/ablation-seeds` (`216ed53a`). Keep `main` and `runs/ablation-seeds`
untouched; keep the legacy web deck (`thesis/presentation/make_deck.py`) for historical provenance. Register the four
approved binary deliverables plus their 4-file `SHA256SUMS.txt` in `ledgers/ARTIFACTS.csv` under
`thesis/final-delivery/` targeting private `DefectDetectionMainOrg/defectlens-bench-artifacts`, and ship an
allowlisted 3-commit publisher (`tools/publish_final_delivery_hf.py`). Third-party presentation templates, dataset
images, and internal supervisor/audit files stay out of the public GitHub repository.
Consequences: authorized team members fetch only the final binaries via `python tools/fetch_artifacts.py thesis/final-delivery/`.
Because `Ahmed03Ayman` currently has `READ` role in `DefectDetectionMainOrg`, the `uploaded` column stays empty in
`ledgers/ARTIFACTS.csv` until a `WRITE`/`ADMIN` member executes `tools/publish_final_delivery_hf.py`.
