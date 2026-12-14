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
