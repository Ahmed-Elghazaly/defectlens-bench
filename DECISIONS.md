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
