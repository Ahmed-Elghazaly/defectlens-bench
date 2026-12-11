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
