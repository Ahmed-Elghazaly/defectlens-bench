# MRAD — zero-shot anomaly detection with memory-driven retrieval (reproduced, benchmarked, improved)

**Paper:** MRAD: Zero-Shot Anomaly Detection with Memory-Driven Retrieval, ICLR 2026,
[arXiv 2602.00522](https://arxiv.org/abs/2602.00522) · **Upstream code:** [CROVO1026/MRAD](https://github.com/CROVO1026/MRAD)
pinned at `1fedf0e6` (`ref_repo_1fedf0e`, git submodule)
**Who:** Ahmed Ayman, Ezz Khaled · **Source of this folder:** github.com/EzzKhaled/MRAD_Anamoly @ `fcc3847`, plus
files that exist only in the team's Drive export (every file: `ledgers/PROVENANCE.csv` at the repo root)

## 1. What it does (plain words)
Input: one photo of a product. Output: an anomaly score and an anomaly map. MRAD builds two memories from an
auxiliary dataset (image-level and patch-level CLIP features of normal and defective photos) and scores a new photo
by retrieving the closest memories. Three heads: **MRAD-TF** uses the memories as they are (training-free);
**MRAD-FT** also trains two small projection layers; **MRAD-CLIP** also learns text prompts. Zero-shot: the memories
and training come from one dataset (MVTec AD when testing VisA, VisA when testing every other set, as in
AnomalyCLIP's protocol) and the tested products are never seen.

## 2. What we ran (one pipeline in four stages; `notebooks/<stage>` produces `results/<stage>`)
| Stage | What | Datasets | Run record |
|---|---|---|---|
| `1_reproduction` | train MRAD-FT and MRAD-CLIP under the paper's stated protocol (lr 5e-4, BCE image loss, fusion k = 0.5, 518 px, seed 111) and compare with the paper | MVTec AD, VisA, MPDD, BTAD, DTD-Synthetic, KSDD2 | Kaggle ahmed03aymann (mrad-baseline-gpu, mrad-reverse-visa-gpu, …), `docs/links/` |
| `2_benchmark_18datasets` | re-score stage 1's models with 14 metrics | 8 industrial + 10 medical | Kaggle ahmed03aymann (mrad-v2-*), Colab; `docs/links/sessions_links.md` |
| `3_improvements` | 50 leakage-free ablations, then FT+ / CLIP+ (paper protocol + horizontal-flip test-time augmentation, no extra parameters; FT+ with seeds 111/222/333) | ablations on auxiliary splits; final on the 8 industrial sets | Colab (2A-2E), `results/3_improvements/checkpoints/` |
| `4_tables_figures` | final tables, figures and heat-map grids | all | `notebooks/4_tables_figures/`, `results/4_tables_figures/RESULTS_PROVENANCE.csv` |

## 3. Headline numbers (as recorded; nothing here is re-computed)
Percent. Sources: stage 1 = `results/1_reproduction/tables/master_table1_all_benchmarks.csv`; stage 3 =
`results/4_tables_figures/tables/mrad_paper_vs_old_vs_improved.csv` (its "P1" column equals stage 2's values).

| Test set (trained on) | Head | Metric | Paper (reported) | Ours, stage 1 | Ours, stage 3 (FT+ / CLIP+) |
|---|---|---|---|---|---|
| MVTec AD (VisA) | MRAD-FT | image AUROC | 92.3 | 92.42 | 92.75 |
| MVTec AD (VisA) | MRAD-CLIP | image AUROC | 94.0 | 92.33 | 93.50 |
| MVTec AD (VisA) | MRAD-CLIP | pixel AUROC | 93.0 | 92.04 | 92.79 |
| VisA (MVTec AD) | MRAD-FT | image AUROC | 85.5 | 82.17 | 82.55 |
| VisA (MVTec AD) | MRAD-CLIP | image AUROC | 85.7 | 84.85 | 85.07 |
| VisA (MVTec AD) | MRAD-CLIP | pixel AUROC | 95.9 | 95.57 | 95.54 |

All 18 datasets × 3 heads × 14 metrics: `results/4_tables_figures/tables/mrad_expanded_team_table.csv`.
Recorded numbers are never edited (AGENTS.md §2); the shared evaluator will add columns later, not replace these.

## 4. Folder map
| Path | What is in it |
|---|---|
| `src/` | core code used by every stage: training and testing wrappers, memory-bank builder, checkpoints, parameter audit, analysis |
| `src_v2/` | stages 2-4: 14-metric evaluator (`unified_metrics.py`), all-heads evaluation, CPU backfill, ablation and training drivers, notebook builder, final export |
| `tests_v2/` | 35 tests |
| `configs/`, `requirements_v2.txt` | run configs; Python requirements |
| `KAGGLE_READY_V2/` | notebook templates with the code bundle embedded (read by `src_v2/notebook_builder.py` and the tests) |
| `audit_phase0/TABLE_FILL_MATRIX.csv` | input table of the stage-2 backfill (read by the code) |
| `ref_repo_1fedf0e/` | the official MRAD code (git submodule) |
| `notebooks/<stage>/` | the executed notebooks of each stage (big ones on Hugging Face, stripped copies in git) |
| `results/<stage>/` | each stage's outputs; `results/3_improvements/checkpoints/` = FT+ / CLIP+ weights and memory banks (on Hugging Face; metadata in git) |
| `docs/` | `MRAD_Paper.pdf`, `reports/` (presentations, gaps report, 18-dataset sheet), `audits/` (stage 1 audit report; phase 0-3 audits), `links/` (Kaggle/Colab/Hugging Face links), `history/` (the team's READMEs) |
| `METRICS.md`, `MRAD_V2_MASTER_SPEC.md`, `datasets_researched_complete.md` | metric definitions, stage 2-4 specification, dataset research |

## 5. How to run
- Tests (inside this folder): `uv run --no-project --python 3.12 --with-requirements requirements_v2.txt python -B -m
  pytest tests_v2 -q -p no:cacheprovider` → 34 passed, 1 skipped (the skipped test needs a hash snapshot that exists
  only on the original author's machine).
- GPU work ran on Kaggle (T4) and Colab (L4, A100): notebooks in `notebooks/`, links in `docs/links/`.
- Weights: stage 1 on Hugging Face `ezzkeleg/mrad-visa-to-mvtec`; stage 3 on `Ahmed03Ayman/mrad-clip-v2` and in this
  repo's artifact store (`python tools/fetch_artifacts.py methods/mrad/results/3_improvements/checkpoints`).

## 6. Differences from the paper / upstream, and known gaps
1. MRAD-FT's PRO@30 is far below the paper (e.g. MVTec AD 73.42 vs 85.4) while its continuous AUPRO@30 is not: the
   team's audit traces it to MRAD's 200-step threshold grid, which BCE-trained maps (95.8-99.2 % of normal pixels
   below 0.01) fall between (`docs/audits/`).
2. KSDD2 was evaluated twice (stage 1 on Colab A100, stage 2 again); 12 of the 72 stage-1 headline cells differ
   from stage 2 by up to 0.1 point, all but one on KSDD2. Stage 2 is the complete record.
3. SDD and DAGM use non-paper splits and are left out of the paper-comparable means.
4. One training run per head in stage 1 (seed 111); FT+ has 3 seeds, CLIP+ one.

## 7. Changes made when this folder was imported and consolidated
- `.gitignore`: `cache/`, `checkpoints/`, `data/`, `tmp/` anchored to this folder's root (they hid the results'
  checkpoint metadata); the `ref_repo_1fedf0e/` rule removed (now a pinned submodule).
- `tests_v2/test_py311_compat_and_immutability.py`: the bundle drift check ignores CRLF vs LF only (bundles built on
  Windows); the stored SHA-256 now checks the embedded bytes.
- `requirements_v2.txt`: `tabulate` added (imported by `src/test_mrad.py`; tests failed to collect without it).
- One pipeline instead of generations (2026-12-11, `tools/consolidate_mrad.py`): v1 → stage 1, v2 phases 1-3 → stages
  2-4. The first run (v0: same experiment as stage 1, before the paper-exact protocol) and two duplicate documents
  were removed; each removed file is listed with its reason in `ledgers/REMOVED.csv`.
- This README is new; the team's READMEs are in `docs/history/`.
