# AdaptCLIP — few-shot anomaly detection with adapted CLIP (reproduced)

**Paper:** AdaptCLIP, [arXiv 2505.09926](https://arxiv.org/abs/2505.09926) · **Upstream code:**
[gaobb/AdaptCLIP](https://github.com/gaobb/AdaptCLIP) pinned at `354d9e3` (`third_party/AdaptCLIP`)
**Who:** Ahmed Tamer · **Source of this folder:** github.com/Ahmed-Elghazaly/adaptclip-repro @ `d687114`, plus
files that existed only in its working tree (every file: `ledgers/PROVENANCE.csv` at the repo root)

## 1. What it does (plain words)
Input: one photo of a product, plus 0, 1, 2 or 4 normal photos of the same product. Output: an anomaly score for
the photo and an anomaly map. AdaptCLIP keeps CLIP frozen and trains three small adapters (visual, textual, and a
prompt-query adapter that compares the photo with the normal photos). It is trained on one dataset (e.g. MVTec AD)
and tested on another (e.g. VisA), so the tested products are never seen in training.

## 2. What we ran
| Setting | Datasets | Shots | Seeds | Run record |
|---|---|---|---|---|
| A. authors' released checkpoints | trained on MVTec AD → tested on VisA, and VisA → MVTec AD | 0, 1, 2, 4 | – (evaluation) | `ledgers/RUNS.csv`, `kaggle/` |
| B. our retraining with the official recipe (15 epochs, batch 8) | same two directions | 0, 1, 2, 4 | seed 10, one run per dataset | `ledgers/RUNS.csv` |
| Phase 5: more test sets with our and the authors' MVTec-trained models | BTAD, MPDD, KSDD, DTD-Synthetic; Br35H, Kvasir, Endo | 0, 1, 2, 4 | shot draws 10/20/30 | `ledgers/RUNS.csv` (gpu5-gpu8) |
| Phase 6: training-seed spread | MVTec AD, VisA | 0-4 | training seeds | `ledgers/RUNS.csv` (gpu4-v1) |
| Phase 7: one table over 17 test sets (adds KSDD2, DAGM), next to AnomalyVFM | 17 sets | 0, 1, 2, 4 | shot draws 10/20/30 | `ledgers/RUNS.csv` (gpu9-v2), `docs/PHASE7_TABLE.md` |

All runs on Kaggle GPUs (T4, torch 2.7.1). Every number: `ledgers/RESULTS.csv`.

## 3. Headline numbers (as recorded; nothing here is re-computed)
Image AUROC / pixel AUPR in percent. Source: `docs/REPORT.md` sections A and B.

| Direction | Shots | Paper (reported) | Authors' checkpoint, our run | Our retrain (seed 10) |
|---|---|---|---|---|
| trained on MVTec AD → tested on VisA | 0 | 84.8 / 26.1 | 85.0 / 26.2 | 85.2 / 25.6 |
| trained on MVTec AD → tested on VisA | 4 | 93.1 / 41.8 | 93.1 / 41.9 | 92.8 / 40.6 |
| trained on VisA → tested on MVTec AD | 0 | 93.5 / 38.3 | 93.5 / 38.3 | 92.5 / 38.4 |
| trained on VisA → tested on MVTec AD | 4 | 96.6 / 57.2 | 96.6 / 57.2 | 96.9 / 57.7 |

Reading: the authors' checkpoints reproduce the paper within 0.2 point (all shots, all metrics); our single
retraining lands within 0.4 point at image level except VisA-trained zero-shot (−1.0), and differs on pixel AUPR in
both directions (REPORT C gives the hypotheses; the 3-seed phase measures the spread). Recorded numbers are never
edited (AGENTS.md §2).

## 4. Folder map
| Path | What is in it |
|---|---|
| `src/` | our code: data preparation, evaluation wrappers, bundle builder, report generator |
| `patches/` | patches 0001-0005 to the official code (metric-state reset, full score CSVs, few-shot mean/std import path, training resume and epoch log, feature cache) |
| `third_party/AdaptCLIP` | the official code (git submodule at the pin above) |
| `tests/` | 269 tests |
| `kaggle/` | Kaggle notebook sources, one folder per session (`kaggle/data/` = the data-preparation notebook) |
| `experiments/registry.yaml` | every run's plan and pass rule, written before it ran |
| `ledgers/` | RUNS.csv, RESULTS.csv, DATA.csv |
| `outputs/` | per-session outputs; `outputs/viz1-v1/` heat-map pictures (big files on Hugging Face) |
| `reference/` | paper text and LaTeX, the paper's numbers |
| `docs/` | `GUIDE.md` (plain-language guide), `REPORT.md` (all results), `PHASE7_TABLE.md`, `IMPROVEMENTS.md`, `KNOWLEDGE.md`, `figures/`, `journal/`, `history/` (the original repo's README, PLAN, STATE, DECISIONS, AGENTS) |

## 5. How to run
- Environment and tests (inside this folder): `uv run --locked pytest -q` → 269 passed.
- GPU work runs on Kaggle: the notebook sources are in `kaggle/`.
- Big files: `python tools/fetch_artifacts.py methods/adaptclip/<path>` from the repo root.

## 6. Differences from the paper / upstream, and known gaps
1. One retraining per dataset in step B; GPU training is not bit-reproducible (two identical 1-epoch runs differed
   by up to 0.0011 in the weights), so single-run gaps can be run-to-run spread.
2. T4 GPUs and torch 2.7.1 instead of the authors' V100; evaluation differences from this are ≤ 0.2 point (step A).
3. On HeadCT, BrainMRI and Br35H few-shot scores fall below zero-shot (measured; REPORT section D explains it from the
   saved scores).

## 7. Changes made when this folder was imported
- `tests/test_upstream_and_patches.py`: the submodule test asks git for the submodule's checked-out commit (its git
  directory moved under the combined repo's `.git`).
- `.gitignore`: `!kaggle/data/` added (the original `data/` rule had hidden the data-preparation notebook, which was
  therefore never committed; imported from the working tree) and `!reference/paper/` (paper files kept here).
- The original front page (it still said "set-up only") moved to `docs/history/README_original.md`; this README
  replaces it.
