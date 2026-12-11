# AnomalyVFM — zero-shot anomaly detection with a tuned vision foundation model (reproduced)

**Paper:** AnomalyVFM, CVPR 2026, [arXiv 2601.20524](https://arxiv.org/abs/2601.20524) · **Upstream code:**
[MaticFuc/AnomalyVFM](https://github.com/MaticFuc/AnomalyVFM) pinned at `4da96b4` (`third_party/AnomalyVFM`), with
[NVlabs/RADIO](https://github.com/NVlabs/RADIO) `fbd19ec` and [dinov2](https://github.com/facebookresearch/dinov2)
`7b187bd` (`third_party/`)
**Who:** Ahmed Tamer · **Source of this folder:** github.com/Ahmed-Elghazaly/anomalyvfm-repro @ `173d1ad` (every
file: `ledgers/PROVENANCE.csv` at the repo root)

## 1. What it does (plain words)
Input: one photo of a product. Output: an anomaly score for the photo and an anomaly map (one value per pixel).
AnomalyVFM takes a frozen vision foundation model (RADIO here; also DINOv2, CLIP, SigLIP2), adds small trainable
low-rank adapters and a light decoder, and trains them on synthetic defect pictures only (FLUX-generated pairs).
"Zero-shot" means no photo of the tested product, normal or defective, is used for training.

## 2. What we ran
| Setting | Datasets | Shots | Seeds | Run record |
|---|---|---|---|---|
| A. authors' released checkpoints (RADIO, DINOv2, CLIP, SigLIP2) | MVTec AD, VisA (+ RADIO on BTAD, MPDD, KSDD, DTD-Synthetic, 9 medical sets, then KSDD2 and DAGM) | 0 | – (evaluation) | `ledgers/RUNS.csv`, `kaggle/` (sessions gpu1, gpu4-6, gpu8) |
| B.1 RADIO retrained with the released code's defaults | same 17 sets | 0 | seed 12, one run | `ledgers/RUNS.csv` (B2-gpu2-v1-code) |
| B.2 RADIO retrained with the paper's stated settings | the first 15 sets (not KSDD2, DAGM) | 0 | seed 12, one run | `ledgers/RUNS.csv` (B2-gpu2-v1-paper) |

All runs on Kaggle Tesla T4 (torch 2.10, Python 3.10). Every run: `ledgers/RUNS.csv`; every number: `ledgers/RESULTS.csv`.

## 3. Headline numbers (as recorded; nothing here is re-computed)
RADIO backbone, dataset means in percent. Source: `docs/REPORT.md` (sections A, B.1, B.2; generated from
`ledgers/RESULTS.csv`).

| Dataset | Metric | Paper Table 2 (reported) | Authors' results files (reported) | Released checkpoint, our run | Our retrain, code config | Our retrain, paper config |
|---|---|---|---|---|---|---|
| MVTec AD | image AUROC | 94.9 | 96.45 | 96.45 | 96.46 | 93.82 |
| MVTec AD | pixel AUROC | 92.7 | 92.04 | 92.04 | 92.01 | 87.67 |
| VisA | image AUROC | 93.6 | 92.89 | 92.89 | 92.86 | 93.16 |
| VisA | pixel AUROC | 96.2 | 95.75 | 95.75 | 95.74 | 92.35 |

Reading: the released code is reproducible exactly (retrain = released checkpoint within 0.11 points on every
MVTec AD / VisA mean); the paper's stated settings on the released data come close at image level but fall far
below at pixel level (REPORT C.2-C.3 lists the hypotheses). Recorded numbers are never edited (AGENTS.md §2); the
shared evaluator will add columns later, not replace these.

## 4. Folder map
| Path | What is in it |
|---|---|
| `src/anomalyvfm_repro/` | our code: data checks, evaluation wrappers, bundle builder for Kaggle, report generator |
| `patches/` | patches 0001-0009 to the official code (each off by default; SHA-256 manifests per tree) |
| `third_party/` | official AnomalyVFM, RADIO, dinov2 (git submodules at the pins above) |
| `tests/` | 279 tests (unit, integration, bundle checks) |
| `kaggle/` | the Kaggle notebook sources, one folder per session (data, GPU runs) |
| `experiments/registry.yaml` | every run's plan and pass rule, written before it ran |
| `ledgers/` | RUNS.csv, RESULTS.csv (every measured number), DATA.csv (checksums of data and weights) |
| `outputs/` | per-session outputs (metrics, logs; big files on Hugging Face) |
| `reference/` | paper text and LaTeX, the paper's numbers, issue snapshot, synthetic dataset zip index |
| `docs/` | `GUIDE.md` (plain-language guide to everything), `REPORT.md` (all results), `KNOWLEDGE.md` (facts, dated), `journal/`, `history/` (the original repo's README, PLAN, STATE, DECISIONS, AGENTS) |

## 5. How to run
- Environment and tests (inside this folder): `MACOSX_DEPLOYMENT_TARGET=13.0 uv run --locked --python-platform
  aarch64-apple-darwin pytest -q` → 278 passed, 1 skipped (needs the network) on a Mac. On Linux: `uv run --locked
  pytest -q`.
- Report: `uv run python -m anomalyvfm_repro.report` rewrites sections A-B of `docs/REPORT.md` from the ledgers.
- GPU work runs on Kaggle (T4): the notebook sources are in `kaggle/`; the code is shipped as a bundle
  (`python -m anomalyvfm_repro.bundle build --out DIR`).
- Big files: `python tools/fetch_artifacts.py methods/anomalyvfm/<path>` from the repo root.

## 6. Differences from the paper / upstream, and known gaps
1. The paper trained on 10,000 synthetic images that are not among the released files; we use the released set
   (FLUX.1-krea-dev + DINOv3 filter), whose masks are reported to be partly misaligned (upstream issue #2).
2. One training run per config (seed 12), like the authors; the seed-to-seed spread is not measured.
3. KSDD2 and DAGM were measured last (run P7-gpu8, released and code-config models): their numbers are in
   `ledgers/RESULTS.csv` but not yet in `docs/REPORT.md`, whose section C.4 predates that run. Real-IAD is not
   measured, so the paper's 9-dataset average cannot be formed.
4. T4 GPUs and torch 2.10 instead of the authors' A100; evaluation is deterministic (a repeat gave byte-identical
   files), training is not bit-reproducible across GPUs.
5. Licences: the official AnomalyVFM code has no licence (research evaluation only; never redistribute); RADIO is
   under the NVIDIA Source Code License; MVTec AD CC BY-NC-SA 4.0, VisA CC BY 4.0. Data and weights are never committed.

## 7. Changes made when this folder was imported
- `tests/test_upstream.py`: the submodule-pin test reads the combined repo's top-level `.gitmodules` (submodule paths
  now carry the `methods/anomalyvfm/` prefix).
- `.gitignore`: `!reference/paper/` added, so the paper files are kept in this private repo (PDFs on Hugging Face).
- The original front page moved to `docs/history/README_original.md` (its links point at files now in
  `docs/history/`); this README replaces it.
