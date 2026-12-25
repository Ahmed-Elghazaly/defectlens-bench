# Enhancements — our changes on top of the reproduced methods (mainly AnomalyVFM)

**Who:** Ahmed Tamer · **Source of this folder:** the owner's private working repository at commit `4244ce8`
(enhancement files only) plus run outputs from its working tree (every file: `ledgers/PROVENANCE.csv` at the repo root)
**Base models:** AnomalyVFM's released RADIO checkpoint (`methods/anomalyvfm`) and SubspaceAD (`methods/subspacead`)

## 1. What it is (plain words)
Experiments that try to raise the numbers of the reproduced methods with concrete changes inside the models. The main
line is **V1**: AnomalyVFM, which normally looks at one photo, is given a small compare block (trained on the
synthetic defect pictures and their clean twins) so it can also read k = 0-16 normal "good photos" of the product.
On top of V1: a training-free **add-on** (a nearest-match residual between the photo and the good photos, block 18 of
RADIO; block 12 until EXP-S1, 2026-12-25), and a **transductive** setting (no real good photo: the test set's most normal-looking photos, by V1's own
zero-shot score, serve as good photos). Every experiment has a registry entry written before it ran.

## 2. What we ran (labels as recorded: all exploratory, test sets used for development by owner rule 2026-12-09)
| Registry id | Idea | Verdict by its own pre-written rule |
|---|---|---|
| EXP-T0-fusion | add AnomalyVFM's zero-shot and SubspaceAD's 1-shot evidence (fixed weights) | failed (MPDD −11.42 vs the better single model) |
| EXP-T0b-gated | trust the 1-shot evidence only as far as it agrees with the zero-shot one | failed (BTAD −0.82) |
| EXP-V1-goodphoto | V1: AnomalyVFM reads good photos | passed on development sets (k = 1: MPDD +2.51, VisA +1.08) |
| EXP-V1b-confirm | V1 on held-out sets | failed (MVTec AD +0.17, below the +1.0 bar; BTAD −2.43 vs SubspaceAD) |
| EXP-V2-maps | sharper zero-shot maps (more RADIO layers, edge branch, refined masks) | closed: no flag passed (`mask` came closest) |
| EXP-V1c-pack | test-time pack (12 views, two image sizes) and test photos as good photos | pack: no gain; test photos as good photos: entered the transductive track |
| EXP-V1p-probe | which unused evidence sees the defects V1 misses | measured (training-free); led to the add-on |
| EXP-V1d-rawhead, EXP-V1e-w1b | a learned image head on the raw residuals | failed / not promoted (causes measured) |
| EXP-W0-flownomaly | re-run Flownomaly (best reported few-shot) under our protocol, as a referee | smoke test passed; full run not done |
| EXP-V1f-cal | V1 + the add-on, with calibration | promoted, small: leave-one-out calibration +0.13 over the plain add-on at k ≥ 2 (the add-on itself lifts V1 from 93.74 to 94.46) |
| EXP-V1g-scorers | other training-free normality scorers instead of nearest match | none beats nearest match after fusion |
| EXP-V1h-extra-scores | two more scores on top (LocalSubspaceAD, SubspaceAD's PCA residual) | promoted by the rule, small (+0.15 / +0.04) |
| EXP-V1j-zt-addon | the add-on in the transductive track | **promoted**: +0.46 (95 % CI +0.07 to +0.77), held-out pair +0.67 |
| EXP-S1-heldout-selection | the add-on's layer, statistic, weight and calibration chosen again, on MVTec AD + VisA only (draws 42-46), so that the other datasets are untouched by the choice | adopted (2026-12-25): block 18, top 1 %, weight 4, no calibration; 97.02 on the two selection sets against 96.39 with the earlier settings and 95.56 without the add-on. On the four core sets outside the choice (benchmark draws) the add-on gives −0.28 / −0.04 / +0.54 at k = 1 / 2 / 4 |

Full design, every result and every failure with its cause: `docs/ENHANCE.md`; a plain-language guide to the chosen
topics: `docs/enhancements_guide.md`.

## 3. Headline numbers (as recorded; nothing here is re-computed)
Image AUROC in percent, class mean per dataset.

| Setting | MVTec AD | VisA | MPDD | BTAD | Source |
|---|---|---|---|---|---|
| AnomalyVFM released, no photo (base) | 96.45 | 92.89 | 85.73 | 93.62 | `methods/anomalyvfm/docs/REPORT.md` A |
| Transductive, V1 + add-on, k = 8 test photos as references (promoted) | 97.17 | 95.40 | 89.82 | 94.71 | `outputs/enhance/v1j/decision.json` |
| Few-shot, V1 + calibrated add-on, k = 4 real good photos (best exploratory; signal and weight picked after seeing test data) | 98.73 | 96.28 | 91.24 | 96.77 | `docs/ENHANCE.md` "Step 2 result" |

The few-shot row is not a clean held-out number (chosen on test data); the transductive row's weight was chosen on
MPDD + VisA, with MVTec AD and BTAD held out. Reported bars from other papers: `docs/fewshot_bars_2026-12-10.csv`
(values read in each paper's own table). Recorded numbers are never edited (AGENTS.md §2).

## 4. Folder map
| Path | What is in it |
|---|---|
| `experiments/enhance/<name>/` | code and Kaggle notebook sources per experiment: `t0_fusion`, `t0b_gated`, `c4_mapscore`, `v1_goodphoto` (V1 training and evaluation, `confirm/`, `pack/`, `probe/`, `w1/` = add-on, heads, calibration, scorers, transductive), `v2_maps`, `w0_flownomaly` |
| `experiments/registry.yaml` | the 14 registry entries (hypothesis, splits, baseline, rule, cost cap), written before each run |
| `tests/enhance/` | 290 tests |
| `outputs/enhance/<run>/` | run outputs: metrics, decision files, logs; score files (`*.npz`) on Hugging Face |
| `docs/` | `ENHANCE.md` (design and results log), `enhancements_guide.md` (guide), `fewshot_bars_2026-12-10.csv` |

## 5. How to run
- Tests (inside this folder): `uv run --no-project --python 3.12 --with pytest --with pyyaml --with numpy --with torch
  --with torchvision --with scikit-learn --with scipy --with pillow --with safetensors python -B -m pytest
  tests/enhance -q -p no:cacheprovider` → 287 passed, 3 skipped with the score files fetched (`python
  tools/fetch_artifacts.py enhancements/outputs` from the repo root); without them the tests that read real outputs
  skip.
- GPU runs are Kaggle notebooks (free T4): the notebook sources and the exact push and fetch commands are in the
  experiment folders (READMEs, `make_kernel.py`); `c4_mapscore` runs on the Mac on AnomalyVFM's saved maps.

## 6. Known gaps
1. Single training run for V1 (one seed); test-time results are means over 5 draws of good photos.
2. Test sets were used for development (owner rule 2026-12-09), so no number here is a clean held-out estimate
   except where a held-out pair is named.
3. The Flownomaly referee (EXP-W0) ran only its smoke test.

## 7. Changes made when this folder was imported
- Research pointers removed from the READMEs, the registry, `docs/enhancements_guide.md` and `docs/ENHANCE.md` (owner:
  no references to the separate research); experiment content unchanged.
- `experiments/registry.yaml`: unit values quoted (the imported file was not valid YAML).
- `tests/enhance/test_v1_w1_analyse.py`: the two real-output tests also skip when the score files are not fetched.
