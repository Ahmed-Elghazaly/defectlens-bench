# PLAN — reproduce the AdaptCLIP baseline on Kaggle (v1.1, 2026-11-22)

Goal (owner, 2026-11-22): recreate the AdaptCLIP baseline faithfully, as a side project fully separate from
DefectLens. Step A: run the official code with the authors' checkpoints and match the paper. Step B: retrain both
checkpoints with the same recipe and match again. MVTec AD and VisA first; the other datasets later.
Facts live in `docs/KNOWLEDGE.md` (cited below as K§n); decisions in `DECISIONS.md`.

## Principles
1. **Faithful first.** Run the official code at the pinned commit (K§2). Any change to it is a separate,
   reviewed patch file with a written reason, and a change that could move a number must be proven
   number-neutral (identical output on a subset) before use. Useful additions are allowed (owner, DECISIONS
   2026-11-22) as long as they do not move a number silently.
2. **Decide the pass/fail rule before running** (registry entry in `experiments/registry.yaml`).
3. **Rehearse before every unattended Kaggle run:** the exact notebook on a tiny subset (1 class, a few images)
   in the same environment; check every output file exists and parses. A full run starts only after that.
4. **Every number has a run:** each reported value comes from a saved log/CSV of a recorded run
   (`ledgers/RUNS.csv`, `ledgers/RESULTS.csv`), with the code commit, upstream commit, environment lock hash,
   GPU and seed.
5. **Report gaps honestly**, with per-class tables, even when they are large.

6. **Compute is scarce: right the first time, nothing computed twice, both GPUs busy** (owner, 2026-11-22).
   - Each GPU notebook runs its own rehearsal first and **gates** itself: it checks every output file, the
     patched-vs-official equality and the timings, and only then continues into the full runs (no human round trip
     between rehearsal and full run); any failed check stops the notebook with a clear message. The owner approves
     the whole notebook once, before it is pushed.
   - The ViT-L features of a test image do not depend on the shot count or seed, so they are computed once and
     reused by all 10 (shots, seed) settings of a direction (unit S7), after proving identical numbers.
   - One job per T4; work is packed into as few sessions as possible (layout fixed after G2 timings, see Phase 2).
   - CPU-only work (data, weights, code bundle) runs in CPU notebooks, which use no GPU quota.
7. **Clear and simple:** one way to do each thing (one runner, one CLI wrapper, one lock), every check automatic.

## Work units (in order; a unit starts when the ones before it are done)

### Phase 0 — Mac setup (no GPU, no data)
| Unit | What | Done when |
|---|---|---|
| S1 | Read the repo files and re-check new upstream issues/commits since 2026-11-22 | Any change is written into K§2 with a date |
| S2 | Vendor upstream: `third_party/AdaptCLIP` as a **git submodule** pinned at `354d9e3` (GPL-2.0 text kept) | `git submodule status` shows the pinned SHA |
| S3 | Patches folder `patches/` (each `.patch` with a header: what, why, number-neutral proof). First patch: memory-safe evaluator (K§2.4 item 3). Runner script with explicit, correct train/test pairs (K§2.4 items 1–2) | Patches apply cleanly to the pinned commit (tested) |
| S4 | Environment: `env/requirements.txt` = official pins minus `gradio` and minus `opencv-python` (keep headless), for **Python 3.12**; lock with `uv pip compile --generate-hashes` | Lock file committed; a K§4.1 note says exactly what differs from upstream and why |
| S5 | Mac tests (CPU, small): meta.json writers on fake folder trees; evaluator patch equals the original on random tensors; P-AUPR trapezoid vs AP on a toy example; sampler reproduces `torch.randint` choices; patches apply; guard hook tests | `uv run pytest -q` green |
| S6 | Kaggle CLI: owner installs/authenticates (token never in chat); Claude checks with a harmless `kaggle kernels list --mine` | CLI works; method recorded in K§5 |
| S7 | Single-pass evaluator: forward each test image through CLIP once, apply all 10 (shots, seed) settings of a direction, finish the metrics class by class (memory stays small); writes exactly the official log/CSV files per setting. Mac tests with a stub model; on GPU, the G2 rehearsal must show identical CSVs to official `test.py` (patched) for 1 class, every setting | Mac tests green; G2 equality written into the notebook gate |

### Phase 1 — Data and weights on Kaggle (private datasets)
| Unit | What | Done when |
|---|---|---|
| D1 | VisA: a CPU notebook downloads the AWS archive + `1cls.csv` at the pinned spot-diff commit, records SHA-256 and sizes, writes `meta.json` with the official `VisASolver`, saves as a private dataset | Counts 8,659 / 962 / 1,200 (K§3.2); checksums in `ledgers/DATA.csv` |
| D2 | MVTec AD: owner fills the form; download (in Kaggle or on the Mac, ≈5 GB, decide then) → private dataset; `meta.json` with the official `MVTecSolver` | Counts 3,629 / 467 / 1,258 (K§3.1); checksums recorded |
| D3 | Weights: CLIP ViT-L/14@336 (SHA-256 from its URL) and the two HF adapter checkpoints (owner accepts the gate, downloads with a read token on the Mac, 2 × 7.5 MB) → one private "weights" dataset | SHA-256 of all three recorded in `ledgers/DATA.csv` |
| D4 | Code delivery: our repo code (runner, patches, lock) reaches Kaggle as a private dataset versioned from the commit SHA (no GitHub token on Kaggle); upstream is cloned from public GitHub at the pinned SHA, or shipped in the same dataset | A notebook prints both SHAs at start |

### Phase 2 — Smoke (GPU, minutes)
| Unit | What | Done when |
|---|---|---|
| G1 | Build the Python 3.12 env on a T4×2 session; print python/torch/CUDA/driver/`get_arch_list()`; import every upstream module | Versions logged; no import errors |
| G2 | Rehearsal + gate, inside the first GPU notebook: official checkpoint, 1 class per direction, a few images, all 10 settings. Gate (all must hold, `results.compare_runs`): (a) single-pass engine = official `test.py` (patched) byte for byte per setting; (b) evaluator with patch 0001 = without it (copy prepared with patches 0002-0004 only); every output file present. Measures time per image and peak memory | `RUNS.csv` row; K§4.2 estimates replaced with measurements |
| G3 | Training rehearsal: 1 epoch on 16 images; resume from a saved epoch works | Loss logged; resumed run continues the epoch count |

Session layout (estimate; fixed after the first measured timings): GPU session 1 = G1 + G2 + G3 rehearsals, then A2
for both directions (one per T4) in the same session. GPU session 2 = B2 training of both directions in parallel,
then B3 evaluation in the same session if time allows (resume support covers a session that dies). D1-D4 are done
together in CPU notebooks once the owner items (MVTec form, Hugging Face token) are done.

### Phase 3 — Official checkpoints (Step A)
| Unit | What | Done when |
|---|---|---|
| A1 | Registry entry first (tolerance rule decided before running, e.g. per-dataset means within a stated number of points of Tables 1–2; the rule and its reason are written down) | Entry committed |
| A2 | MVTec-trained checkpoint → VisA test: shots 0 (seed 10), 1/2/4 (seeds 10, 20, 30). VisA-trained → MVTec test, same. Run on the two T4s in parallel | 20 result CSVs + reference lists saved |
| A3 | Compare with Tables 1–2, 9–14 (per class, all six metrics + AUPRO for our record); mean ± std over seeds with `tools/compute_fs_mean_std.py`; note whether one-shot matches Tables 1–2 or Tables 5–6 (K§1.3) | `RESULTS.csv` rows and `docs/REPORT.md` section A |

### Phase 4 — Retraining (Step B)
| Unit | What | Done when |
|---|---|---|
| B1 | Registry entry (1 training seed = 10 for now; owner may add seeds later) | Entry committed |
| B2 | Train on MVTec AD test (GPU 0) and on VisA test (GPU 1), 15 epochs, official recipe; save every epoch | Both `epoch_15.pth`, training logs, wall time, peak memory |
| B3 | Evaluate both retrained checkpoints exactly as A2; compare with the paper and with the official checkpoints (per class) | `REPORT.md` section B, with the gap and its likely causes stated as hypotheses |

### Phase 5 — Other datasets (later; one at a time; owner decision 2026-11-22)
BTAD, MPDD, MVTec 3D-AD (RGB), DTD-Synthetic, KSDD → Br35H, Covid, Kvasir, Endo → Real-IAD last (only if size
and access fit Kaggle). Each: source and licence check, `meta.json` writer with tests and count check against
Table 7, smoke, then the official MVTec-trained checkpoint and our retrained one.

### Phase 6 — Improvements (after B3; owner decision 2026-11-22)
Goal: better code and better numbers than the baseline, reported next to it, never in place of it.
Rules: each change is one named variant (patch or flag) with its reason written **before** it is run; changes are
chosen without looking at MVTec/VisA test numbers (from first principles, the paper's own analysis, or tuned on a
third dataset such as BTAD or MPDD), because those test sets are the evaluation targets; each variant is compared
with the baseline per class, all six metrics, same seeds; the candidate list and its compute cost are agreed with
the owner first.

### Optional
- EXPLAIN: `docs/HOW_ADAPTCLIP_WORKS.md`, a concrete walk-through with made-up numbers (shapes, what is trained
  vs frozen, what happens at test time), written after S1–S3 so it matches the code.
- More training seeds (owner said "maybe later").

## Risks
| Risk | Effect | Mitigation |
|---|---|---|
| Evaluator runs out of GPU memory on a T4 | Run dies late | Patch with equality proof (S3, G2) |
| Python 3.13 image cannot install the pins | No environment | Separate Python 3.12 venv via uv (S4, G1) |
| Kaggle image or CLI changes | Silent drift | Our own locked venv; log versions every run |
| Session hits 12 h or is killed | Lost training | Save every epoch; resume support; outputs ≤ 20 GB |
| Weekly GPU quota runs out | Delay | Smoke first; plan runs per week in STATE.md |
| MVTec licence (non-commercial) | Legal | Private datasets only; never public |
| Numbers differ from the paper | Unclear cause | Official checkpoints first separate evaluation errors from training errors |
