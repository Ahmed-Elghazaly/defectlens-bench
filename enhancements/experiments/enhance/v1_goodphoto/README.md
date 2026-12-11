# V1 · AnomalyVFM good-photo path (backlog TASK-57, ENHANCE.md §7)

Purpose: test whether AnomalyVFM gets better when it can compare a test photo with 0-4 good photos of the same
product. A new compare block sits between the RADIO encoder and the decoder. It starts switched off (zero-initialised),
so the untrained V1 equals AnomalyVFM. It is trained on AnomalyVFM's own synthetic pairs: each defect photo gets its
clean twin as the good photo. Owner decisions: DECISIONS.md 2026-12-08 "Model tweaks"; twin download approved the
same day.

| Step | Folder | Where | Output |
|---|---|---|---|
| 1. fetch the 2,846 clean twins missing from the training sample (4.72 GB) | `fetch_twins/` | Kaggle CPU notebook `nanonanite/defectlens-v1-twins` | `twins/train/ok/*.png`, `TWINS_MANIFEST.json` |
| 2. parity gate, train V1 (2×T4), evaluate it (k = 0, 1, 2, 4) | `train_eval/` | Kaggle GPU notebook `nanonanite/defectlens-v1-goodphoto` (`MODE` smoke first, then full) | `v1/`: STATUS.json, parity.json, train_log.csv, v1_trainable.pt, metrics_*.csv, summary.json |
| 3. held-out confirmation on MVTec AD + BTAD (evaluation only; registry EXP-V1b-confirm) | `confirm/` | Kaggle GPU notebook `nanonanite/defectlens-v1b-confirm` (`make_kernel.py smoke|full`) | `v1b/`: STATUS.json, metrics_*.csv, parity/, summary.json; rule applied by `verdict.py` |
| 4. test-time pack (rot12, 1024 px, k up to 16) and test photos as good photos (zt) on all four datasets (evaluation only; EXP-V1c-pack, TASK-61) | `pack/` | Kaggle GPU notebook `nanonanite/defectlens-v1c-pack` (2 workers, one per T4; `make_kernel.py smoke|full`) | `v1c/`: STATUS.json, metrics_*.csv, summary.json, w0/ w1/ (per-photo scores, zt_refs.csv, timing.csv) |
| 5. training-free probe of P1/P2's evidence: same-place patch residual, summary-token distance, mid-layer (blocks 12, 18) residuals next to V1's logit, k = 1, 4 (evaluation only; EXP-V1p-probe, TASK-62) | `probe/` | Kaggle GPU notebook `nanonanite/defectlens-v1p-probe` (2 workers; `make_kernel.py smoke|full`; reads the pack run for its parity gate) | `v1p/`: STATUS.json, parity.json, w0/ w1/ (signals/*.npz, timing.csv); rule applied by `probe/analyse.py` |
| 6. W1: V1 retrained with an image head on the raw residuals (final, blocks 12, 18), flags rawhead / rawrel (EXP-V1d-rawhead, TASK-63) | `w1/` | Kaggle GPU notebooks `nanonanite/defectlens-v1d-{smoke,rawhead,rawrel}` (`make_kernel.py` writes all three) | `v1d/`: STATUS.json, w1_trainable.pt, train_log.csv (head weights), metrics_*.csv, summary.json, w0/ w1/ scores; rule applied by `w1/analyse.py` |

Inputs come from the owner's AnomalyVFM-Repro on Kaggle (read-only): the code bundle `nanonanite/anomalyvfm-repro-code`
(its `zipfetch.py`, the zip index and the training draws, all SHA-256-checked) and the 6,400-draw training sample.
Licences: AnomalyVFM's code and weights state no licence (research evaluation only, never redistributed); the
synthetic dataset card declares MIT; RADIO is for non-commercial research. Everything stays private.
Tests (36, incl. CPU rehearsals of both workers and a 2-rank gloo run that must equal the 1-rank weights):
`uv run --no-project --python 3.12 --with pytest --with torch --with torchvision --with safetensors --with scikit-learn --with scipy pytest tests/enhance/test_v1_*.py -q`.
Run (owner's Kaggle token is read by the CLI; never print it):
`uvx --python 3.12 --with six kaggle kernels push -p experiments/enhance/v1_goodphoto/fetch_twins`

## Fixed before running (2026-12-08; registry EXP-V1-goodphoto)
- **Model.** AnomalyVFM code config unchanged (RADIOv2.5-L/16 at 768 px, DoRA rank 64, decoder with 1 up layer, linear
  image head on the 3 summary tokens). New compare block, per query token q (48 × 48 tokens of 1024 numbers):
  1. reference bank = the final tokens of every good-photo view (computed with the same encoder, no gradient, eval mode);
  2. nearest bank token r* by cosine similarity; distance s = 1 − cos(q, r*);
  3. z = (s − median s) / (1.4826 · MAD s + 1e-6) over the photo's tokens (removes the overall match level, which is
     higher for a real good photo of another object than for a twin);
  4. c = W2 · GELU(W1 · [q̂ − r̂*; z]) with W1: 1025 → 256, W2: 256 → 1024 and **W2 = 0 at the start**; the decoder
     reads q + c, so before training V1 equals AnomalyVFM;
  5. image score = head(summary) + w · [top-1% mean of z, max of z], w = 0 at the start.
  No good photo (k = 0): c = 0 and the extra image term is 0.
- **Training.** The code config's 6,400 draws in the replay order (micro-batches of 8, 4 accumulation steps, 200
  steps), same loss, optimizer and seed 12. Good photo of `train/bad/X` = its twin `train/ok/X`; of `train/ok/Y` =
  itself. The good photo (never the query) is augmented, with parameters drawn from a per-sample seed: rotation by a
  uniform angle (probability 0.5) or ±10°, random resized crop (scale 0.7-1.0), colour jitter (brightness, contrast,
  saturation 0.3; hue 0.05), Gaussian blur σ ≤ 1.5. Each sample has no good photo with probability 0.3. Two T4s, each
  computing 2 of the 4 micro-batches of a step; gradients summed across both before every step.
- **Evaluation.** MPDD and VisA test sets with the exact P7 / T0 image ids; good photos = T0's draws (seeds 42-46,
  same function), k = 0, 1, 2, 4; test-time views of each good photo: 0°, 90°, 180°, 270°. Maps as AnomalyVFM's
  test.py (sigmoid, 96 × 96, 5 × 5 mean filter), scored with the shared evaluator (fullmetrics, SHA-256 218e6b7c…);
  pixel metrics for draw 42. Gate first: the released checkpoint through this pipeline must reproduce P7's scores
  and maps on one VisA class.
