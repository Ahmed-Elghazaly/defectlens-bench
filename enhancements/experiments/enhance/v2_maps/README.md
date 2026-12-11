# V2 · sharper AnomalyVFM maps (backlog TASK-58, ENHANCE.md §7-§8, registry EXP-V2-maps)

Purpose: AnomalyVFM leads zero-shot image AUROC but draws weak maps (team comparison: MVTec AD pixel AUROC 92.0 vs
SubspaceAD 1-shot 97.4; BTAD AU-PRO 61.9). Owner 2026-12-08 chose this as the second tweak ("decoder reads 4 layers
plus an edge branch, pixel-exact masks, overlap loss"). AGENTS.md §5: one change per run, combined only after each
is judged alone.

## Fixed before running (2026-12-08)
- **Recipe** = AnomalyVFM code config (as V1 and AnomalyVFM-Repro B2): RADIOv2.5-L/16 at 768 px, DoRA 64, decoder
  with 1 up layer, 200 steps x 32 (8 x 4 accumulation), AdamW 1e-4, wd 1e-2, seed 12, the 6,400 replayed draws, two
  T4s with the gradients summed. Evaluation = AnomalyVFM test.py's maps (sigmoid, 96 x 96, 5 x 5 mean filter) through
  the shared evaluator, k = 0, every class of MPDD and VisA; the parity gate (released checkpoint vs P7) runs first.
- **Flags** (one per Kaggle notebook `nanonanite/defectlens-v2-<flag>`; copies written by `make_flags.py`):
  - `base`: no change - the control (compared with V2 flags, and with B2's P7 code maps to measure training noise);
  - `layers`: RADIO blocks 6, 12, 18 (forward hooks; prefix tokens dropped) -> LayerNorm -> 1x1 conv (zero start),
    added to the final tokens the decoder reads;
  - `edge`: three stride-2 convs (3 -> 32 -> 64 -> 64, GroupNorm, ReLU) on the RGB photo, 768 -> 96 px, 1x1 conv
    (zero start) to 512 channels, added to the decoder's last feature map before its two final 1x1 convs;
  - `mask`: each defect mask refined from the pair's pixel difference: blur (sigma 1.5 px at 1024), Otsu threshold
    (middle of the plateau on ties) inside the released mask dilated by 33 x 33 px; the released mask is kept when the
    refined area is below 0.1x or above 3x its area (counted in the log). Raw pixel difference alone would mark the
    whole repainted rectangle (the generator repaints a rectangle, not only the defect);
  - `dice`: + 1.0 x soft Dice over the micro-batch, 1 - (2 sum(p g) + 1) / (sum p + sum g + 1).
- **Rule** (registry): a flag passes if pixel AP (class mean) beats `base` by >= 1.0 on MPDD or VisA, loses no more than
  0.5 on the other, and image AUROC drops no more than 0.5 on either. Passing flags are then combined.
- **Smoke** = one notebook (`kaggle/smoke`) that runs the parity gate and every flag for 2 steps + the first class.
Tests (41, incl. every flag's rehearsal and a 2-rank gloo run with the layer taps):
`uv run --no-project --python 3.12 --with pytest --with torch --with torchvision --with safetensors --with scikit-learn --with scipy pytest tests/enhance/test_v2_maps.py -q`
Run: `python experiments/enhance/v2_maps/make_flags.py`, then `uvx --python 3.12 --with six kaggle kernels push -p experiments/enhance/v2_maps/kaggle/<smoke|flag>`.
