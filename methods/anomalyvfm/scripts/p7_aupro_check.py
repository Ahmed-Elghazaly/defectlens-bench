"""P7 parity-miss check (DECISIONS 2026-12-07): on saved 256x256 maps (MapWriter .npz files given as arguments), compare
the shared evaluator (fullmetrics, exact) with ADEval 1.1.0 (200 strips, CPU accumulator, as upstream test.py calls it).
Why: the earlier ledger values came from ADEval; this shows how far its binning alone moves AUPRO, P-AP and P-AUROC.
Run: uv run python scripts/p7_aupro_check.py <maps>/released/mpdd/bracket_white.npz ..."""
import sys
from pathlib import Path

import numpy as np
import torch
from adeval import EvalAccumulator

from anomalyvfm_repro import fullmetrics

for path in map(Path, sys.argv[1:]):
    z = fullmetrics.load_maps(path)
    maps = torch.from_numpy(z["maps"].astype(np.float32))
    masks = torch.from_numpy(z["masks"])
    full = fullmetrics.pixel_metrics([(maps, masks)])
    exact = fullmetrics.aupro_exact(maps.numpy(), masks.numpy(), 0.3)
    acc = EvalAccumulator(float(z["scores"].min()), float(z["scores"].max()), float(maps.min()), float(maps.max()),
                              skip_pixel_aupro=False, nstrips=200)
    acc.add_anomap_batch(maps.numpy(), masks.numpy().astype(np.uint8))
    s = acc.summary()
    pix = {k: v for k, v in s.items() if "p_" in k or "pixel" in k.lower()}
    print(path.parent.parent.name, path.stem, "n", len(maps), "positive px", int(masks.sum()))
    print(f"  fullmetrics AUPRO@30 {full['AUPRO@30']*100:.3f}  exact reference {exact*100:.3f}  P-AP {full['P-AP']*100:.3f}"
          f"  P-AUROC {full['P-AUROC']*100:.3f}")
    print("  ADEval", {k: round(float(v) * 100, 3) for k, v in pix.items()})
