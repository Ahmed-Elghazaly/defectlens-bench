"""Patch 0001 must give bit-identical metric values to the original Evaluator while keeping no stored state.

Random multi-class data with blob-shaped masks (so AUPRO has real regions), evaluated class after class exactly as
test.py does, once with the pinned code and once with the patched copy, each in its own interpreter.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HELPER = Path(__file__).parent / "helpers" / "eval_metrics.py"
METRICS = ["I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max", "P-AUPRO", "I-Overkill@5"]


def fake_results(seed: int, classes: int = 4, per_class: int = 12, size: int = 24) -> dict:
    """Results dict in test.py's format: per image a score, a label, a pixel map and a mask with 1-2 blobs."""
    gen = torch.Generator().manual_seed(seed)
    names, gt_sp, pr_sp, gt_px, pr_px = [], [], [], [], []
    for c in range(classes):
        for i in range(per_class):
            anomalous = i % 2  # both labels in every class, as AUROC needs
            mask = torch.zeros(size, size, dtype=torch.int32)
            if anomalous:
                for _ in range(1 + i % 3 // 2):  # one or two rectangular defects
                    y, x = torch.randint(0, size - 6, (2,), generator=gen).tolist()
                    mask[y:y + 5, x:x + 4] = 1
            pmap = torch.rand(size, size, generator=gen) + 0.6 * mask  # defects score higher, imperfectly
            names.append(f"class{c}")
            gt_sp.append(anomalous)
            pr_sp.append(float(pmap.max()) + 0.3 * torch.rand(1, generator=gen).item())
            gt_px.append(mask)
            pr_px.append(pmap)
    return {"cls_names": np.array(names), "gt_anomalys": torch.tensor(gt_sp, dtype=torch.int32),
            "pr_anomalys": torch.tensor(pr_sp), "gt_masks": torch.stack(gt_px), "pr_masks": torch.stack(pr_px),
            "sample_ids": np.array([str(i) for i in range(len(names))]), "order": [f"class{c}" for c in range(classes)]}


def run_evaluator(tree: Path, results_file: Path) -> dict:
    """Metrics per class from the Evaluator of `tree`."""
    out = subprocess.run([sys.executable, str(HELPER), str(tree), str(results_file), *METRICS], cwd=tree,
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out.strip().splitlines()[-1])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_patched_evaluator_is_identical_and_stateless(seed, tmp_path, upstream_dir, patched_dir):
    results_file = tmp_path / "results.pt"
    torch.save(fake_results(seed), results_file)
    original = run_evaluator(upstream_dir, results_file)
    patched = run_evaluator(patched_dir, results_file)
    original_state, patched_state = original.pop("_state_tensors"), patched.pop("_state_tensors")
    assert patched == original  # exact float equality for every class and metric
    # the bug being fixed: the original keeps tensors from every class; the patched one keeps none
    assert original_state > 0
    assert patched_state == 0
    # sanity: the fake data is informative, so a broken metric would not pass by accident
    assert all(0.5 < v["P-AUROC"] <= 1 for v in patched.values())
