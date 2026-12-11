"""Bounded async CPU PRO tests: exact sequential numerical equivalence, safe CPU copy, and error surfacing."""

from __future__ import annotations

import numpy as np
import pytest

from src_v2.async_pro import BoundedAsyncCategoryEvaluator
from src_v2.unified_metrics import PIXEL_METRICS, evaluate_category_full


@pytest.mark.parametrize("executor_kind", ["thread", "process"])
def test_async_pro_matches_sequential_exact_and_safe_copies(executor_kind):
    rng = np.random.default_rng(2026)
    cats = ("cat_a", "cat_b", "cat_c")
    seq_res = {}
    inputs = {}

    for ci, cat in enumerate(cats):
        masks = np.zeros((6, 48, 48), dtype=np.uint8)
        masks[3:, 10:22, 14:28] = 1
        amaps = rng.uniform(0.02, 0.30, size=(6, 48, 48)).astype(np.float32)
        amaps[masks == 1] = rng.uniform(0.50, 0.98, size=int((masks == 1).sum())).astype(np.float32)
        labels = [0, 0, 0, 1, 1, 1]
        scores = [0.1, 0.2, 0.25, 0.7, 0.85, 0.9]
        inputs[cat] = (labels, scores, masks, amaps)
        seq_res[cat] = evaluate_category_full(
            category=cat,
            gt_labels=labels,
            pred_scores=scores,
            gt_masks=masks,
            anomaly_maps=amaps,
            has_pixel_masks=True,
        )

    with BoundedAsyncCategoryEvaluator(max_workers=2, max_inflight=2, executor_kind=executor_kind) as ev:
        for cat in cats:
            labels, scores, masks, amaps = inputs[cat]
            # Keep mutable views and mutate immediately AFTER submit to prove CPU copy isolation!
            m_mut = masks.copy()
            a_mut = amaps.copy()
            ev.submit_category(
                head="mrad-clip",
                category=cat,
                gt_labels=labels,
                pred_scores=scores,
                gt_masks=m_mut,
                anomaly_maps=a_mut,
                has_pixel_masks=True,
            )
            m_mut.fill(0)
            a_mut.fill(0.0)

        gathered = ev.gather_all(expected_counts_by_head={"mrad-clip": {c: 6 for c in cats}})

    assert set(gathered["mrad-clip"].keys()) == set(cats)
    max_pro_diff = 0.0
    max_aupro_diff = 0.0
    for cat in cats:
        g = gathered["mrad-clip"][cat]
        s = seq_res[cat]
        assert g["n_images"] == 6
        for m in PIXEL_METRICS:
            assert abs(float(g["metrics"][m]) - float(s["metrics"][m])) < 1e-12
        max_pro_diff = max(
            max_pro_diff,
            abs(float(g["metrics"]["PRO @30% (MRAD grid)"]) - float(s["metrics"]["PRO @30% (MRAD grid)"])),
        )
        max_aupro_diff = max(
            max_aupro_diff,
            abs(float(g["metrics"]["AUPRO @30%"]) - float(s["metrics"]["AUPRO @30%"])),
        )
    assert max_pro_diff < 1e-12
    assert max_aupro_diff < 1e-12


def test_async_pro_surfaces_worker_exception_and_count_mismatch():
    masks = np.zeros((4, 32, 32), dtype=np.uint8)
    masks[2:, 8:16, 8:16] = 1
    bad_amaps = np.zeros((4, 32, 32), dtype=np.float32)
    bad_amaps[0, 0, 0] = np.nan

    with pytest.raises(ValueError, match="Non-finite"):
        with BoundedAsyncCategoryEvaluator(max_workers=1, max_inflight=1, executor_kind="thread") as ev:
            ev.submit_category(
                head="mrad-tf",
                category="bad_cat",
                gt_labels=[0, 0, 1, 1],
                pred_scores=[0.1, 0.2, 0.8, 0.9],
                gt_masks=masks,
                anomaly_maps=bad_amaps,
                has_pixel_masks=True,
            )
            ev.gather_all()

    good_amaps = np.random.default_rng(1).uniform(0, 1, (4, 32, 32)).astype(np.float32)
    with pytest.raises(RuntimeError, match="Category completeness check failed"):
        with BoundedAsyncCategoryEvaluator(max_workers=1, max_inflight=1, executor_kind="thread") as ev:
            ev.submit_category(
                head="mrad-tf",
                category="cat_1",
                gt_labels=[0, 0, 1, 1],
                pred_scores=[0.1, 0.2, 0.8, 0.9],
                gt_masks=masks,
                anomaly_maps=good_amaps,
                has_pixel_masks=True,
            )
            ev.gather_all(expected_counts_by_head={"mrad-tf": {"cat_1": 4, "missing_cat": 4}})
