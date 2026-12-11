"""Unit tests for Phase 3 Master Export engine (consolidation, tables, 220-DPI figures, RGB heatmaps, ZIP)."""

from __future__ import annotations

import json
import os
import zipfile

import numpy as np
import pandas as pd

from src_v2.phase3_master_export import (
    ALL_14_COL_ORDER,
    DATASET_DISPLAY,
    FULL_18_ORDER,
    INDUSTRIAL_ORDER,
    _fmt_delta,
    _fmt_val,
    _pick_representative_samples,
    _tex_escape,
    _write_dataframe_all_formats,
)


def test_phase3_table_formatters_and_writers(tmp_path):
    assert _fmt_val(92.456, 2) == "92.46"
    assert _fmt_val(float("nan")) == "n/a"
    assert _fmt_val("n/a (image-only)") == "n/a"
    assert _fmt_delta(0.55, 2) == "+0.55"
    assert _fmt_delta(-1.2, 2) == "-1.20"
    assert _tex_escape("A_B & 100%") == "A\\_B \\& 100\\%"

    df = pd.DataFrame([
        {"Dataset": "MVTec-AD", "Head": "CLIP+", "P1 I-AUROC": 92.33, "P2 I-AUROC": 93.50, "d_I-AUROC": 1.17},
        {"Dataset": "SDD", "Head": "CLIP+", "P1 I-AUROC": 91.00, "P2 I-AUROC": 92.35, "d_I-AUROC": 1.35},
    ])
    out = _write_dataframe_all_formats(
        df,
        tmp_path,
        "sample_table",
        title="Sample Thesis Table",
        caption="Test caption with 50% & underscore_name",
        tex_label="tab:test",
    )
    for ext in ("csv", "xlsx", "md", "tex"):
        assert os.path.isfile(out[ext]), f"Missing {ext}"
    tex_txt = open(out["tex"], "r", encoding="utf-8").read()
    assert "\\toprule" in tex_txt and "\\bottomrule" in tex_txt and "+1.17" in tex_txt


def test_phase3_representative_sample_picker_prioritizes_buckets_and_diversity():
    samples = [
        {"sample_id": "s1", "cls_name": "catA", "label": 1, "buckets": ["full_set_best_tp_rank_1"]},
        {"sample_id": "s2", "cls_name": "catA", "label": 1, "buckets": ["full_set_hard_fn_rank_1"]},
        {"sample_id": "s3", "cls_name": "catA", "label": 0, "buckets": ["full_set_hard_fp_rank_1"]},
        {"sample_id": "s4", "cls_name": "catB", "label": 1, "buckets": ["full_set_best_tp_rank_2"]},
        {"sample_id": "s5", "cls_name": "catC", "label": 1, "buckets": ["full_set_best_tp_rank_3"]},
    ]
    picked = _pick_representative_samples(samples, max_rows=4)
    assert [p["sample_id"] for p in picked] == ["s1", "s2", "s3", "s4"]


def test_phase3_dataset_orders_complete():
    assert len(FULL_18_ORDER) == 18
    assert len(INDUSTRIAL_ORDER) == 8
    assert len(ALL_14_COL_ORDER) == 14
    for d in FULL_18_ORDER:
        assert d in DATASET_DISPLAY
