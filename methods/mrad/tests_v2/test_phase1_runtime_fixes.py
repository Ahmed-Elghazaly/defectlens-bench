"""Regression tests for all Phase 1 Kaggle/Colab runtime fixes synced into src_v2/.

Covers:
  1. Liver CT nested img/ subfolder layout (duongkaiba/bmad-aaclip Liver_AD/hist_DIY/test/{good,ungood}/img/)
  2. Universal deterministic sample_id disambiguation (VisA duplicate stems + BrainMRI multi-ext stems)
  3. BoundedAsyncCategoryEvaluator memory-safe thread/1/1 defaults
  4. Lightweight backup/restore excluding work_data/ and portable remote path resolution
  5. Offline AnomalyCLIP.py (thop) & simple_tokenizer.py (ftfy/regex) guards in patch_ref_repo_copy
"""

from __future__ import annotations

import json
import os
import shutil

import numpy as np
from PIL import Image
import pandas as pd

from src_v2.async_pro import BoundedAsyncCategoryEvaluator
from src_v2.datasets.adapters import get_adapter
from src_v2.datasets.base import NormalizedAnomalyDatasetV2, disambiguate_meta_sample_ids
from src_v2.env_utils import CLIP_SHA256, PINNED_COMMIT, atomic_json_dump, patch_ref_repo_copy
from src_v2.eval_all_heads import (
    _is_dataset_completion_valid,
    backup_lightweight_results_to_dir,
    estimate_dataset_hours,
    export_updated_table_fill_matrix,
    restore_completed_datasets_from_backup,
)


def _save_rgb(path: str, color=(80, 90, 100)) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", (16, 16), color).save(path)


def test_liver_ct_nested_img_folder_layout(tmp_path):
    lv_root = tmp_path / "bmad-aaclip" / "Liver_AD" / "hist_DIY"
    for i in range(4):
        _save_rgb(str(lv_root / "test" / "good" / "img" / f"10_{295 + i}.png"), color=(20, 20, 20))
    for i in range(3):
        _save_rgb(str(lv_root / "test" / "ungood" / "img" / f"10_{327 + i}.png"), color=(200, 20, 20))

    ad = get_adapter("liver_ct")
    assert ad.matches_root(str(lv_root))
    work_dir = tmp_path / "work_liver"
    aud = ad.prepare_and_audit(str(lv_root), str(work_dir), strict=True)
    assert aud["status"] == "PASS"
    assert aud["splits"]["test"]["normal"] == 4
    assert aud["splits"]["test"]["anomaly"] == 3
    assert aud["splits"]["test"]["total"] == 7

    ds = NormalizedAnomalyDatasetV2(str(work_dir), "liver_ct", mode="test")
    assert len(ds) == 7
    assert any("/img/" in ds.data_all[0]["img_path"] for _ in [0])
    assert ds[0]["img"].mode == "RGB"


def test_universal_sample_id_disambiguation_visa_and_brainmri(tmp_path):
    # VisA with same stem 011.JPG under Normal/ and Anomaly/ in capsules
    vs_root = tmp_path / "VisA_dup"
    from src_v2.datasets.adapters import VISA_CLS

    rows = ["object,split,label,image,mask"]
    for c in VISA_CLS:
        _save_rgb(str(vs_root / c / "Data" / "Images" / "Normal" / "011.JPG"))
        _save_rgb(str(vs_root / c / "Data" / "Images" / "Anomaly" / "011.JPG"))
        mk_p = vs_root / c / "Data" / "Masks" / "Anomaly" / "011.png"
        mk_p.parent.mkdir(parents=True, exist_ok=True)
        arr = np.zeros((16, 16), dtype=np.uint8)
        arr[2:8, 2:8] = 255
        Image.fromarray(arr).save(mk_p)
        rows.append(f"{c},train,normal,{c}/Data/Images/Normal/011.JPG,")
        rows.append(f"{c},test,normal,{c}/Data/Images/Normal/011.JPG,")
        rows.append(f"{c},test,anomaly,{c}/Data/Images/Anomaly/011.JPG,{c}/Data/Masks/Anomaly/011.png")
    (vs_root / "split_csv").mkdir(parents=True, exist_ok=True)
    (vs_root / "split_csv" / "1cls.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    aud_vs = get_adapter("visa").prepare_and_audit(str(vs_root), str(tmp_path / "work_visa"), strict=True)
    assert aud_vs["status"] == "PASS"
    assert aud_vs["integrity_checks"]["duplicate_ids_count"] == 0
    assert aud_vs["splits"]["test"]["total"] == len(VISA_CLS) * 2

    # BrainMRI multi-extension duplicate stem (Y92.jpg vs Y92.png)
    bm_container = tmp_path / "brainmri_dup"
    bm_root = bm_container / "brain_tumor_dataset"
    _save_rgb(str(bm_root / "no" / "n1.jpg"))
    _save_rgb(str(bm_root / "yes" / "Y92.jpg"))
    _save_rgb(str(bm_root / "yes" / "Y92.png"))
    aud_bm = get_adapter("brainmri").prepare_and_audit(str(bm_container), str(tmp_path / "work_bm"), strict=True)
    assert aud_bm["status"] == "PASS"
    assert aud_bm["integrity_checks"]["duplicate_ids_count"] == 0
    assert aud_bm["splits"]["test"]["total"] == 3

    # Direct unit test of disambiguate_meta_sample_ids determinism
    meta = {
        "test": {
            "capsules": [
                {"img_path": "a/011.JPG", "anomaly": 0, "sample_id": "visa:test:capsules:011"},
                {"img_path": "b/011.JPG", "anomaly": 1, "sample_id": "visa:test:capsules:011"},
            ]
        }
    }
    renamed = disambiguate_meta_sample_ids(meta)
    assert renamed == 1
    assert meta["test"]["capsules"][1]["sample_id"] != meta["test"]["capsules"][0]["sample_id"]


def test_async_pro_safe_defaults_and_calibrated_runtime_estimator():
    ev = BoundedAsyncCategoryEvaluator()
    assert ev.max_workers == 1
    assert ev.max_inflight == 1
    assert ev.executor_kind == "thread"

    est_h, tag = estimate_dataset_hours(1725, has_pixel_masks=True, hardware_profile="kaggle_t4")
    assert est_h > 1.0
    assert "Analytically Estimated" in tag


def test_lightweight_backup_restore_and_portable_completion_paths(workspace_root, tmp_path):
    out_root = tmp_path / "eval_all_heads"
    ds_dir = out_root / "datasets" / "sdd"
    work_raw = out_root / "work_data" / "sdd" / "images"
    ds_dir.mkdir(parents=True)
    work_raw.mkdir(parents=True)
    (work_raw / "huge_image.png").write_bytes(b"FAKE_RAW_IMAGE_BYTES")
    (out_root / "consolidated_manifest.json").write_text('{"status": "ok"}\n', encoding="utf-8")

    m_file = ds_dir / "metrics_14_mrad_tf.json"
    atomic_json_dump(
        str(m_file),
        {
            "dataset": "sdd",
            "model_type": "mrad-tf",
            "paper_comparable": True,
            "comparability_note": "",
            "mean": {"Image AUROC": 91.25},
        },
    )
    comp_file = ds_dir / "sdd_completion.json"
    # Intentionally record non-existent remote Linux path to test cross-OS portable resolution
    atomic_json_dump(
        str(comp_file),
        {
            "status": "COMPLETE",
            "exp_tag": "exp_x",
            "dataset": "sdd",
            "dataset_manifest_hash": "abc123",
            "k": 0.5,
            "git_commit": PINNED_COMMIT,
            "clip_weights_sha256": CLIP_SHA256,
            "checkpoint_shas": {"mrad-tf": None},
            "head_metric_files": {"mrad-tf": "/kaggle/working/outputs/exp_x/datasets/sdd/metrics_14_mrad_tf.json"},
        },
    )

    assert _is_dataset_completion_valid(
        str(comp_file),
        exp_tag="exp_x",
        dataset_name="sdd",
        dataset_manifest_hash="abc123",
        ckpt_shas={"mrad-tf": None},
        k=0.5,
        heads=("mrad-tf",),
        git_commit=PINNED_COMMIT,
        clip_sha=CLIP_SHA256,
    )

    # Portable table export must resolve sibling metrics_14_mrad_tf.json
    base_tfm = os.path.join(workspace_root, "audit_phase0", "TABLE_FILL_MATRIX.csv")
    out_tfm = tmp_path / "TABLE_FILL_MATRIX_PORTABLE.csv"
    res = export_updated_table_fill_matrix(base_tfm, str(out_root / "datasets"), str(out_tfm))
    assert res["cells_updated"] == 1
    df = pd.read_csv(out_tfm, dtype=str, keep_default_na=False)
    row = df[(df["dataset_id"] == "sdd") & (df["variant"] == "MRAD-TF") & (df["metric"] == "Image AUROC")]
    assert row["verified_local_value"].iloc[0] == "91.25"

    # Backup must exclude work_data/ raw images and copy datasets/ + manifests cleanly
    b_dir = tmp_path / "drive_backup"
    b_rep = backup_lightweight_results_to_dir(str(out_root), str(b_dir), dataset_name="sdd")
    assert b_rep["backed_up"] is True
    assert not (b_dir / "work_data").exists()
    assert (b_dir / "datasets" / "sdd" / "sdd_completion.json").is_file()
    assert (b_dir / "consolidated_manifest.json").is_file()

    # Restore into fresh out_root2
    out_root2 = tmp_path / "eval_restored"
    restored = restore_completed_datasets_from_backup(str(out_root2), str(b_dir), ["sdd", "headct"])
    assert restored == ["sdd"]
    assert (out_root2 / "datasets" / "sdd" / "metrics_14_mrad_tf.json").is_file()


def test_patch_ref_repo_copy_offline_guards(workspace_root, tmp_path):
    ref_copy = tmp_path / "MRAD"
    shutil.copytree(
        os.path.join(workspace_root, "ref_repo_1fedf0e"),
        ref_copy,
        ignore=shutil.ignore_patterns(".git", "__pycache__"),
    )
    log = patch_ref_repo_copy(str(ref_copy), str(tmp_path / "clip_ckpt"))
    assert "patched:AnomalyCLIP_lib/AnomalyCLIP.py" in log
    assert "patched:AnomalyCLIP_lib/simple_tokenizer.py" in log

    ac_txt = (ref_copy / "AnomalyCLIP_lib" / "AnomalyCLIP.py").read_text(encoding="utf-8")
    assert "except ImportError:\n    profile = None" in ac_txt

    st_txt = (ref_copy / "AnomalyCLIP_lib" / "simple_tokenizer.py").read_text(encoding="utf-8")
    assert "_USING_REGEX_PKG" in st_txt
    assert "class _FallbackFtfy" in st_txt
