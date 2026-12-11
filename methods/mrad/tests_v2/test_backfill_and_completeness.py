"""Sec. 4.3 completeness validation, SHA-256 reconciliation, Reverse VisA resolution, and 0-GPU backfill tests."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import torch

from src_v2.backfill_cpu import reconcile_attached_artifacts, run_cpu_backfill_pipeline, verify_scores_json_completeness
from src_v2.env_utils import CLIP_SHA256, KNOWN_RUN_B_VISA_SHAS, PINNED_COMMIT, atomic_json_dump, sha256_file


def _write_fake_eval_dir(ev_dir: str, dataset: str = "mpdd", model_type: str = "mrad-clip", ckpt_sha: str = "abc123", with_full_maps: bool = False):
    os.makedirs(ev_dir, exist_ok=True)
    scores = [
        {"global_idx": 0, "cls": "connector", "label": 0, "cls_label_idx": 0, "img_path": "c/good/0.png", "score": 0.10, "y_cls": 0.05, "topk_mean": 0.15},
        {"global_idx": 1, "cls": "connector", "label": 0, "cls_label_idx": 1, "img_path": "c/good/1.png", "score": 0.20, "y_cls": 0.10, "topk_mean": 0.30},
        {"global_idx": 2, "cls": "connector", "label": 1, "cls_label_idx": 0, "img_path": "c/anom/0.png", "score": 0.85, "y_cls": 0.80, "topk_mean": 0.90},
        {"global_idx": 3, "cls": "connector", "label": 1, "cls_label_idx": 1, "img_path": "c/anom/1.png", "score": 0.95, "y_cls": 0.90, "topk_mean": 1.00},
    ]
    atomic_json_dump(os.path.join(ev_dir, "scores.json"), scores)
    atomic_json_dump(os.path.join(ev_dir, "metrics.json"), {
        "exp_tag": "paper_exact_lr5e-4_bce_seed111",
        "dataset": dataset,
        "model_type": model_type,
        "checkpoint_sha256": None if model_type == "mrad-tf" else ckpt_sha,
        "mean": {"P-AUROC": 97.5, "PRO": 89.7, "I-AUROC": 100.0, "I-AP": 100.0},
        "per_category": {"connector": {"P-AUROC": 97.5, "PRO": 89.7, "I-AUROC": 100.0, "I-AP": 100.0}},
    })
    atomic_json_dump(os.path.join(ev_dir, "eval_config.json"), {
        "exp_tag": "paper_exact_lr5e-4_bce_seed111",
        "dataset": dataset,
        "model_type": model_type,
        "checkpoint_sha256": None if model_type == "mrad-tf" else ckpt_sha,
        "k": 0.5,
        "git_commit": PINNED_COMMIT,
        "clip_weights_sha256": CLIP_SHA256,
    })
    maps_dir = os.path.join(ev_dir, "maps")
    os.makedirs(maps_dir, exist_ok=True)
    n_maps = 4 if with_full_maps else 2
    for i in range(n_maps):
        np.savez_compressed(os.path.join(maps_dir, f"m_{i}.npz"), amap=np.zeros((8, 8), dtype=np.float32))


def test_sec43_completeness_checks_and_strided_map_guard(tmp_path):
    ev_strided = tmp_path / "ev_strided"
    _write_fake_eval_dir(str(ev_strided), with_full_maps=False)
    rep = verify_scores_json_completeness(str(ev_strided), expected_k=0.5)
    assert rep["status"] == "VERIFIED_COMPLETE"
    assert abs(rep["image_metrics_macro"]["Image AUROC"] - 100.0) < 1e-6
    assert abs(rep["image_metrics_macro"]["Image TPR @1% FPR"] - 100.0) < 1e-6
    # Strided maps MUST refuse pixel backfill!
    assert rep["pixel_backfill_allowed"] is False
    assert "prohibits" in rep["pixel_backfill_reason"]

    # Reject duplicate global_idx
    scores_dup = json.load(open(ev_strided / "scores.json", "r", encoding="utf-8"))
    scores_dup[1]["global_idx"] = 0
    atomic_json_dump(str(ev_strided / "scores.json"), scores_dup)
    rep_dup = verify_scores_json_completeness(str(ev_strided))
    assert rep_dup["status"] == "REJECTED_DUPLICATE"

    # Reject fused formula mismatch
    _write_fake_eval_dir(str(tmp_path / "ev_bad_formula"))
    s_bad = json.load(open(tmp_path / "ev_bad_formula" / "scores.json", "r", encoding="utf-8"))
    s_bad[0]["score"] = 0.999
    atomic_json_dump(str(tmp_path / "ev_bad_formula" / "scores.json"), s_bad)
    assert verify_scores_json_completeness(str(tmp_path / "ev_bad_formula"), expected_k=0.5)["status"] == "REJECTED_FORMULA_MISMATCH"


def test_sha256_mismatch_rejection_reverse_visa_resolution_and_backfill(workspace_root, tmp_path):
    in_root = tmp_path / "kaggle_outputs"
    # 1. Tampered Run B bank -> must produce VERSION_MISMATCH_REJECTED
    bank_dir = in_root / "mrad-baseline-gpu" / "cache"
    bank_dir.mkdir(parents=True)
    img_b = bank_dir / "cache_model_visa.pt"
    pat_b = bank_dir / "cache_patch_model_visa.pt"
    img_b.write_bytes(b"wrong_bank")
    pat_b.write_bytes(b"wrong_patch_bank")
    atomic_json_dump(str(bank_dir / "counts_visa.json"), {
        "image_bank": {"sha256": sha256_file(str(img_b))},
        "patch_bank": {"sha256": sha256_file(str(pat_b))},
    })

    # 2. Reverse VisA metadata + manifest -> must resolve Reverse VisA UNTRACEABLE -> VERIFIED_COMPLETE
    rev_dir = in_root / "mrad-reverse-visa-gpu"
    for mtype, folder in (("mrad-ft", "mrad-ft_mvtec"), ("mrad-clip", "mrad-clip_mvtec")):
        cdir = rev_dir / "checkpoints" / "paper_exact_lr5e-4_bce_seed111_rev_mvtec_to_visa" / folder
        cdir.mkdir(parents=True)
        fname = "mrad_ft_final.pth" if mtype == "mrad-ft" else "mrad_clip_final.pth"
        atomic_json_dump(str(cdir / fname.replace(".pth", ".meta.json")), {
            "checkpoint_file": fname,
            "checkpoint_sha256": "deadbeef" * 8,
            "meta": {"model_type": mtype, "aux_dataset": "mvtec", "exp_tag": "paper_exact_lr5e-4_bce_seed111_rev_mvtec_to_visa"},
        })
    atomic_json_dump(str(rev_dir / "results" / "run_manifest.json"), {
        "exp_tag": "paper_exact_lr5e-4_bce_seed111_rev_mvtec_to_visa",
        "config": {"AUX": "mvtec", "TARGET": "visa"},
    })

    # 3. Valid Group B eval dir for MPDD MRAD-CLIP (should backfill Image F1-max / AUPR / TPR@1% / TPR@5%)
    _write_fake_eval_dir(str(in_root / "mrad-extra" / "mpdd_clip_k0p5"), dataset="mpdd", model_type="mrad-clip")

    rec = reconcile_attached_artifacts([str(in_root)])
    assert len(rec["version_mismatches"]) == 1
    assert rec["version_mismatches"][0]["status"] == "VERSION_MISMATCH_REJECTED"
    assert rec["reverse_visa_provenance"]["status"] == "VERIFIED_COMPLETE"

    tfm_in = os.path.join(workspace_root, "audit_phase0", "TABLE_FILL_MATRIX.csv")
    out_dir = tmp_path / "out_bf"
    bf = run_cpu_backfill_pipeline([str(in_root)], str(out_dir), table_fill_csv_in=tfm_in, run_diagnostics=False)
    assert bf["verified_evals_count"] == 1
    assert bf["table_cells_updated"] > 0
    assert bf["exploratory_f5_k_sweeps"] == []
    df_out = pd.read_csv(bf["backfilled_csv_path"])
    mpdd_f1 = df_out[(df_out["dataset_id"] == "mpdd") & (df_out["variant"] == "MRAD-CLIP") & (df_out["metric"] == "Image F1-max")]
    assert mpdd_f1["status"].iloc[0] == "FILLED_FROM_ARTIFACT (CPU)"
    assert abs(float(mpdd_f1["verified_local_value"].iloc[0]) - 100.0) < 1e-4
    visa_ft_p = df_out[(df_out["dataset_id"] == "visa") & (df_out["variant"] == "MRAD-FT") & (df_out["metric"] == "Pixel AUROC")]
    assert visa_ft_p["status"].iloc[0] == "FILLED_VERIFIED"
