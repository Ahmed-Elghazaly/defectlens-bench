"""Shared-backbone 8-image equivalence hard-stop gate, src/test_mrad cross-check, and Phase 1 batch evaluation tests."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch

from src.resume_smoke_test import make_synthetic_components
from src.test_mrad import build_test_argparser, run_evaluation
from src.train_mrad import build_train_argparser, run_training
from src_v2.datasets.adapters import get_adapter
from src_v2.datasets.base import NormalizedAnomalyDatasetV2
from src_v2.env_utils import CLIP_MODEL_NAME, CLIP_SHA256, PINNED_COMMIT
from src_v2.eval_all_heads import evaluate_dataset_shared_heads, run_phase1_batch
from src_v2.shared_backbone_gate import (
    SharedBackboneEquivalenceError,
    run_8_image_equivalence_gate,
    select_8_canary_indices,
)


def _train_tiny_ckpts(patched_repo_dir: str, tmp_path, clip, ds_aux, cache_tuple, imports):
    ckpt_root = tmp_path / "ckpts"
    exp_tag = "phase1_gate_test"
    for mtype, fe, ce in (("mrad-ft", "1", "0"), ("mrad-clip", "1", "1")):
        args = build_train_argparser().parse_args([
            "--repo_dir", patched_repo_dir,
            "--data_path", str(tmp_path),
            "--save_path", str(ckpt_root / mtype),
            "--cache_dir", str(tmp_path),
            "--dataset", "syn_aux",
            "--exp_tag", exp_tag,
            "--model_type", mtype,
            "--ft_epochs", fe,
            "--clip_epochs", ce,
            "--learning_rate", "0.0005",
            "--cls_loss", "bce",
            "--paper_exact", "true",
            "--batch_size", "4",
            "--image_size", "32",
            "--num_workers", "0",
            "--pin_memory", "false",
            "--depth", "4",
            "--n_ctx", "4",
            "--t_n_ctx", "2",
            "--seed", "111",
            "--device", "cpu",
            "--dataset_manifest_hash", "aux_hash",
        ])
        run_training(args, clip_model_override=clip, dataset_override=ds_aux, cache_override=cache_tuple, repo_imports_override=imports)
    ft_path = str(ckpt_root / "mrad-ft" / "mrad_ft_final.pth")
    clip_path = str(ckpt_root / "mrad-clip" / "mrad_clip_final.pth")
    return ft_path, clip_path


def test_8_image_shared_backbone_gate_equivalence_and_hard_stop(patched_repo_dir, tmp_path):
    clip, ds_aux, cache_tuple, imports = make_synthetic_components(patched_repo_dir, seed=111, image_size=32, n_samples=12)
    _, ds_tgt, _, _ = make_synthetic_components(patched_repo_dir, seed=222, image_size=32, n_samples=12)
    ft_path, clip_path = _train_tiny_ckpts(patched_repo_dir, tmp_path, clip, ds_aux, cache_tuple, imports)

    # 1. Deterministic 8-image selection covers both normal & anomalous across both categories
    sel = select_8_canary_indices(ds_tgt, count=8)
    assert len(sel) == 8
    assert sum(1 for s in sel if s["anomaly"] == 0) == 4
    assert sum(1 for s in sel if s["anomaly"] == 1) == 4
    assert len({s["cls_name"] for s in sel}) == 2

    # 2. Load head modules & run src/test_mrad reference independently for TF, FT, CLIP
    from src.checkpoint_utils import load_checkpoint_strict

    p_ft = load_checkpoint_strict(ft_path, map_location="cpu", require_meta=True)
    p_cl = load_checkpoint_strict(clip_path, map_location="cpu", require_meta=True)
    im_dim, pt_dim = int(cache_tuple[0].shape[1]), int(cache_tuple[2].shape[1])

    ft_im = imports["MLP"](d_model=im_dim).eval(); ft_im.load_state_dict(p_ft["image_proj"])
    ft_pt = imports["Projector"](pt_dim, im_dim, length=2).eval(); ft_pt.load_state_dict(p_ft["patch_proj"])
    cl_im = imports["MLP"](d_model=im_dim).eval(); cl_im.load_state_dict(p_cl["image_proj"])
    cl_pt = imports["Projector"](pt_dim, im_dim, length=2).eval(); cl_pt.load_state_dict(p_cl["patch_proj"])
    cl_pl = imports["AnomalyCLIP_PromptLearner"](clip, {"Prompt_length": 4, "learnabel_text_embedding_depth": 4, "learnabel_text_embedding_length": 2}).eval()
    cl_pl.load_state_dict(p_cl["prompt_learner"])
    cl_pp = imports["AnomalyMLP"](d_model=im_dim).eval(); cl_pp.load_state_dict(p_cl["prompt_proj"])

    heads_mods = {
        "mrad-tf": None,
        "mrad-ft": {"image_proj": ft_im, "patch_proj": ft_pt},
        "mrad-clip": {"image_proj": cl_im, "patch_proj": cl_pt, "prompt_learner": cl_pl, "prompt_proj": cl_pp},
    }
    bank_h = {"image_bank_sha256": "b_im", "patch_bank_sha256": "b_pt"}
    h_cfgs = [
        {
            "head": h, "clip_model_name": CLIP_MODEL_NAME, "clip_weights_sha256": CLIP_SHA256,
            "image_size": 32, "features_list": [6, 12, 18, 24], "feature_map_layer": [0, 1, 2, 3],
            "dpam_layer": 24, "average_neighbor_kernels": (1, 3, 5), "sigma": 4, "k": 0.5,
            "aux_dataset": "syn_aux", "memory_bank_hashes": bank_h,
        }
        for h in ("mrad-tf", "mrad-ft", "mrad-clip")
    ]

    rep_pass = run_8_image_equivalence_gate(
        dataset=ds_tgt, clip_model=clip, cache_tuple=cache_tuple,
        heads_modules=heads_mods, repo_imports=imports, head_configs=h_cfgs,
        image_size=32, k=0.5, sigma=4, device="cpu",
        report_path=str(tmp_path / "gate_pass.json"),
    )
    assert rep_pass["status"] == "PASS"
    assert rep_pass["max_feature_abs_diff"] <= 1e-6
    for h, st in rep_pass["per_head"].items():
        assert st["max_map_abs_diff"] <= 1e-5
        assert st["max_fused_score_abs_diff"] <= 1e-5

    # 3. Deliberate perturbation MUST hard-stop with SharedBackboneEquivalenceError!
    with pytest.raises(SharedBackboneEquivalenceError, match="GATE FAILED"):
        run_8_image_equivalence_gate(
            dataset=ds_tgt, clip_model=clip, cache_tuple=cache_tuple,
            heads_modules=heads_mods, repo_imports=imports, head_configs=h_cfgs,
            image_size=32, k=0.5, sigma=4, device="cpu",
            simulate_perturbation_head="mrad-clip",
        )

    # 4. Direct end-to-end equivalence between src/test_mrad.run_evaluation and src_v2.evaluate_dataset_shared_heads
    audit_tgt = {
        "dataset": "syn_tgt", "aux_dataset": "syn_aux", "benchmark_tier": "OFFICIAL_PAPER_MAIN",
        "split_comparison_status": "MATCH_PAPER", "paper_comparable": True, "comparability_note": "",
        "observed_has_image_labels": True, "observed_has_pixel_masks": True, "dataset_manifest_hash": "tgt_h",
    }
    v2_res = evaluate_dataset_shared_heads(
        dataset_name="syn_tgt", dataset=ds_tgt, dataset_audit=audit_tgt,
        out_dir=str(tmp_path / "v2_eval"), exp_tag="phase1_gate_test",
        clip_model=clip, cache_tuple=cache_tuple, heads_modules=heads_mods,
        ckpt_shas={"mrad-tf": None, "mrad-ft": "ft_s", "mrad-clip": "cl_s"},
        repo_imports=imports, image_size=32, k=0.5, sigma=4, device="cpu",
        async_workers=1, async_inflight=1, executor_kind="thread",
    )
    for mtype, cp in (("mrad-tf", None), ("mrad-ft", ft_path), ("mrad-clip", clip_path)):
        ev_args = build_test_argparser().parse_args([
            "--repo_dir", patched_repo_dir, "--data_path", str(tmp_path),
            "--save_path", str(tmp_path / f"v1_{mtype}"),
            "--cache_dir", str(tmp_path), "--dataset", "syn_tgt", "--memory_dataset", "syn_aux",
            "--exp_tag", "phase1_gate_test", "--model_type", mtype, "--k", "0.5",
            "--paper_exact", "true", "--image_size", "32", "--depth", "4", "--n_ctx", "4", "--t_n_ctx", "2",
            "--seed", "111", "--device", "cpu", "--num_workers", "0", "--pin_memory", "false",
            "--compute_pixel_aupro", "true", "--latency_warmup", "1", "--latency_iters", "2",
            "--dataset_manifest_hash", "tgt_h",
        ] + (["--checkpoint_path", cp] if cp else []))
        v1_res = run_evaluation(
            ev_args, clip_model_override=clip, dataset_override=ds_tgt, cache_override=cache_tuple, repo_imports_override=imports
        )
        v1_scores = json.load(open(tmp_path / f"v1_{mtype}" / "scores.json", encoding="utf-8"))
        v2_scores = json.load(open(v2_res["heads"][mtype]["scores_path"], encoding="utf-8"))
        assert len(v1_scores) == len(v2_scores)
        # Reordered by category in v2; compare per img_path exact score match < 1e-5!
        v1_map = {r["img_path"]: r["score"] for r in v1_scores}
        v2_map = {r["img_path"]: r["score"] for r in v2_scores}
        for ip in v1_map:
            assert abs(v1_map[ip] - v2_map[ip]) < 1e-5


def test_phase1_batch_resume_and_budget_guard(tmp_path):
    from PIL import Image
    hc_root = tmp_path / "HeadCT_b"
    for nm, val in (("good", 30), ("hemorrhage", 210)):
        os.makedirs(hc_root / "brain" / "test" / nm, exist_ok=True)
        for i in range(3):
            Image.new("RGB", (24, 24), (val + i, 50, 50)).save(hc_root / "brain" / "test" / nm / f"{i}.png")

    sdd_root = tmp_path / "SDD_b"
    os.makedirs(sdd_root / "electrical commutators" / "test" / "good", exist_ok=True)
    os.makedirs(sdd_root / "electrical commutators" / "test" / "defect", exist_ok=True)
    os.makedirs(sdd_root / "electrical commutators" / "ground_truth" / "defect", exist_ok=True)
    for i in range(3):
        Image.new("RGB", (24, 24), (20, 20, 20)).save(sdd_root / "electrical commutators" / "test" / "good" / f"g{i}.png")
        Image.new("RGB", (24, 24), (220, 20, 20)).save(sdd_root / "electrical commutators" / "test" / "defect" / f"d{i}.png")
        mk = np.zeros((24, 24), dtype=np.uint8)
        mk[4:12, 4:12] = 255
        Image.fromarray(mk).save(sdd_root / "electrical commutators" / "ground_truth" / "defect" / f"d{i}.png")

    calls = []

    def _stub_eval(ds_name, ds_work, audit, ds_out, ctx):
        calls.append(ds_name)
        m_p = os.path.join(ds_out, "metrics_14_mrad_tf.json")
        open(m_p, "w", encoding="utf-8").write("{}\n")
        comp_p = os.path.join(ds_out, f"{ds_name}_completion.json")
        open(comp_p, "w", encoding="utf-8").write(json.dumps({
            "status": "COMPLETE", "exp_tag": "exp1", "dataset": ds_name,
            "dataset_manifest_hash": audit["dataset_manifest_hash"], "k": 0.5,
            "git_commit": PINNED_COMMIT, "clip_weights_sha256": CLIP_SHA256,
            "checkpoint_shas": ctx["ckpt_shas"], "head_metric_files": {"mrad-tf": m_p},
        }))
        return {"dataset": ds_name, "status": "COMPLETE"}

    out_root = tmp_path / "batch_out"
    ctx_map = {"visa": {"ckpt_shas": {"mrad-tf": None}, "cache_tuple": (), "heads_modules": {}}}
    # Run small profile with headct + sdd only discovered
    sum1 = run_phase1_batch(
        output_root=str(out_root), exp_tag="exp1",
        discovered_datasets={"headct": str(hc_root), "sdd": str(sdd_root)},
        explicit_datasets=["sdd", "headct"],  # will process in given order
        session_target_hours=2.0, hardware_profile="kaggle_t4",
        clip_model=torch.nn.Identity(), aux_contexts=ctx_map, repo_imports={},
        heads=("mrad-tf",), run_single_dataset_fn=_stub_eval,
    )
    assert sum1["completed_newly"] == ["sdd", "headct"]
    assert sum1["run_diagnostics"] is False

    # Re-run: both must resume cleanly without invoking _stub_eval again!
    calls.clear()
    sum2 = run_phase1_batch(
        output_root=str(out_root), exp_tag="exp1",
        discovered_datasets={"headct": str(hc_root), "sdd": str(sdd_root)},
        explicit_datasets=["sdd", "headct"],
        session_target_hours=2.0, hardware_profile="kaggle_t4",
        clip_model=torch.nn.Identity(), aux_contexts=ctx_map, repo_imports={},
        heads=("mrad-tf",), run_single_dataset_fn=_stub_eval,
    )
    assert calls == [] and sum2["resumed_cached"] == ["sdd", "headct"]

    # Budget guard: 0.0h budget must stop cleanly BEFORE starting any dataset!
    sum3 = run_phase1_batch(
        output_root=str(tmp_path / "batch_budget_stop"), exp_tag="exp1",
        discovered_datasets={"headct": str(hc_root), "sdd": str(sdd_root)},
        explicit_datasets=["headct", "sdd"],
        session_target_hours=0.0, hardware_profile="kaggle_t4",
        clip_model=torch.nn.Identity(), aux_contexts=ctx_map, repo_imports={},
        heads=("mrad-tf",), run_single_dataset_fn=_stub_eval,
    )
    assert sum3["completed_newly"] == [] and sum3["budget_stopped_remaining"] == ["headct", "sdd"]


def test_export_updated_table_and_opt_in_diagnostics(workspace_root, tmp_path):
    import pandas as pd
    from src_v2.env_utils import atomic_json_dump
    from src_v2.eval_all_heads import export_updated_table_fill_matrix, run_opt_in_exploratory_diagnostics

    ds_dir = tmp_path / "datasets" / "sdd"
    ds_dir.mkdir(parents=True)
    m_p = ds_dir / "metrics_14_mrad_tf.json"
    atomic_json_dump(str(m_p), {
        "dataset": "sdd",
        "model_type": "mrad-tf",
        "paper_comparable": True,
        "comparability_note": "",
        "mean": {"Image AUROC": 88.5, "Pixel AUROC": 93.2, "PRO @30% (MRAD grid)": 79.1},
    })
    atomic_json_dump(str(ds_dir / "scores_mrad_tf.json"), [
        {"global_idx": 0, "cls": "electrical commutators", "label": 0, "score": 0.15, "y_cls": 0.1, "topk_mean": 0.2},
        {"global_idx": 1, "cls": "electrical commutators", "label": 0, "score": 0.25, "y_cls": 0.2, "topk_mean": 0.3},
        {"global_idx": 2, "cls": "electrical commutators", "label": 1, "score": 0.85, "y_cls": 0.8, "topk_mean": 0.9},
        {"global_idx": 3, "cls": "electrical commutators", "label": 1, "score": 0.95, "y_cls": 0.9, "topk_mean": 1.0},
    ])
    atomic_json_dump(str(ds_dir / "sdd_completion.json"), {
        "status": "COMPLETE",
        "head_metric_files": {"mrad-tf": str(m_p)},
    })

    base_tfm = os.path.join(workspace_root, "audit_phase0", "TABLE_FILL_MATRIX.csv")
    out_tfm = tmp_path / "TABLE_FILL_MATRIX_UPDATED.csv"
    res = export_updated_table_fill_matrix(base_tfm, str(tmp_path / "datasets"), str(out_tfm))
    assert res["cells_updated"] == 3
    df_u = pd.read_csv(out_tfm, dtype=str, keep_default_na=False)
    row_sdd = df_u[(df_u["dataset_id"] == "sdd") & (df_u["variant"] == "MRAD-TF") & (df_u["metric"] == "Pixel AUROC")]
    assert row_sdd["status"].iloc[0] == "FILLED_VERIFIED"
    assert row_sdd["verified_local_value"].iloc[0] == "93.2"

    # Opt-in diagnostics: off by default, works cleanly when True
    off_rep = run_opt_in_exploratory_diagnostics(
        output_dir=str(tmp_path / "diag_off"), datasets_out_dir=str(tmp_path / "datasets"),
        discovered_datasets={}, search_roots=[], clip_model=torch.nn.Identity(),
        aux_contexts={}, repo_imports={}, run_diagnostics=False,
    )
    assert off_rep["executed"] is False

    on_rep = run_opt_in_exploratory_diagnostics(
        output_dir=str(tmp_path / "diag_on"), datasets_out_dir=str(tmp_path / "datasets"),
        discovered_datasets={}, search_roots=[], clip_model=torch.nn.Identity(),
        aux_contexts={}, repo_imports={}, run_diagnostics=True,
    )
    assert on_rep["executed"] is True
    assert on_rep["classification"] == "exploratory, test-informed"
    assert len(on_rep["f5_k_sweeps"]) == 1 and len(on_rep["f5_k_sweeps"][0]["k_sweep"]) == 11
