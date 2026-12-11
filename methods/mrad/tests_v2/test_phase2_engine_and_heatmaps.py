"""Comprehensive Phase 2 unit & integration tests (splits, bank isolation, Top-M, EMA, TTA, selection, heatmaps).

Python 3.11-3.13 compatible syntax only.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src_v2.datasets.base import NormalizedAnomalyDatasetV2
from src_v2.env_utils import atomic_json_dump
from src_v2.phase2_eval_and_heatmaps import (
    HeatmapPackCollector,
    backup_phase2_artifacts_to_dir,
    evaluate_dataset_phase2,
    freeze_final_phase2_configs,
    load_head_modules_from_phase2_ckpt,
    rescore_image_fusion_cpu,
    resolve_async_pro_config,
    run_phase2_8_image_equivalence_gate,
    run_phase2_aux_screening,
    run_phase2_industrial_target_batch,
)
from src_v2.phase2_retrieval_and_train import (
    WarmupRampedEMA,
    build_isolated_memory_banks_v2,
    compute_multi_percentile_score,
    compute_patch_socre_v2,
    compute_socre_v2,
    run_phase2_training,
)
from src_v2.phase2_splits import (
    AUX_FAMILY_SPLITS,
    build_auxiliary_split_dirs,
    evaluate_selection_candidate,
    export_leaderboard_csv,
    load_and_verify_config_yaml,
    rank_phase2_candidates,
    save_frozen_config_yaml,
)
from src_v2.shared_backbone_gate import SharedBackboneEquivalenceError


def _make_mock_repo_and_clip():
    class _MockCLIP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.im_lin = nn.Linear(3, 16, bias=False)
            self.pat_lin = nn.Linear(3, 24, bias=False)
            self.proj_lin = nn.Linear(3, 16, bias=False)

        def encode_image(self, img, features_list, DPAM_layer=24):
            del features_list, DPAM_layer
            b = img.shape[0]
            im_f = self.im_lin(img.mean(dim=(2, 3)))
            pf_small = F.adaptive_avg_pool2d(img, (4, 4)).permute(0, 2, 3, 1).reshape(b, 16, 3)
            return im_f, [self.pat_lin(pf_small)] * 4, None, [self.proj_lin(pf_small)] * 4

        def encode_text_learn(self, prompts, tokenized, compound):
            del tokenized, compound
            return prompts.reshape(prompts.shape[0], 2, -1)

    class _MockProj(nn.Module):
        def __init__(self, in_dim: int, out_dim: int, length: int = 2) -> None:
            super().__init__()
            del length
            self.l0 = nn.Linear(in_dim, out_dim)
            self.l1 = nn.Linear(in_dim, out_dim)

        def forward(self, x, idx: int = 0):
            return self.l0(x) if idx == 0 else self.l1(x)

    class _MockMLP(nn.Module):
        def __init__(self, d_model: int = 16) -> None:
            super().__init__()
            self.f1 = nn.Linear(d_model, d_model)
            self.f2 = nn.Linear(d_model, d_model)

        def forward(self, a, b):
            return self.f1(a), self.f2(b)

    class _MockAnomMLP(nn.Module):
        def __init__(self, d_model: int = 16) -> None:
            super().__init__()
            self.fc = nn.Linear(d_model * 2, d_model * 2)

        def forward(self, a, b):
            return self.fc(torch.cat([a, b], dim=-1))

    class _MockPromptLearner(nn.Module):
        def __init__(self, clip_model, dd) -> None:
            super().__init__()
            del clip_model, dd
            self.ctx = nn.Parameter(torch.randn(1, 32) * 0.05)

        def forward(self, cls_id=None, bias=None):
            del cls_id
            return self.ctx.expand(bias.shape[0], -1) + 0.1 * bias, None, []

    class _MockFocal(nn.Module):
        def forward(self, pred, gt):
            p = pred.clamp(1e-5, 1.0 - 1e-5)
            return F.binary_cross_entropy(p[:, 1, :, :], gt)

    class _MockDice(nn.Module):
        def forward(self, pred, gt):
            inter = (pred * gt).sum()
            return 1.0 - (2.0 * inter + 1e-5) / (pred.sum() + gt.sum() + 1e-5)

    def _mock_tf(args):
        sz = int(args.image_size)

        def _im(im):
            arr = np.asarray(im.convert("RGB").resize((sz, sz)), dtype=np.float32) / 255.0
            return torch.from_numpy(arr).permute(2, 0, 1)

        def _mk(mk):
            arr = np.asarray(mk.resize((sz, sz)), dtype=np.float32) / 255.0
            return torch.from_numpy(arr).unsqueeze(0)

        return _im, _mk

    torch.manual_seed(111)
    clip = _MockCLIP().eval()
    repo = {
        "MLP": _MockMLP,
        "Projector": _MockProj,
        "AnomalyMLP": _MockAnomMLP,
        "AnomalyCLIP_PromptLearner": _MockPromptLearner,
        "FocalLoss": _MockFocal,
        "BinaryDiceLoss": _MockDice,
        "average_neighbor": lambda x: x,
        "get_transform": _mock_tf,
    }
    return clip, repo


def _make_synthetic_aux_meta(root: str, aux_dataset: str, img_sz: int = 32, n_per_cat: int = 4) -> str:
    os.makedirs(os.path.join(root, "imgs"), exist_ok=True)
    os.makedirs(os.path.join(root, "masks"), exist_ok=True)
    rng = np.random.default_rng(111)
    spec = AUX_FAMILY_SPLITS[aux_dataset]
    meta_test = {}
    for cat in list(spec["train_categories"]) + list(spec["val_categories"]):
        recs = []
        for i in range(n_per_cat):
            anom = 0 if i < (n_per_cat // 2) else 1
            arr = rng.integers(20, 230, size=(img_sz, img_sz, 3), dtype=np.uint8)
            if anom == 1:
                arr[8:20, 8:20, 0] = 250
            ip = os.path.join(root, "imgs", f"{cat}_{i}.png")
            Image.fromarray(arr, mode="RGB").save(ip)
            mp = ""
            if anom == 1:
                mk = np.zeros((img_sz, img_sz), dtype=np.uint8)
                mk[8:20, 8:20] = 255
                mp = os.path.join(root, "masks", f"{cat}_{i}_mask.png")
                Image.fromarray(mk, mode="L").save(mp)
            recs.append({
                "img_path": ip,
                "mask_path": mp,
                "cls_name": cat,
                "specie_name": "good" if anom == 0 else "defect",
                "anomaly": anom,
                "sample_id": f"{aux_dataset}:test:{cat}:{i:03d}",
            })
        meta_test[cat] = recs
    atomic_json_dump(os.path.join(root, "meta.json"), {"train": {}, "test": meta_test})
    return root


def test_family_level_aux_splits_and_bank_isolation_guard(tmp_path):
    for aux in ("visa", "mvtec"):
        full_wk = _make_synthetic_aux_meta(str(tmp_path / f"full_{aux}"), aux, img_sz=32, n_per_cat=4)
        split = build_auxiliary_split_dirs(full_wk, aux, str(tmp_path / f"split_{aux}"))
        assert split["disjoint_categories_verified"] is True
        assert split["disjoint_sample_ids_verified"] is True
        assert set(split["train_categories"]).isdisjoint(set(split["val_categories"]))
        assert set(split["train_sample_ids"]).isdisjoint(set(split["val_sample_ids"]))
        if aux == "visa":
            assert set(split["val_categories"]) == {"pcb1", "pcb2", "pcb3", "pcb4"}
            assert "macaroni1" in split["train_categories"] and "macaroni2" in split["train_categories"]
        else:
            assert set(split["val_categories"]) == {"carpet", "grid", "leather", "tile", "wood"}
            assert len(split["train_categories"]) == 10

    # Strict bank isolation MUST reject leaked validation categories
    clip, repo = _make_mock_repo_and_clip()
    pre, tpre = repo["get_transform"](type("_A", (), {"image_size": 32})())
    full_visa_ds = NormalizedAnomalyDatasetV2(str(tmp_path / "full_visa"), "visa", transform=pre, target_transform=tpre)
    with pytest.raises(RuntimeError, match="BANK ISOLATION VIOLATION"):
        build_isolated_memory_banks_v2(
            clip_model=clip,
            dataset=full_visa_ds,
            cache_dir=str(tmp_path / "bad_bank"),
            bank_tag="bad",
            aux_dataset="visa",
            split_kind="aux_train_only",
            device="cpu",
            average_neighbor_fn=repo["average_neighbor"],
            forbidden_categories=("pcb1", "pcb2", "pcb3", "pcb4"),
            image_size=32,
            batch_size=4,
        )


def test_top_m_exact_ref_repo_equivalence_and_sparsity(workspace_root):
    ref_dir = os.path.join(workspace_root, "ref_repo_1fedf0e")
    if ref_dir not in sys.path:
        sys.path.insert(0, ref_dir)
    from mrad import compute_patch_socre as ref_patch_fn
    from mrad import compute_socre as ref_img_fn

    torch.manual_seed(7)
    im_f = F.normalize(torch.randn(2, 16), dim=-1)
    ck = F.normalize(torch.randn(40, 16), dim=-1)
    cv = F.one_hot(torch.randint(0, 2, (40,)), num_classes=2).float()
    pf = F.normalize(torch.randn(2, 9, 24), dim=-1)
    pp = F.normalize(torch.randn(2, 9, 16), dim=-1)
    pk = F.normalize(torch.randn(50, 24), dim=-1)
    pv = F.one_hot(torch.randint(0, 2, (50,)), num_classes=2).float()

    # top_m=None MUST match ref_repo/mrad.py to 0.0
    ref_l, _ = ref_img_fn(im_f, ck, cv, "cpu", proj=None, need_mask=True, use_proj=False)
    v2_l, _ = compute_socre_v2(im_f, ck, cv, "cpu", proj=None, need_mask=True, use_proj=False, top_m=None)
    assert torch.max(torch.abs(ref_l - v2_l)).item() == 0.0

    ref_pl, ref_bias, _, _ = ref_patch_fn(
        pf, pk, pv, device="cpu", proj=None, need_mask=True, patch_projection=pp, is_mradft=False, use_proj=False
    )
    v2_pl, v2_bias, _, _ = compute_patch_socre_v2(
        pf, pk, pv, device="cpu", proj=None, need_mask=True, patch_projection=pp, is_mradft=False, use_proj=False, top_m=None
    )
    assert torch.max(torch.abs(ref_pl - v2_pl)).item() == 0.0
    assert torch.max(torch.abs(ref_bias - v2_bias)).item() == 0.0

    # top_m=8 MUST be differentiable and preserve probability simplex
    proj_img = nn.Linear(16, 16)
    im_q = im_f.clone().requires_grad_(True)
    l_sparse, _ = compute_socre_v2(proj_img(im_q), ck, cv, "cpu", proj=None, need_mask=False, use_proj=False, top_m=8)
    assert torch.allclose(l_sparse.sum(dim=-1), torch.ones(2), atol=1e-5)
    l_sparse[:, 1].sum().backward()
    assert im_q.grad is not None and torch.isfinite(im_q.grad).all() and im_q.grad.abs().max().item() > 0


def test_warmup_ramped_ema_schedule_and_resume():
    m = nn.Linear(4, 2)
    with torch.no_grad():
        m.weight.fill_(1.0)
        m.bias.zero_()
    ema = WarmupRampedEMA({"lin": m}, decay_min=0.90, decay_max=0.995, warmup_steps=10)
    assert abs(ema.current_decay() - 0.90) < 1e-9
    with torch.no_grad():
        m.weight.fill_(2.0)
    d0 = ema.update({"lin": m})
    assert abs(d0 - 0.90) < 1e-9
    # After 1 step at decay=0.90: 0.9*1.0 + 0.1*2.0 = 1.1
    assert torch.allclose(ema.shadow["lin"]["weight"], torch.full_like(m.weight, 1.1), atol=1e-6)
    st = ema.state_dict()
    ema2 = WarmupRampedEMA({"lin": m}, decay_min=0.5, decay_max=0.6, warmup_steps=2)
    ema2.load_state_dict(st)
    assert ema2.num_updates == 1 and abs(ema2.decay_max - 0.995) < 1e-9
    ema2.apply_to({"lin": m})
    assert torch.allclose(m.weight, torch.full_like(m.weight, 1.1), atol=1e-6)


def test_preregistered_5_metric_selection_rule_and_yaml_freeze(tmp_path):
    base = {
        "Pixel AUROC": 92.0,
        "Image AUROC": 88.0,
        "Image AP": 90.0,
        "AUPRO @30%": 85.0,
        "PRO @30% (MRAD grid)": 75.0,
    }
    good = {
        "Pixel AUROC": 92.6,
        "Image AUROC": 89.0,
        "Image AP": 91.0,
        "AUPRO @30%": 86.2,
        "PRO @30% (MRAD grid)": 78.0,
    }
    bad_core = dict(good, **{"Image AUROC": 87.0})  # drops -1.0 > 0.50 limit
    grid_collapse = dict(good, **{"PRO @30% (MRAD grid)": 70.0})  # drops -5.0, exempt ONLY if coverage < 75%

    ev_base = evaluate_selection_candidate(base, base, candidate_name="ctrl", num_changed_factors=0)
    ev_good = evaluate_selection_candidate(good, base, candidate_name="ema", num_changed_factors=1)
    ev_bad = evaluate_selection_candidate(bad_core, base, candidate_name="bad_core", num_changed_factors=1)
    ev_cov = evaluate_selection_candidate(
        grid_collapse, base, candidate_name="low_cov", num_changed_factors=1, pro_fpr_coverage_pct=42.0
    )
    ev_nocov = evaluate_selection_candidate(
        grid_collapse, base, candidate_name="high_cov_drop", num_changed_factors=1, pro_fpr_coverage_pct=92.0
    )

    assert ev_good["eligible"] is True and ev_good["mean_5_delta"] > 1.0
    assert ev_bad["eligible"] is False
    assert ev_cov["eligible"] is True and len(ev_cov["notes"]) == 1
    assert ev_nocov["eligible"] is False

    lb = rank_phase2_candidates([ev_base, ev_good, ev_bad, ev_cov, ev_nocov], baseline_name="ctrl")
    assert lb["selected_winner"] == "ema"
    csv_p = export_leaderboard_csv(lb, str(tmp_path / "lb.csv"))
    assert os.path.isfile(csv_p)

    # Frozen YAML tamper detection
    res = save_frozen_config_yaml({"status": "FROZEN_FOR_TARGET_EVAL", "k": 0.5}, str(tmp_path / "final.yaml"))
    loaded, sha = load_and_verify_config_yaml(res["yaml_path"], require_sidecar_sha=True)
    assert sha == res["sha256"] and loaded["k"] == 0.5
    with open(res["yaml_path"], "a", encoding="utf-8") as f:
        f.write("# tampered\n")
    with pytest.raises(RuntimeError, match="modified after freeze"):
        load_and_verify_config_yaml(res["yaml_path"], require_sidecar_sha=True)


def test_async_pro_config_and_industrial_scope_and_heatmaps(tmp_path):
    # Hardware-aware async PRO defaults & overrides
    k_cfg = resolve_async_pro_config("kaggle_t4")
    c_cfg = resolve_async_pro_config("colab_a100")
    o_cfg = resolve_async_pro_config("colab_a100", async_workers=4, async_inflight=3, executor_kind="thread")
    assert (k_cfg["async_workers"], k_cfg["async_inflight"], k_cfg["executor_kind"]) == (1, 1, "thread")
    assert (c_cfg["async_workers"], c_cfg["async_inflight"], c_cfg["executor_kind"]) == (2, 2, "thread")
    assert (o_cfg["async_workers"], o_cfg["async_inflight"], o_cfg["executor_kind"]) == (4, 3, "thread")

    # End-to-end mini screening -> final train -> 8-image gate -> FT+/CLIP+ eval (MRAD-TF skipped) + heatmap pack
    clip, repo = _make_mock_repo_and_clip()
    pre, tpre = repo["get_transform"](type("_A", (), {"image_size": 32})())
    full_wk = _make_synthetic_aux_meta(str(tmp_path / "visa_full"), "visa", img_sz=32, n_per_cat=4)
    split = build_auxiliary_split_dirs(full_wk, "visa", str(tmp_path / "visa_split"))
    tr_ds = NormalizedAnomalyDatasetV2(split["aux_train_dir"], "visa", transform=pre, target_transform=tpre)
    vl_ds = NormalizedAnomalyDatasetV2(split["aux_val_dir"], "visa", transform=pre, target_transform=tpre)
    vl_aud = json.load(open(os.path.join(split["aux_val_dir"], "split_audit.json"), "r", encoding="utf-8"))

    cache_tup, bmeta = build_isolated_memory_banks_v2(
        clip_model=clip,
        dataset=tr_ds,
        cache_dir=str(tmp_path / "banks"),
        bank_tag="visa_aux_train",
        aux_dataset="visa",
        split_kind="aux_train_only",
        device="cpu",
        average_neighbor_fn=repo["average_neighbor"],
        forbidden_categories=split["val_categories"],
        forbidden_sample_ids=split["val_sample_ids"],
        image_size=32,
        batch_size=4,
    )

    scr = run_phase2_aux_screening(
        aux_dataset="visa",
        aux_train_dataset=tr_ds,
        aux_val_dataset=vl_ds,
        aux_val_audit=vl_aud,
        cache_tuple=cache_tup,
        bank_manifest=bmeta,
        clip_model=clip,
        repo_imports=repo,
        out_root=str(tmp_path / "screening"),
        explicit_experiments=[
            "ft_ctrl_paper_exact",
            "ft_ablation_a_no_cosine",
            "ft_ablation_b_warmup_ema",
            "ft_ablation_c_hflip_tta",
            "ft_ablation_d_multiperc_k05",
            "ft_ablation_e_infer_topm_64",
            "clip_ctrl_paper_exact",
        ],
        ft_epochs=1,
        clip_epochs=1,
        batch_size=4,
        image_size=32,
        sigma=1,
        device="cpu",
    )
    assert len(scr["completed_newly"]) == 7
    assert "mrad-ft" in scr["leaderboards"] and "mrad-clip" in scr["leaderboards"]

    # Load FT+ & CLIP+ ckpts, verify 8-image Phase 2 gate (with TTA + Top-M + multi-percentile) & hard-stop
    ft_ckpt = os.path.join(str(tmp_path / "screening"), "ft_ablation_b_warmup_ema", "ckpt", "mrad_ft_plus_final.pth")
    cl_ckpt = os.path.join(str(tmp_path / "screening"), "clip_ctrl_paper_exact", "ckpt", "mrad_clip_plus_final.pth")
    pdim, idim = int(cache_tup[2].shape[1]), int(cache_tup[0].shape[1])
    ft_mods, ft_sha = load_head_modules_from_phase2_ckpt(
        ckpt_path=ft_ckpt, model_type="mrad-ft", clip_model=clip, patch_in_dim=pdim, img_dim=idim, repo_imports=repo, device="cpu"
    )
    cl_mods, cl_sha = load_head_modules_from_phase2_ckpt(
        ckpt_path=cl_ckpt, model_type="mrad-clip", clip_model=clip, patch_in_dim=pdim, img_dim=idim, repo_imports=repo, device="cpu"
    )
    h_icfg = {
        "mrad-ft": {"k": 0.5, "top_m": 8, "use_hflip_tta": True, "top_percentiles": [0.005, 0.01, 0.02], "percentile_weights": [0.3333, 0.3333, 0.3334]},
        "mrad-clip": {"k": 0.7, "top_m": 16, "use_hflip_tta": False, "top_percentiles": [0.01], "percentile_weights": [1.0]},
    }
    gate = run_phase2_8_image_equivalence_gate(
        dataset=vl_ds,
        clip_model=clip,
        cache_tuple=cache_tup,
        heads_modules={"mrad-ft": ft_mods, "mrad-clip": cl_mods},
        head_inference_configs=h_icfg,
        repo_imports=repo,
        image_size=32,
        sigma=1,
        device="cpu",
    )
    assert gate["status"] == "PASS"
    assert gate["active_heads"] == ["mrad-ft", "mrad-clip"]
    for h in ("mrad-ft", "mrad-clip"):
        assert gate["per_head"][h]["max_map_abs_diff"] <= 1e-5
        assert gate["per_head"][h]["max_fused_score_abs_diff"] <= 1e-5

    with pytest.raises(SharedBackboneEquivalenceError):
        run_phase2_8_image_equivalence_gate(
            dataset=vl_ds,
            clip_model=clip,
            cache_tuple=cache_tup,
            heads_modules={"mrad-ft": ft_mods, "mrad-clip": cl_mods},
            head_inference_configs=h_icfg,
            repo_imports=repo,
            image_size=32,
            sigma=1,
            device="cpu",
            simulate_perturbation_head="mrad-clip",
        )

    # Verify target eval skips mrad-tf, rejects medical datasets, saves true RGB heatmap pack, and excludes work_data on backup
    mpdd_src = tmp_path / "mpdd_src"
    rng = np.random.default_rng(7)
    for cls in ("bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes"):
        for sub, is_a in (("good", False), ("scratch", True)):
            os.makedirs(mpdd_src / cls / "test" / sub, exist_ok=True)
            if is_a:
                os.makedirs(mpdd_src / cls / "ground_truth" / sub, exist_ok=True)
            for j in range(2):
                arr = rng.integers(30, 220, size=(32, 32, 3), dtype=np.uint8)
                Image.fromarray(arr, mode="RGB").save(mpdd_src / cls / "test" / sub / f"{j:03d}.png")
                if is_a:
                    mk = np.zeros((32, 32), dtype=np.uint8)
                    mk[6:16, 6:16] = 255
                    Image.fromarray(mk, mode="L").save(mpdd_src / cls / "ground_truth" / sub / f"{j:03d}_mask.png")

    aux_ctxs = {
        "visa": {
            "cache_tuple": cache_tup,
            "heads_modules": {"mrad-tf": None, "mrad-ft": ft_mods, "mrad-clip": cl_mods},
            "head_inference_configs": h_icfg,
            "ckpt_shas": {"mrad-ft": ft_sha, "mrad-clip": cl_sha},
        }
    }
    with pytest.raises(ValueError, match="Phase 2 scope violation"):
        run_phase2_industrial_target_batch(
            output_root=str(tmp_path / "bad_scope"),
            exp_tag="p2_test",
            discovered_datasets={"headct": str(mpdd_src)},
            batch_profile="industrial_small",
            explicit_datasets=["headct"],
            session_target_hours=1.0,
            hardware_profile="cpu",
            clip_model=clip,
            aux_contexts=aux_ctxs,
            repo_imports=repo,
            image_size=32,
            sigma=1,
            device="cpu",
        )

    out_eval = str(tmp_path / "phase2_eval")
    bk_dir = str(tmp_path / "drive_backup")
    batch = run_phase2_industrial_target_batch(
        output_root=out_eval,
        exp_tag="p2_test",
        discovered_datasets={"mpdd": str(mpdd_src)},
        batch_profile="industrial_small",
        explicit_datasets=["mpdd"],
        session_target_hours=1.0,
        hardware_profile="cpu",
        clip_model=clip,
        aux_contexts=aux_ctxs,
        repo_imports=repo,
        image_size=32,
        sigma=1,
        device="cpu",
        save_heatmap_pack=True,
        heatmap_pack_size=32,
        heatmap_max_samples=10,
        drive_backup_dir=bk_dir,
    )
    assert batch["mrad_tf_skipped"] is True
    assert batch["completed_newly"] == ["mpdd"]
    mpdd_out = os.path.join(out_eval, "datasets", "mpdd")
    assert not os.path.isfile(os.path.join(mpdd_out, "metrics_14_mrad_tf.json"))
    assert os.path.isfile(os.path.join(mpdd_out, "metrics_14_mrad_ft.json"))
    assert os.path.isfile(os.path.join(mpdd_out, "metrics_14_mrad_clip.json"))

    hm_manifest_p = os.path.join(mpdd_out, "heatmap_pack", "heatmap_pack_manifest.json")
    assert os.path.isfile(hm_manifest_p)
    hm = json.load(open(hm_manifest_p, "r", encoding="utf-8"))
    assert hm["true_rgb_guaranteed"] is True
    assert hm["total_dataset_samples"] == 24
    assert 4 <= hm["total_saved_samples"] <= 10
    first_npz = os.path.join(mpdd_out, "heatmap_pack", hm["samples"][0]["npz_relpath"])
    z = np.load(first_npz)
    assert z["rgb_u8"].shape == (32, 32, 3) and z["rgb_u8"].dtype == np.uint8
    assert z["gt_mask_u8"].shape == (32, 32) and z["gt_mask_u8"].dtype == np.uint8
    assert "amap_mrad_ft_f16" in z and "amap_mrad_clip_f16" in z and "amap_mrad_tf_f16" not in z

    # Lightweight Drive backup MUST contain heatmap_pack & metrics and NEVER work_data/
    assert os.path.isfile(os.path.join(bk_dir, "datasets", "mpdd", "heatmap_pack", "heatmap_pack_manifest.json"))
    assert not os.path.exists(os.path.join(bk_dir, "work_data"))

    # Phase 2 full artifact backup also excludes work_data/
    os.makedirs(os.path.join(out_eval, "work_data", "dummy"), exist_ok=True)
    bk2 = str(tmp_path / "drive_backup_full")
    backup_phase2_artifacts_to_dir(out_eval, bk2)
    assert not os.path.exists(os.path.join(bk2, "work_data"))


def test_evaluate_selection_candidate_handles_degenerate_and_non_finite_metrics(tmp_path):
    base = {
        "Pixel AUROC": 92.0,
        "Image AUROC": 88.0,
        "Image AP": 90.0,
        "AUPRO @30%": 85.0,
        "PRO @30% (MRAD grid)": 75.0,
    }
    degen_str = dict(base, **{"PRO @30% (MRAD grid)": "n/a (degenerate official PRO: constant anomaly map with 0 FPR points < 0.3)"})
    degen_nan = dict(base, **{"Pixel AUROC": float("nan"), "Image AP": float("inf")})
    degen_none = dict(base, **{"AUPRO @30%": None, "Image AUROC": True})

    ev_base = evaluate_selection_candidate(base, base, candidate_name="ctrl", num_changed_factors=0)
    ev_str = evaluate_selection_candidate(degen_str, base, candidate_name="matched_topm")
    ev_nan = evaluate_selection_candidate(degen_nan, base, candidate_name="nan_run")
    ev_none = evaluate_selection_candidate(degen_none, base, candidate_name="none_run")

    for ev in (ev_str, ev_nan, ev_none):
        assert ev["eligible"] is False
        assert any("degenerate/non-numeric" in r for r in ev["disqualify_reasons"])
        assert any("recorded as 0.0 for leaderboard safety" in n for n in ev["notes"])
    assert ev_str["metrics"]["PRO @30% (MRAD grid)"] == 0.0
    assert ev_nan["metrics"]["Pixel AUROC"] == 0.0 and ev_nan["metrics"]["Image AP"] == 0.0
    assert ev_none["metrics"]["AUPRO @30%"] == 0.0 and ev_none["metrics"]["Image AUROC"] == 0.0

    lb = rank_phase2_candidates([ev_base, ev_str, ev_nan, ev_none], baseline_name="ctrl")
    assert lb["selected_winner"] == "ctrl"
    assert lb["eligible_candidates"] == 1
    csv_p = export_leaderboard_csv(lb, str(tmp_path / "degen_lb.csv"))
    assert os.path.isfile(csv_p)


def test_colab_search_roots_includes_kaggle_input_and_kagglehub(monkeypatch):
    from src_v2.env_utils import resolve_search_roots

    fake_dirs = {
        os.path.abspath("/content/drive/MyDrive/MRAD_v2_inputs"),
        os.path.abspath("/kaggle/input"),
        os.path.abspath("/root/.cache/kagglehub"),
        os.path.abspath("/content/mrad_inputs"),
    }
    monkeypatch.setattr(os.path, "isdir", lambda p: os.path.abspath(p) in fake_dirs)
    roots = resolve_search_roots(
        runtime="colab",
        drive_roots=["/content/drive/MyDrive/MRAD_v2_inputs"],
        include_kagglehub_cache=True,
    )
    assert os.path.abspath("/kaggle/input") in roots
    assert os.path.abspath("/root/.cache/kagglehub") in roots
    assert os.path.abspath("/content/drive/MyDrive/MRAD_v2_inputs") in roots


def test_notebook_colab_auto_drive_mount_and_frozen_wave2_configs(workspace_root):
    import nbformat

    ft_cfg, _ = load_and_verify_config_yaml(
        os.path.join(workspace_root, "configs", "final_ft_plus.yaml"), require_sidecar_sha=True
    )
    cl_cfg, _ = load_and_verify_config_yaml(
        os.path.join(workspace_root, "configs", "final_clip_plus.yaml"), require_sidecar_sha=True
    )
    assert ft_cfg["status"] == "FROZEN_FOR_TARGET_EVAL"
    assert cl_cfg["status"] == "FROZEN_FOR_TARGET_EVAL"
    for aux in ("visa", "mvtec"):
        assert ft_cfg["per_aux"][aux]["use_hflip_tta"] is True
        assert cl_cfg["per_aux"][aux]["use_hflip_tta"] is True

    nb_p = os.path.join(workspace_root, "KAGGLE_READY_V2", "MRAD_v2_improved_gpu.ipynb")
    nb = nbformat.read(nb_p, as_version=4)
    cell1_src = nb.cells[1].source
    ix_mount = cell1_src.find('drive.mount("/content/drive")')
    ix_restore = cell1_src.find("restore_phase2_artifacts_from_backup(")
    assert ix_mount != -1 and ix_restore != -1 and ix_mount < ix_restore


def test_screening_resume_safety_regenerates_missing_val_eval_scores(tmp_path):
    clip, repo = _make_mock_repo_and_clip()
    pre, tpre = repo["get_transform"](type("_A", (), {"image_size": 32})())
    full_wk = _make_synthetic_aux_meta(str(tmp_path / "visa_full"), "visa", img_sz=32, n_per_cat=4)
    split = build_auxiliary_split_dirs(full_wk, "visa", str(tmp_path / "visa_split"))
    tr_ds = NormalizedAnomalyDatasetV2(split["aux_train_dir"], "visa", transform=pre, target_transform=tpre)
    vl_ds = NormalizedAnomalyDatasetV2(split["aux_val_dir"], "visa", transform=pre, target_transform=tpre)
    vl_aud = json.load(open(os.path.join(split["aux_val_dir"], "split_audit.json"), "r", encoding="utf-8"))

    cache_tup, bmeta = build_isolated_memory_banks_v2(
        clip_model=clip,
        dataset=tr_ds,
        cache_dir=str(tmp_path / "banks"),
        bank_tag="visa_aux_train",
        aux_dataset="visa",
        split_kind="aux_train_only",
        device="cpu",
        average_neighbor_fn=repo["average_neighbor"],
        forbidden_categories=split["val_categories"],
        forbidden_sample_ids=split["val_sample_ids"],
        image_size=32,
        batch_size=4,
    )

    scr_out = str(tmp_path / "screening")
    bk_dir = str(tmp_path / "drive_bk")
    # Simulate stale partial Drive restore: screening_result.json exists for ft_ctrl_paper_exact,
    # pointing to a non-existent val_eval/scores_mrad_ft.json!
    ctrl_dir = os.path.join(scr_out, "ft_ctrl_paper_exact")
    os.makedirs(ctrl_dir, exist_ok=True)
    atomic_json_dump(
        os.path.join(ctrl_dir, "screening_result.json"),
        {
            "status": "COMPLETE",
            "name": "ft_ctrl_paper_exact",
            "model_type": "mrad-ft",
            "metrics_path": "/nonexistent/val_eval/metrics_14_mrad_ft.json",
            "scores_path": "/nonexistent/val_eval/scores_mrad_ft.json",
            "checkpoint_path": "/nonexistent/ckpt/mrad_ft_plus_final.pth",
            "macro_mean": {},
        },
    )

    # Must NOT raise FileNotFoundError — must regenerate ft_ctrl_paper_exact, run CPU rescore, and back up val_eval + ckpt
    res = run_phase2_aux_screening(
        aux_dataset="visa",
        aux_train_dataset=tr_ds,
        aux_val_dataset=vl_ds,
        aux_val_audit=vl_aud,
        cache_tuple=cache_tup,
        bank_manifest=bmeta,
        clip_model=clip,
        repo_imports=repo,
        out_root=scr_out,
        explicit_experiments=["ft_ctrl_paper_exact", "ft_ablation_d_single_k07"],
        ft_epochs=1,
        clip_epochs=1,
        batch_size=4,
        image_size=32,
        sigma=1,
        device="cpu",
        drive_backup_dir=bk_dir,
    )
    assert "ft_ctrl_paper_exact" in res["completed_newly"]
    assert "ft_ablation_d_single_k07" in res["completed_newly"]
    assert os.path.isfile(os.path.join(bk_dir, "aux_screening", "visa", "ft_ctrl_paper_exact", "val_eval", "scores_mrad_ft.json"))
    assert os.path.isfile(os.path.join(bk_dir, "aux_screening", "visa", "ft_ctrl_paper_exact", "ckpt", "mrad_ft_plus_final.pth"))

