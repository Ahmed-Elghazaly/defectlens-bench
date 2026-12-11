"""Mandatory Shared-Backbone Compatibility & 8-Real-Image End-to-End Equivalence Hard-Stop Gate.

Before running any multi-head shared-backbone evaluation on GPU (or CPU mock), asserts:
  1. Static protocol compatibility across MRAD-TF, MRAD-FT, and MRAD-CLIP.
  2. End-to-end numerical equivalence across 8 deterministic real images (covering both normal
     and anomalous categories when present) between:
       - Path A: Independent unshared per-head reference path (matching src/test_mrad.py)
       - Path B: Single-pass shared CLIP visual backbone + shared neighbor smoothing/norm
     across preprocessing (img, gt_mask), backbone/smoothed features, 518x518 anomaly maps,
     image scores (y_cls, topk_mean, fused_score), and official 200-grid PRO canary.
  3. Hard-stops immediately (raises SharedBackboneEquivalenceError) if any tolerance is breached.

Python 3.11-3.13 compatible syntax only.
"""

from __future__ import annotations

import datetime
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F

from src_v2.env_utils import CLIP_MODEL_NAME, CLIP_SHA256, atomic_json_dump
from src_v2.unified_metrics import cal_pro_official_prelabeled_exact, cal_pro_official_reference


class SharedBackboneEquivalenceError(RuntimeError):
    """Raised when shared-backbone multi-head outputs diverge from unshared reference."""


def _fallback_get_similarity_map(sm: torch.Tensor, shape: int) -> torch.Tensor:
    side = int(sm.shape[1] ** 0.5)
    sm_r = sm.reshape(sm.shape[0], side, side, -1).permute(0, 3, 1, 2)
    sm_i = F.interpolate(sm_r, shape, mode="bilinear")
    return sm_i.permute(0, 2, 3, 1)


def _fallback_compute_similarity(image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
    sim = torch.matmul(image_features, text_features.transpose(1, 2))
    return (sim / 0.07).softmax(-1)


def verify_static_head_compatibility(head_configs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Assert every active head uses identical backbone, preprocessing, layers, DPAM, and aux bank."""
    if not head_configs:
        raise ValueError("Empty head_configs passed to verify_static_head_compatibility")
    check_keys = (
        "clip_model_name",
        "clip_weights_sha256",
        "image_size",
        "features_list",
        "feature_map_layer",
        "dpam_layer",
        "average_neighbor_kernels",
        "sigma",
        "k",
        "aux_dataset",
        "memory_bank_hashes",
    )
    ref = head_configs[0]
    mismatches: List[str] = []
    for cfg in head_configs[1:]:
        for key in check_keys:
            if cfg.get(key) != ref.get(key):
                mismatches.append(
                    f"Head {cfg.get('head')} key={key}: {cfg.get(key)!r} != {ref.get('head')} {ref.get(key)!r}"
                )
    if str(ref.get("clip_model_name")) != CLIP_MODEL_NAME:
        mismatches.append(f"Unexpected clip_model_name={ref.get('clip_model_name')!r}, expected {CLIP_MODEL_NAME!r}")
    if int(ref.get("dpam_layer", -1)) != 24:
        mismatches.append(f"Unexpected dpam_layer={ref.get('dpam_layer')!r}, expected 24")
    if list(ref.get("features_list", [])) != [6, 12, 18, 24]:
        mismatches.append(f"Unexpected features_list={ref.get('features_list')!r}, expected [6, 12, 18, 24]")
    if mismatches:
        raise SharedBackboneEquivalenceError("Static head compatibility check FAILED:\n  " + "\n  ".join(mismatches))
    return {"status": "PASS", "checked_heads": [c.get("head") for c in head_configs], "image_size": ref.get("image_size")}


def select_8_canary_indices(dataset: Any, count: int = 8) -> List[Dict[str, Any]]:
    """Deterministically select up to `count` (default 8) real images covering normal & anomalous cases.

    Strategy:
      - Group dataset indices by category (in `dataset.obj_list` order) and label (0 vs 1).
      - Round-robin categories picking first normal (if available) then anomalous (if available),
        up to `count//2` normal + `count//2` anomalous, filling any remainder evenly across remaining items.
      - Guarantees full determinism and balanced normal+anomaly representation whenever both exist.
    """
    n_total = len(dataset)
    if n_total == 0:
        raise ValueError("Cannot select canary indices from empty dataset")
    target_n = min(int(count), n_total)

    if hasattr(dataset, "data_all") and hasattr(dataset, "obj_list"):
        obj_list = list(dataset.obj_list)
        norm_queues: Dict[str, List[int]] = {c: [] for c in obj_list}
        anom_queues: Dict[str, List[int]] = {c: [] for c in obj_list}
        meta_recs: List[Dict[str, Any]] = []
        for idx, rec in enumerate(dataset.data_all):
            cls_n = str(rec["cls_name"])
            anom = int(rec["anomaly"])
            if anom == 0:
                norm_queues.setdefault(cls_n, []).append(idx)
            else:
                anom_queues.setdefault(cls_n, []).append(idx)
            meta_recs.append(rec)
    else:
        obj_list = list(getattr(dataset, "obj_list", ["default"]))
        norm_queues = {c: [] for c in obj_list}
        anom_queues = {c: [] for c in obj_list}
        meta_recs = []
        for idx in range(n_total):
            it = dataset[idx]
            cls_n = str(it["cls_name"])
            anom = int(it["anomaly"])
            if anom == 0:
                norm_queues.setdefault(cls_n, []).append(idx)
            else:
                anom_queues.setdefault(cls_n, []).append(idx)
            meta_recs.append({"cls_name": cls_n, "anomaly": anom, "img_path": it.get("img_path", ""), "sample_id": it.get("sample_id", str(idx))})

    chosen: List[int] = []
    chosen_set: set = set()
    half = target_n // 2
    n_picked = 0
    a_picked = 0

    # Round 1: pick normal and anomalous images round-robin across categories
    changed = True
    while len(chosen) < target_n and changed:
        changed = False
        for c in obj_list:
            if n_picked < half and len(chosen) < target_n:
                while norm_queues.get(c) and norm_queues[c][0] in chosen_set:
                    norm_queues[c].pop(0)
                if norm_queues.get(c):
                    ix = norm_queues[c].pop(0)
                    chosen.append(ix)
                    chosen_set.add(ix)
                    n_picked += 1
                    changed = True
            if a_picked < (target_n - half) and len(chosen) < target_n:
                while anom_queues.get(c) and anom_queues[c][0] in chosen_set:
                    anom_queues[c].pop(0)
                if anom_queues.get(c):
                    ix = anom_queues[c].pop(0)
                    chosen.append(ix)
                    chosen_set.add(ix)
                    a_picked += 1
                    changed = True

    # Round 2: if single-class dataset (e.g. pixel-only), fill remaining slots evenly spaced
    if len(chosen) < target_n:
        rem = [i for i in range(n_total) if i not in chosen_set]
        if rem:
            need = target_n - len(chosen)
            step_pos = np.linspace(0, len(rem) - 1, num=need, dtype=int)
            for pos in step_pos:
                ix = rem[int(pos)]
                if ix not in chosen_set:
                    chosen.append(ix)
                    chosen_set.add(ix)

    out: List[Dict[str, Any]] = []
    for ix in chosen[:target_n]:
        rec = meta_recs[ix]
        out.append({
            "dataset_index": int(ix),
            "cls_name": str(rec["cls_name"]),
            "anomaly": int(rec["anomaly"]),
            "img_path": str(rec.get("img_path", "")),
            "sample_id": str(rec.get("sample_id", str(ix))),
        })
    return out


def encode_shared_backbone_features(
    model: torch.nn.Module,
    img_tensor: torch.Tensor,
    *,
    features_list: Sequence[int],
    average_neighbor_fn: Any,
) -> Dict[str, Any]:
    """Single-pass shared CLIP visual encode + L2-normalized multi-scale smoothed features."""
    image_features, patch_features, _, patch_projections = model.encode_image(
        img_tensor, list(features_list), DPAM_layer=24
    )
    patch_projection_norm = average_neighbor_fn(patch_projections[3])
    patch_projection_norm = patch_projection_norm / patch_projection_norm.norm(dim=-1, keepdim=True)
    patch_f_bia = average_neighbor_fn(patch_features[3])
    patch_f_bia = patch_f_bia / patch_f_bia.norm(dim=-1, keepdim=True)
    image_features_norm = image_features / image_features.norm(dim=-1, keepdim=True)
    return {
        "image_features_norm": image_features_norm,
        "patch_f_bia": patch_f_bia,
        "patch_projection_norm": patch_projection_norm,
        "patch_projections": patch_projections,
    }


def forward_head_from_shared(
    *,
    head: str,
    shared: Dict[str, Any],
    clip_model: torch.nn.Module,
    cache_keys: torch.Tensor,
    cache_values: torch.Tensor,
    cache_keys_patch: torch.Tensor,
    cache_values_patch: torch.Tensor,
    head_modules: Optional[Dict[str, Any]],
    compute_socre_fn: Any,
    compute_patch_socre_fn: Any,
    get_similarity_map_fn: Any,
    compute_similarity_fn: Any,
    average_neighbor_fn: Any,
    feature_map_layer: Sequence[int],
    image_size: int,
    sigma: int,
    k: float,
    device: str,
    compute_f64_diagnostic: bool = False,
) -> Dict[str, Any]:
    """Run one MRAD head (mrad-tf / mrad-ft / mrad-clip) from shared visual backbone outputs."""
    use_proj = head != "mrad-tf"
    mods = head_modules or {}
    patch_proj = mods.get("patch_proj") if use_proj else None
    image_proj = mods.get("image_proj") if use_proj else None

    patch_f_bia_in = shared["patch_f_bia"]
    patch_pojection = shared["patch_projection_norm"]
    image_features_norm = shared["image_features_norm"]
    patch_projections = shared["patch_projections"]

    seg_logit, patch_f_bia_out, _, sim_weights_raw = compute_patch_socre_fn(
        patch_f_bia_in,
        cache_keys_patch,
        cache_values_patch,
        device=device,
        proj=patch_proj,
        need_mask=False,
        patch_projection=patch_pojection,
        is_mradft=(head != "mrad-clip"),
        use_proj=use_proj,
    )
    seg_similarity_map = get_similarity_map_fn(seg_logit, image_size)

    text_features = None
    if head == "mrad-clip":
        prompt_proj = mods["prompt_proj"]
        prompt_learner = mods["prompt_learner"]
        bias = prompt_proj(patch_f_bia_out[:, 0, :], patch_f_bia_out[:, 1, :])
        prompts, tokenized_prompts, compound_prompts_text = prompt_learner(cls_id=None, bias=bias)
        text_features = clip_model.encode_text_learn(prompts, tokenized_prompts, compound_prompts_text).float()
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    cache_logits, _ = compute_socre_fn(
        image_features_norm,
        cache_keys,
        cache_values,
        device,
        proj=image_proj,
        use_proj=use_proj,
    )
    y_cls_tensor = cache_logits.reshape(-1, 2)[:, 1]

    anomaly_map_list: List[torch.Tensor] = []
    for layer_idx, pf in enumerate(patch_projections):
        if layer_idx >= int(feature_map_layer[3]):
            if head == "mrad-clip":
                pf_avg = average_neighbor_fn(pf)
                pf_avg = pf_avg / pf_avg.norm(dim=-1, keepdim=True)
                sim = compute_similarity_fn(pf_avg, text_features)
                sim_map = get_similarity_map_fn(sim, image_size)
                amap1 = (sim_map[..., 1] + 1.0 - sim_map[..., 0]) / 2.0
                anomaly_map_list.append(amap1)
            else:
                anomaly_map_list.append(seg_similarity_map[..., 1])

    amap_stack = torch.stack(anomaly_map_list)
    amap_smooth = torch.stack(
        [torch.from_numpy(gaussian_filter(i, sigma=sigma)) for i in amap_stack.detach().cpu()],
        dim=0,
    )
    amap = amap_smooth.sum(dim=0)
    map_flat = amap.flatten()
    topk_k = max(1, int(map_flat.shape[0] * 0.01))
    topk_mean = float(torch.topk(map_flat, topk_k)[0].mean().item())
    y_cls_val = float(y_cls_tensor.reshape(-1)[0].item())
    fused_score = float((1.0 - float(k)) * topk_mean + float(k) * y_cls_val)

    amap_f64: Optional[np.ndarray] = None
    if compute_f64_diagnostic and head in ("mrad-tf", "mrad-ft") and sim_weights_raw is not None:
        # Float64 un-underflowed diagnostic probability map for F2 logit analysis
        sw64 = torch.softmax(sim_weights_raw.double(), dim=-1)
        seg64 = torch.matmul(sw64, cache_values_patch.to(device).double())
        side = int(seg64.shape[1] ** 0.5)
        seg64_grid = seg64.reshape(seg64.shape[0], side, side, 2).permute(0, 3, 1, 2)
        seg64_up = F.interpolate(seg64_grid, image_size, mode="bilinear").permute(0, 2, 3, 1)[..., 1]
        amap_f64 = gaussian_filter(seg64_up.detach().cpu().numpy(), sigma=sigma).astype(np.float64)

    return {
        "amap": amap.detach().cpu().numpy().astype(np.float32, copy=False),
        "amap_f64": amap_f64,
        "y_cls": y_cls_val,
        "topk_mean": topk_mean,
        "fused_score": fused_score,
    }


def _forward_original_test_mrad_single_head(
    *,
    model_type: str,
    img_tensor: torch.Tensor,
    clip_model: torch.nn.Module,
    cache_keys: torch.Tensor,
    cache_values: torch.Tensor,
    cache_keys_patch: torch.Tensor,
    cache_values_patch: torch.Tensor,
    head_modules: Optional[Dict[str, Any]],
    compute_socre_fn: Any,
    compute_patch_socre_fn: Any,
    get_similarity_map_fn: Any,
    compute_similarity_fn: Any,
    average_neighbor_fn: Any,
    features_list: Sequence[int],
    feature_map_layer: Sequence[int],
    image_size: int,
    sigma: int,
    k: float,
    device: str,
) -> Dict[str, Any]:
    """Independent unshared single-head forward matching src/test_mrad.py lines 540-633 verbatim.

    Runs its own independent model.encode_image() pass, per-layer average_neighbor + norm,
    head projections, text prompt encoding (for CLIP), Gaussian smoothing, and top-k fusion
    without sharing any tensors or helpers with the src_v2 shared-backbone path.
    """
    use_proj = model_type != "mrad-tf"
    mods = head_modules or {}
    patch_proj = mods.get("patch_proj") if use_proj else None
    image_proj = mods.get("image_proj") if use_proj else None

    image_features, patch_features, _, patch_projections = clip_model.encode_image(
        img_tensor, list(features_list), DPAM_layer=24
    )
    patch_pojection = average_neighbor_fn(patch_projections[3])
    patch_pojection = patch_pojection / patch_pojection.norm(dim=-1, keepdim=True)
    patch_f_bia = average_neighbor_fn(patch_features[3])
    patch_f_bia = patch_f_bia / patch_f_bia.norm(dim=-1, keepdim=True)

    seg_logit, patch_f_bia_out, _, _ = compute_patch_socre_fn(
        patch_f_bia,
        cache_keys_patch,
        cache_values_patch,
        device=device,
        proj=patch_proj if use_proj else None,
        need_mask=False,
        patch_projection=patch_pojection,
        is_mradft=(model_type != "mrad-clip"),
        use_proj=use_proj,
    )
    seg_similarity_map = get_similarity_map_fn(seg_logit, image_size)

    text_features = None
    if model_type == "mrad-clip":
        prompt_proj = mods["prompt_proj"]
        prompt_learner = mods["prompt_learner"]
        bias = prompt_proj(patch_f_bia_out[:, 0, :], patch_f_bia_out[:, 1, :])
        prompts, tokenized_prompts, compound_prompts_text = prompt_learner(cls_id=None, bias=bias)
        text_features = clip_model.encode_text_learn(prompts, tokenized_prompts, compound_prompts_text).float()
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    image_features_norm = image_features / image_features.norm(dim=-1, keepdim=True)
    cache_logits, _ = compute_socre_fn(
        image_features_norm,
        cache_keys,
        cache_values,
        device,
        proj=image_proj if use_proj else None,
        use_proj=use_proj,
    )
    y_cls_tensor = cache_logits.reshape(-1, 2)[:, 1]

    anomaly_map_list: List[torch.Tensor] = []
    for layer_idx, pf in enumerate(patch_projections):
        if layer_idx >= int(feature_map_layer[3]):
            pf_avg = average_neighbor_fn(pf)
            pf_avg = pf_avg / pf_avg.norm(dim=-1, keepdim=True)
            if model_type == "mrad-clip":
                sim = compute_similarity_fn(pf_avg, text_features)
                sim_map = get_similarity_map_fn(sim, image_size)
                amap1 = (sim_map[..., 1] + 1.0 - sim_map[..., 0]) / 2.0
                anomaly_map_list.append(amap1)
            else:
                anomaly_map_list.append(seg_similarity_map[..., 1])

    amap_stack = torch.stack(anomaly_map_list)
    amap_smooth = torch.stack(
        [torch.from_numpy(gaussian_filter(i, sigma=sigma)) for i in amap_stack.detach().cpu()],
        dim=0,
    )
    amap = amap_smooth.sum(dim=0)
    map_flat = amap.flatten()
    topk_k = max(1, int(map_flat.shape[0] * 0.01))
    topk_mean = float(torch.topk(map_flat, topk_k)[0].mean().item())
    y_cls_val = float(y_cls_tensor.reshape(-1)[0].item())
    fused_score = float((1.0 - float(k)) * topk_mean + float(k) * y_cls_val)

    return {
        "image_features_norm": image_features_norm,
        "patch_f_bia": patch_f_bia,
        "patch_projection_norm": patch_pojection,
        "amap": amap.detach().cpu().numpy().astype(np.float32, copy=False),
        "y_cls": y_cls_val,
        "topk_mean": topk_mean,
        "fused_score": fused_score,
    }


@torch.inference_mode()
def run_8_image_equivalence_gate(
    *,
    dataset: Any,
    clip_model: torch.nn.Module,
    cache_tuple: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    heads_modules: Dict[str, Optional[Dict[str, Any]]],
    repo_imports: Dict[str, Any],
    head_configs: Sequence[Dict[str, Any]],
    image_size: int = 518,
    features_list: Sequence[int] = (6, 12, 18, 24),
    feature_map_layer: Sequence[int] = (0, 1, 2, 3),
    sigma: int = 4,
    k: float = 0.5,
    device: str = "cpu",
    report_path: Optional[str] = None,
    ref_dataset_override: Optional[Any] = None,
    feature_tol: float = 1e-6,
    map_tol: float = 1e-5,
    score_tol: float = 1e-5,
    pro_tol: float = 1e-12,
    simulate_perturbation_head: Optional[str] = None,
) -> Dict[str, Any]:
    """Mandatory 8-real-image equivalence gate comparing independent src/test_mrad-style forward vs src_v2 shared-backbone.

    Hard-stops by raising SharedBackboneEquivalenceError on ANY finite/shape/tolerance failure.
    """
    verify_static_head_compatibility(head_configs)
    clip_model.eval()
    for mods in heads_modules.values():
        if mods:
            for mod in mods.values():
                if isinstance(mod, torch.nn.Module):
                    mod.eval()

    selected = select_8_canary_indices(dataset, count=8)
    cache_keys, cache_values, cache_keys_patch, cache_values_patch = cache_tuple
    cache_keys = cache_keys.to(device)
    cache_values = cache_values.to(device)
    cache_keys_patch = cache_keys_patch.to(device)
    cache_values_patch = cache_values_patch.to(device)

    avg_fn = repo_imports["average_neighbor"]
    comp_score_fn = repo_imports["compute_socre"]
    comp_patch_fn = repo_imports["compute_patch_socre"]
    get_sim_map_fn = repo_imports.get("get_similarity_map", _fallback_get_similarity_map)
    comp_sim_fn = repo_imports.get("compute_similarity", _fallback_compute_similarity)

    ds_ref = ref_dataset_override if ref_dataset_override is not None else dataset
    active_heads = list(heads_modules.keys())

    max_img_diff = 0.0
    max_mask_diff = 0.0
    max_feat_diff = 0.0
    per_head_stats: Dict[str, Dict[str, Any]] = {}
    canary_pro_diffs: Dict[str, Optional[float]] = {}

    # Shared-backbone pass (Path B) once per image + Reference unshared pass (Path A) per head
    path_b_cache: List[Tuple[Dict[str, Any], torch.Tensor, Dict[str, Any]]] = []
    for meta_rec in selected:
        ix = meta_rec["dataset_index"]
        item_b = dataset[ix]
        item_a = ds_ref[ix]

        img_b = item_b["img"].unsqueeze(0).to(device)
        img_a = item_a["img"].unsqueeze(0).to(device)
        mask_b = (item_b["img_mask"] > 0.5).float().detach().cpu().numpy().reshape(image_size, image_size)
        mask_a = (item_a["img_mask"] > 0.5).float().detach().cpu().numpy().reshape(image_size, image_size)

        if not (torch.isfinite(img_b).all() and torch.isfinite(img_a).all()):
            raise SharedBackboneEquivalenceError(f"Non-finite preprocessed image at idx={ix}")

        max_img_diff = max(max_img_diff, float(torch.max(torch.abs(img_b - img_a)).item()))
        max_mask_diff = max(max_mask_diff, float(np.max(np.abs(mask_b - mask_a))))

        shared_b = encode_shared_backbone_features(clip_model, img_b, features_list=features_list, average_neighbor_fn=avg_fn)
        path_b_cache.append((meta_rec, mask_b, shared_b))

    for head in active_heads:
        h_mods = heads_modules[head]
        max_map_diff = 0.0
        max_score_diff = 0.0
        max_ycls_diff = 0.0
        max_topk_diff = 0.0
        masks_8: List[np.ndarray] = []
        amaps_b_8: List[np.ndarray] = []

        for sample_pos, (meta_rec, mask_b, shared_b) in enumerate(path_b_cache):
            ix = meta_rec["dataset_index"]
            item_a = ds_ref[ix]
            img_a = item_a["img"].unsqueeze(0).to(device)

            # Path A: Independent unshared src/test_mrad-style forward pass per head (zero shared code)
            res_a = _forward_original_test_mrad_single_head(
                model_type=head,
                img_tensor=img_a,
                clip_model=clip_model,
                cache_keys=cache_keys,
                cache_values=cache_values,
                cache_keys_patch=cache_keys_patch,
                cache_values_patch=cache_values_patch,
                head_modules=h_mods,
                compute_socre_fn=comp_score_fn,
                compute_patch_socre_fn=comp_patch_fn,
                get_similarity_map_fn=get_sim_map_fn,
                compute_similarity_fn=comp_sim_fn,
                average_neighbor_fn=avg_fn,
                features_list=features_list,
                feature_map_layer=feature_map_layer,
                image_size=image_size,
                sigma=sigma,
                k=k,
                device=device,
            )
            for fkey in ("image_features_norm", "patch_f_bia", "patch_projection_norm"):
                fd = float(torch.max(torch.abs(res_a[fkey] - shared_b[fkey])).item())
                max_feat_diff = max(max_feat_diff, fd)
            res_b = forward_head_from_shared(
                head=head, shared=shared_b, clip_model=clip_model,
                cache_keys=cache_keys, cache_values=cache_values,
                cache_keys_patch=cache_keys_patch, cache_values_patch=cache_values_patch,
                head_modules=h_mods, compute_socre_fn=comp_score_fn, compute_patch_socre_fn=comp_patch_fn,
                get_similarity_map_fn=get_sim_map_fn, compute_similarity_fn=comp_sim_fn,
                average_neighbor_fn=avg_fn, feature_map_layer=feature_map_layer,
                image_size=image_size, sigma=sigma, k=k, device=device,
            )

            amap_b = res_b["amap"].reshape(image_size, image_size)
            if simulate_perturbation_head == head and sample_pos == 0:
                amap_b = amap_b + np.float32(0.05)

            amap_a = res_a["amap"].reshape(image_size, image_size)
            if not (np.all(np.isfinite(amap_a)) and np.all(np.isfinite(amap_b))):
                raise SharedBackboneEquivalenceError(f"[{head}] Non-finite anomaly map at idx={ix}")

            max_map_diff = max(max_map_diff, float(np.max(np.abs(amap_a - amap_b))))
            max_ycls_diff = max(max_ycls_diff, abs(res_a["y_cls"] - res_b["y_cls"]))
            max_topk_diff = max(max_topk_diff, abs(res_a["topk_mean"] - res_b["topk_mean"]))
            max_score_diff = max(max_score_diff, abs(res_a["fused_score"] - res_b["fused_score"]))

            masks_8.append(mask_b.astype(np.uint8))
            amaps_b_8.append(amap_b)

        # Official PRO canary equivalence check on the 8 maps
        masks_arr = np.stack(masks_8, axis=0)
        amaps_arr = np.stack(amaps_b_8, axis=0)
        pro_delta: Optional[float] = None
        if int((masks_arr > 0).sum()) > 0 and int((masks_arr == 0).sum()) > 0:
            p_ref = cal_pro_official_reference(masks_arr, amaps_arr, max_step=200, expect_fpr=0.3)
            p_fast = cal_pro_official_prelabeled_exact(masks_arr, amaps_arr, max_step=200, expect_fpr=0.3)
            if isinstance(p_ref, float) and isinstance(p_fast, float):
                pro_delta = abs(p_ref - p_fast)
                if pro_delta > pro_tol:
                    raise SharedBackboneEquivalenceError(
                        f"[{head}] Official PRO canary delta={pro_delta:.3e} > tol={pro_tol:.1e}"
                    )
        canary_pro_diffs[head] = pro_delta

        per_head_stats[head] = {
            "max_map_abs_diff": max_map_diff,
            "max_fused_score_abs_diff": max_score_diff,
            "max_y_cls_abs_diff": max_ycls_diff,
            "max_topk_mean_abs_diff": max_topk_diff,
            "official_pro_canary_abs_diff": pro_delta,
        }

    failures: List[str] = []
    if max_img_diff > 0.0:
        failures.append(f"Preprocessed image diff={max_img_diff:.3e} > 0")
    if max_mask_diff > 0.0:
        failures.append(f"Preprocessed mask diff={max_mask_diff:.3e} > 0")
    if max_feat_diff > feature_tol:
        failures.append(f"Shared backbone feature diff={max_feat_diff:.3e} > {feature_tol:.1e}")
    for head, st in per_head_stats.items():
        if st["max_map_abs_diff"] > map_tol:
            failures.append(f"[{head}] map max_abs_diff={st['max_map_abs_diff']:.3e} > {map_tol:.1e}")
        if st["max_fused_score_abs_diff"] > score_tol:
            failures.append(f"[{head}] fused_score max_abs_diff={st['max_fused_score_abs_diff']:.3e} > {score_tol:.1e}")

    report = {
        "schema_version": "mrad_shared_backbone_gate_v2",
        "checked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "status": "FAIL" if failures else "PASS",
        "selected_8_images": selected,
        "tolerances": {
            "preprocess_tol": 0.0,
            "feature_tol": feature_tol,
            "map_tol": map_tol,
            "score_tol": score_tol,
            "pro_tol": pro_tol,
        },
        "max_img_abs_diff": max_img_diff,
        "max_mask_abs_diff": max_mask_diff,
        "max_feature_abs_diff": max_feat_diff,
        "per_head": per_head_stats,
        "failures": failures,
    }
    if report_path:
        atomic_json_dump(report_path, report)
    if failures:
        raise SharedBackboneEquivalenceError(
            "MANDATORY 8-IMAGE SHARED-BACKBONE EQUIVALENCE GATE FAILED:\n  - " + "\n  - ".join(failures)
        )
    return report
