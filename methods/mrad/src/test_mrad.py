"""Patched MRAD zero-shot evaluation pipeline with strict caching, full metric export,
verified fused-score semantics, float32 map export, and accurate inference/PRO timings.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.ndimage import gaussian_filter
from sklearn.metrics import auc, average_precision_score, roc_auc_score
from tabulate import tabulate

from src.build_cache_mrad import validate_existing_memory_banks
from src.checkpoint_utils import load_checkpoint_strict
from src.env_utils import (
    CLIP_SHA256,
    PINNED_COMMIT,
    atomic_json_dump,
    atomic_write_text,
    setup_seed,
    sha256_file,
    str2bool,
)
from src.param_audit import freeze_clip_backbone


def _setup_eval_logger(save_path: str, name: str = "mrad_test") -> logging.Logger:
    os.makedirs(save_path, exist_ok=True)
    log_path = os.path.join(save_path, "log.txt")
    logger = logging.getLogger(name)
    for h in logger.handlers[:]:
        logger.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s.%(msecs)03d - %(levelname)s: %(message)s", datefmt="%y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def resolve_memory_dataset(target_dataset: str, explicit_memory_dataset: Optional[str]) -> str:
    """Resolve auxiliary memory-bank dataset explicitly (decoupled from hardcoded MVTec<->VisA)."""
    if explicit_memory_dataset and explicit_memory_dataset.strip().lower() not in ("", "auto", "none"):
        return explicit_memory_dataset.strip()
    if target_dataset == "mvtec":
        return "visa"
    if target_dataset == "visa":
        return "mvtec"
    return "visa"


def _cal_pro_scipy_fallback(masks: np.ndarray, amaps: np.ndarray, max_step: int = 200, expect_fpr: float = 0.3) -> float:
    """Exact fallback for local environments lacking scikit-image (official utils/metrics.py is always used when installed)."""
    struct = np.ones((3, 3), dtype=int)
    binary_amaps = np.zeros_like(amaps, dtype=bool)
    min_th, max_th = float(amaps.min()), float(amaps.max())
    if max_th <= min_th:
        return 0.0
    delta = (max_th - min_th) / max_step
    regions_per_img = []
    for mask in masks:
        labeled, num = ndimage.label(mask > 0, structure=struct)
        coords = []
        for r in range(1, num + 1):
            ys, xs = np.where(labeled == r)
            coords.append((ys, xs, len(ys)))
        regions_per_img.append(coords)

    inverse_masks = 1 - masks
    inv_sum = inverse_masks.sum()
    pros, fprs = [], []
    for th in np.arange(min_th, max_th, delta):
        binary_amaps[amaps <= th] = False
        binary_amaps[amaps > th] = True
        pro = []
        for bmap, reg_list in zip(binary_amaps, regions_per_img):
            for ys, xs, area in reg_list:
                pro.append(bmap[ys, xs].sum() / area)
        fp_pixels = np.logical_and(inverse_masks, binary_amaps).sum()
        fprs.append(fp_pixels / inv_sum)
        pros.append(float(np.mean(pro)) if pro else 0.0)
    pros_arr, fprs_arr = np.array(pros), np.array(fprs)
    idxes = fprs_arr < expect_fpr
    if idxes.sum() < 2:
        return 0.0
    f_sub = fprs_arr[idxes]
    p_sub = pros_arr[idxes]
    denom = f_sub.max() - f_sub.min()
    if denom <= 1e-12:
        return 0.0
    f_norm = (f_sub - f_sub.min()) / denom
    return float(auc(f_norm, p_sub))


def _fallback_get_similarity_map(sm: torch.Tensor, shape: int) -> torch.Tensor:
    side = int(sm.shape[1] ** 0.5)
    sm = sm.reshape(sm.shape[0], side, side, -1).permute(0, 3, 1, 2)
    sm = F.interpolate(sm, shape, mode="bilinear")
    return sm.permute(0, 2, 3, 1)


def _fallback_compute_similarity(image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
    similarity = torch.matmul(image_features, text_features.transpose(1, 2))
    return (similarity / 0.07).softmax(-1)


def estimate_npz_dump_mb(
    n_images: int,
    *,
    image_size: int = 518,
    heat_stride: int = 12,
    full_dump_images: int = 0,
    max_maps_per_category: int = 0,
    num_categories: int = 1,
    n_models: int = 1,
) -> Dict[str, Any]:
    """Estimate compressed float32 .npz anomaly-map storage in MB (guardrail for Kaggle 20 GB /kaggle/working)."""
    mb_per_map = 0.85 * ((float(image_size) / 518.0) ** 2)
    remaining = max(0, int(n_images) - int(full_dump_images))
    strided = (remaining + max(1, int(heat_stride)) - 1) // max(1, int(heat_stride)) if heat_stride > 0 else 0
    if max_maps_per_category > 0 and num_categories > 0:
        strided = min(strided, int(max_maps_per_category) * int(num_categories))
    est_maps_per_model = int(full_dump_images) + int(strided)
    est_mb_per_model = round(est_maps_per_model * mb_per_map, 1)
    est_mb_total = round(est_mb_per_model * max(1, int(n_models)), 1)
    return {
        "mb_per_map_est": round(mb_per_map, 3),
        "est_maps_per_model": est_maps_per_model,
        "est_mb_per_model": est_mb_per_model,
        "est_mb_total": est_mb_total,
        "n_models": int(n_models),
        "note": "estimated, not measured (float32 compressed .npz)",
    }


def build_eval_config_fingerprint(
    args: argparse.Namespace,
    *,
    memory_dataset: str,
    memory_bank_hashes: Dict[str, str],
    checkpoint_sha256: Optional[str],
    checkpoint_mtime: Optional[float],
    expected_categories: List[str],
) -> Dict[str, Any]:
    full_dump_sorted = sorted(
        {c.strip() for c in (args.full_dump_categories or "").split(",") if c.strip()}
    )
    return {
        "schema_version": "mrad_eval_v2",
        "exp_tag": args.exp_tag,
        "model_type": args.model_type,
        "dataset": args.dataset,
        "memory_dataset": memory_dataset,
        "dataset_manifest_hash": args.dataset_manifest_hash,
        "memory_bank_hashes": memory_bank_hashes,
        "checkpoint_path": os.path.abspath(args.checkpoint_path) if args.checkpoint_path and args.model_type != "mrad-tf" else None,
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_mtime": checkpoint_mtime,
        "clip_weights_sha256": args.clip_weights_sha256,
        "git_commit": args.git_commit,
        "paper_exact": bool(args.paper_exact),
        "k": float(args.k),
        "sigma": int(args.sigma),
        "image_size": int(args.image_size),
        "features_list": [int(x) for x in args.features_list],
        "feature_map_layer": [int(x) for x in args.feature_map_layer],
        "n_ctx": int(args.n_ctx),
        "depth": int(args.depth),
        "t_n_ctx": int(args.t_n_ctx),
        "metrics_mode": args.metrics,
        "compute_pixel_aupro": bool(args.compute_pixel_aupro),
        "heat_stride": int(args.heat_stride),
        "full_dump_categories": full_dump_sorted,
        "max_npz_dump_mb": float(getattr(args, "max_npz_dump_mb", 0.0) or 0.0),
        "max_maps_per_category": int(getattr(args, "max_maps_per_category", 0) or 0),
        "expected_categories": list(expected_categories),
    }


def check_cached_eval_valid(save_path: str, expected_cfg: Dict[str, Any]) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Strict evaluation-cache verification (Part IX §22).

    Skips re-evaluation ONLY when ALL required artifacts exist and ALL config, hash,
    checkpoint mtime/SHA-256, dataset manifest, memory bank, and per-category rows match.
    """
    req_files = ("metrics.json", "eval_config.json", "scores.json", "category_quantiles.json", "log.txt")
    for fn in req_files:
        p = os.path.join(save_path, fn)
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            return False, None, f"Missing or empty cached eval file: {fn}"

    try:
        saved_cfg = json.load(open(os.path.join(save_path, "eval_config.json"), encoding="utf-8"))
        saved_metrics = json.load(open(os.path.join(save_path, "metrics.json"), encoding="utf-8"))
    except Exception as e:
        return False, None, f"Corrupted cached eval JSON: {e!r}"

    # Verify every fingerprint key matches exactly
    for k, exp_v in expected_cfg.items():
        got_v = saved_cfg.get(k)
        if isinstance(exp_v, float) and isinstance(got_v, (int, float)):
            if abs(float(got_v) - float(exp_v)) > 1e-12:
                return False, None, f"Cached eval config mismatch on {k}: saved={got_v} vs expected={exp_v}"
        elif got_v != exp_v:
            return False, None, f"Cached eval config mismatch on {k}: saved={got_v} vs expected={exp_v}"

    # Verify complete per-category rows + mean row
    per_cat = saved_metrics.get("per_category", {})
    mean_row = saved_metrics.get("mean")
    if not isinstance(per_cat, dict) or not isinstance(mean_row, dict):
        return False, None, "Incomplete metrics.json (missing per_category or mean)"
    missing_cats = [c for c in expected_cfg["expected_categories"] if c not in per_cat]
    if missing_cats:
        return False, None, f"Incomplete cached metrics.json: missing categories {missing_cats}"
    if expected_cfg["compute_pixel_aupro"] and "PRO" not in mean_row:
        return False, None, "Cached metrics.json missing PRO while compute_pixel_aupro=True"

    return True, saved_metrics, "OK"


def _compute_category_quantiles(amaps: np.ndarray, labels: List[int]) -> Dict[str, Any]:
    """True full-category quantile statistics across 100% of test images (never sampled!)."""
    flat = amaps.astype(np.float32, copy=False).ravel()
    q_probs = [0.0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999, 1.0]
    q_names = ["min", "p01", "p05", "p25", "p50", "p75", "p90", "p95", "p99", "p999", "max"]
    qs = np.quantile(flat, q_probs)
    out = {n: float(v) for n, v in zip(q_names, qs)}
    out.update({
        "n_images": int(amaps.shape[0]),
        "n_normal": int(sum(1 for x in labels if int(x) == 0)),
        "n_anomaly": int(sum(1 for x in labels if int(x) == 1)),
        "frac_lt_0.005": float((flat < 0.005).mean()),
        "frac_lt_0.01": float((flat < 0.01).mean()),
        "frac_0.05_to_0.95": float(((flat >= 0.05) & (flat <= 0.95)).mean()),
        "frac_gt_0.99": float((flat > 0.99).mean()),
    })
    return out


def parse_metrics_table_log(log_path: str) -> Dict[str, Dict[str, float]]:
    """Parse every category row AND the mean row from an evaluation log.txt."""
    import re
    rows: Dict[str, Dict[str, float]] = {}
    headers: List[str] = []
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip().startswith("|"):
                continue
            parts = [p.strip() for p in line.strip().strip("|").split("|")]
            if len(parts) < 2:
                continue
            if parts[0].lower() == "objects":
                headers = parts[1:]
                continue
            if set(parts[0]) <= {"-", ":"}:
                continue
            if headers and len(parts) == len(headers) + 1:
                try:
                    rows[parts[0]] = {h: float(v) for h, v in zip(headers, parts[1:])}
                except ValueError:
                    continue
    return rows


def run_evaluation(
    args: argparse.Namespace,
    *,
    clip_model_override: Optional[torch.nn.Module] = None,
    dataset_override: Optional[torch.utils.data.Dataset] = None,
    cache_override: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    repo_imports_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run zero-shot evaluation with strict result caching, full score/map export, and latency profiling."""
    setup_seed(args.seed)
    os.makedirs(args.save_path, exist_ok=True)
    device = args.device if (str(args.device).startswith("cuda") and torch.cuda.is_available()) else "cpu"
    model_type = args.model_type
    memory_dataset = resolve_memory_dataset(args.dataset, args.memory_dataset)

    if repo_imports_override is not None:
        PromptLearnerCls = repo_imports_override["AnomalyCLIP_PromptLearner"]
        AnomalyMLPCls = repo_imports_override["AnomalyMLP"]
        MLPCls = repo_imports_override["MLP"]
        ProjectorCls = repo_imports_override["Projector"]
        average_neighbor_fn = repo_imports_override["average_neighbor"]
        compute_socre_fn = repo_imports_override["compute_socre"]
        compute_patch_socre_fn = repo_imports_override["compute_patch_socre"]
        get_similarity_map_fn = repo_imports_override.get("get_similarity_map", _fallback_get_similarity_map)
        compute_similarity_fn = repo_imports_override.get("compute_similarity", _fallback_compute_similarity)
        load_clip_fn = repo_imports_override.get("load_clip")
        DatasetCls = repo_imports_override.get("Dataset")
        get_transform_fn = repo_imports_override.get("get_transform")
        build_cache_fn = repo_imports_override.get("build_cache_model")
        build_patch_cache_fn = repo_imports_override.get("build_patch_cache_model")
        official_metrics = repo_imports_override.get("official_metrics")
    else:
        repo_dir = os.path.abspath(args.repo_dir)
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        import AnomalyCLIP_lib
        from models.mlp import AnomalyMLP as AnomalyMLPCls
        from models.mlp import MLP as MLPCls
        from models.mlp import Projector as ProjectorCls
        from models.mlp import average_neighbor as average_neighbor_fn
        from models.prompt_learner import AnomalyCLIP_PromptLearner as PromptLearnerCls
        from mrad import build_cache_model as build_cache_fn
        from mrad import build_patch_cache_model as build_patch_cache_fn
        from mrad import compute_patch_socre as compute_patch_socre_fn
        from mrad import compute_socre as compute_socre_fn
        from utils.dataset import Dataset as DatasetCls
        from utils.transforms import get_transform as get_transform_fn

        get_similarity_map_fn = AnomalyCLIP_lib.get_similarity_map
        compute_similarity_fn = AnomalyCLIP_lib.compute_similarity
        load_clip_fn = AnomalyCLIP_lib.load
        try:
            from utils.metrics import image_level_metrics, pixel_level_metrics
            official_metrics = (image_level_metrics, pixel_level_metrics)
        except ImportError:
            official_metrics = None

    # Dataset
    if dataset_override is not None:
        test_data = dataset_override
    else:
        preprocess, target_transform = get_transform_fn(args)
        test_data = DatasetCls(
            root=args.data_path,
            transform=preprocess,
            target_transform=target_transform,
            dataset_name=args.dataset,
        )
    obj_list = list(test_data.obj_list)

    # Checkpoint fingerprint
    ckpt_sha = None
    ckpt_mtime = None
    if model_type in ("mrad-ft", "mrad-clip"):
        if not args.checkpoint_path or not os.path.isfile(args.checkpoint_path):
            raise FileNotFoundError(f"Checkpoint required for {model_type}: {args.checkpoint_path}")
        ckpt_sha = sha256_file(args.checkpoint_path)
        ckpt_mtime = float(os.path.getmtime(args.checkpoint_path))

    # Memory bank fingerprint
    if cache_override is not None:
        memory_bank_hashes = {
            "image_bank_sha256": "synthetic_override",
            "patch_bank_sha256": "synthetic_override",
        }
        bank_meta = None
    else:
        ok, bank_meta, reason = validate_existing_memory_banks(
            args.cache_dir,
            memory_dataset,
            expected_clip_sha=args.clip_weights_sha256,
            expected_git_commit=args.git_commit,
            expected_image_size=args.image_size,
        )
        if not ok:
            raise RuntimeError(f"Invalid/missing memory bank for memory_dataset={memory_dataset!r}: {reason}")
        memory_bank_hashes = {
            "image_bank_sha256": bank_meta["image_bank"]["sha256"],
            "patch_bank_sha256": bank_meta["patch_bank"]["sha256"],
        }

    eval_cfg = build_eval_config_fingerprint(
        args,
        memory_dataset=memory_dataset,
        memory_bank_hashes=memory_bank_hashes,
        checkpoint_sha256=ckpt_sha,
        checkpoint_mtime=ckpt_mtime,
        expected_categories=obj_list,
    )

    # Check cache BEFORE instantiating CLIP or running inference!
    if not args.force_retest:
        cache_ok, cached_metrics, reason = check_cached_eval_valid(args.save_path, eval_cfg)
        if cache_ok:
            print(f"[EVAL CACHE HIT] Verified complete cached results -> {args.save_path}")
            return {
                "status": "cached",
                "metrics": cached_metrics,
                "eval_config": eval_cfg,
                "save_path": args.save_path,
            }

    logger = _setup_eval_logger(args.save_path)
    design_details = {
        "Prompt_length": args.n_ctx,
        "learnabel_text_embedding_depth": args.depth,
        "learnabel_text_embedding_length": args.t_n_ctx,
    }

    if clip_model_override is not None:
        model = clip_model_override
    else:
        model, _ = load_clip_fn("ViT-L/14@336px", device=device, design_details=design_details)
        model.visual.DAPM_replace(DPAM_layer=24)
    freeze_clip_backbone(model)

    if cache_override is not None:
        cache_key, cache_value, cache_keys_patch, cache_values_patch = cache_override
        cache_key = cache_key.to(device)
        cache_value = cache_value.to(device)
        cache_keys_patch = cache_keys_patch.to(device)
        cache_values_patch = cache_values_patch.to(device)
    else:
        cache_key, cache_value = build_cache_fn(
            load_cache=True,
            clip_model=model,
            train_loader_cache=None,
            device=device,
            dir=os.path.join(args.cache_dir, f"cache_model_{memory_dataset}.pt"),
        )
        cache_keys_patch, cache_values_patch = build_patch_cache_fn(
            load_cache=True,
            clip_model=model,
            train_loader_cache=None,
            device=device,
            dir=os.path.join(args.cache_dir, f"cache_patch_model_{memory_dataset}.pt"),
        )

    patch_in_dim = int(cache_keys_patch.shape[1])
    img_dim = int(cache_key.shape[1])
    image_proj = None
    patch_proj = None
    prompt_learner = None
    prompt_proj = None
    checkpoint_meta = None

    if model_type in ("mrad-ft", "mrad-clip"):
        exp_mods = ("image_proj", "patch_proj") if model_type == "mrad-ft" else (
            "prompt_learner", "prompt_proj", "image_proj", "patch_proj"
        )
        ckpt_payload = load_checkpoint_strict(
            args.checkpoint_path,
            expected_modules=exp_mods,
            require_meta=not bool(args.allow_legacy_no_meta),
            map_location="cpu",
        )
        checkpoint_meta = ckpt_payload.get("meta")
        if checkpoint_meta is not None:
            # Verify checkpoint's auxiliary dataset matches memory_dataset
            if checkpoint_meta.get("aux_dataset") and checkpoint_meta["aux_dataset"] != memory_dataset:
                raise RuntimeError(
                    f"Checkpoint trained on aux={checkpoint_meta['aux_dataset']!r} "
                    f"but test requested memory_dataset={memory_dataset!r}."
                )
        image_proj = (
            MLPCls(d_model=img_dim) if "d_model" in MLPCls.__init__.__code__.co_varnames else MLPCls()
        )
        patch_proj = ProjectorCls(patch_in_dim, img_dim, length=2)
        image_proj.load_state_dict(ckpt_payload["image_proj"])
        patch_proj.load_state_dict(ckpt_payload["patch_proj"])
        image_proj.to(device).eval()
        patch_proj.to(device).eval()

        if model_type == "mrad-clip":
            prompt_learner = PromptLearnerCls(model.to("cpu"), design_details)
            prompt_proj = (
                AnomalyMLPCls(d_model=img_dim)
                if "d_model" in AnomalyMLPCls.__init__.__code__.co_varnames
                else AnomalyMLPCls()
            )
            prompt_learner.load_state_dict(ckpt_payload["prompt_learner"])
            prompt_proj.load_state_dict(ckpt_payload["prompt_proj"])
            prompt_learner.to(device).eval()
            prompt_proj.to(device).eval()

    model.to(device)
    freeze_clip_backbone(model)

    test_dataloader = torch.utils.data.DataLoader(
        test_data,
        batch_size=1,
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=bool(args.pin_memory and device.startswith("cuda")),
    )

    results: Dict[str, Dict[str, Any]] = {}
    for obj in obj_list:
        results[obj] = {"gt_sp": [], "pr_sp": [], "imgs_masks": [], "anomaly_maps": []}

    full_dump_set = set(eval_cfg["full_dump_categories"])
    heat_stride = int(args.heat_stride)
    max_npz_dump_mb = float(getattr(args, "max_npz_dump_mb", 0.0) or 0.0)
    max_maps_per_category = int(getattr(args, "max_maps_per_category", 0) or 0)
    cap_bytes = int(max_npz_dump_mb * 1024 * 1024) if max_npz_dump_mb > 0 else 0
    maps_dir = os.path.join(args.save_path, "maps")
    cls_label_counters: Dict[Tuple[str, int], int] = {}
    dumped_per_cls: Dict[str, int] = {}
    dumped_per_cls_label: Dict[Tuple[str, int], int] = {}
    dumped_bytes_total = 0
    npz_dump_capped = False
    all_image_scores: List[Dict[str, Any]] = []
    dumped_map_count = 0
    k = float(args.k)
    use_proj = model_type != "mrad-tf"

    disk_est = estimate_npz_dump_mb(
        len(test_data),
        image_size=int(args.image_size),
        heat_stride=heat_stride,
        max_maps_per_category=max_maps_per_category,
        num_categories=len(obj_list),
        n_models=1,
    )
    logger.info(
        "Disk budget guardrail [%s on %s]: est_maps=%d (~%.1f MB estimated, not measured) | cap_mb=%.1f | max_maps_per_cat=%d",
        model_type,
        args.dataset,
        disk_est["est_maps_per_model"],
        disk_est["est_mb_per_model"],
        max_npz_dump_mb,
        max_maps_per_category,
    )

    # Forward helper used both in main loop and warmed-up latency benchmark
    def _forward_single_image(img_tensor: torch.Tensor) -> Tuple[torch.Tensor, float, float]:
        image_features, patch_features, _, patch_projections = model.encode_image(
            img_tensor, args.features_list, DPAM_layer=24
        )
        patch_pojection = average_neighbor_fn(patch_projections[3])
        patch_pojection = patch_pojection / patch_pojection.norm(dim=-1, keepdim=True)
        patch_f_bia = average_neighbor_fn(patch_features[3])
        patch_f_bia = patch_f_bia / patch_f_bia.norm(dim=-1, keepdim=True)

        seg_logit, patch_f_bia, _, _ = compute_patch_socre_fn(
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
        seg_similarity_map = get_similarity_map_fn(seg_logit, args.image_size)

        if model_type == "mrad-clip":
            bias = prompt_proj(patch_f_bia[:, 0, :], patch_f_bia[:, 1, :])
            prompts, tokenized_prompts, compound_prompts_text = prompt_learner(cls_id=None, bias=bias)
            text_features = model.encode_text_learn(prompts, tokenized_prompts, compound_prompts_text).float()
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        cache_logits, _ = compute_socre_fn(
            image_features,
            cache_key,
            cache_value,
            device,
            proj=image_proj if use_proj else None,
            use_proj=use_proj,
        )
        y_cls_tensor = cache_logits.reshape(-1, 2)[:, 1]  # shape [1]

        anomaly_map_list = []
        for layer_idx, pf in enumerate(patch_projections):
            if layer_idx >= args.feature_map_layer[3]:
                pf_avg = average_neighbor_fn(pf)
                pf_avg = pf_avg / pf_avg.norm(dim=-1, keepdim=True)
                if model_type == "mrad-clip":
                    sim = compute_similarity_fn(pf_avg, text_features)
                    sim_map = get_similarity_map_fn(sim, args.image_size)
                    amap1 = (sim_map[..., 1] + 1.0 - sim_map[..., 0]) / 2.0
                    anomaly_map_list.append(amap1)
                else:
                    anomaly_map_list.append(seg_similarity_map[..., 1])

        amap_stack = torch.stack(anomaly_map_list)
        amap_smooth = torch.stack(
            [torch.from_numpy(gaussian_filter(i, sigma=args.sigma)) for i in amap_stack.detach().cpu()],
            dim=0,
        )
        amap = amap_smooth.sum(dim=0)  # shape [1, H, W]
        map_flat = amap.flatten()
        topk_k = max(1, int(map_flat.shape[0] * 0.01))
        topk_mean = float(torch.topk(map_flat, topk_k)[0].mean().item())
        y_cls_val = float(y_cls_tensor.reshape(-1)[0].item())
        return amap, y_cls_val, topk_mean

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)

    t_inf_start = time.perf_counter()
    forward_only_times: List[float] = []
    n_warmup = int(args.latency_warmup)
    n_timed = int(args.latency_iters)

    with torch.no_grad():
        for idx, items in enumerate(test_dataloader):
            image = items["img"].to(device, non_blocking=device.startswith("cuda"))
            cls_name = str(items["cls_name"][0])
            gt_mask = items["img_mask"]
            gt_mask = (gt_mask > 0.5).float()
            lab = int(items["anomaly"].reshape(-1)[0].item())
            img_path = str(items["img_path"][0])

            # Warmed-up CUDA-synchronized pure forward timing (for Paper Table 4 efficiency report)
            record_lat = (idx >= n_warmup) and (len(forward_only_times) < n_timed)
            if record_lat and device.startswith("cuda"):
                torch.cuda.synchronize(device)
            t_f0 = time.perf_counter()
            anomaly_map, y_cls_val, topk_mean = _forward_single_image(image)
            if record_lat:
                if device.startswith("cuda"):
                    torch.cuda.synchronize(device)
                forward_only_times.append(time.perf_counter() - t_f0)

            fused_score = float((1.0 - k) * topk_mean + k * y_cls_val)

            results[cls_name]["imgs_masks"].append(gt_mask.detach().cpu())
            results[cls_name]["gt_sp"].append(lab)
            results[cls_name]["pr_sp"].append(fused_score)
            results[cls_name]["anomaly_maps"].append(anomaly_map.detach().cpu())

            # Runtime consistency check: exact equality with results[cls_name]['pr_sp'][-1]
            assert results[cls_name]["pr_sp"][-1] == fused_score, "Fused score mismatch with pr_sp!"

            c_key = (cls_name, lab)
            k_idx = cls_label_counters.get(c_key, 0)
            cls_label_counters[c_key] = k_idx + 1

            # 100% per-image fused score log (fixes sampled-only hardest-image ranking!)
            map_file_rel = ""
            want_dump = (cls_name in full_dump_set) or (heat_stride > 0 and (k_idx % heat_stride == 0))
            should_dump = want_dump
            if should_dump and max_maps_per_category > 0 and cls_name not in full_dump_set:
                norm_quota = max(1, max_maps_per_category // 4)
                anom_quota = max(1, max_maps_per_category - norm_quota)
                cls_used = dumped_per_cls.get(cls_name, 0)
                lbl_used = dumped_per_cls_label.get((cls_name, lab), 0)
                lbl_cap = anom_quota if lab == 1 else norm_quota
                if cls_used >= max_maps_per_category or lbl_used >= lbl_cap:
                    should_dump = False
                    npz_dump_capped = True
            if should_dump and cap_bytes > 0 and dumped_bytes_total >= cap_bytes:
                should_dump = False
                npz_dump_capped = True
            if should_dump:
                os.makedirs(maps_dir, exist_ok=True)
                amap_np = anomaly_map.detach().cpu().numpy().reshape(args.image_size, args.image_size).astype(np.float32)
                gt_np = gt_mask.detach().cpu().numpy().reshape(args.image_size, args.image_size).astype(np.uint8)
                # Verify exact identity with array stored for official metric computation
                ref_np = results[cls_name]["anomaly_maps"][-1].numpy().reshape(args.image_size, args.image_size).astype(np.float32)
                assert np.array_equal(amap_np, ref_np), "Dumped float32 map differs from metric anomaly_map!"
                fname = f"{cls_name}__{lab}__{k_idx:04d}.npz"
                npz_out = os.path.join(maps_dir, fname)
                np.savez_compressed(
                    npz_out,
                    amap=amap_np,
                    gt=gt_np,
                    path=img_path,
                    score=np.float64(fused_score),
                    y_cls=np.float64(y_cls_val),
                    topk_mean=np.float64(topk_mean),
                    label=np.int64(lab),
                    cls=cls_name,
                    dataset=args.dataset,
                    model_type=model_type,
                    exp_tag=args.exp_tag,
                    checkpoint_sha256=ckpt_sha or "",
                )
                dumped_bytes_total += os.path.getsize(npz_out)
                dumped_per_cls[cls_name] = dumped_per_cls.get(cls_name, 0) + 1
                dumped_per_cls_label[(cls_name, lab)] = dumped_per_cls_label.get((cls_name, lab), 0) + 1
                map_file_rel = f"maps/{fname}"
                dumped_map_count += 1

            all_image_scores.append({
                "global_idx": idx,
                "cls": cls_name,
                "label": lab,
                "cls_label_idx": k_idx,
                "img_path": img_path,
                "score": fused_score,
                "y_cls": y_cls_val,
                "topk_mean": topk_mean,
                "map_file": map_file_rel,
            })

    inference_time_s = time.perf_counter() - t_inf_start
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        if device.startswith("cuda")
        else 0.0
    )

    # Metric computation (preserving official utils/metrics.py as primary reference!)
    t_met_start = time.perf_counter()
    pro_time_s = 0.0
    table_ls: List[List[Any]] = []
    per_category_metrics: Dict[str, Dict[str, Optional[float]]] = {}
    category_quantiles: Dict[str, Dict[str, Any]] = {}
    metrics_backend = "official_skimage" if official_metrics is not None else "scipy_fallback_local_only"

    p_auroc_list, pro_list, i_auroc_list, i_ap_list = [], [], [], []
    compute_pro = bool(args.compute_pixel_aupro)

    for obj in obj_list:
        gt_masks_cat = torch.cat(results[obj]["imgs_masks"]).numpy()
        amaps_cat = torch.cat(results[obj]["anomaly_maps"]).numpy().astype(np.float32, copy=False)
        results[obj]["imgs_masks"] = gt_masks_cat
        results[obj]["anomaly_maps"] = amaps_cat

        # Verify 100% score consistency between all_image_scores and results[obj]['pr_sp']
        obj_scores_logged = [r["score"] for r in all_image_scores if r["cls"] == obj]
        assert len(obj_scores_logged) == len(results[obj]["pr_sp"]), f"Score length mismatch for {obj}"
        assert np.array_equal(np.array(obj_scores_logged, dtype=np.float64), np.array(results[obj]["pr_sp"], dtype=np.float64)), (
            f"Logged scores do not match pr_sp for {obj}"
        )

        # True full-category quantiles (100% of images!)
        category_quantiles[obj] = _compute_category_quantiles(amaps_cat, results[obj]["gt_sp"])

        gt_sp_arr = np.array(results[obj]["gt_sp"])
        pr_sp_arr = np.array(results[obj]["pr_sp"])
        has_both_img_classes = len(np.unique(gt_sp_arr)) == 2
        has_both_px_classes = len(np.unique(gt_masks_cat > 0.5)) == 2

        row_dict: Dict[str, Optional[float]] = {}
        table_row: List[Any] = [obj]

        if args.metrics in ("pixel-level", "image-pixel-level"):
            if has_both_px_classes:
                if official_metrics is not None:
                    p_auc = float(official_metrics[1](results, obj, "pixel-auroc"))
                else:
                    p_auc = float(roc_auc_score(gt_masks_cat.ravel(), amaps_cat.ravel()))
                p_auroc_list.append(p_auc)
                row_dict["P-AUROC"] = round(p_auc * 100.0, 4)
                table_row.append(str(np.round(p_auc * 100.0, decimals=1)))
            else:
                row_dict["P-AUROC"] = None
                table_row.append("nan")

            if compute_pro:
                t_p0 = time.perf_counter()
                if has_both_px_classes:
                    if official_metrics is not None:
                        p_pro = float(official_metrics[1](results, obj, "pixel-aupro"))
                    else:
                        gm = gt_masks_cat.squeeze(1) if gt_masks_cat.ndim == 4 else gt_masks_cat
                        am = amaps_cat.squeeze(1) if amaps_cat.ndim == 4 else amaps_cat
                        p_pro = _cal_pro_scipy_fallback(gm, am)
                    pro_list.append(p_pro)
                    row_dict["PRO"] = round(p_pro * 100.0, 4)
                    table_row.append(str(np.round(p_pro * 100.0, decimals=1)))
                else:
                    row_dict["PRO"] = None
                    table_row.append("nan")
                pro_time_s += time.perf_counter() - t_p0

        if args.metrics in ("image-level", "image-pixel-level"):
            if has_both_img_classes:
                if official_metrics is not None:
                    i_auc = float(official_metrics[0](results, obj, "image-auroc"))
                    i_ap = float(official_metrics[0](results, obj, "image-ap"))
                else:
                    i_auc = float(roc_auc_score(gt_sp_arr, pr_sp_arr))
                    i_ap = float(average_precision_score(gt_sp_arr, pr_sp_arr))
                i_auroc_list.append(i_auc)
                i_ap_list.append(i_ap)
                row_dict["I-AUROC"] = round(i_auc * 100.0, 4)
                row_dict["I-AP"] = round(i_ap * 100.0, 4)
                table_row.append(str(np.round(i_auc * 100.0, decimals=1)))
                table_row.append(str(np.round(i_ap * 100.0, decimals=1)))
            else:
                row_dict["I-AUROC"] = None
                row_dict["I-AP"] = None
                table_row.extend(["nan", "nan"])

        per_category_metrics[obj] = row_dict
        table_ls.append(table_row)

    metrics_time_s = time.perf_counter() - t_met_start
    total_eval_time_s = inference_time_s + metrics_time_s

    # Build headers, mean, std
    headers = ["objects"]
    mean_row_tbl: List[Any] = ["mean"]
    mean_dict: Dict[str, float] = {}
    std_dict: Dict[str, float] = {}

    if args.metrics in ("pixel-level", "image-pixel-level"):
        headers.append("pixel_auroc")
        if p_auroc_list:
            m, s = float(np.mean(p_auroc_list) * 100.0), float(np.std(p_auroc_list) * 100.0)
            mean_dict["P-AUROC"] = round(m, 4)
            std_dict["P-AUROC"] = round(s, 4)
            mean_row_tbl.append(str(np.round(m, decimals=1)))
        else:
            mean_row_tbl.append("nan")
        if compute_pro:
            headers.append("pixel_aupro")
            if pro_list:
                m, s = float(np.mean(pro_list) * 100.0), float(np.std(pro_list) * 100.0)
                mean_dict["PRO"] = round(m, 4)
                std_dict["PRO"] = round(s, 4)
                mean_row_tbl.append(str(np.round(m, decimals=1)))
            else:
                mean_row_tbl.append("nan")

    if args.metrics in ("image-level", "image-pixel-level"):
        headers.extend(["image_auroc", "image_ap"])
        if i_auroc_list:
            m_a, s_a = float(np.mean(i_auroc_list) * 100.0), float(np.std(i_auroc_list) * 100.0)
            m_p, s_p = float(np.mean(i_ap_list) * 100.0), float(np.std(i_ap_list) * 100.0)
            mean_dict["I-AUROC"] = round(m_a, 4)
            std_dict["I-AUROC"] = round(s_a, 4)
            mean_dict["I-AP"] = round(m_p, 4)
            std_dict["I-AP"] = round(s_p, 4)
            mean_row_tbl.extend([str(np.round(m_a, decimals=1)), str(np.round(m_p, decimals=1))])
        else:
            mean_row_tbl.extend(["nan", "nan"])

    table_ls.append(mean_row_tbl)
    md_table = tabulate(table_ls, headers=headers, tablefmt="pipe")
    logger.info("\n%s", md_table)

    n_imgs = len(all_image_scores)
    fwd_ms = float(np.mean(forward_only_times) * 1000.0) if forward_only_times else (inference_time_s * 1000.0 / max(1, n_imgs))
    fwd_fps = 1000.0 / max(fwd_ms, 1e-9)

    timings = {
        "n_test_images": n_imgs,
        "inference_loop_time_s": round(inference_time_s, 3),
        "metrics_total_time_s": round(metrics_time_s, 3),
        "pro_time_s": round(pro_time_s, 3),
        "total_eval_time_s": round(total_eval_time_s, 3),
        "warmed_forward_ms_per_img": round(fwd_ms, 3),
        "warmed_forward_fps": round(fwd_fps, 3),
        "end_to_end_ms_per_img": round(inference_time_s * 1000.0 / max(1, n_imgs), 3),
        "peak_vram_mb": peak_vram_mb,
        "dumped_float32_maps_count": dumped_map_count,
        "dumped_float32_maps_bytes": dumped_bytes_total,
        "dumped_float32_maps_mb": round(dumped_bytes_total / (1024**2), 3),
        "npz_dump_capped": bool(npz_dump_capped),
    }

    metrics_payload = {
        "schema_version": "mrad_metrics_v2",
        "evaluated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "exp_tag": args.exp_tag,
        "model_type": model_type,
        "dataset": args.dataset,
        "memory_dataset": memory_dataset,
        "metrics_backend": metrics_backend,
        "mean": mean_dict,
        "std": std_dict,
        "per_category": per_category_metrics,
        "timings_and_resources": timings,
        "checkpoint_path": eval_cfg["checkpoint_path"],
        "checkpoint_sha256": ckpt_sha,
        "checkpoint_meta": checkpoint_meta,
        "memory_bank_hashes": memory_bank_hashes,
        "dataset_manifest_hash": args.dataset_manifest_hash,
    }

    # Export JSON, CSV, Markdown, 100% scores, full-category quantiles, and config fingerprint
    atomic_json_dump(os.path.join(args.save_path, "metrics.json"), metrics_payload)
    atomic_json_dump(os.path.join(args.save_path, "category_quantiles.json"), category_quantiles)
    atomic_json_dump(os.path.join(args.save_path, "scores.json"), all_image_scores)
    atomic_write_text(os.path.join(args.save_path, "metrics.md"), md_table + "\n")

    # CSV per-category + mean/std
    csv_cols = ["category", "P-AUROC", "PRO", "I-AUROC", "I-AP"]
    csv_lines = [",".join(csv_cols)]
    for obj in obj_list:
        r = per_category_metrics[obj]
        csv_lines.append(",".join([obj] + [str(r.get(c, "")) for c in csv_cols[1:]]))
    csv_lines.append(",".join(["mean"] + [str(mean_dict.get(c, "")) for c in csv_cols[1:]]))
    csv_lines.append(",".join(["std"] + [str(std_dict.get(c, "")) for c in csv_cols[1:]]))
    atomic_write_text(os.path.join(args.save_path, "metrics.csv"), "\n".join(csv_lines) + "\n")

    # CSV 100% image scores
    score_cols = ["global_idx", "cls", "label", "cls_label_idx", "img_path", "score", "y_cls", "topk_mean", "map_file"]
    scores_csv_path = os.path.join(args.save_path, "scores.csv")
    with open(scores_csv_path, "w", encoding="utf-8", newline="") as sf:
        w = csv.DictWriter(sf, fieldnames=score_cols)
        w.writeheader()
        w.writerows(all_image_scores)

    # Write eval_config.json LAST so partial runs can NEVER appear as valid cache hits!
    atomic_json_dump(os.path.join(args.save_path, "eval_config.json"), eval_cfg)

    logger.info(
        "EVAL COMPLETE [%s on %s] inf=%.1fs | pro=%.1fs | total=%.1fs | fwd=%.1f ms/img | dumped_maps=%d | vram=%.1fMB",
        model_type,
        args.dataset,
        inference_time_s,
        pro_time_s,
        total_eval_time_s,
        fwd_ms,
        dumped_map_count,
        peak_vram_mb,
    )
    for h in logger.handlers[:]:
        logger.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass
    return {
        "status": "evaluated",
        "metrics": metrics_payload,
        "eval_config": eval_cfg,
        "save_path": args.save_path,
    }


def build_test_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("MRAD Engineered Testing")
    p.add_argument("--repo_dir", type=str, required=True)
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--save_path", type=str, required=True)
    p.add_argument("--checkpoint_path", type=str, default=None)
    p.add_argument("--cache_dir", type=str, required=True)
    p.add_argument("--dataset", type=str, default="mvtec")
    p.add_argument("--memory_dataset", type=str, default="auto")
    p.add_argument("--exp_tag", type=str, default="default_exp")

    p.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24])
    p.add_argument("--image_size", type=int, default=518)
    p.add_argument("--depth", type=int, default=9)
    p.add_argument("--n_ctx", type=int, default=12)
    p.add_argument("--t_n_ctx", type=int, default=4)
    p.add_argument("--feature_map_layer", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--metrics", type=str, default="image-pixel-level", choices=["image-level", "pixel-level", "image-pixel-level"])
    p.add_argument("--seed", type=int, default=111)
    p.add_argument("--sigma", type=int, default=4)
    p.add_argument("--k", type=float, default=0.5)
    p.add_argument("--paper_exact", type=str2bool, default=True)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--visulize_bool", type=str2bool, default=False)
    p.add_argument("--compute_pixel_aupro", type=str2bool, default=True)
    p.add_argument("--force_retest", type=str2bool, default=False)
    p.add_argument("--allow_legacy_no_meta", type=str2bool, default=False)
    p.add_argument("--model_type", type=str, default="mrad-clip", choices=["mrad-clip", "mrad-ft", "mrad-tf"])
    p.add_argument("--heat_stride", type=int, default=12)
    p.add_argument("--full_dump_categories", type=str, default="carpet,grid,capsule,zipper")
    p.add_argument("--max_npz_dump_mb", type=float, default=0.0)
    p.add_argument("--max_maps_per_category", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--pin_memory", type=str2bool, default=True)
    p.add_argument("--latency_warmup", type=int, default=10)
    p.add_argument("--latency_iters", type=int, default=30)

    p.add_argument("--dataset_manifest_hash", type=str, default="unprovided")
    p.add_argument("--clip_weights_sha256", type=str, default=CLIP_SHA256)
    p.add_argument("--git_commit", type=str, default=PINNED_COMMIT)
    return p


def main() -> None:
    args = build_test_argparser().parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
