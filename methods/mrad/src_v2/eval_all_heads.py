"""Phase 1 Multi-Head Baseline Evaluation Engine (Shared Backbone + Bounded Async CPU PRO).

Key guarantees:
  - Baseline inference ONLY using existing verified checkpoints (ZERO Phase 1 retraining)
  - Small-to-large dataset batching with ready 'small' / 'medium' / 'large' / 'all_small_to_large' profiles
  - Atomic per-dataset completion manifests + clean resume
  - Session budget guard: stops cleanly before starting a dataset if elapsed + est > target session cap
  - Computes all 14 Team PDF metrics + Class 3 F2 diagnostics (full-set, zero strided .npz subsampling)
  - Exploratory F3 / F5 diagnostics gated strictly behind run_diagnostics=False default
  - Python 3.11-3.13 compatible syntax only
"""

from __future__ import annotations

import datetime
import gc
import json
import math
import os
import shutil
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src_v2.async_pro import BoundedAsyncCategoryEvaluator
from src_v2.datasets.adapters import get_adapter, get_batch_datasets, write_skipped_datasets_csv
from src_v2.datasets.base import NormalizedAnomalyDatasetV2
from src_v2.env_utils import CLIP_SHA256, PINNED_COMMIT, atomic_json_dump, sha256_file, torch_load_compat
from src_v2.shared_backbone_gate import (
    _fallback_compute_similarity,
    _fallback_get_similarity_map,
    encode_shared_backbone_features,
    forward_head_from_shared,
)
from src_v2.unified_metrics import (
    ALL_14_METRICS,
    IMAGE_METRICS,
    NA_IMAGE_ONLY,
    NA_PIXEL_ONLY,
    PIXEL_METRICS,
    aggregate_macro_metrics,
    compute_continuous_aupro,
    compute_image_metrics_dict,
    compute_pixel_pr_area_adeval,
    compute_f1_max_oracle,
)

# Newly Measured Phase 1 per-dataset wall times (seconds, shared 3-head inference + PRO, 518x518, bs=1)
NEWLY_MEASURED_PHASE1_WALL_S: Dict[str, Dict[str, Any]] = {
    "headct": {"wall_s": 135.334, "n_images": 200, "has_pixel_masks": False, "hardware_profile": "kaggle_t4"},
    "endo": {"wall_s": 496.680, "n_images": 200, "has_pixel_masks": True, "hardware_profile": "kaggle_t4"},
    "brainmri": {"wall_s": 176.085, "n_images": 253, "has_pixel_masks": False, "hardware_profile": "kaggle_t4"},
    "isic": {"wall_s": 1027.171, "n_images": 379, "has_pixel_masks": True, "hardware_profile": "kaggle_t4"},
    "cvc_colondb": {"wall_s": 973.276, "n_images": 380, "has_pixel_masks": True, "hardware_profile": "kaggle_t4"},
    "sdd": {"wall_s": 998.688, "n_images": 399, "has_pixel_masks": True, "hardware_profile": "kaggle_t4"},
    "mpdd": {"wall_s": 786.924, "n_images": 458, "has_pixel_masks": True, "hardware_profile": "kaggle_t4"},
    "cvc_clinicdb": {"wall_s": 2443.250, "n_images": 612, "has_pixel_masks": True, "hardware_profile": "kaggle_t4"},
    "tn3k": {"wall_s": 2724.379, "n_images": 614, "has_pixel_masks": True, "hardware_profile": "kaggle_t4"},
    "btad": {"wall_s": 2374.286, "n_images": 741, "has_pixel_masks": True, "hardware_profile": "kaggle_t4"},
    "kvasir": {"wall_s": 7968.918, "n_images": 1000, "has_pixel_masks": True, "hardware_profile": "colab_l4"},
    "ksdd2": {"wall_s": 3556.874, "n_images": 1004, "has_pixel_masks": True, "hardware_profile": "colab_l4"},
    "dtd_synthetic": {"wall_s": 3117.043, "n_images": 1304, "has_pixel_masks": True, "hardware_profile": "colab_l4"},
    "liver_ct": {"wall_s": 627.763, "n_images": 1493, "has_pixel_masks": False, "hardware_profile": "colab_l4"},
    "mvtec": {"wall_s": 4240.812, "n_images": 1725, "has_pixel_masks": True, "hardware_profile": "kaggle_t4"},
    "visa": {"wall_s": 5472.895, "n_images": 2162, "has_pixel_masks": True, "hardware_profile": "kaggle_t4"},
    "br35h": {"wall_s": 2219.767, "n_images": 3000, "has_pixel_masks": False, "hardware_profile": "kaggle_t4"},
    "dagm": {"wall_s": 20913.174, "n_images": 8050, "has_pixel_masks": True, "hardware_profile": "colab_l4"},
}

# Calibrated per-image latencies (seconds/img across 3 shared heads + thread async CPU PRO)
_PROJ_SEC_PER_IMG = {
    "kaggle_t4": {"pixel": 2.65, "image_only": 0.74},
    "colab_l4": {"pixel": 3.25, "image_only": 0.42},
    "colab_a100": {"pixel": 1.40, "image_only": 0.22},
    "cpu": {"pixel": 0.50, "image_only": 0.30},
}

LIGHTWEIGHT_RESULT_EXCLUDE_DIRS = frozenset({
    "work_data", "work_data_v2", "raw_data_v2", "_dryrun_fixtures", "__pycache__",
})


def _resolve_metric_file_path(comp_path: str, head: str, recorded_path: Optional[str]) -> Optional[str]:
    """Resolve head metric file portably across Kaggle/Colab/Windows using sibling basename fallback."""
    if recorded_path and os.path.isfile(recorded_path):
        return recorded_path
    base_dir = os.path.dirname(os.path.abspath(comp_path))
    if recorded_path:
        cand = os.path.join(base_dir, os.path.basename(recorded_path))
        if os.path.isfile(cand):
            return cand
    h_tag = str(head).replace("-", "_")
    cand2 = os.path.join(base_dir, f"metrics_14_{h_tag}.json")
    if os.path.isfile(cand2):
        return cand2
    return None


def restore_completed_datasets_from_backup(
    output_root: str,
    backup_dir: str,
    dataset_names: Sequence[str],
) -> List[str]:
    """Restore lightweight per-dataset results from a backup dir (e.g. Google Drive) if missing locally."""
    restored: List[str] = []
    if not backup_dir:
        return restored
    b_ds_root = os.path.join(backup_dir, "datasets")
    l_ds_root = os.path.join(output_root, "datasets")
    if not os.path.isdir(b_ds_root):
        return restored
    os.makedirs(l_ds_root, exist_ok=True)
    for raw_ds in dataset_names:
        ds_name = get_adapter(raw_ds).descriptor.name
        src = os.path.join(b_ds_root, ds_name)
        dst = os.path.join(l_ds_root, ds_name)
        src_comp = os.path.join(src, f"{ds_name}_completion.json")
        dst_comp = os.path.join(dst, f"{ds_name}_completion.json")
        if os.path.isfile(src_comp) and not os.path.isfile(dst_comp):
            shutil.copytree(src, dst, dirs_exist_ok=True)
            restored.append(ds_name)
    return restored


def backup_lightweight_results_to_dir(
    output_root: str,
    backup_dir: str,
    dataset_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Copy ONLY lightweight result artifacts (datasets/, manifests, JSON/CSV reports) — never work_data/."""
    if not backup_dir:
        return {"backed_up": False, "reason": "backup_dir is empty"}
    os.makedirs(backup_dir, exist_ok=True)
    copied_datasets: List[str] = []
    copied_files: List[str] = []

    if dataset_name is not None:
        src_ds = os.path.join(output_root, "datasets", dataset_name)
        if os.path.isdir(src_ds):
            shutil.copytree(src_ds, os.path.join(backup_dir, "datasets", dataset_name), dirs_exist_ok=True)
            copied_datasets.append(dataset_name)
    else:
        ds_root = os.path.join(output_root, "datasets")
        if os.path.isdir(ds_root):
            for entry in sorted(os.listdir(ds_root)):
                src_ds = os.path.join(ds_root, entry)
                if os.path.isdir(src_ds) and entry not in LIGHTWEIGHT_RESULT_EXCLUDE_DIRS:
                    shutil.copytree(src_ds, os.path.join(backup_dir, "datasets", entry), dirs_exist_ok=True)
                    copied_datasets.append(entry)

    diag_src = os.path.join(output_root, "exploratory_diagnostics")
    if os.path.isdir(diag_src):
        shutil.copytree(diag_src, os.path.join(backup_dir, "exploratory_diagnostics"), dirs_exist_ok=True)

    for fname in sorted(os.listdir(output_root)):
        if fname in LIGHTWEIGHT_RESULT_EXCLUDE_DIRS:
            continue
        fpath = os.path.join(output_root, fname)
        if os.path.isfile(fpath):
            shutil.copy2(fpath, os.path.join(backup_dir, fname))
            copied_files.append(fname)

    return {"backed_up": True, "backup_dir": backup_dir, "datasets": copied_datasets, "files": copied_files}


def estimate_dataset_hours(n_images: int, *, has_pixel_masks: bool, hardware_profile: str = "kaggle_t4") -> Tuple[float, str]:
    """Return calibrated runtime estimate in hours for session budget gating."""
    rates = _PROJ_SEC_PER_IMG.get(hardware_profile, _PROJ_SEC_PER_IMG["kaggle_t4"])
    rate = rates["pixel"] if has_pixel_masks else rates["image_only"]
    return round((int(n_images) * rate) / 3600.0, 4), "Analytically Estimated (calibrated from Phase 1 Newly Measured timings)"


def _load_heads_for_aux(
    *,
    aux_dataset: str,
    clip_model: torch.nn.Module,
    ckpt_paths: Dict[str, Optional[str]],
    repo_imports: Dict[str, Any],
    patch_in_dim: int,
    img_dim: int,
    n_ctx: int,
    depth: int,
    t_n_ctx: int,
    device: str,
    heads: Sequence[str],
    allow_legacy_no_meta: bool = False,
) -> Tuple[Dict[str, Optional[Dict[str, Any]]], Dict[str, Optional[str]]]:
    """Load MRAD-FT / MRAD-CLIP checkpoints with strict aux_dataset verification."""
    heads_mods: Dict[str, Optional[Dict[str, Any]]] = {}
    ckpt_shas: Dict[str, Optional[str]] = {}
    design_details = {
        "Prompt_length": int(n_ctx),
        "learnabel_text_embedding_depth": int(depth),
        "learnabel_text_embedding_length": int(t_n_ctx),
    }
    MLPCls = repo_imports["MLP"]
    ProjectorCls = repo_imports["Projector"]
    AnomalyMLPCls = repo_imports["AnomalyMLP"]
    PromptLearnerCls = repo_imports["AnomalyCLIP_PromptLearner"]
    load_ckpt_fn = repo_imports["load_checkpoint_strict"]

    for head in heads:
        if head == "mrad-tf":
            heads_mods[head] = None
            ckpt_shas[head] = None
            continue

        cp = ckpt_paths.get(head)
        if not cp or not os.path.isfile(cp):
            raise FileNotFoundError(f"Missing required checkpoint for {head} (aux={aux_dataset}): {cp}")
        exp_mods = ("image_proj", "patch_proj") if head == "mrad-ft" else (
            "prompt_learner", "prompt_proj", "image_proj", "patch_proj"
        )
        payload = load_ckpt_fn(
            cp,
            expected_modules=exp_mods,
            require_meta=not bool(allow_legacy_no_meta),
            map_location="cpu",
        )
        meta = payload.get("meta")
        if meta is not None and meta.get("aux_dataset") and meta["aux_dataset"] != aux_dataset:
            raise RuntimeError(
                f"Checkpoint {cp} was trained on aux={meta['aux_dataset']!r}, cannot pair with aux={aux_dataset!r}"
            )
        ckpt_shas[head] = sha256_file(cp)

        im_proj = MLPCls(d_model=img_dim) if "d_model" in MLPCls.__init__.__code__.co_varnames else MLPCls()
        pt_proj = ProjectorCls(patch_in_dim, img_dim, length=2)
        im_proj.load_state_dict(payload["image_proj"])
        pt_proj.load_state_dict(payload["patch_proj"])
        im_proj.to(device).eval()
        pt_proj.to(device).eval()
        mods: Dict[str, Any] = {"image_proj": im_proj, "patch_proj": pt_proj}

        if head == "mrad-clip":
            pl = PromptLearnerCls(clip_model.to("cpu"), design_details)
            pr_proj = AnomalyMLPCls(d_model=img_dim) if "d_model" in AnomalyMLPCls.__init__.__code__.co_varnames else AnomalyMLPCls()
            pl.load_state_dict(payload["prompt_learner"])
            pr_proj.load_state_dict(payload["prompt_proj"])
            pl.to(device).eval()
            pr_proj.to(device).eval()
            mods["prompt_learner"] = pl
            mods["prompt_proj"] = pr_proj
            clip_model.to(device)

        heads_mods[head] = mods

    return heads_mods, ckpt_shas


def _build_pooled_metrics(
    *,
    all_labels: List[int],
    all_scores: List[float],
    has_image_labels: bool,
    has_pixel_masks: bool,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if has_image_labels and len(set(all_labels)) >= 2:
        out.update(compute_image_metrics_dict(all_labels, all_scores))
    else:
        for im_m in IMAGE_METRICS:
            out[im_m] = NA_PIXEL_ONLY
    if not has_pixel_masks:
        for px_m in PIXEL_METRICS:
            out[px_m] = NA_IMAGE_ONLY
    else:
        for px_m in PIXEL_METRICS:
            out[px_m] = "computed_per_category_macro_primary (pooled pixel concat skipped to prevent >16GB RAM spike on large datasets)"
    return out


def _is_dataset_completion_valid(
    comp_path: str,
    *,
    exp_tag: str,
    dataset_name: str,
    dataset_manifest_hash: str,
    ckpt_shas: Dict[str, Optional[str]],
    k: float,
    heads: Sequence[str],
    git_commit: str,
    clip_sha: str,
) -> bool:
    if not os.path.isfile(comp_path):
        return False
    try:
        comp = json.load(open(comp_path, "r", encoding="utf-8"))
    except Exception:
        return False
    if comp.get("status") != "COMPLETE":
        return False
    if comp.get("exp_tag") != exp_tag or comp.get("dataset") != dataset_name:
        return False
    if comp.get("dataset_manifest_hash") != dataset_manifest_hash:
        return False
    if comp.get("git_commit") != git_commit or comp.get("clip_weights_sha256") != clip_sha:
        return False
    if abs(float(comp.get("k", -1.0)) - float(k)) > 1e-9:
        return False
    saved_shas = comp.get("checkpoint_shas", {})
    for h in heads:
        if saved_shas.get(h) != ckpt_shas.get(h):
            return False
        mp = _resolve_metric_file_path(comp_path, h, comp.get("head_metric_files", {}).get(h))
        if not mp:
            return False
    return True


def evaluate_dataset_shared_heads(
    *,
    dataset_name: str,
    dataset: Any,
    dataset_audit: Dict[str, Any],
    out_dir: str,
    exp_tag: str,
    clip_model: torch.nn.Module,
    cache_tuple: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    heads_modules: Dict[str, Optional[Dict[str, Any]]],
    ckpt_shas: Dict[str, Optional[str]],
    repo_imports: Dict[str, Any],
    features_list: Sequence[int] = (6, 12, 18, 24),
    feature_map_layer: Sequence[int] = (0, 1, 2, 3),
    image_size: int = 518,
    sigma: int = 4,
    k: float = 0.5,
    device: str = "cpu",
    async_workers: int = 1,
    async_inflight: int = 1,
    executor_kind: str = "thread",
    strict_native_adeval: bool = False,
    verify_pro_canary: bool = True,
    git_commit: str = PINNED_COMMIT,
    clip_weights_sha256: str = CLIP_SHA256,
) -> Dict[str, Any]:
    """Evaluate all active heads in a single shared CLIP backbone pass per image, category-by-category."""
    os.makedirs(out_dir, exist_ok=True)
    heads = list(heads_modules.keys())
    has_img_lbl = bool(dataset_audit["observed_has_image_labels"])
    has_px_masks = bool(dataset_audit["observed_has_pixel_masks"])
    paper_comparable = bool(dataset_audit["paper_comparable"])
    comparability_note = str(dataset_audit.get("comparability_note", ""))
    split_cmp = str(dataset_audit["split_comparison_status"])

    clip_model.eval()
    for mods in heads_modules.values():
        if mods:
            for mod in mods.values():
                if isinstance(mod, torch.nn.Module):
                    mod.eval()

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

    # Group dataset indices by category so full-res amaps live in RAM ONLY 1 category at a time
    cat_indices: Dict[str, List[int]] = {c: [] for c in dataset.obj_list}
    if hasattr(dataset, "data_all"):
        for idx, rec in enumerate(dataset.data_all):
            cat_indices.setdefault(str(rec["cls_name"]), []).append(idx)
    else:
        for idx in range(len(dataset)):
            cat_indices.setdefault(str(dataset[idx]["cls_name"]), []).append(idx)

    expected_counts: Dict[str, Dict[str, int]] = {h: {} for h in heads}
    all_scores_by_head: Dict[str, List[Dict[str, Any]]] = {h: [] for h in heads}
    t_start = time.perf_counter()

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    global_seq = 0
    with BoundedAsyncCategoryEvaluator(
        max_workers=async_workers,
        max_inflight=async_inflight,
        executor_kind=executor_kind,
    ) as async_eval:
        for cat in dataset.obj_list:
            idxs = cat_indices.get(cat, [])
            if not idxs:
                continue
            expected_counts_cat = len(idxs)
            gt_labels_cat: List[int] = []
            gt_masks_cat: List[np.ndarray] = []
            pred_scores_cat: Dict[str, List[float]] = {h: [] for h in heads}
            amaps_cat: Dict[str, List[np.ndarray]] = {h: [] for h in heads}
            amaps_f64_cat: Dict[str, List[np.ndarray]] = {h: [] for h in heads}

            with torch.inference_mode():
                for cls_pos, ds_idx in enumerate(idxs):
                    item = dataset[ds_idx]
                    img_t = item["img"].unsqueeze(0).to(device, non_blocking=device.startswith("cuda"))
                    lab = int(item["anomaly"])
                    gt_labels_cat.append(lab)
                    if has_px_masks:
                        mk_np = (item["img_mask"] > 0.5).numpy().reshape(image_size, image_size).astype(np.uint8)
                        gt_masks_cat.append(mk_np)

                    # One shared backbone forward + one OOM recovery retry
                    try:
                        shared = encode_shared_backbone_features(
                            clip_model, img_t, features_list=features_list, average_neighbor_fn=avg_fn
                        )
                    except RuntimeError as exc:
                        if "out of memory" in str(exc).lower() and device.startswith("cuda"):
                            torch.cuda.empty_cache()
                            gc.collect()
                            shared = encode_shared_backbone_features(
                                clip_model, img_t, features_list=features_list, average_neighbor_fn=avg_fn
                            )
                        else:
                            raise

                    for h in heads:
                        want_f64 = h in ("mrad-tf", "mrad-ft") and has_px_masks
                        h_res = forward_head_from_shared(
                            head=h,
                            shared=shared,
                            clip_model=clip_model,
                            cache_keys=cache_keys,
                            cache_values=cache_values,
                            cache_keys_patch=cache_keys_patch,
                            cache_values_patch=cache_values_patch,
                            head_modules=heads_modules[h],
                            compute_socre_fn=comp_score_fn,
                            compute_patch_socre_fn=comp_patch_fn,
                            get_similarity_map_fn=get_sim_map_fn,
                            compute_similarity_fn=comp_sim_fn,
                            average_neighbor_fn=avg_fn,
                            feature_map_layer=feature_map_layer,
                            image_size=image_size,
                            sigma=sigma,
                            k=k,
                            device=device,
                            compute_f64_diagnostic=want_f64,
                        )
                        pred_scores_cat[h].append(h_res["fused_score"])
                        if has_px_masks:
                            amaps_cat[h].append(h_res["amap"].reshape(image_size, image_size))
                            if h_res["amap_f64"] is not None:
                                amaps_f64_cat[h].append(h_res["amap_f64"].reshape(image_size, image_size))

                        all_scores_by_head[h].append({
                            "global_idx": global_seq,
                            "cls": cat,
                            "cls_label_idx": cls_pos,
                            "label": lab,
                            "img_path": str(item.get("img_path", "")),
                            "sample_id": str(item.get("sample_id", "")),
                            "score": h_res["fused_score"],
                            "y_cls": h_res["y_cls"],
                            "topk_mean": h_res["topk_mean"],
                        })
                    global_seq += 1

            masks_np = np.stack(gt_masks_cat, axis=0) if has_px_masks else None
            for h_idx, h in enumerate(heads):
                expected_counts[h][cat] = expected_counts_cat
                amaps_np = np.stack(amaps_cat[h], axis=0) if has_px_masks else None
                f64_np = np.stack(amaps_f64_cat[h], axis=0) if (has_px_masks and amaps_f64_cat[h]) else None
                async_eval.submit_category(
                    head=h,
                    category=cat,
                    gt_labels=gt_labels_cat,
                    pred_scores=pred_scores_cat[h],
                    gt_masks=masks_np,
                    anomaly_maps=amaps_np,
                    has_pixel_masks=has_px_masks,
                    amaps_f64=f64_np,
                    strict_native_adeval=strict_native_adeval,
                    verify_official_pro_canary=bool(verify_pro_canary and h_idx == 0 and cat == dataset.obj_list[0]),
                )

            # Free category map buffers immediately
            del gt_masks_cat, amaps_cat, amaps_f64_cat, masks_np
            gc.collect()

        gathered = async_eval.gather_all(expected_counts_by_head=expected_counts)

    wall_s = time.perf_counter() - t_start
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        if (device.startswith("cuda") and torch.cuda.is_available())
        else 0.0
    )
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    head_metric_files: Dict[str, str] = {}
    summary_by_head: Dict[str, Any] = {}

    for h in heads:
        cat_res = gathered.get(h, {})
        mean_14, std_14 = aggregate_macro_metrics(
            cat_res,
            has_image_labels=has_img_lbl,
            has_pixel_masks=has_px_masks,
        )
        all_lbls = [int(r["label"]) for r in all_scores_by_head[h]]
        all_scs = [float(r["score"]) for r in all_scores_by_head[h]]
        pooled = _build_pooled_metrics(
            all_labels=all_lbls,
            all_scores=all_scs,
            has_image_labels=has_img_lbl,
            has_pixel_masks=has_px_masks,
        )
        per_cat_14 = {c: cat_res[c]["metrics"] for c in sorted(cat_res.keys())}
        diag_map = {c: cat_res[c]["diagnostic_only"] for c in sorted(cat_res.keys())}
        adeval_backends = sorted({str(cat_res[c]["adeval_backend"]) for c in cat_res})
        canary_diffs = [cat_res[c]["official_pro_canary_abs_diff"] for c in cat_res if cat_res[c]["official_pro_canary_abs_diff"] is not None]

        h_tag = h.replace("-", "_")
        metrics_payload = {
            "schema_version": "mrad_metrics_14_v2",
            "evaluated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "exp_tag": exp_tag,
            "model_type": h,
            "dataset": dataset_name,
            "aux_dataset": dataset_audit["aux_dataset"],
            "benchmark_tier": dataset_audit["benchmark_tier"],
            "split_comparison_status": split_cmp,
            "paper_comparable": paper_comparable,
            "comparability_note": comparability_note,
            "n_test_images": len(all_lbls),
            "checkpoint_sha256": ckpt_shas.get(h),
            "dataset_manifest_hash": dataset_audit["dataset_manifest_hash"],
            "clip_weights_sha256": clip_weights_sha256,
            "git_commit": git_commit,
            "adeval_backends": adeval_backends,
            "official_pro_canary_max_abs_diff": max(canary_diffs) if canary_diffs else None,
            "mean": mean_14,
            "std": std_14,
            "pooled_micro": pooled,
            "per_category": per_cat_14,
            "timings": {
                "shared_multihead_dataset_wall_s": round(wall_s, 3),
                "peak_vram_mb": peak_vram_mb,
                "runtime_evidence_level": "Newly Measured",
            },
        }
        m_path = os.path.join(out_dir, f"metrics_14_{h_tag}.json")
        s_path = os.path.join(out_dir, f"scores_{h_tag}.json")
        d_path = os.path.join(out_dir, f"f2_pro_diagnostics_{h_tag}.json")
        atomic_json_dump(m_path, metrics_payload)
        atomic_json_dump(s_path, all_scores_by_head[h])
        atomic_json_dump(d_path, {
            "classification": "DIAGNOSTIC ONLY",
            "f2_guardrail": (
                "DIAGNOSTIC ONLY: Never replace Class 1 PRO @30% (MRAD grid) with logit or continuous AUPRO in paper comparisons."
            ),
            "per_category_diagnostics": diag_map,
        })
        head_metric_files[h] = m_path
        summary_by_head[h] = {
            "metrics_path": m_path,
            "scores_path": s_path,
            "diagnostics_path": d_path,
            "mean": mean_14,
        }

    comp_path = os.path.join(out_dir, f"{dataset_name}_completion.json")
    atomic_json_dump(comp_path, {
        "schema_version": "mrad_dataset_completion_v2",
        "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "status": "COMPLETE",
        "exp_tag": exp_tag,
        "dataset": dataset_name,
        "dataset_manifest_hash": dataset_audit["dataset_manifest_hash"],
        "split_comparison_status": split_cmp,
        "paper_comparable": paper_comparable,
        "comparability_note": comparability_note,
        "k": float(k),
        "git_commit": git_commit,
        "clip_weights_sha256": clip_weights_sha256,
        "checkpoint_shas": ckpt_shas,
        "head_metric_files": head_metric_files,
        "shared_wall_time_s": round(wall_s, 3),
    })

    return {
        "status": "COMPLETE",
        "dataset": dataset_name,
        "wall_time_s": round(wall_s, 3),
        "completion_manifest": comp_path,
        "heads": summary_by_head,
    }


def run_phase1_batch(
    *,
    output_root: str,
    exp_tag: str,
    discovered_datasets: Dict[str, str],
    batch_profile: str = "small",
    explicit_datasets: Optional[Sequence[str]] = None,
    session_target_hours: float = 3.8,
    hardware_profile: str = "kaggle_t4",
    clip_model: torch.nn.Module,
    aux_contexts: Dict[str, Dict[str, Any]],
    repo_imports: Dict[str, Any],
    team_splits: Optional[Dict[str, str]] = None,
    heads: Sequence[str] = ("mrad-tf", "mrad-ft", "mrad-clip"),
    image_size: int = 518,
    k: float = 0.5,
    sigma: int = 4,
    device: str = "cpu",
    async_workers: int = 1,
    async_inflight: int = 1,
    executor_kind: str = "thread",
    force_retest: bool = False,
    run_diagnostics: bool = False,
    run_single_dataset_fn: Optional[Any] = None,
    drive_backup_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute budgeted Phase 1 baseline evaluation in small-to-large order with atomic resume & budget guard."""
    os.makedirs(output_root, exist_ok=True)
    requested = list(explicit_datasets) if explicit_datasets is not None else list(get_batch_datasets(batch_profile))
    work_data_root = os.path.join(output_root, "work_data")
    completed_dir = os.path.join(output_root, "datasets")
    os.makedirs(work_data_root, exist_ok=True)
    os.makedirs(completed_dir, exist_ok=True)

    if drive_backup_dir:
        restore_completed_datasets_from_backup(output_root, drive_backup_dir, requested)

    session_start = time.perf_counter()
    completed: List[Dict[str, Any]] = []
    resumed: List[str] = []
    skipped_missing: List[str] = []
    budget_stopped_remaining: List[str] = []
    skip_reasons: Dict[str, str] = {}

    for idx_ds, raw_ds in enumerate(requested):
        ad = get_adapter(raw_ds)
        ds_name = ad.descriptor.name
        if ds_name not in discovered_datasets:
            skipped_missing.append(ds_name)
            continue

        aux_ds = ad.descriptor.aux_dataset
        if aux_ds not in aux_contexts:
            skip_reasons[ds_name] = f"Missing auxiliary memory bank/checkpoints for aux={aux_ds!r}"
            skipped_missing.append(ds_name)
            continue

        ctx = aux_contexts[aux_ds]
        ds_work = os.path.join(work_data_root, ds_name)
        ds_out = os.path.join(completed_dir, ds_name)
        os.makedirs(ds_out, exist_ok=True)
        audit_p = os.path.join(ds_out, f"dataset_audit_{ds_name}.json")
        team_split_p = (team_splits or {}).get(ds_name)

        audit = ad.prepare_and_audit(
            discovered_datasets[ds_name],
            ds_work,
            audit_output_path=audit_p,
            strict=True,
            team_split_path=team_split_p,
        )

        comp_path = os.path.join(ds_out, f"{ds_name}_completion.json")
        if not force_retest and _is_dataset_completion_valid(
            comp_path,
            exp_tag=exp_tag,
            dataset_name=ds_name,
            dataset_manifest_hash=audit["dataset_manifest_hash"],
            ckpt_shas=ctx["ckpt_shas"],
            k=k,
            heads=heads,
            git_commit=PINNED_COMMIT,
            clip_sha=CLIP_SHA256,
        ):
            resumed.append(ds_name)
            continue

        elapsed_h = (time.perf_counter() - session_start) / 3600.0
        n_test = int(audit["splits"]["test"]["total"])
        est_h, _ = estimate_dataset_hours(
            n_test, has_pixel_masks=bool(audit["observed_has_pixel_masks"]), hardware_profile=hardware_profile
        )
        if (elapsed_h + est_h) > float(session_target_hours):
            budget_stopped_remaining = [get_adapter(x).descriptor.name for x in requested[idx_ds:]]
            break

        if run_single_dataset_fn is not None:
            ds_res = run_single_dataset_fn(ds_name, ds_work, audit, ds_out, ctx)
        else:
            preprocess, target_transform = repo_imports["get_transform"](
                type("_Args", (), {"image_size": image_size})()
            )
            ds_obj = NormalizedAnomalyDatasetV2(
                ds_work, ds_name, mode="test", transform=preprocess, target_transform=target_transform
            )
            ds_res = evaluate_dataset_shared_heads(
                dataset_name=ds_name,
                dataset=ds_obj,
                dataset_audit=audit,
                out_dir=ds_out,
                exp_tag=exp_tag,
                clip_model=clip_model,
                cache_tuple=ctx["cache_tuple"],
                heads_modules=ctx["heads_modules"],
                ckpt_shas=ctx["ckpt_shas"],
                repo_imports=repo_imports,
                image_size=image_size,
                sigma=sigma,
                k=k,
                device=device,
                async_workers=async_workers,
                async_inflight=async_inflight,
                executor_kind=executor_kind,
            )
        completed.append(ds_res)
        if drive_backup_dir:
            backup_lightweight_results_to_dir(output_root, drive_backup_dir, dataset_name=ds_name)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    skipped_csv = os.path.join(output_root, "SKIPPED_DATASETS.csv")
    write_skipped_datasets_csv(skipped_csv, requested, discovered_datasets, skip_reasons=skip_reasons)

    summary = {
        "schema_version": "mrad_phase1_batch_manifest_v2",
        "finished_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "exp_tag": exp_tag,
        "batch_profile": batch_profile,
        "requested_datasets": requested,
        "completed_newly": [c["dataset"] for c in completed],
        "resumed_cached": resumed,
        "skipped_not_attached": skipped_missing,
        "budget_stopped_remaining": budget_stopped_remaining,
        "session_elapsed_hours": round((time.perf_counter() - session_start) / 3600.0, 4),
        "session_target_hours": float(session_target_hours),
        "skipped_datasets_csv": skipped_csv,
        "run_diagnostics": bool(run_diagnostics),
    }
    manifest_p = os.path.join(output_root, "consolidated_manifest.json")
    atomic_json_dump(manifest_p, summary)
    summary["manifest_path"] = manifest_p
    if drive_backup_dir:
        backup_lightweight_results_to_dir(output_root, drive_backup_dir, dataset_name=None)
    return summary


_VARIANT_DISPLAY_TO_KEY = {
    "MRAD-TF": "mrad-tf",
    "MRAD-FT": "mrad-ft",
    "MRAD-CLIP": "mrad-clip",
}


def export_updated_table_fill_matrix(
    base_tfm_csv: str,
    datasets_out_dir: str,
    out_csv_path: str,
) -> Dict[str, Any]:
    """Update a copy of TABLE_FILL_MATRIX.csv from completed Phase 1 metrics_14_<head>.json files."""
    import pandas as pd
    from src_v2.env_utils import atomic_write_text

    if not os.path.isfile(base_tfm_csv):
        raise FileNotFoundError(f"Base TABLE_FILL_MATRIX.csv not found: {base_tfm_csv}")
    df = pd.read_csv(base_tfm_csv, dtype=str, keep_default_na=False)

    loaded_metrics: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if os.path.isdir(datasets_out_dir):
        for ds_name in sorted(os.listdir(datasets_out_dir)):
            ds_dir = os.path.join(datasets_out_dir, ds_name)
            comp_p = os.path.join(ds_dir, f"{ds_name}_completion.json")
            if not os.path.isfile(comp_p):
                continue
            comp = json.load(open(comp_p, "r", encoding="utf-8"))
            for head, m_path in comp.get("head_metric_files", {}).items():
                resolved_mp = _resolve_metric_file_path(comp_p, head, m_path)
                if resolved_mp:
                    mpayload = json.load(open(resolved_mp, "r", encoding="utf-8"))
                    loaded_metrics[(ds_name.lower(), str(head).lower())] = {
                        "payload": mpayload,
                        "path": resolved_mp,
                        "sha256": sha256_file(resolved_mp),
                    }

    cells_updated = 0
    for idx, row in df.iterrows():
        ds_id = str(row["dataset_id"]).lower()
        h_key = _VARIANT_DISPLAY_TO_KEY.get(str(row["variant"]), "")
        metric_name = str(row["metric"])
        hit = loaded_metrics.get((ds_id, h_key))
        if not hit:
            continue
        payload = hit["payload"]
        val = payload.get("mean", {}).get(metric_name)
        if isinstance(val, (int, float)):
            df.at[idx, "verified_local_value"] = str(round(float(val), 4))
            df.at[idx, "status"] = "FILLED_VERIFIED"
            df.at[idx, "source_artifact"] = str(hit["path"]).replace("\\", "/")
            df.at[idx, "source_sha256"] = str(hit["sha256"])
            df.at[idx, "cpu_backfill_vs_gpu_needed"] = "PHASE1_FILLED_VERIFIED"
            if not payload.get("paper_comparable", True) and payload.get("comparability_note"):
                cur_n = str(row.get("notes", ""))
                note_add = str(payload["comparability_note"])
                if note_add not in cur_n:
                    df.at[idx, "notes"] = (cur_n + " | " + note_add) if cur_n else note_add
            cells_updated += 1

    atomic_write_text(out_csv_path, df.to_csv(index=False))
    return {"out_csv_path": out_csv_path, "cells_updated": cells_updated, "datasets_loaded": len({k[0] for k in loaded_metrics})}


def run_opt_in_exploratory_diagnostics(
    *,
    output_dir: str,
    datasets_out_dir: str,
    discovered_datasets: Dict[str, str],
    search_roots: Sequence[str],
    clip_model: torch.nn.Module,
    aux_contexts: Dict[str, Dict[str, Any]],
    repo_imports: Dict[str, Any],
    run_diagnostics: bool = False,
    device: str = "cpu",
    image_size: int = 518,
    sigma: int = 4,
    k: float = 0.5,
) -> Dict[str, Any]:
    """Run strictly opt-in exploratory F3 & F5 diagnostics ONLY when run_diagnostics=True."""
    os.makedirs(output_dir, exist_ok=True)
    if not run_diagnostics:
        return {"executed": False, "reason": "RUN_DIAGNOSTICS is False (default off per Spec Sec. 4.1)"}

    from src_v2.backfill_cpu import reconcile_attached_artifacts, run_exploratory_f5_k_sweep

    f5_sweeps: List[Dict[str, Any]] = []
    if os.path.isdir(datasets_out_dir):
        for ds_cand in sorted(os.listdir(datasets_out_dir)):
            tf_scores = os.path.join(datasets_out_dir, ds_cand, "scores_mrad_tf.json")
            if os.path.isfile(tf_scores):
                sw = run_exploratory_f5_k_sweep(tf_scores)
                sw["dataset"] = ds_cand
                f5_sweeps.append(sw)

    # F3 probe: enumerate ONLY mrad_clip_epoch_*.pth actually verified on disk
    f3_epochs_found: List[Dict[str, Any]] = []
    if search_roots:
        rec = reconcile_attached_artifacts(search_roots, max_depth=8)
        for ck in rec.get("checkpoints", []):
            if ck.get("model_type") == "mrad-clip" and ck.get("status") == "VERIFIED":
                mpath = str(ck.get("meta_path", ""))
                if "_epoch_" in os.path.basename(mpath):
                    f3_epochs_found.append({
                        "pth_path": ck.get("pth_path"),
                        "aux_dataset": ck.get("aux_dataset"),
                        "sha256": ck.get("actual_pth_sha256"),
                    })

    f3_results: List[Dict[str, Any]] = []
    for ep_info in f3_epochs_found:
        aux_ds = str(ep_info.get("aux_dataset", ""))
        pth_p = ep_info.get("pth_path")
        if aux_ds != "visa" or not pth_p or "mvtec" not in discovered_datasets:
            continue
        ctx = aux_contexts.get("visa")
        if not ctx or "mrad-clip" not in ctx["heads_modules"] or not ctx["heads_modules"]["mrad-clip"]:
            continue
        load_ckpt_fn = repo_imports.get("load_checkpoint_strict")
        if load_ckpt_fn is not None:
            payload = load_ckpt_fn(pth_p, expected_modules=("prompt_learner", "prompt_proj", "image_proj", "patch_proj"), require_meta=True, map_location="cpu")
        else:
            payload = torch_load_compat(pth_p, map_location="cpu")
        base_mods = ctx["heads_modules"]["mrad-clip"]
        ep_mods = {
            "image_proj": base_mods["image_proj"],
            "patch_proj": base_mods["patch_proj"],
            "prompt_learner": base_mods["prompt_learner"],
            "prompt_proj": base_mods["prompt_proj"],
        }
        ep_mods["image_proj"].load_state_dict(payload["image_proj"])
        ep_mods["patch_proj"].load_state_dict(payload["patch_proj"])
        ep_mods["prompt_learner"].load_state_dict(payload["prompt_learner"])
        ep_mods["prompt_proj"].load_state_dict(payload["prompt_proj"])

        ad = get_adapter("mvtec")
        ep_tag_name = os.path.splitext(os.path.basename(pth_p))[0]
        w_dir = os.path.join(output_dir, "_f3_work_mvtec")
        o_dir = os.path.join(output_dir, "f3_" + ep_tag_name)
        aud = ad.prepare_and_audit(discovered_datasets["mvtec"], w_dir, strict=True)
        pre, tpre = repo_imports["get_transform"](type("_Args", (), {"image_size": image_size})())
        ds_mv = NormalizedAnomalyDatasetV2(w_dir, "mvtec", mode="test", transform=pre, target_transform=tpre)
        ev = evaluate_dataset_shared_heads(
            dataset_name="mvtec", dataset=ds_mv, dataset_audit=aud, out_dir=o_dir,
            exp_tag="exploratory_f3_" + ep_tag_name, clip_model=clip_model,
            cache_tuple=ctx["cache_tuple"], heads_modules={"mrad-clip": ep_mods},
            ckpt_shas={"mrad-clip": ep_info["sha256"]}, repo_imports=repo_imports,
            image_size=image_size, sigma=sigma, k=k, device=device,
            async_workers=1, async_inflight=1, executor_kind="thread",
        )
        per_cat = json.load(open(ev["heads"]["mrad-clip"]["metrics_path"], "r", encoding="utf-8"))["per_category"]
        focus_cats = {c: per_cat[c] for c in ("screw", "metal_nut", "transistor") if c in per_cat}
        f3_results.append({
            "classification": "exploratory, test-informed",
            "checkpoint": pth_p,
            "sha256": ep_info["sha256"],
            "mean": ev["heads"]["mrad-clip"]["mean"],
            "focus_categories": focus_cats,
        })

    rep = {
        "executed": True,
        "classification": "exploratory, test-informed",
        "f5_k_sweeps": f5_sweeps,
        "f3_verified_epoch_files_found": f3_epochs_found,
        "f3_mvtec_probe_results": f3_results,
    }
    rep_p = os.path.join(output_dir, "exploratory_diagnostics_report.json")
    atomic_json_dump(rep_p, rep)
    rep["report_path"] = rep_p
    return rep

