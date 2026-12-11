"""Phase 2 Auxiliary Screening, FT+/CLIP+ Final Evaluation (MRAD-TF Skipped), Gate & Lightweight Heatmap Pack.

Key capabilities & Phase 1 runtime lessons built in:
  1. Configurable Async CPU PRO (`resolve_async_pro_config`): safe low defaults (1/1/thread) for Kaggle 30GB RAM,
     with safe scaled-up defaults (2/2/thread, overrideable up to 4) for Colab A100/L4 High-RAM.
  2. Skips re-running MRAD-TF during Phase 2 final industrial target eval (evaluates FT+ and CLIP+ ONLY
     with single-pass shared CLIP backbone -> saves ~33% wall-time on DAGM & all 8 industrial targets).
  3. Bounded-RAM Lightweight Heatmap Sample Pack (`HeatmapPackCollector`): exact full-dataset ranking
     (hardest FN, hardest FP, best TP + per-category coverage, capped at 24 samples/dataset, true RGB uint8 +
     uint8 GT mask + float16 anomaly maps at 256x256 -> ~150 KB/sample) so Phase 3 (0 GPU) renders 220-DPI
     RGB heatmaps with colorbars & GT contours directly without raw datasets or gray fallbacks.
  4. Mandatory 8-real-image shared-backbone equivalence hard-stop gate supporting FT+/CLIP+ subsets and
     all Phase 2 inference knobs (Top-M, 2x H-Flip TTA, multi-percentile fusion).
  5. Complete atomic resume, session budget guards, inter-dataset gc.collect() + CUDA cache clear, and
     lightweight Drive backup (work_data/ excluded).

Python 3.11-3.13 compatible syntax only.
"""

from __future__ import annotations

import copy
import datetime
import gc
import json
import os
import re
import shutil
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch

from src_v2.async_pro import BoundedAsyncCategoryEvaluator
from src_v2.datasets.adapters import get_adapter, write_skipped_datasets_csv
from src_v2.datasets.base import NormalizedAnomalyDatasetV2
from src_v2.env_utils import (
    CLIP_SHA256,
    PINNED_COMMIT,
    atomic_json_dump,
    sha256_file,
    torch_load_compat,
)
from src_v2.eval_all_heads import (
    LIGHTWEIGHT_RESULT_EXCLUDE_DIRS,
    backup_lightweight_results_to_dir,
    estimate_dataset_hours,
    restore_completed_datasets_from_backup,
)
from src_v2.phase2_retrieval_and_train import (
    compute_multi_percentile_score,
    compute_patch_socre_v2,
    compute_socre_v2,
    encode_shared_backbone_with_optional_tta,
    forward_head_from_shared_phase2,
    run_phase2_training,
)
from src_v2.phase2_splits import (
    PHASE2_INDUSTRIAL_BATCH_PROFILES,
    PHASE2_INDUSTRIAL_TARGETS,
    PRE_REGISTERED_SELECTION_RULE,
    SELECTION_METRICS,
    evaluate_selection_candidate,
    export_leaderboard_csv,
    rank_phase2_candidates,
    save_frozen_config_yaml,
)
from src_v2.shared_backbone_gate import (
    SharedBackboneEquivalenceError,
    _fallback_compute_similarity,
    _fallback_get_similarity_map,
    select_8_canary_indices,
)
from src_v2.unified_metrics import (
    IMAGE_METRICS,
    NA_IMAGE_ONLY,
    NA_PIXEL_ONLY,
    PIXEL_METRICS,
    aggregate_macro_metrics,
    cal_pro_official_prelabeled_exact,
    cal_pro_official_reference,
    compute_image_metrics_dict,
)


def resolve_async_pro_config(
    hardware_profile: str = "kaggle_t4",
    *,
    async_workers: Optional[int] = None,
    async_inflight: Optional[int] = None,
    executor_kind: Optional[str] = None,
) -> Dict[str, Any]:
    """Return safe, hardware-aware Async CPU PRO worker settings with full user override support.

    - kaggle_t4 / cpu (<=30 GB RAM): safe defaults (workers=1, inflight=1, thread) preventing BrokenProcessPool OOM.
    - colab_a100 / colab_l4 (High-RAM 50-83 GB): scaled defaults (workers=2, inflight=2, thread) for faster PRO
      while avoiding process-fork RAM duplication; user can still override up to 4 workers/inflight explicitly.
    """
    hw = str(hardware_profile).strip().lower()
    if hw in ("colab_a100", "colab_l4"):
        def_w, def_in, def_kind = 2, 2, "thread"
        note = "Colab High-RAM default (2 thread workers / 2 inflight; safe to scale up to 4 on A100/L4 High-RAM)"
    else:
        def_w, def_in, def_kind = 1, 1, "thread"
        note = "Kaggle/local 30GB RAM safe default (1 thread worker / 1 inflight; prevents BrokenProcessPool OOM)"

    w = max(1, int(def_w if async_workers is None else async_workers))
    inf = max(1, int(def_in if async_inflight is None else async_inflight))
    kind = str(def_kind if executor_kind is None else executor_kind).strip().lower()
    if kind not in ("thread", "process"):
        raise ValueError(f"Unsupported executor_kind={kind!r}; expected 'thread' or 'process'")
    return {"async_workers": w, "async_inflight": inf, "executor_kind": kind, "profile_note": note}


# ---------------------------------------------------------------------------
# Bounded-RAM Lightweight Heatmap Sample Pack Collector (for 0-GPU Phase 3)
# ---------------------------------------------------------------------------

def _safe_slug(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_")
    return (s or "sample")[:max_len]


def _load_rgb_thumbnail(img_path: str, pack_size: int, fallback_tensor: Optional[torch.Tensor] = None) -> np.ndarray:
    """Load true RGB image thumbnail as uint8 (pack_size, pack_size, 3) with zero gray fallbacks."""
    if img_path and os.path.isfile(img_path):
        with Image.open(img_path) as im:
            rgb = im.convert("RGB").resize((int(pack_size), int(pack_size)), Image.BILINEAR)
            arr = np.asarray(rgb, dtype=np.uint8)
            if arr.ndim == 3 and arr.shape[2] == 3:
                return arr
    if fallback_tensor is not None:
        # Denormalize CLIP tensor [3, H, W] cleanly when dry-run synthetic dataset has no file path
        t = fallback_tensor.detach().cpu().float()
        if t.ndim == 4:
            t = t[0]
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
        t_vis = (t * std + mean).clamp(0.0, 1.0).permute(1, 2, 0).numpy()
        rgb = Image.fromarray((t_vis * 255.0).round().astype(np.uint8), mode="RGB").resize(
            (int(pack_size), int(pack_size)), Image.BILINEAR
        )
        return np.asarray(rgb, dtype=np.uint8)
    raise FileNotFoundError(f"Cannot load true RGB image for heatmap pack (zero gray fallback allowed): {img_path!r}")


def _resize_mask_u8(mask_2d: Optional[np.ndarray], pack_size: int) -> np.ndarray:
    if mask_2d is None:
        return np.zeros((int(pack_size), int(pack_size)), dtype=np.uint8)
    m_im = Image.fromarray(((np.asarray(mask_2d) > 0).astype(np.uint8) * 255), mode="L").resize(
        (int(pack_size), int(pack_size)), Image.NEAREST
    )
    return (np.asarray(m_im, dtype=np.uint8) > 127).astype(np.uint8)


def _resize_amap_f16(amap_2d: np.ndarray, pack_size: int) -> Tuple[np.ndarray, float, float]:
    arr = np.asarray(amap_2d, dtype=np.float32)
    orig_min = float(np.min(arr))
    orig_max = float(np.max(arr))
    im = Image.fromarray(arr, mode="F").resize((int(pack_size), int(pack_size)), Image.BILINEAR)
    arr_r = np.asarray(im, dtype=np.float32)
    return arr_r.astype(np.float16), orig_min, orig_max


class HeatmapPackCollector:
    """Bounded-RAM exact full-dataset sample collector for 0-GPU Phase 3 220-DPI RGB heatmaps.

    Tracks exact full-dataset top-K buckets across ALL N test images without keeping all N maps in RAM:
      - hard_fn: lowest-scoring anomalies (label == 1)
      - hard_fp: highest-scoring normals (label == 0)
      - best_tp: highest-scoring anomalies (label == 1)
      - cat_best_tp / cat_hard_fn: 1 best & 1 hardest anomaly per category for multi-class coverage
    """

    def __init__(
        self,
        *,
        dataset_name: str,
        heads: Sequence[str],
        primary_rank_head: Optional[str] = None,
        pack_size: int = 256,
        k_hard_fn: int = 4,
        k_hard_fp: int = 4,
        k_best_tp: int = 4,
        max_total_samples: int = 24,
    ) -> None:
        self.dataset_name = str(dataset_name)
        self.heads = list(heads)
        self.primary_rank_head = (
            primary_rank_head
            if (primary_rank_head in self.heads)
            else ("mrad-clip" if "mrad-clip" in self.heads else self.heads[0])
        )
        self.pack_size = int(pack_size)
        self.k_hard_fn = int(k_hard_fn)
        self.k_hard_fp = int(k_hard_fp)
        self.k_best_tp = int(k_best_tp)
        self.max_total_samples = int(max_total_samples)
        self.total_seen = 0

        # Each entry is (rank_score, sample_id, record_dict) kept strictly bounded in memory
        self._hard_fn: List[Tuple[float, str, Dict[str, Any]]] = []  # keep smallest scores
        self._hard_fp: List[Tuple[float, str, Dict[str, Any]]] = []  # keep largest scores
        self._best_tp: List[Tuple[float, str, Dict[str, Any]]] = []  # keep largest scores
        self._cat_best_tp: Dict[str, Tuple[float, str, Dict[str, Any]]] = {}
        self._cat_hard_fn: Dict[str, Tuple[float, str, Dict[str, Any]]] = {}

    def _build_entry(
        self,
        *,
        sample_id: str,
        cls_name: str,
        label: int,
        img_path: str,
        fallback_tensor: Optional[torch.Tensor],
        gt_mask_2d: Optional[np.ndarray],
        per_head_outputs: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        rgb_u8 = _load_rgb_thumbnail(img_path, self.pack_size, fallback_tensor=fallback_tensor)
        gt_u8 = _resize_mask_u8(gt_mask_2d, self.pack_size)
        amaps_f16: Dict[str, np.ndarray] = {}
        head_meta: Dict[str, Dict[str, float]] = {}
        for h in self.heads:
            ho = per_head_outputs[h]
            af16, omin, omax = _resize_amap_f16(ho["amap"], self.pack_size)
            amaps_f16[h] = af16
            head_meta[h] = {
                "fused_score": round(float(ho["fused_score"]), 6),
                "y_cls": round(float(ho["y_cls"]), 6),
                "topk_mean": round(float(ho["topk_mean"]), 6),
                "map_min": round(float(omin), 6),
                "map_max": round(float(omax), 6),
            }
        return {
            "sample_id": str(sample_id),
            "cls_name": str(cls_name),
            "label": int(label),
            "img_path": str(img_path),
            "primary_score": round(float(per_head_outputs[self.primary_rank_head]["fused_score"]), 6),
            "per_head": head_meta,
            "_rgb_u8": rgb_u8,
            "_gt_mask_u8": gt_u8,
            "_amaps_f16": amaps_f16,
        }

    def consider(
        self,
        *,
        sample_id: str,
        cls_name: str,
        label: int,
        img_path: str,
        fallback_tensor: Optional[torch.Tensor],
        gt_mask_2d: Optional[np.ndarray],
        per_head_outputs: Dict[str, Dict[str, Any]],
    ) -> None:
        """Check whether sample belongs in any bounded bucket; only thumbnail if admitted."""
        self.total_seen += 1
        score = float(per_head_outputs[self.primary_rank_head]["fused_score"])
        sid = str(sample_id)
        cat = str(cls_name)
        lbl = int(label)

        want_hard_fn = False
        want_best_tp = False
        want_hard_fp = False
        want_cat_best = False
        want_cat_hard = False

        if lbl == 1:
            if len(self._hard_fn) < self.k_hard_fn or score < self._hard_fn[-1][0]:
                want_hard_fn = True
            if len(self._best_tp) < self.k_best_tp or score > self._best_tp[-1][0]:
                want_best_tp = True
            if cat not in self._cat_best_tp or score > self._cat_best_tp[cat][0]:
                want_cat_best = True
            if cat not in self._cat_hard_fn or score < self._cat_hard_fn[cat][0]:
                want_cat_hard = True
        else:
            if len(self._hard_fp) < self.k_hard_fp or score > self._hard_fp[-1][0]:
                want_hard_fp = True

        if not (want_hard_fn or want_best_tp or want_hard_fp or want_cat_best or want_cat_hard):
            return

        entry = self._build_entry(
            sample_id=sid,
            cls_name=cat,
            label=lbl,
            img_path=img_path,
            fallback_tensor=fallback_tensor,
            gt_mask_2d=gt_mask_2d,
            per_head_outputs=per_head_outputs,
        )

        if want_hard_fn:
            self._hard_fn.append((score, sid, entry))
            self._hard_fn.sort(key=lambda t: (t[0], t[1]))
            del self._hard_fn[self.k_hard_fn :]
        if want_best_tp:
            self._best_tp.append((score, sid, entry))
            self._best_tp.sort(key=lambda t: (-t[0], t[1]))
            del self._best_tp[self.k_best_tp :]
        if want_hard_fp:
            self._hard_fp.append((score, sid, entry))
            self._hard_fp.sort(key=lambda t: (-t[0], t[1]))
            del self._hard_fp[self.k_hard_fp :]
        if want_cat_best:
            self._cat_best_tp[cat] = (score, sid, entry)
        if want_cat_hard:
            self._cat_hard_fn[cat] = (score, sid, entry)

    def finalize_and_save(self, pack_dir: str) -> Dict[str, Any]:
        """Deduplicate kept samples, save compressed .npz thumbnails + manifest JSON."""
        os.makedirs(pack_dir, exist_ok=True)
        samples_dir = os.path.join(pack_dir, "samples")
        os.makedirs(samples_dir, exist_ok=True)

        # Priority order: global exact full-set buckets FIRST, then per-category coverage up to max_total_samples
        ordered_buckets: List[Tuple[str, Dict[str, Any]]] = []
        for _, _, e in self._hard_fn:
            ordered_buckets.append(("full_set_hard_fn", e))
        for _, _, e in self._hard_fp:
            ordered_buckets.append(("full_set_hard_fp", e))
        for _, _, e in self._best_tp:
            ordered_buckets.append(("full_set_best_tp", e))
        for cat in sorted(self._cat_best_tp.keys()):
            ordered_buckets.append((f"cat_best_tp:{cat}", self._cat_best_tp[cat][2]))
        for cat in sorted(self._cat_hard_fn.keys()):
            ordered_buckets.append((f"cat_hard_fn:{cat}", self._cat_hard_fn[cat][2]))

        merged: Dict[str, Dict[str, Any]] = {}
        order_ids: List[str] = []
        for bname, e in ordered_buckets:
            sid = e["sample_id"]
            if sid in merged:
                if bname not in merged[sid]["buckets"]:
                    merged[sid]["buckets"].append(bname)
            else:
                if len(order_ids) >= self.max_total_samples:
                    continue
                rec = dict(e)
                rec["buckets"] = [bname]
                merged[sid] = rec
                order_ids.append(sid)

        manifest_samples: List[Dict[str, Any]] = []
        total_bytes = 0
        for idx, sid in enumerate(order_ids):
            rec = merged[sid]
            fname = f"{idx:02d}_{_safe_slug(rec['cls_name'], 20)}_{_safe_slug(sid, 32)}.npz"
            fpath = os.path.join(samples_dir, fname)
            arrays: Dict[str, np.ndarray] = {
                "rgb_u8": rec["_rgb_u8"],
                "gt_mask_u8": rec["_gt_mask_u8"],
            }
            for h, af16 in rec["_amaps_f16"].items():
                arrays[f"amap_{h.replace('-', '_')}_f16"] = af16
            np.savez_compressed(fpath, **arrays)
            fsize = os.path.getsize(fpath)
            total_bytes += fsize
            manifest_samples.append({
                "pack_index": idx,
                "sample_id": rec["sample_id"],
                "cls_name": rec["cls_name"],
                "label": rec["label"],
                "img_path": rec["img_path"],
                "buckets": rec["buckets"],
                "primary_rank_head": self.primary_rank_head,
                "primary_score": rec["primary_score"],
                "per_head": rec["per_head"],
                "npz_relpath": f"samples/{fname}",
                "npz_bytes": fsize,
                "npz_sha256": sha256_file(fpath),
            })

        manifest = {
            "schema_version": "mrad_heatmap_pack_v1",
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "dataset": self.dataset_name,
            "selection_scope": "full_dataset_exact_rank_plus_category_coverage",
            "ranking_note": (
                f"hard_fn, hard_fp, and best_tp were selected by EXACT full-dataset ranking over all "
                f"{self.total_seen} test samples using {self.primary_rank_head}; additional per-category "
                f"best/hardest anomalies fill up to max_total_samples={self.max_total_samples}."
            ),
            "total_dataset_samples": self.total_seen,
            "heads_included": self.heads,
            "primary_rank_head": self.primary_rank_head,
            "pack_size": self.pack_size,
            "true_rgb_guaranteed": True,
            "total_saved_samples": len(manifest_samples),
            "total_pack_bytes": total_bytes,
            "samples": manifest_samples,
        }
        atomic_json_dump(os.path.join(pack_dir, "heatmap_pack_manifest.json"), manifest)
        return manifest


# ---------------------------------------------------------------------------
# Mandatory Phase 2 8-Image Shared-Backbone Equivalence Hard-Stop Gate
# ---------------------------------------------------------------------------

def _unshared_reference_phase2_head(
    *,
    head: str,
    img_tensor: torch.Tensor,
    clip_model: torch.nn.Module,
    cache_keys: torch.Tensor,
    cache_values: torch.Tensor,
    cache_keys_patch: torch.Tensor,
    cache_values_patch: torch.Tensor,
    head_modules: Optional[Dict[str, Any]],
    repo_imports: Dict[str, Any],
    features_list: Sequence[int],
    feature_map_layer: Sequence[int],
    image_size: int,
    sigma: int,
    head_infer_cfg: Dict[str, Any],
    device: str,
) -> Dict[str, Any]:
    """Independent unshared single-head forward pass matching Phase 2 inference config verbatim."""
    avg_fn = repo_imports["average_neighbor"]
    use_tta = bool(head_infer_cfg.get("use_hflip_tta", False))
    s_orig, s_flip = encode_shared_backbone_with_optional_tta(
        clip_model, img_tensor, features_list=features_list, average_neighbor_fn=avg_fn, use_hflip_tta=use_tta
    )
    res = forward_head_from_shared_phase2(
        head=head,
        shared_orig=s_orig,
        shared_hflip=s_flip,
        clip_model=clip_model,
        cache_keys=cache_keys,
        cache_values=cache_values,
        cache_keys_patch=cache_keys_patch,
        cache_values_patch=cache_values_patch,
        head_modules=head_modules,
        repo_imports=repo_imports,
        feature_map_layer=feature_map_layer,
        image_size=image_size,
        sigma=sigma,
        k=float(head_infer_cfg.get("k", 0.5)),
        top_m=head_infer_cfg.get("top_m"),
        use_hflip_tta=use_tta,
        top_percentiles=tuple(head_infer_cfg.get("top_percentiles", (0.01,))),
        percentile_weights=head_infer_cfg.get("percentile_weights"),
        device=device,
    )
    res["shared_orig"] = s_orig
    return res


@torch.inference_mode()
def run_phase2_8_image_equivalence_gate(
    *,
    dataset: Any,
    clip_model: torch.nn.Module,
    cache_tuple: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    heads_modules: Dict[str, Optional[Dict[str, Any]]],
    head_inference_configs: Dict[str, Dict[str, Any]],
    repo_imports: Dict[str, Any],
    image_size: int = 518,
    features_list: Sequence[int] = (6, 12, 18, 24),
    feature_map_layer: Sequence[int] = (0, 1, 2, 3),
    sigma: int = 4,
    device: str = "cpu",
    report_path: Optional[str] = None,
    feature_tol: float = 1e-6,
    map_tol: float = 1e-5,
    score_tol: float = 1e-5,
    pro_tol: float = 1e-12,
    simulate_perturbation_head: Optional[str] = None,
) -> Dict[str, Any]:
    """Mandatory 8-real-image equivalence gate for Phase 2 FT+/CLIP+ shared-backbone evaluation."""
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
    active_heads = list(heads_modules.keys())
    any_tta = any(bool(head_inference_configs.get(h, {}).get("use_hflip_tta", False)) for h in active_heads)

    shared_cache: List[Tuple[Dict[str, Any], np.ndarray, Dict[str, Any], Optional[Dict[str, Any]]]] = []
    for meta_rec in selected:
        ix = meta_rec["dataset_index"]
        it = dataset[ix]
        img_t = it["img"].unsqueeze(0).to(device)
        mask_b = (it["img_mask"] > 0.5).float().detach().cpu().numpy().reshape(image_size, image_size)
        s_orig, s_flip = encode_shared_backbone_with_optional_tta(
            clip_model, img_t, features_list=features_list, average_neighbor_fn=avg_fn, use_hflip_tta=any_tta
        )
        shared_cache.append((meta_rec, mask_b, s_orig, s_flip))

    max_feat_diff = 0.0
    per_head_stats: Dict[str, Dict[str, Any]] = {}
    for head in active_heads:
        h_cfg = head_inference_configs.get(head, {})
        max_map_diff = 0.0
        max_score_diff = 0.0
        max_ycls_diff = 0.0
        masks_8: List[np.ndarray] = []
        amaps_b_8: List[np.ndarray] = []

        for pos, (meta_rec, mask_b, s_orig, s_flip) in enumerate(shared_cache):
            ix = meta_rec["dataset_index"]
            img_t = dataset[ix]["img"].unsqueeze(0).to(device)
            res_a = _unshared_reference_phase2_head(
                head=head,
                img_tensor=img_t,
                clip_model=clip_model,
                cache_keys=cache_keys,
                cache_values=cache_values,
                cache_keys_patch=cache_keys_patch,
                cache_values_patch=cache_values_patch,
                head_modules=heads_modules[head],
                repo_imports=repo_imports,
                features_list=features_list,
                feature_map_layer=feature_map_layer,
                image_size=image_size,
                sigma=sigma,
                head_infer_cfg=h_cfg,
                device=device,
            )
            for fkey in ("image_features_norm", "patch_f_bia", "patch_projection_norm"):
                max_feat_diff = max(
                    max_feat_diff, float(torch.max(torch.abs(res_a["shared_orig"][fkey] - s_orig[fkey])).item())
                )

            res_b = forward_head_from_shared_phase2(
                head=head,
                shared_orig=s_orig,
                shared_hflip=s_flip if bool(h_cfg.get("use_hflip_tta", False)) else None,
                clip_model=clip_model,
                cache_keys=cache_keys,
                cache_values=cache_values,
                cache_keys_patch=cache_keys_patch,
                cache_values_patch=cache_values_patch,
                head_modules=heads_modules[head],
                repo_imports=repo_imports,
                feature_map_layer=feature_map_layer,
                image_size=image_size,
                sigma=sigma,
                k=float(h_cfg.get("k", 0.5)),
                top_m=h_cfg.get("top_m"),
                use_hflip_tta=bool(h_cfg.get("use_hflip_tta", False)),
                top_percentiles=tuple(h_cfg.get("top_percentiles", (0.01,))),
                percentile_weights=h_cfg.get("percentile_weights"),
                device=device,
            )
            amap_b = res_b["amap"].reshape(image_size, image_size)
            if simulate_perturbation_head == head and pos == 0:
                amap_b = amap_b + np.float32(0.05)
            amap_a = res_a["amap"].reshape(image_size, image_size)
            if not (np.all(np.isfinite(amap_a)) and np.all(np.isfinite(amap_b))):
                raise SharedBackboneEquivalenceError(f"[{head}] Non-finite anomaly map at idx={ix}")

            max_map_diff = max(max_map_diff, float(np.max(np.abs(amap_a - amap_b))))
            max_score_diff = max(max_score_diff, abs(res_a["fused_score"] - res_b["fused_score"]))
            max_ycls_diff = max(max_ycls_diff, abs(res_a["y_cls"] - res_b["y_cls"]))
            masks_8.append(mask_b.astype(np.uint8))
            amaps_b_8.append(amap_b)

        masks_arr = np.stack(masks_8, axis=0)
        amaps_arr = np.stack(amaps_b_8, axis=0)
        pro_delta: Optional[float] = None
        if int((masks_arr > 0).sum()) > 0 and int((masks_arr == 0).sum()) > 0:
            p_ref = cal_pro_official_reference(masks_arr, amaps_arr, max_step=200, expect_fpr=0.3)
            p_fast = cal_pro_official_prelabeled_exact(masks_arr, amaps_arr, max_step=200, expect_fpr=0.3)
            if isinstance(p_ref, float) and isinstance(p_fast, float):
                pro_delta = abs(p_ref - p_fast)
                if pro_delta > pro_tol:
                    raise SharedBackboneEquivalenceError(f"[{head}] PRO canary delta={pro_delta:.3e} > {pro_tol:.1e}")

        per_head_stats[head] = {
            "max_map_abs_diff": max_map_diff,
            "max_fused_score_abs_diff": max_score_diff,
            "max_y_cls_abs_diff": max_ycls_diff,
            "official_pro_canary_abs_diff": pro_delta,
            "inference_config": h_cfg,
        }

    failures: List[str] = []
    if max_feat_diff > feature_tol:
        failures.append(f"Shared backbone feature diff={max_feat_diff:.3e} > {feature_tol:.1e}")
    for head, st in per_head_stats.items():
        if st["max_map_abs_diff"] > map_tol:
            failures.append(f"[{head}] map diff={st['max_map_abs_diff']:.3e} > {map_tol:.1e}")
        if st["max_fused_score_abs_diff"] > score_tol:
            failures.append(f"[{head}] score diff={st['max_fused_score_abs_diff']:.3e} > {score_tol:.1e}")

    report = {
        "schema_version": "mrad_phase2_shared_backbone_gate_v1",
        "checked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "status": "FAIL" if failures else "PASS",
        "active_heads": active_heads,
        "selected_8_images": selected,
        "max_feature_abs_diff": max_feat_diff,
        "per_head": per_head_stats,
        "failures": failures,
    }
    if report_path:
        atomic_json_dump(report_path, report)
    if failures:
        raise SharedBackboneEquivalenceError(
            "MANDATORY PHASE 2 8-IMAGE EQUIVALENCE GATE FAILED:\n  - " + "\n  - ".join(failures)
        )
    return report


# ---------------------------------------------------------------------------
# Phase 2 Multi-Head Shared-Backbone Dataset Evaluator (FT+ & CLIP+ ONLY)
# ---------------------------------------------------------------------------

def evaluate_dataset_phase2(
    *,
    dataset_name: str,
    dataset: Any,
    dataset_audit: Dict[str, Any],
    out_dir: str,
    exp_tag: str,
    clip_model: torch.nn.Module,
    cache_tuple: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    heads_modules: Dict[str, Optional[Dict[str, Any]]],
    head_inference_configs: Dict[str, Dict[str, Any]],
    ckpt_shas: Dict[str, Optional[str]],
    repo_imports: Dict[str, Any],
    features_list: Sequence[int] = (6, 12, 18, 24),
    feature_map_layer: Sequence[int] = (0, 1, 2, 3),
    image_size: int = 518,
    sigma: int = 4,
    device: str = "cpu",
    async_workers: int = 1,
    async_inflight: int = 1,
    executor_kind: str = "thread",
    save_heatmap_pack: bool = True,
    heatmap_pack_size: int = 256,
    heatmap_max_samples: int = 24,
    git_commit: str = PINNED_COMMIT,
    clip_weights_sha256: str = CLIP_SHA256,
) -> Dict[str, Any]:
    """Evaluate active Phase 2 heads (e.g., FT+ and CLIP+ ONLY, skipping TF) + optional heatmap pack."""
    os.makedirs(out_dir, exist_ok=True)
    heads = list(heads_modules.keys())
    has_img_lbl = bool(dataset_audit.get("observed_has_image_labels", True))
    has_px_masks = bool(dataset_audit.get("observed_has_pixel_masks", True))
    paper_comparable = bool(dataset_audit.get("paper_comparable", False))
    comparability_note = str(dataset_audit.get("comparability_note", ""))
    split_cmp = str(dataset_audit.get("split_comparison_status", "UNSPECIFIED"))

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
    any_tta = any(bool(head_inference_configs.get(h, {}).get("use_hflip_tta", False)) for h in heads)

    cat_indices: Dict[str, List[int]] = {c: [] for c in dataset.obj_list}
    if hasattr(dataset, "data_all"):
        for idx, rec in enumerate(dataset.data_all):
            cat_indices.setdefault(str(rec["cls_name"]), []).append(idx)
    else:
        for idx in range(len(dataset)):
            cat_indices.setdefault(str(dataset[idx]["cls_name"]), []).append(idx)

    heatmap_collector = (
        HeatmapPackCollector(
            dataset_name=dataset_name,
            heads=heads,
            pack_size=heatmap_pack_size,
            max_total_samples=heatmap_max_samples,
        )
        if save_heatmap_pack
        else None
    )

    expected_counts: Dict[str, Dict[str, int]] = {h: {} for h in heads}
    all_scores_by_head: Dict[str, List[Dict[str, Any]]] = {h: [] for h in heads}
    t_start = time.perf_counter()

    if str(device).startswith("cuda") and torch.cuda.is_available():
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
            gt_labels_cat: List[int] = []
            gt_masks_cat: List[np.ndarray] = []
            pred_scores_cat: Dict[str, List[float]] = {h: [] for h in heads}
            amaps_cat: Dict[str, List[np.ndarray]] = {h: [] for h in heads}

            with torch.inference_mode():
                for ds_idx in idxs:
                    item = dataset[ds_idx]
                    img_t = item["img"].unsqueeze(0).to(device, non_blocking=str(device).startswith("cuda"))
                    lab = int(item["anomaly"])
                    gt_labels_cat.append(lab)
                    mk_np: Optional[np.ndarray] = None
                    if has_px_masks:
                        mk_np = (item["img_mask"] > 0.5).numpy().reshape(image_size, image_size).astype(np.uint8)
                        gt_masks_cat.append(mk_np)

                    try:
                        s_orig, s_flip = encode_shared_backbone_with_optional_tta(
                            clip_model,
                            img_t,
                            features_list=features_list,
                            average_neighbor_fn=avg_fn,
                            use_hflip_tta=any_tta,
                        )
                    except RuntimeError as exc:
                        if "out of memory" in str(exc).lower() and str(device).startswith("cuda"):
                            torch.cuda.empty_cache()
                            gc.collect()
                            s_orig, s_flip = encode_shared_backbone_with_optional_tta(
                                clip_model,
                                img_t,
                                features_list=features_list,
                                average_neighbor_fn=avg_fn,
                                use_hflip_tta=any_tta,
                            )
                        else:
                            raise

                    per_head_outputs: Dict[str, Dict[str, Any]] = {}
                    sid = str(item.get("sample_id") or f"{dataset_name}:{cat}:{ds_idx}")
                    im_p = str(item.get("img_path", ""))
                    for h in heads:
                        h_cfg = head_inference_configs.get(h, {})
                        h_res = forward_head_from_shared_phase2(
                            head=h,
                            shared_orig=s_orig,
                            shared_hflip=s_flip if bool(h_cfg.get("use_hflip_tta", False)) else None,
                            clip_model=clip_model,
                            cache_keys=cache_keys,
                            cache_values=cache_values,
                            cache_keys_patch=cache_keys_patch,
                            cache_values_patch=cache_values_patch,
                            head_modules=heads_modules[h],
                            repo_imports=repo_imports,
                            feature_map_layer=feature_map_layer,
                            image_size=image_size,
                            sigma=sigma,
                            k=float(h_cfg.get("k", 0.5)),
                            top_m=h_cfg.get("top_m"),
                            use_hflip_tta=bool(h_cfg.get("use_hflip_tta", False)),
                            top_percentiles=tuple(h_cfg.get("top_percentiles", (0.01,))),
                            percentile_weights=h_cfg.get("percentile_weights"),
                            device=device,
                        )
                        per_head_outputs[h] = h_res
                        pred_scores_cat[h].append(h_res["fused_score"])
                        if has_px_masks:
                            amaps_cat[h].append(h_res["amap"].reshape(image_size, image_size))
                        all_scores_by_head[h].append({
                            "global_idx": global_seq,
                            "sample_id": sid,
                            "cls": cat,
                            "label": lab,
                            "img_path": im_p,
                            "score": h_res["fused_score"],
                            "y_cls": h_res["y_cls"],
                            "topk_mean": h_res["topk_mean"],
                            "topk_0p5": h_res["topk_0p5"],
                            "topk_1p0": h_res["topk_1p0"],
                            "topk_2p0": h_res["topk_2p0"],
                        })

                    if heatmap_collector is not None:
                        heatmap_collector.consider(
                            sample_id=sid,
                            cls_name=cat,
                            label=lab,
                            img_path=im_p,
                            fallback_tensor=item["img"],
                            gt_mask_2d=mk_np,
                            per_head_outputs=per_head_outputs,
                        )
                    global_seq += 1

            masks_cat_arr = np.stack(gt_masks_cat, axis=0) if has_px_masks else None
            for h_idx, h in enumerate(heads):
                expected_counts[h][cat] = len(idxs)
                amaps_arr = np.stack(amaps_cat[h], axis=0) if has_px_masks else None
                async_eval.submit_category(
                    head=h,
                    category=cat,
                    gt_labels=gt_labels_cat,
                    pred_scores=pred_scores_cat[h],
                    gt_masks=masks_cat_arr,
                    anomaly_maps=amaps_arr,
                    has_pixel_masks=has_px_masks,
                    amaps_f64=None,
                    strict_native_adeval=False,
                    verify_official_pro_canary=bool(h_idx == 0 and cat == dataset.obj_list[0]),
                )

            del gt_masks_cat, amaps_cat, masks_cat_arr
            gc.collect()

        cat_results = async_eval.gather_all(expected_counts_by_head=expected_counts)

    wall_s = round(time.perf_counter() - t_start, 3)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 2)
        if (str(device).startswith("cuda") and torch.cuda.is_available())
        else 0.0
    )

    heatmap_manifest: Optional[Dict[str, Any]] = None
    if heatmap_collector is not None:
        heatmap_manifest = heatmap_collector.finalize_and_save(os.path.join(out_dir, "heatmap_pack"))

    head_metric_files: Dict[str, str] = {}
    head_summaries: Dict[str, Any] = {}
    for h in heads:
        cat_res_h = cat_results.get(h, {})
        per_cat_metrics: Dict[str, Dict[str, Any]] = {}
        f2_diags: Dict[str, Any] = {}
        for cat in sorted(cat_res_h.keys()):
            res = cat_res_h[cat]
            per_cat_metrics[cat] = res["metrics"]
            if res.get("diagnostic_only") is not None:
                f2_diags[cat] = res["diagnostic_only"]

        mean_14, std_14 = aggregate_macro_metrics(
            cat_res_h, has_image_labels=has_img_lbl, has_pixel_masks=has_px_masks
        )
        scores_h = all_scores_by_head[h]
        all_lbls = [int(r["label"]) for r in scores_h]
        all_scs = [float(r["score"]) for r in scores_h]
        pooled: Dict[str, Any] = {}
        if has_img_lbl and len(set(all_lbls)) >= 2:
            pooled.update(compute_image_metrics_dict(all_lbls, all_scs))
        else:
            for m in IMAGE_METRICS:
                pooled[m] = NA_PIXEL_ONLY
        for m in PIXEL_METRICS:
            pooled[m] = NA_IMAGE_ONLY if not has_px_masks else "macro_primary"

        # Mean 200-grid FPR coverage across categories for F2-aware selection guardrail
        cov_vals: List[float] = []
        for d in f2_diags.values():
            gdiag = d.get("official_200grid_diagnostics") if isinstance(d, dict) else None
            if isinstance(gdiag, dict) and isinstance(gdiag.get("fpr_max"), (int, float)):
                cov_vals.append(min(100.0, (float(gdiag["fpr_max"]) / 0.30) * 100.0))
        mean_cov_pct = round(float(np.mean(cov_vals)), 2) if cov_vals else None

        h_tag = h.replace("-", "_")
        scores_path = os.path.join(out_dir, f"scores_{h_tag}.json")
        f2_path = os.path.join(out_dir, f"f2_pro_diagnostics_{h_tag}.json")
        metrics_path = os.path.join(out_dir, f"metrics_14_{h_tag}.json")

        atomic_json_dump(scores_path, scores_h)
        atomic_json_dump(
            f2_path,
            {"dataset": dataset_name, "head": h, "per_category": f2_diags, "mean_200grid_fpr_coverage_pct": mean_cov_pct},
        )
        payload = {
            "schema_version": "mrad_phase2_metrics14_v1",
            "evaluated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "exp_tag": exp_tag,
            "dataset": dataset_name,
            "head": h,
            "checkpoint_sha256": ckpt_shas.get(h),
            "inference_config": head_inference_configs.get(h, {}),
            "dataset_manifest_hash": dataset_audit.get("dataset_manifest_hash", "unprovided"),
            "split_comparison_status": split_cmp,
            "paper_comparable": paper_comparable,
            "comparability_note": comparability_note,
            "git_commit": git_commit,
            "clip_weights_sha256": clip_weights_sha256,
            "n_samples": len(scores_h),
            "n_categories": len(per_cat_metrics),
            "wall_time_s": wall_s,
            "peak_vram_mb": peak_vram_mb,
            "mean_200grid_fpr_coverage_pct": mean_cov_pct,
            "macro_mean": mean_14,
            "macro_std": std_14,
            "pooled_metrics": pooled,
            "per_category": per_cat_metrics,
            "scores_sha256": sha256_file(scores_path),
            "f2_diagnostics_sha256": sha256_file(f2_path),
        }
        atomic_json_dump(metrics_path, payload)
        head_metric_files[h] = metrics_path
        head_summaries[h] = {
            "macro_mean": mean_14,
            "mean_200grid_fpr_coverage_pct": mean_cov_pct,
            "metrics_path": metrics_path,
            "scores_path": scores_path,
        }

    comp_path = os.path.join(out_dir, f"{dataset_name}_completion.json")
    comp_manifest = {
        "schema_version": "mrad_phase2_dataset_completion_v1",
        "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "status": "COMPLETE",
        "exp_tag": exp_tag,
        "dataset": dataset_name,
        "heads": heads,
        "dataset_manifest_hash": dataset_audit.get("dataset_manifest_hash", "unprovided"),
        "split_comparison_status": split_cmp,
        "paper_comparable": paper_comparable,
        "comparability_note": comparability_note,
        "head_inference_configs": head_inference_configs,
        "checkpoint_shas": ckpt_shas,
        "head_metric_files": head_metric_files,
        "heatmap_pack_samples": heatmap_manifest["total_saved_samples"] if heatmap_manifest else 0,
        "heatmap_pack_bytes": heatmap_manifest["total_pack_bytes"] if heatmap_manifest else 0,
        "shared_wall_time_s": wall_s,
        "peak_vram_mb": peak_vram_mb,
        "git_commit": git_commit,
        "clip_weights_sha256": clip_weights_sha256,
    }
    atomic_json_dump(comp_path, comp_manifest)

    gc.collect()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "completion": comp_manifest,
        "heads": head_summaries,
        "heatmap_pack": heatmap_manifest,
    }


# ---------------------------------------------------------------------------
# Zero-GPU CPU Re-Scoring for Ablation (d) Multi-Percentile / Fusion Weight k
# ---------------------------------------------------------------------------

def rescore_image_fusion_cpu(
    base_metrics_payload: Dict[str, Any],
    base_scores: Sequence[Dict[str, Any]],
    *,
    k: float,
    top_percentiles: Sequence[float] = (0.01,),
    percentile_weights: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Recompute exact image-level macro metrics on CPU from saved topk_0p5/1p0/2p0 & y_cls (0 GPU!).

    Pixel metrics are mathematically identical because image-score fusion does not alter 2D maps.
    """
    pcts = [float(p) for p in top_percentiles]
    if percentile_weights is None:
        wts = [1.0 / float(len(pcts))] * len(pcts)
    else:
        wts = [float(x) for x in percentile_weights]
        s = sum(wts)
        wts = [x / s for x in wts]

    key_map = {0.005: "topk_0p5", 0.01: "topk_1p0", 0.02: "topk_2p0"}
    by_cat_lbl: Dict[str, List[int]] = {}
    by_cat_sc: Dict[str, List[float]] = {}
    for rec in base_scores:
        cat = str(rec["cls"])
        by_cat_lbl.setdefault(cat, []).append(int(rec["label"]))
        tk = 0.0
        for p, w in zip(pcts, wts):
            rk = next((v for pv, v in key_map.items() if abs(p - pv) < 1e-9), None)
            if rk is None or rk not in rec:
                raise KeyError(f"Missing saved percentile {p} ({rk}) in score record for CPU re-scoring")
            tk += w * float(rec[rk])
        fused = (1.0 - float(k)) * tk + float(k) * float(rec["y_cls"])
        by_cat_sc.setdefault(cat, []).append(float(fused))

    new_per_cat = copy.deepcopy(base_metrics_payload["per_category"])
    for cat, lbls in by_cat_lbl.items():
        if len(set(lbls)) >= 2:
            im_m = compute_image_metrics_dict(lbls, by_cat_sc[cat])
            new_per_cat[cat].update(im_m)
    has_px = any(isinstance(v.get("Pixel AUROC"), (int, float)) for v in new_per_cat.values())
    mean_14, std_14 = aggregate_macro_metrics(
        {c: {"metrics": m} for c, m in new_per_cat.items()},
        has_image_labels=True,
        has_pixel_masks=has_px,
    )
    out = copy.deepcopy(base_metrics_payload)
    out["per_category"] = new_per_cat
    out["macro_mean"] = mean_14
    out["macro_std"] = std_14
    out["inference_config"] = dict(out.get("inference_config", {}))
    out["inference_config"].update({
        "k": float(k),
        "top_percentiles": list(pcts),
        "percentile_weights": list(wts),
        "rescored_on_cpu": True,
    })
    return out


# ---------------------------------------------------------------------------
# Pre-Registered Phase 2 Ablation Grid & Auxiliary Validation Screening Runner
# ---------------------------------------------------------------------------

def get_default_phase2_ablation_grid(aux_dataset: str) -> List[Dict[str, Any]]:
    """Return the pre-registered Phase 2 ablation grid strictly separating Protocol-Bundle vs 1-Factor runs."""
    aux = str(aux_dataset).strip().lower()
    return [
        # --- MRAD-FT Fast Track (1 epoch each) ---
        {
            "name": "ft_ctrl_paper_exact",
            "model_type": "mrad-ft",
            "category": "BASELINE_CONTROL",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": True,
            "use_ema": False,
            "top_m_train": None,
            "top_m_infer": None,
            "use_hflip_tta": False,
            "top_percentiles": [0.01],
            "percentile_weights": [1.0],
            "k": 0.5,
            "seed": 111,
            "num_changed_factors": 0,
            "reuse_ckpt_from": None,
            "cpu_rescore_from": None,
            "aux_dataset": aux,
        },
        {
            "name": "ft_bundle_repo_default",
            "model_type": "mrad-ft",
            "category": "PROTOCOL_BUNDLE_COMPARISON",
            "protocol": "repo_default",
            "learning_rate": 4e-4,
            "cls_loss": "ce",
            "use_ft_scheduler": True,
            "use_ema": False,
            "top_m_train": None,
            "top_m_infer": None,
            "use_hflip_tta": False,
            "top_percentiles": [0.01],
            "percentile_weights": [1.0],
            "k": 0.7,
            "seed": 111,
            "num_changed_factors": 3,
            "reuse_ckpt_from": None,
            "cpu_rescore_from": None,
            "aux_dataset": aux,
        },
        {
            "name": "ft_ablation_a_no_cosine",
            "model_type": "mrad-ft",
            "category": "ONE_FACTOR_A_SCHEDULER_F4",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": False,
            "use_ema": False,
            "top_m_train": None,
            "top_m_infer": None,
            "use_hflip_tta": False,
            "top_percentiles": [0.01],
            "percentile_weights": [1.0],
            "k": 0.5,
            "seed": 111,
            "num_changed_factors": 1,
            "reuse_ckpt_from": None,
            "cpu_rescore_from": None,
            "aux_dataset": aux,
        },
        {
            "name": "ft_ablation_a_s222_cosine",
            "model_type": "mrad-ft",
            "category": "ONE_FACTOR_A_SCHEDULER_F4_SEED222",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": True,
            "use_ema": False,
            "top_m_train": None,
            "top_m_infer": None,
            "use_hflip_tta": False,
            "top_percentiles": [0.01],
            "percentile_weights": [1.0],
            "k": 0.5,
            "seed": 222,
            "num_changed_factors": 1,
            "reuse_ckpt_from": None,
            "cpu_rescore_from": None,
            "aux_dataset": aux,
        },
        {
            "name": "ft_ablation_a_s222_no_cosine",
            "model_type": "mrad-ft",
            "category": "ONE_FACTOR_A_SCHEDULER_F4_SEED222",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": False,
            "use_ema": False,
            "top_m_train": None,
            "top_m_infer": None,
            "use_hflip_tta": False,
            "top_percentiles": [0.01],
            "percentile_weights": [1.0],
            "k": 0.5,
            "seed": 222,
            "num_changed_factors": 1,
            "reuse_ckpt_from": None,
            "cpu_rescore_from": None,
            "aux_dataset": aux,
        },
        {
            "name": "ft_ablation_b_warmup_ema",
            "model_type": "mrad-ft",
            "category": "ONE_FACTOR_B_WARMUP_EMA",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": True,
            "use_ema": True,
            "ema_decay_min": 0.90,
            "ema_decay_max": 0.995,
            "ema_warmup_steps": 100,
            "top_m_train": None,
            "top_m_infer": None,
            "use_hflip_tta": False,
            "top_percentiles": [0.01],
            "percentile_weights": [1.0],
            "k": 0.5,
            "seed": 111,
            "num_changed_factors": 1,
            "reuse_ckpt_from": None,
            "cpu_rescore_from": None,
            "aux_dataset": aux,
        },
        {
            "name": "ft_ablation_c_hflip_tta",
            "model_type": "mrad-ft",
            "category": "ONE_FACTOR_C_HFLIP_TTA_2X",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": True,
            "use_ema": False,
            "top_m_train": None,
            "top_m_infer": None,
            "use_hflip_tta": True,
            "top_percentiles": [0.01],
            "percentile_weights": [1.0],
            "k": 0.5,
            "seed": 111,
            "num_changed_factors": 1,
            "reuse_ckpt_from": "ft_ctrl_paper_exact",
            "cpu_rescore_from": None,
            "aux_dataset": aux,
        },
        {
            "name": "ft_ablation_d_multiperc_k05",
            "model_type": "mrad-ft",
            "category": "ONE_FACTOR_D_MULTI_PERCENTILE",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": True,
            "use_ema": False,
            "top_m_train": None,
            "top_m_infer": None,
            "use_hflip_tta": False,
            "top_percentiles": [0.005, 0.01, 0.02],
            "percentile_weights": [0.3333333333, 0.3333333333, 0.3333333333],
            "k": 0.5,
            "seed": 111,
            "num_changed_factors": 1,
            "reuse_ckpt_from": "ft_ctrl_paper_exact",
            "cpu_rescore_from": "ft_ctrl_paper_exact",
            "aux_dataset": aux,
        },
        {
            "name": "ft_ablation_d_multiperc_k07",
            "model_type": "mrad-ft",
            "category": "ONE_FACTOR_D_MULTI_PERCENTILE",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": True,
            "use_ema": False,
            "top_m_train": None,
            "top_m_infer": None,
            "use_hflip_tta": False,
            "top_percentiles": [0.005, 0.01, 0.02],
            "percentile_weights": [0.3333333333, 0.3333333333, 0.3333333333],
            "k": 0.7,
            "seed": 111,
            "num_changed_factors": 2,
            "reuse_ckpt_from": "ft_ctrl_paper_exact",
            "cpu_rescore_from": "ft_ctrl_paper_exact",
            "aux_dataset": aux,
        },
        {
            "name": "ft_ablation_d_single_k07",
            "model_type": "mrad-ft",
            "category": "ONE_FACTOR_D_FUSION_K07",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": True,
            "use_ema": False,
            "top_m_train": None,
            "top_m_infer": None,
            "use_hflip_tta": False,
            "top_percentiles": [0.01],
            "percentile_weights": [1.0],
            "k": 0.7,
            "seed": 111,
            "num_changed_factors": 1,
            "reuse_ckpt_from": "ft_ctrl_paper_exact",
            "cpu_rescore_from": "ft_ctrl_paper_exact",
            "aux_dataset": aux,
        },
        {
            "name": "ft_ablation_e_infer_topm_64",
            "model_type": "mrad-ft",
            "category": "ONE_FACTOR_E_TOPM_INFER_ONLY",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": True,
            "use_ema": False,
            "top_m_train": None,
            "top_m_infer": 64,
            "use_hflip_tta": False,
            "top_percentiles": [0.01],
            "percentile_weights": [1.0],
            "k": 0.5,
            "seed": 111,
            "num_changed_factors": 1,
            "reuse_ckpt_from": "ft_ctrl_paper_exact",
            "cpu_rescore_from": None,
            "aux_dataset": aux,
        },
        {
            "name": "ft_ablation_e_infer_topm_128",
            "model_type": "mrad-ft",
            "category": "ONE_FACTOR_E_TOPM_INFER_ONLY",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": True,
            "use_ema": False,
            "top_m_train": None,
            "top_m_infer": 128,
            "use_hflip_tta": False,
            "top_percentiles": [0.01],
            "percentile_weights": [1.0],
            "k": 0.5,
            "seed": 111,
            "num_changed_factors": 1,
            "reuse_ckpt_from": "ft_ctrl_paper_exact",
            "cpu_rescore_from": None,
            "aux_dataset": aux,
        },
        {
            "name": "ft_ablation_e_infer_topm_256",
            "model_type": "mrad-ft",
            "category": "ONE_FACTOR_E_TOPM_INFER_ONLY",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": True,
            "use_ema": False,
            "top_m_train": None,
            "top_m_infer": 256,
            "use_hflip_tta": False,
            "top_percentiles": [0.01],
            "percentile_weights": [1.0],
            "k": 0.5,
            "seed": 111,
            "num_changed_factors": 1,
            "reuse_ckpt_from": "ft_ctrl_paper_exact",
            "cpu_rescore_from": None,
            "aux_dataset": aux,
        },
        {
            "name": "ft_ablation_e_matched_topm_64",
            "model_type": "mrad-ft",
            "category": "ONE_FACTOR_E_TOPM_MATCHED",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": True,
            "use_ema": False,
            "top_m_train": 64,
            "top_m_infer": 64,
            "use_hflip_tta": False,
            "top_percentiles": [0.01],
            "percentile_weights": [1.0],
            "k": 0.5,
            "seed": 111,
            "num_changed_factors": 1,
            "reuse_ckpt_from": None,
            "cpu_rescore_from": None,
            "aux_dataset": aux,
        },
        {
            "name": "ft_ablation_e_matched_topm_128",
            "model_type": "mrad-ft",
            "category": "ONE_FACTOR_E_TOPM_MATCHED",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": True,
            "use_ema": False,
            "top_m_train": 128,
            "top_m_infer": 128,
            "use_hflip_tta": False,
            "top_percentiles": [0.01],
            "percentile_weights": [1.0],
            "k": 0.5,
            "seed": 111,
            "num_changed_factors": 1,
            "reuse_ckpt_from": None,
            "cpu_rescore_from": None,
            "aux_dataset": aux,
        },
        {
            "name": "ft_ablation_e_matched_topm_256",
            "model_type": "mrad-ft",
            "category": "ONE_FACTOR_E_TOPM_MATCHED",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": True,
            "use_ema": False,
            "top_m_train": 256,
            "top_m_infer": 256,
            "use_hflip_tta": False,
            "top_percentiles": [0.01],
            "percentile_weights": [1.0],
            "k": 0.5,
            "seed": 111,
            "num_changed_factors": 1,
            "reuse_ckpt_from": None,
            "cpu_rescore_from": None,
            "aux_dataset": aux,
        },
        # --- MRAD-CLIP Stage (1 FT + 5 CLIP epochs) ---
        {
            "name": "clip_ctrl_paper_exact",
            "model_type": "mrad-clip",
            "category": "BASELINE_CONTROL",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": False,
            "use_clip_scheduler": False,
            "use_ema": False,
            "top_m_train": None,
            "top_m_infer": None,
            "use_hflip_tta": False,
            "top_percentiles": [0.01],
            "percentile_weights": [1.0],
            "k": 0.5,
            "seed": 111,
            "num_changed_factors": 0,
            "reuse_ckpt_from": None,
            "cpu_rescore_from": None,
            "aux_dataset": aux,
        },
        {
            "name": "clip_bundle_repo_default",
            "model_type": "mrad-clip",
            "category": "PROTOCOL_BUNDLE_COMPARISON",
            "protocol": "repo_default",
            "learning_rate": 4e-4,
            "cls_loss": "ce",
            "use_ft_scheduler": False,
            "use_clip_scheduler": False,
            "use_ema": False,
            "top_m_train": None,
            "top_m_infer": None,
            "use_hflip_tta": False,
            "top_percentiles": [0.01],
            "percentile_weights": [1.0],
            "k": 0.7,
            "seed": 111,
            "num_changed_factors": 3,
            "reuse_ckpt_from": None,
            "cpu_rescore_from": None,
            "aux_dataset": aux,
        },
        {
            "name": "clip_ablation_a_stage1_cosine",
            "model_type": "mrad-clip",
            "category": "ONE_FACTOR_A_SCHEDULER_F4",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": True,
            "use_clip_scheduler": False,
            "use_ema": False,
            "top_m_train": None,
            "top_m_infer": None,
            "use_hflip_tta": False,
            "top_percentiles": [0.01],
            "percentile_weights": [1.0],
            "k": 0.5,
            "seed": 111,
            "num_changed_factors": 1,
            "reuse_ckpt_from": None,
            "cpu_rescore_from": None,
            "aux_dataset": aux,
        },
        {
            "name": "clip_ablation_b_warmup_ema",
            "model_type": "mrad-clip",
            "category": "ONE_FACTOR_B_WARMUP_EMA",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": False,
            "use_clip_scheduler": False,
            "use_ema": True,
            "ema_decay_min": 0.90,
            "ema_decay_max": 0.995,
            "ema_warmup_steps": 100,
            "top_m_train": None,
            "top_m_infer": None,
            "use_hflip_tta": False,
            "top_percentiles": [0.01],
            "percentile_weights": [1.0],
            "k": 0.5,
            "seed": 111,
            "num_changed_factors": 1,
            "reuse_ckpt_from": None,
            "cpu_rescore_from": None,
            "aux_dataset": aux,
        },
        {
            "name": "clip_ablation_c_hflip_tta",
            "model_type": "mrad-clip",
            "category": "ONE_FACTOR_C_HFLIP_TTA_2X",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": False,
            "use_clip_scheduler": False,
            "use_ema": False,
            "top_m_train": None,
            "top_m_infer": None,
            "use_hflip_tta": True,
            "top_percentiles": [0.01],
            "percentile_weights": [1.0],
            "k": 0.5,
            "seed": 111,
            "num_changed_factors": 1,
            "reuse_ckpt_from": "clip_ctrl_paper_exact",
            "cpu_rescore_from": None,
            "aux_dataset": aux,
        },
        {
            "name": "clip_ablation_d_multiperc_k05",
            "model_type": "mrad-clip",
            "category": "ONE_FACTOR_D_MULTI_PERCENTILE",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": False,
            "use_clip_scheduler": False,
            "use_ema": False,
            "top_m_train": None,
            "top_m_infer": None,
            "use_hflip_tta": False,
            "top_percentiles": [0.005, 0.01, 0.02],
            "percentile_weights": [0.3333333333, 0.3333333333, 0.3333333333],
            "k": 0.5,
            "seed": 111,
            "num_changed_factors": 1,
            "reuse_ckpt_from": "clip_ctrl_paper_exact",
            "cpu_rescore_from": "clip_ctrl_paper_exact",
            "aux_dataset": aux,
        },
        {
            "name": "clip_ablation_d_multiperc_k07",
            "model_type": "mrad-clip",
            "category": "ONE_FACTOR_D_MULTI_PERCENTILE",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": False,
            "use_clip_scheduler": False,
            "use_ema": False,
            "top_m_train": None,
            "top_m_infer": None,
            "use_hflip_tta": False,
            "top_percentiles": [0.005, 0.01, 0.02],
            "percentile_weights": [0.3333333333, 0.3333333333, 0.3333333333],
            "k": 0.7,
            "seed": 111,
            "num_changed_factors": 2,
            "reuse_ckpt_from": "clip_ctrl_paper_exact",
            "cpu_rescore_from": "clip_ctrl_paper_exact",
            "aux_dataset": aux,
        },
        {
            "name": "clip_ablation_e_infer_topm_128",
            "model_type": "mrad-clip",
            "category": "ONE_FACTOR_E_TOPM_INFER_ONLY",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": False,
            "use_clip_scheduler": False,
            "use_ema": False,
            "top_m_train": None,
            "top_m_infer": 128,
            "use_hflip_tta": False,
            "top_percentiles": [0.01],
            "percentile_weights": [1.0],
            "k": 0.5,
            "seed": 111,
            "num_changed_factors": 1,
            "reuse_ckpt_from": "clip_ctrl_paper_exact",
            "cpu_rescore_from": None,
            "aux_dataset": aux,
        },
        {
            "name": "clip_ablation_e_infer_topm_256",
            "model_type": "mrad-clip",
            "category": "ONE_FACTOR_E_TOPM_INFER_ONLY",
            "protocol": "paper_exact",
            "learning_rate": 5e-4,
            "cls_loss": "bce",
            "use_ft_scheduler": False,
            "use_clip_scheduler": False,
            "use_ema": False,
            "top_m_train": None,
            "top_m_infer": 256,
            "use_hflip_tta": False,
            "top_percentiles": [0.01],
            "percentile_weights": [1.0],
            "k": 0.5,
            "seed": 111,
            "num_changed_factors": 1,
            "reuse_ckpt_from": "clip_ctrl_paper_exact",
            "cpu_rescore_from": None,
            "aux_dataset": aux,
        },
    ]


def load_head_modules_from_phase2_ckpt(
    *,
    ckpt_path: str,
    model_type: str,
    clip_model: torch.nn.Module,
    patch_in_dim: int,
    img_dim: int,
    repo_imports: Dict[str, Any],
    device: str,
    n_ctx: int = 12,
    depth: int = 9,
    t_n_ctx: int = 4,
) -> Tuple[Dict[str, Any], str]:
    """Instantiate & load Phase 2 checkpoint modules onto target device in eval mode."""
    payload = torch_load_compat(ckpt_path, map_location="cpu")
    MLPCls = repo_imports["MLP"]
    ProjectorCls = repo_imports["Projector"]
    im_proj = MLPCls(d_model=img_dim) if "d_model" in MLPCls.__init__.__code__.co_varnames else MLPCls()
    pt_proj = ProjectorCls(patch_in_dim, img_dim, length=2)
    im_proj.load_state_dict(payload["image_proj"])
    pt_proj.load_state_dict(payload["patch_proj"])
    im_proj.to(device).eval()
    pt_proj.to(device).eval()
    mods: Dict[str, Any] = {"image_proj": im_proj, "patch_proj": pt_proj}

    if model_type == "mrad-clip":
        AnomalyMLPCls = repo_imports["AnomalyMLP"]
        PromptLearnerCls = repo_imports["AnomalyCLIP_PromptLearner"]
        dd = {
            "Prompt_length": int(n_ctx),
            "learnabel_text_embedding_depth": int(depth),
            "learnabel_text_embedding_length": int(t_n_ctx),
        }
        pl = PromptLearnerCls(clip_model.to("cpu"), dd)
        pp = AnomalyMLPCls(d_model=img_dim) if "d_model" in AnomalyMLPCls.__init__.__code__.co_varnames else AnomalyMLPCls()
        pl.load_state_dict(payload["prompt_learner"])
        pp.load_state_dict(payload["prompt_proj"])
        pl.to(device).eval()
        pp.to(device).eval()
        clip_model.to(device)
        mods["prompt_learner"] = pl
        mods["prompt_proj"] = pp
    return mods, sha256_file(ckpt_path)


def run_phase2_aux_screening(
    *,
    aux_dataset: str,
    aux_train_dataset: Any,
    aux_val_dataset: Any,
    aux_val_audit: Dict[str, Any],
    cache_tuple: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    bank_manifest: Dict[str, Any],
    clip_model: torch.nn.Module,
    repo_imports: Dict[str, Any],
    out_root: str,
    ablation_grid: Optional[Sequence[Dict[str, Any]]] = None,
    screen_scope: str = "ft_only",
    explicit_experiments: Optional[Sequence[str]] = None,
    ft_epochs: int = 1,
    clip_epochs: int = 5,
    batch_size: int = 8,
    image_size: int = 518,
    sigma: int = 4,
    device: str = "cpu",
    async_workers: int = 1,
    async_inflight: int = 1,
    executor_kind: str = "thread",
    session_target_hours: float = 4.0,
    drive_backup_dir: Optional[str] = None,
    amp: bool = False,
) -> Dict[str, Any]:
    """Run controlled Phase 2 auxiliary-validation screening with atomic per-experiment resume & leaderboards."""
    os.makedirs(out_root, exist_ok=True)
    all_grid = list(ablation_grid) if ablation_grid is not None else get_default_phase2_ablation_grid(aux_dataset)

    if explicit_experiments:
        exp_set = set(explicit_experiments)
        grid = [e for e in all_grid if e["name"] in exp_set]
    elif screen_scope == "ft_only":
        grid = [e for e in all_grid if e["model_type"] == "mrad-ft"]
    elif screen_scope == "clip_only":
        grid = [e for e in all_grid if e["model_type"] == "mrad-clip"]
    else:
        grid = all_grid

    t_sess0 = time.perf_counter()
    results_by_name: Dict[str, Dict[str, Any]] = {}
    ckpt_paths_by_name: Dict[str, str] = {}
    completed_newly: List[str] = []
    resumed_cached: List[str] = []
    budget_stopped: List[str] = []

    ck, _, pk, _ = cache_tuple
    patch_in_dim, img_dim = int(pk.shape[1]), int(ck.shape[1])

    # Pre-identify which experiments are depended upon by ANY experiment in grid (for resume safety & backup)
    dep_need_scores = {str(e["cpu_rescore_from"]) for e in grid if e.get("cpu_rescore_from")}
    dep_need_ckpt = {str(e["reuse_ckpt_from"]) for e in grid if e.get("reuse_ckpt_from")}
    all_dep_targets = {str(e["cpu_rescore_from"]) for e in all_grid if e.get("cpu_rescore_from")} | {
        str(e["reuse_ckpt_from"]) for e in all_grid if e.get("reuse_ckpt_from")
    }

    # Pre-load any previously completed experiments in out_root (supports partial resume & cross-mount paths)
    for prev_exp in all_grid:
        pname = str(prev_exp["name"])
        p_res = os.path.join(out_root, pname, "screening_result.json")
        if os.path.isfile(p_res):
            try:
                pc = json.load(open(p_res, "r", encoding="utf-8"))
                if pc.get("status") == "COMPLETE" and pc.get("name") == pname:
                    # Portable path fallback if checkpoint/metrics moved across Kaggle/Colab mounts
                    pmtype = str(prev_exp["model_type"])
                    pmtag = pmtype.replace("-", "_")
                    pstem = "mrad_ft_plus" if pmtype == "mrad-ft" else "mrad_clip_plus"
                    local_ckpt = os.path.join(out_root, pname, "ckpt", f"{pstem}_final.pth")
                    if (not pc.get("checkpoint_path") or not os.path.isfile(str(pc["checkpoint_path"]))) and os.path.isfile(local_ckpt):
                        pc["checkpoint_path"] = local_ckpt
                    for m_cand in (
                        os.path.join(out_root, pname, "val_eval", f"metrics_14_{pmtag}.json"),
                        os.path.join(out_root, pname, f"metrics_14_{pmtag}.json"),
                    ):
                        if (not pc.get("metrics_path") or not os.path.isfile(str(pc["metrics_path"]))) and os.path.isfile(m_cand):
                            pc["metrics_path"] = m_cand
                            break
                    for s_cand in (
                        os.path.join(out_root, pname, "val_eval", f"scores_{pmtag}.json"),
                        os.path.join(out_root, pname, f"scores_{pmtag}.json"),
                    ):
                        if (not pc.get("scores_path") or not os.path.isfile(str(pc["scores_path"]))) and os.path.isfile(s_cand):
                            pc["scores_path"] = s_cand
                            break

                    # Resume safety: if an uncompleted experiment depends on pname's raw scores or ckpt,
                    # verify those files actually exist on disk (else skip cache so pname regenerates cleanly!)
                    has_scores = bool(
                        pc.get("metrics_path") and os.path.isfile(str(pc["metrics_path"]))
                        and pc.get("scores_path") and os.path.isfile(str(pc["scores_path"]))
                    )
                    has_ckpt = bool(pc.get("checkpoint_path") and os.path.isfile(str(pc["checkpoint_path"])))
                    if pname in dep_need_scores and not has_scores:
                        print(f"[RESUME SAFETY] Cached {pname} missing val_eval scores/metrics needed for CPU rescore -> will regenerate.")
                        continue
                    if pname in dep_need_ckpt and not has_ckpt:
                        print(f"[RESUME SAFETY] Cached {pname} missing checkpoint needed for downstream reuse -> will regenerate.")
                        continue

                    results_by_name[pname] = pc
                    if has_ckpt:
                        ckpt_paths_by_name[pname] = str(pc["checkpoint_path"])
            except Exception:
                pass

    for exp in grid:
        name = str(exp["name"])
        mtype = str(exp["model_type"])
        exp_dir = os.path.join(out_root, name)
        os.makedirs(exp_dir, exist_ok=True)
        res_path = os.path.join(exp_dir, "screening_result.json")

        if name in results_by_name:
            resumed_cached.append(name)
            continue

        elapsed_h = (time.perf_counter() - t_sess0) / 3600.0
        if session_target_hours > 0 and elapsed_h >= float(session_target_hours) and not exp.get("cpu_rescore_from"):
            budget_stopped.append(name)
            continue

        # Fast path: CPU-only re-scoring for Ablation (d)
        if exp.get("cpu_rescore_from"):
            src_name = str(exp["cpu_rescore_from"])
            if src_name not in results_by_name:
                raise RuntimeError(f"Experiment {name} depends on {src_name} which has not completed yet.")
            src_res = results_by_name[src_name]
            base_m_path = src_res["metrics_path"]
            base_s_path = src_res["scores_path"]
            base_m = json.load(open(base_m_path, "r", encoding="utf-8"))
            base_s = json.load(open(base_s_path, "r", encoding="utf-8"))
            rescored = rescore_image_fusion_cpu(
                base_m,
                base_s,
                k=float(exp["k"]),
                top_percentiles=exp["top_percentiles"],
                percentile_weights=exp.get("percentile_weights"),
            )
            m_out = os.path.join(exp_dir, f"metrics_14_{mtype.replace('-', '_')}.json")
            atomic_json_dump(m_out, rescored)
            rec = {
                "status": "COMPLETE",
                "name": name,
                "model_type": mtype,
                "category": exp["category"],
                "aux_dataset": aux_dataset,
                "config": exp,
                "checkpoint_path": src_res.get("checkpoint_path"),
                "checkpoint_sha256": src_res.get("checkpoint_sha256"),
                "metrics_path": m_out,
                "scores_path": base_s_path,
                "macro_mean": rescored["macro_mean"],
                "mean_200grid_fpr_coverage_pct": rescored.get("mean_200grid_fpr_coverage_pct"),
                "inference_cost_multiplier": 2.0 if exp.get("use_hflip_tta") else 1.0,
                "num_changed_factors": int(exp.get("num_changed_factors", 1)),
            }
            atomic_json_dump(res_path, rec)
            results_by_name[name] = rec
            completed_newly.append(name)
            continue

        # Obtain checkpoint (either reuse baseline control or train on aux_train)
        if exp.get("reuse_ckpt_from"):
            src_name = str(exp["reuse_ckpt_from"])
            ckpt_path = ckpt_paths_by_name.get(src_name)
            if not ckpt_path or not os.path.isfile(ckpt_path):
                raise RuntimeError(f"Experiment {name} requires trained checkpoint from {src_name}, not found.")
        else:
            tr = run_phase2_training(
                exp_tag=f"p2_aux_{aux_dataset}_{name}",
                model_type=mtype,
                aux_dataset=aux_dataset,
                split_kind="aux_train_only",
                save_dir=os.path.join(exp_dir, "ckpt"),
                train_dataset=aux_train_dataset,
                clip_model=clip_model,
                cache_tuple=cache_tuple,
                bank_manifest=bank_manifest,
                repo_imports=repo_imports,
                protocol=str(exp["protocol"]),
                learning_rate=float(exp["learning_rate"]),
                cls_loss=str(exp["cls_loss"]),
                ft_epochs=ft_epochs,
                clip_epochs=clip_epochs if mtype == "mrad-clip" else 0,
                batch_size=batch_size,
                image_size=image_size,
                seed=int(exp["seed"]),
                use_ft_scheduler=bool(exp.get("use_ft_scheduler", True)),
                use_clip_scheduler=bool(exp.get("use_clip_scheduler", False)),
                use_ema=bool(exp.get("use_ema", False)),
                ema_decay_min=float(exp.get("ema_decay_min", 0.90)),
                ema_decay_max=float(exp.get("ema_decay_max", 0.995)),
                ema_warmup_steps=int(exp.get("ema_warmup_steps", 100)),
                top_m_train=exp.get("top_m_train"),
                amp=amp,
                device=device,
                dataset_manifest_hash=str(bank_manifest.get("dataset_manifest_hash", "aux_train")),
            )
            ckpt_path = tr["final_path"]
        ckpt_paths_by_name[name] = ckpt_path

        mods, ckpt_sha = load_head_modules_from_phase2_ckpt(
            ckpt_path=ckpt_path,
            model_type=mtype,
            clip_model=clip_model,
            patch_in_dim=patch_in_dim,
            img_dim=img_dim,
            repo_imports=repo_imports,
            device=device,
        )
        infer_cfg = {
            "k": float(exp["k"]),
            "top_m": exp.get("top_m_infer"),
            "use_hflip_tta": bool(exp.get("use_hflip_tta", False)),
            "top_percentiles": list(exp.get("top_percentiles", [0.01])),
            "percentile_weights": list(exp.get("percentile_weights", [1.0])),
        }
        ev = evaluate_dataset_phase2(
            dataset_name=f"{aux_dataset}_aux_val",
            dataset=aux_val_dataset,
            dataset_audit=aux_val_audit,
            out_dir=os.path.join(exp_dir, "val_eval"),
            exp_tag=f"p2_aux_{aux_dataset}_{name}",
            clip_model=clip_model,
            cache_tuple=cache_tuple,
            heads_modules={mtype: mods},
            head_inference_configs={mtype: infer_cfg},
            ckpt_shas={mtype: ckpt_sha},
            repo_imports=repo_imports,
            image_size=image_size,
            sigma=sigma,
            device=device,
            async_workers=async_workers,
            async_inflight=async_inflight,
            executor_kind=executor_kind,
            save_heatmap_pack=False,
        )
        h_sum = ev["heads"][mtype]
        rec = {
            "status": "COMPLETE",
            "name": name,
            "model_type": mtype,
            "category": exp["category"],
            "aux_dataset": aux_dataset,
            "config": exp,
            "checkpoint_path": ckpt_path,
            "checkpoint_sha256": ckpt_sha,
            "metrics_path": h_sum["metrics_path"],
            "scores_path": h_sum["scores_path"],
            "macro_mean": h_sum["macro_mean"],
            "mean_200grid_fpr_coverage_pct": h_sum["mean_200grid_fpr_coverage_pct"],
            "inference_cost_multiplier": 2.0 if exp.get("use_hflip_tta") else 1.0,
            "num_changed_factors": int(exp.get("num_changed_factors", 1)),
        }
        atomic_json_dump(res_path, rec)
        results_by_name[name] = rec
        completed_newly.append(name)

        del mods
        gc.collect()
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

        if drive_backup_dir:
            dst_exp = os.path.join(drive_backup_dir, "aux_screening", aux_dataset, name)
            os.makedirs(dst_exp, exist_ok=True)
            shutil.copy2(res_path, os.path.join(dst_exp, "screening_result.json"))
            shutil.copy2(h_sum["metrics_path"], os.path.join(dst_exp, os.path.basename(h_sum["metrics_path"])))
            # Always back up val_eval/ (scores_*.json, metrics_14_*.json, f2_pro_diagnostics_*.json)
            src_ve = os.path.join(exp_dir, "val_eval")
            if os.path.isdir(src_ve):
                shutil.copytree(src_ve, os.path.join(dst_exp, "val_eval"), dirs_exist_ok=True)
            # If downstream experiments depend on this checkpoint, also back up ckpt/ final weights + meta
            if name in all_dep_targets:
                src_ck = os.path.join(exp_dir, "ckpt")
                if os.path.isdir(src_ck):
                    dst_ck = os.path.join(dst_exp, "ckpt")
                    os.makedirs(dst_ck, exist_ok=True)
                    for cfn in sorted(os.listdir(src_ck)):
                        if cfn.endswith("_final.pth") or cfn.endswith("_final.meta.json") or cfn == "history.json":
                            shutil.copy2(os.path.join(src_ck, cfn), os.path.join(dst_ck, cfn))

    # Build leaderboards per model_type using pre-registered 5-metric rule
    leaderboards: Dict[str, Any] = {}
    recommended_yamls: Dict[str, Any] = {}
    for mtype, ctrl_name, yaml_name in (
        ("mrad-ft", "ft_ctrl_paper_exact", f"recommended_ft_plus_{aux_dataset}.yaml"),
        ("mrad-clip", "clip_ctrl_paper_exact", f"recommended_clip_plus_{aux_dataset}.yaml"),
    ):
        if ctrl_name not in results_by_name:
            continue
        base_mm = results_by_name[ctrl_name]["macro_mean"]
        evaled: List[Dict[str, Any]] = []
        for ename, erec in results_by_name.items():
            if erec["model_type"] != mtype:
                continue
            evaled.append(
                evaluate_selection_candidate(
                    erec["macro_mean"],
                    base_mm,
                    candidate_name=ename,
                    inference_cost_multiplier=float(erec["inference_cost_multiplier"]),
                    num_changed_factors=int(erec["num_changed_factors"]),
                    pro_fpr_coverage_pct=erec.get("mean_200grid_fpr_coverage_pct"),
                )
            )
        lb = rank_phase2_candidates(evaled, baseline_name=ctrl_name)
        leaderboards[mtype] = lb
        atomic_json_dump(os.path.join(out_root, f"leaderboard_{mtype.replace('-', '_')}.json"), lb)
        export_leaderboard_csv(lb, os.path.join(out_root, f"leaderboard_{mtype.replace('-', '_')}.csv"))

        win_name = lb["selected_winner"]
        win_cfg = copy.deepcopy(results_by_name[win_name]["config"])
        frozen_payload = {
            "schema_version": "mrad_phase2_frozen_config_v1",
            "status": "AUX_VALIDATED_CANDIDATE_FOR_FREEZE",
            "aux_dataset": aux_dataset,
            "model_type": mtype,
            "selected_experiment": win_name,
            "selection_decision_note": lb["decision_note"],
            "selection_rule_version": PRE_REGISTERED_SELECTION_RULE["schema_version"],
            "aux_val_metrics": results_by_name[win_name]["macro_mean"],
            "hyperparameters": {
                "protocol": win_cfg["protocol"],
                "learning_rate": win_cfg["learning_rate"],
                "cls_loss": win_cfg["cls_loss"],
                "ft_epochs": ft_epochs,
                "clip_epochs": clip_epochs if mtype == "mrad-clip" else 0,
                "batch_size": batch_size,
                "use_ft_scheduler": bool(win_cfg.get("use_ft_scheduler", True)),
                "use_clip_scheduler": bool(win_cfg.get("use_clip_scheduler", False)),
                "use_ema": bool(win_cfg.get("use_ema", False)),
                "ema_decay_min": float(win_cfg.get("ema_decay_min", 0.90)),
                "ema_decay_max": float(win_cfg.get("ema_decay_max", 0.995)),
                "ema_warmup_steps": int(win_cfg.get("ema_warmup_steps", 100)),
                "top_m_train": win_cfg.get("top_m_train"),
                "top_m_infer": win_cfg.get("top_m_infer"),
                "use_hflip_tta": bool(win_cfg.get("use_hflip_tta", False)),
                "top_percentiles": list(win_cfg.get("top_percentiles", [0.01])),
                "percentile_weights": list(win_cfg.get("percentile_weights", [1.0])),
                "k": float(win_cfg["k"]),
                "seeds": [111, 222, 333] if mtype == "mrad-ft" else [111],
            },
        }
        recommended_yamls[mtype] = save_frozen_config_yaml(frozen_payload, os.path.join(out_root, yaml_name))

    summary = {
        "schema_version": "mrad_phase2_aux_screening_summary_v1",
        "aux_dataset": aux_dataset,
        "screen_scope": screen_scope,
        "completed_newly": completed_newly,
        "resumed_cached": resumed_cached,
        "budget_stopped": budget_stopped,
        "leaderboards": leaderboards,
        "recommended_yamls": recommended_yamls,
    }
    atomic_json_dump(os.path.join(out_root, "aux_screening_summary.json"), summary)
    if drive_backup_dir:
        backup_lightweight_results_to_dir(out_root, os.path.join(drive_backup_dir, "aux_screening", aux_dataset))
    return summary


# ---------------------------------------------------------------------------
# Phase 2 Final Industrial Target Batch Runner (FT+ & CLIP+ ONLY, MRAD-TF Skipped)
# ---------------------------------------------------------------------------

def run_phase2_industrial_target_batch(
    *,
    output_root: str,
    exp_tag: str,
    discovered_datasets: Dict[str, str],
    batch_profile: str,
    explicit_datasets: Optional[Sequence[str]],
    session_target_hours: float,
    hardware_profile: str,
    clip_model: torch.nn.Module,
    aux_contexts: Dict[str, Dict[str, Any]],
    repo_imports: Dict[str, Any],
    team_splits: Optional[Dict[str, str]] = None,
    image_size: int = 518,
    sigma: int = 4,
    device: str = "cpu",
    async_workers: Optional[int] = None,
    async_inflight: Optional[int] = None,
    executor_kind: Optional[str] = None,
    save_heatmap_pack: bool = True,
    heatmap_pack_size: int = 256,
    heatmap_max_samples: int = 24,
    force_retest: bool = False,
    drive_backup_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run final Phase 2 industrial target eval strictly on FT+ & CLIP+ (MRAD-TF skipped!)."""
    os.makedirs(output_root, exist_ok=True)
    pro_cfg = resolve_async_pro_config(
        hardware_profile,
        async_workers=async_workers,
        async_inflight=async_inflight,
        executor_kind=executor_kind,
    )

    if explicit_datasets:
        requested = [get_adapter(d).descriptor.name for d in explicit_datasets]
    else:
        if batch_profile not in PHASE2_INDUSTRIAL_BATCH_PROFILES:
            raise ValueError(
                f"Unknown Phase 2 batch_profile={batch_profile!r}; valid={sorted(PHASE2_INDUSTRIAL_BATCH_PROFILES.keys())}"
            )
        requested = list(PHASE2_INDUSTRIAL_BATCH_PROFILES[batch_profile])

    # Enforce strict Phase 2 industrial scope (medical datasets locked as Phase 1 final)
    non_ind = [d for d in requested if d not in PHASE2_INDUSTRIAL_TARGETS]
    if non_ind:
        raise ValueError(
            f"Phase 2 scope violation: medical/non-industrial datasets {non_ind} are LOCKED as Phase 1 final. "
            f"Allowed Phase 2 industrial targets: {list(PHASE2_INDUSTRIAL_TARGETS)}"
        )

    restored_from_backup: List[str] = []
    if drive_backup_dir:
        restored_from_backup = restore_completed_datasets_from_backup(output_root, drive_backup_dir, requested)

    t_sess0 = time.perf_counter()
    completed_newly: List[str] = []
    resumed_cached: List[str] = []
    skipped_rows: List[Dict[str, Any]] = []
    budget_stopped: List[str] = []
    per_ds_results: Dict[str, Any] = {}

    get_transform_fn = repo_imports["get_transform"]
    preprocess, target_transform = get_transform_fn(type("_Args", (), {"image_size": int(image_size)})())

    for ds_name in requested:
        adapter = get_adapter(ds_name)
        aux_ds = adapter.descriptor.aux_dataset
        if ds_name not in discovered_datasets:
            skipped_rows.append({"dataset": ds_name, "reason": "not attached under SEARCH_ROOTS"})
            continue
        if aux_ds not in aux_contexts:
            skipped_rows.append({"dataset": ds_name, "reason": f"missing aux context for aux={aux_ds}"})
            continue

        ds_out = os.path.join(output_root, "datasets", ds_name)
        comp_path = os.path.join(ds_out, f"{ds_name}_completion.json")
        ctx = aux_contexts[aux_ds]
        # Strictly exclude mrad-tf from Phase 2 final industrial eval!
        active_heads = {h: m for h, m in ctx["heads_modules"].items() if h in ("mrad-ft", "mrad-clip")}
        if not active_heads:
            raise RuntimeError(f"aux_context[{aux_ds!r}] has no mrad-ft/mrad-clip modules to evaluate!")

        if not force_retest and os.path.isfile(comp_path):
            try:
                comp = json.load(open(comp_path, "r", encoding="utf-8"))
                if (
                    comp.get("status") == "COMPLETE"
                    and comp.get("exp_tag") == exp_tag
                    and comp.get("dataset") == ds_name
                    and comp.get("checkpoint_shas") == {h: ctx["ckpt_shas"].get(h) for h in active_heads}
                ):
                    resumed_cached.append(ds_name)
                    per_ds_results[ds_name] = {"status": "RESUMED_CACHED", "completion": comp}
                    continue
            except Exception:
                pass

        # Estimate remaining time (~0.67x of Phase 1 3-head time since MRAD-TF is skipped!)
        tta_mult = 2.0 if any(
            bool(ctx["head_inference_configs"].get(h, {}).get("use_hflip_tta", False)) for h in active_heads
        ) else 1.0
        est_3h_hrs, _ = estimate_dataset_hours(
            adapter.descriptor.expected_test_total or 500,
            has_pixel_masks=adapter.descriptor.has_pixel_masks,
            hardware_profile=hardware_profile,
        )
        est_hrs = round(est_3h_hrs * 0.67 * tta_mult, 4)
        elapsed_hrs = (time.perf_counter() - t_sess0) / 3600.0
        if session_target_hours > 0 and (elapsed_hrs + est_hrs) > float(session_target_hours) and (completed_newly or elapsed_hrs > 0.1):
            budget_stopped.append(ds_name)
            continue

        work_dir = os.path.join(output_root, "work_data", ds_name)
        ds_audit = adapter.prepare_and_audit(
            discovered_datasets[ds_name],
            work_dir,
            audit_output_path=os.path.join(ds_out, f"dataset_audit_{ds_name}.json"),
            team_split_path=(team_splits or {}).get(ds_name),
            strict=True,
        )
        ds_obj = NormalizedAnomalyDatasetV2(
            work_dir, ds_name, transform=preprocess, target_transform=target_transform
        )

        ev = evaluate_dataset_phase2(
            dataset_name=ds_name,
            dataset=ds_obj,
            dataset_audit=ds_audit,
            out_dir=ds_out,
            exp_tag=exp_tag,
            clip_model=clip_model,
            cache_tuple=ctx["cache_tuple"],
            heads_modules=active_heads,
            head_inference_configs={h: ctx["head_inference_configs"][h] for h in active_heads},
            ckpt_shas={h: ctx["ckpt_shas"].get(h) for h in active_heads},
            repo_imports=repo_imports,
            image_size=image_size,
            sigma=sigma,
            device=device,
            async_workers=pro_cfg["async_workers"],
            async_inflight=pro_cfg["async_inflight"],
            executor_kind=pro_cfg["executor_kind"],
            save_heatmap_pack=save_heatmap_pack,
            heatmap_pack_size=heatmap_pack_size,
            heatmap_max_samples=heatmap_max_samples,
        )
        completed_newly.append(ds_name)
        per_ds_results[ds_name] = {"status": "COMPLETED_NEWLY", **ev}

        if drive_backup_dir:
            backup_lightweight_results_to_dir(output_root, drive_backup_dir, dataset_name=ds_name)

        del ds_obj
        gc.collect()
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    if skipped_rows:
        write_skipped_datasets_csv(skipped_rows, os.path.join(output_root, "SKIPPED_DATASETS.csv"))

    summary = {
        "schema_version": "mrad_phase2_target_batch_v1",
        "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "exp_tag": exp_tag,
        "batch_profile": batch_profile,
        "hardware_profile": hardware_profile,
        "async_pro_config": pro_cfg,
        "mrad_tf_skipped": True,
        "save_heatmap_pack": bool(save_heatmap_pack),
        "restored_from_backup": restored_from_backup,
        "completed_newly": completed_newly,
        "resumed_cached": resumed_cached,
        "skipped_not_attached": [r["dataset"] for r in skipped_rows],
        "budget_stopped_remaining": budget_stopped,
        "elapsed_session_hours": round((time.perf_counter() - t_sess0) / 3600.0, 4),
        "manifest_path": os.path.join(output_root, "phase2_target_batch_summary.json"),
    }
    atomic_json_dump(summary["manifest_path"], summary)
    if drive_backup_dir:
        backup_lightweight_results_to_dir(output_root, drive_backup_dir, dataset_name=None)
    return summary


def restore_phase2_artifacts_from_backup(
    out_root: str,
    backup_dir: str,
) -> Dict[str, Any]:
    """Restore Phase 2 lightweight results, aux_screening/, final_ckpts/, banks/, and final_eval/ from backup_dir (excluding work_data/)."""
    if not backup_dir or not os.path.isdir(backup_dir):
        return {"restored": False, "reason": "backup_dir missing or empty", "restored_dirs": [], "restored_files": []}
    os.makedirs(out_root, exist_ok=True)
    restored_dirs: List[str] = []
    restored_files: List[str] = []

    def _ignore_work(cur_dir: str, names: List[str]) -> List[str]:
        del cur_dir
        return [n for n in names if n in LIGHTWEIGHT_RESULT_EXCLUDE_DIRS]

    for entry in sorted(os.listdir(backup_dir)):
        if entry in LIGHTWEIGHT_RESULT_EXCLUDE_DIRS:
            continue
        src = os.path.join(backup_dir, entry)
        dst = os.path.join(out_root, entry)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True, ignore=_ignore_work)
            restored_dirs.append(entry)
        elif os.path.isfile(src):
            if not os.path.isfile(dst):
                shutil.copy2(src, dst)
                restored_files.append(entry)

    return {"restored": True, "backup_dir": backup_dir, "restored_dirs": restored_dirs, "restored_files": restored_files}


def backup_phase2_artifacts_to_dir(
    out_root: str,
    backup_dir: str,
    *,
    include_banks_and_ckpts: bool = True,
) -> Dict[str, Any]:
    """Copy Phase 2 lightweight results, configs, checkpoints & banks to backup_dir — NEVER copying work_data/."""
    if not backup_dir:
        return {"backed_up": False, "reason": "backup_dir is empty"}
    os.makedirs(backup_dir, exist_ok=True)
    copied_dirs: List[str] = []
    copied_files: List[str] = []

    allowed_subdirs = ["aux_screening", "aux_splits", "final_eval", "configs"]
    if include_banks_and_ckpts:
        allowed_subdirs.extend(["final_ckpts", "banks"])

    for sub in allowed_subdirs:
        src = os.path.join(out_root, sub)
        if not os.path.isdir(src):
            continue
        dst = os.path.join(backup_dir, sub)
        if sub == "final_eval":
            backup_lightweight_results_to_dir(src, dst, dataset_name=None)
        else:
            def _ignore_work(cur_dir: str, names: List[str]) -> List[str]:
                del cur_dir
                return [n for n in names if n in LIGHTWEIGHT_RESULT_EXCLUDE_DIRS]
            shutil.copytree(src, dst, dirs_exist_ok=True, ignore=_ignore_work)
        copied_dirs.append(sub)

    for fn in sorted(os.listdir(out_root)):
        if fn in LIGHTWEIGHT_RESULT_EXCLUDE_DIRS:
            continue
        fp = os.path.join(out_root, fn)
        if os.path.isfile(fp):
            shutil.copy2(fp, os.path.join(backup_dir, fn))
            copied_files.append(fn)

    return {"backed_up": True, "backup_dir": backup_dir, "copied_dirs": copied_dirs, "copied_files": copied_files}


def freeze_final_phase2_configs(
    *,
    per_aux_ft_hparams: Dict[str, Dict[str, Any]],
    per_aux_clip_hparams: Dict[str, Dict[str, Any]],
    configs_dir: str,
    selection_provenance: Optional[Dict[str, Any]] = None,
    status: str = "FROZEN_FOR_TARGET_EVAL",
) -> Dict[str, Dict[str, str]]:
    """Pre-register and SHA-256-freeze configs/final_ft_plus.yaml and configs/final_clip_plus.yaml."""
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    ft_doc = {
        "schema_version": "mrad_phase2_final_config_v1",
        "model_type": "mrad-ft",
        "status": status,
        "frozen_at_utc": now,
        "industrial_scope": list(PHASE2_INDUSTRIAL_TARGETS),
        "selection_rule": PRE_REGISTERED_SELECTION_RULE,
        "selection_provenance": selection_provenance or {},
        "per_aux": per_aux_ft_hparams,
    }
    clip_doc = {
        "schema_version": "mrad_phase2_final_config_v1",
        "model_type": "mrad-clip",
        "status": status,
        "frozen_at_utc": now,
        "max_configs_per_aux": 1,
        "industrial_scope": list(PHASE2_INDUSTRIAL_TARGETS),
        "selection_rule": PRE_REGISTERED_SELECTION_RULE,
        "selection_provenance": selection_provenance or {},
        "per_aux": per_aux_clip_hparams,
    }
    return {
        "final_ft_plus": save_frozen_config_yaml(ft_doc, os.path.join(configs_dir, "final_ft_plus.yaml")),
        "final_clip_plus": save_frozen_config_yaml(clip_doc, os.path.join(configs_dir, "final_clip_plus.yaml")),
    }
