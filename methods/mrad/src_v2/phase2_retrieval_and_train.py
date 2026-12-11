"""Phase 2 Controlled Retrieval, Training, Warmup-Ramped EMA, H-Flip TTA & Multi-Percentile Fusion Engine.

Implements every Phase 2 hypothesis cleanly inside unified src_v2/ (keeping original src/ byte-identical):
  - Protocol-Bundle Comparison: PAPER_EXACT (LR=5e-4, BCE, k=0.5) vs REPO_DEFAULT (LR=4e-4, CE/0.07, k=0.7)
  - Ablation (a) F4 Scheduler-Only: CosineAnnealingLR vs Constant LR (exact RNG isolation inside mrad-ft)
  - Ablation (b) Warmup-Ramped EMA tuned for short ~271-step epochs (shadow FP32 weights, exact resume)
  - Ablation (c) Horizontal-Flip TTA (inference-only, explicitly logged 2.0x inference cost)
  - Ablation (d) Multi-Percentile Image-Score Fusion (0.5% / 1.0% / 2.0% top-k + aux-selected k)
  - Ablation (e) Top-M Sparse Memory Retrieval (M in {64, 128, 256}, inference_only & train_and_test_matched)
                 with STRICT MEMORY-BANK ISOLATION (target test samples NEVER enter any bank!)
  - Ablation (f) Multi-Seed Training (111, 222, 333) with atomic resume & strict metadata checks

Python 3.11-3.13 compatible syntax and torch 2.4-2.15 compatible APIs only.
"""

from __future__ import annotations

import copy
import datetime
import gc
import hashlib
import json
import logging
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
import torch
import torch.nn as nn
import torch.nn.functional as F

from src_v2.env_utils import (
    CLIP_SHA256,
    PINNED_COMMIT,
    atomic_json_dump,
    atomic_torch_save,
    sha256_file,
    torch_load_compat,
)
from src_v2.shared_backbone_gate import (
    _fallback_compute_similarity,
    _fallback_get_similarity_map,
    encode_shared_backbone_features,
)


def _setup_seed_v2(seed: int) -> None:
    import random

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _get_rng_state_v2() -> Dict[str, Any]:
    import random

    st: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        st["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state_v2(st: Dict[str, Any]) -> None:
    import random

    if "python" in st:
        random.setstate(st["python"])
    if "numpy" in st:
        np.random.set_state(st["numpy"])
    if "torch_cpu" in st:
        torch.set_rng_state(st["torch_cpu"])
    if "torch_cuda_all" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["torch_cuda_all"])


def _make_amp_autocast(device: str, enabled: bool) -> Any:
    if not (enabled and str(device).startswith("cuda") and torch.cuda.is_available()):
        return _NullCtx()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def _make_grad_scaler(device: str, enabled: bool) -> Any:
    if not (enabled and str(device).startswith("cuda") and torch.cuda.is_available()):
        return None
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=True)
    return torch.cuda.amp.GradScaler(enabled=True)


class _NullCtx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: Any) -> bool:
        return False


class EpochSamplerV2(torch.utils.data.Sampler):
    """Deterministic per-epoch shuffle sampler supporting exact mid-epoch resume."""

    def __init__(self, n: int, seed: int) -> None:
        self.n = int(n)
        self.seed = int(seed)
        self.epoch = 0
        self.skip = 0

    def set_epoch(self, epoch: int, skip_samples: int = 0) -> None:
        self.epoch = int(epoch)
        self.skip = int(skip_samples)

    def get_epoch_order(self, epoch: Optional[int] = None) -> List[int]:
        ep = self.epoch if epoch is None else int(epoch)
        g = torch.Generator()
        g.manual_seed(self.seed * 100003 + ep)
        return torch.randperm(self.n, generator=g).tolist()

    def state_dict(self) -> Dict[str, int]:
        return {"n": self.n, "seed": self.seed, "epoch": self.epoch, "skip": self.skip}

    def __iter__(self):
        return iter(self.get_epoch_order()[self.skip :])

    def __len__(self) -> int:
        return max(0, self.n - self.skip)


def freeze_clip_backbone_v2(clip_model: nn.Module) -> int:
    n_frozen = 0
    for p in clip_model.parameters():
        p.requires_grad = False
        p.grad = None
        n_frozen += p.numel()
    clip_model.eval()
    return n_frozen


def set_stage_trainability_v2(
    *,
    model_type: str,
    is_ft_stage: bool,
    clip_model: nn.Module,
    patch_proj: nn.Module,
    image_proj: nn.Module,
    prompt_learner: Optional[nn.Module] = None,
    prompt_proj: Optional[nn.Module] = None,
) -> None:
    """Explicit stage trainability matching verified Phase 0/1 parameter audit."""
    freeze_clip_backbone_v2(clip_model)
    if is_ft_stage:
        for mod in (patch_proj, image_proj):
            for p in mod.parameters():
                p.requires_grad = True
            mod.train()
        if model_type == "mrad-clip":
            for mod in (prompt_learner, prompt_proj):
                if mod is not None:
                    for p in mod.parameters():
                        p.requires_grad = False
                        p.grad = None
                    mod.eval()
    else:
        for mod in (patch_proj, image_proj):
            for p in mod.parameters():
                p.requires_grad = False
                p.grad = None
            mod.eval()
        for mod in (prompt_learner, prompt_proj):
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad = True
                mod.train()


# ---------------------------------------------------------------------------
# Sparse Top-M Memory Retrieval (Exact superset of ref_repo/mrad.py)
# ---------------------------------------------------------------------------

def _apply_top_m_sparse_mask(sim_weights: torch.Tensor, top_m: Optional[int]) -> torch.Tensor:
    """Restrict softmax support to top-M entries along last dim while preserving exact autograd gradients.

    When top_m is None or <= 0 or >= N_mem, returns sim_weights unchanged (exact Phase 1 equivalence).
    Note: -inf entries (e.g., from training similarity dropout) have the lowest rank and are never
    selected unless fewer than M finite entries remain.
    """
    if top_m is None or int(top_m) <= 0:
        return sim_weights
    n_mem = int(sim_weights.shape[-1])
    m_eff = min(int(top_m), n_mem)
    if m_eff >= n_mem:
        return sim_weights
    _, top_idx = torch.topk(sim_weights, k=m_eff, dim=-1, largest=True, sorted=False)
    keep_mask = torch.zeros_like(sim_weights, dtype=torch.bool)
    keep_mask.scatter_(-1, top_idx, True)
    return sim_weights.masked_fill(~keep_mask, float("-inf"))


def compute_socre_v2(
    image_features: torch.Tensor,
    cache_keys: torch.Tensor,
    cache_values: torch.Tensor,
    device: str,
    proj: Optional[nn.Module] = None,
    need_mask: bool = False,
    is_train: bool = False,
    use_proj: bool = True,
    top_m: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Image-level retrieval matching ref_repo/mrad.py verbatim when top_m=None, plus sparse Top-M support."""
    del is_train
    ori_sim_weights = torch.matmul(image_features, cache_keys.to(device).t())
    loss_keys = torch.tensor(0.0, device=device)

    if use_proj and proj is not None:
        image_features_proj, cache_keys_proj = proj(image_features, cache_keys)
        sim_weights = torch.matmul(image_features_proj, cache_keys_proj.to(device).t())
    else:
        sim_weights = ori_sim_weights

    if need_mask:
        th = torch.quantile(ori_sim_weights, 0.95, dim=-1, keepdim=True)
        mask = ori_sim_weights > th
        sim_weights = sim_weights.masked_fill(mask, float("-inf"))

    sim_weights = _apply_top_m_sparse_mask(sim_weights, top_m)
    sim_weights = F.softmax(sim_weights, dim=-1)
    logits = torch.matmul(sim_weights, cache_values.to(device).float())
    return logits, loss_keys


def compute_patch_socre_v2(
    patch_features: torch.Tensor,
    cache_keys: torch.Tensor,
    cache_values: torch.Tensor,
    ori_sim_weights: Optional[torch.Tensor] = None,
    device: Optional[str] = None,
    proj: Optional[nn.Module] = None,
    need_mask: bool = False,
    patch_projection: Any = False,
    gt_mask: Any = None,
    anomaly_threshold: float = 0.5,
    is_mradft: bool = False,
    use_proj: bool = True,
    top_m: Optional[int] = None,
) -> Tuple[torch.Tensor, Any, torch.Tensor, torch.Tensor]:
    """Patch-level retrieval matching ref_repo/mrad.py verbatim when top_m=None, plus sparse Top-M support."""
    del ori_sim_weights, gt_mask
    ori_sim_weights_out = torch.matmul(patch_features, cache_keys.to(device).t())

    if use_proj and proj is not None:
        patch_features_proj = proj(patch_features, 0)
        cache_keys_proj = proj(cache_keys, 1)
        sim_weights = torch.matmul(patch_features_proj, cache_keys_proj.T.to(device))
    else:
        sim_weights = ori_sim_weights_out

    finetune_sim_weights = sim_weights.clone()
    if need_mask:
        th = torch.quantile(ori_sim_weights_out, 0.8, dim=-1, keepdim=True)
        mask = ori_sim_weights_out > th
        sim_weights = sim_weights.masked_fill(mask, float("-inf"))

    sim_weights = _apply_top_m_sparse_mask(sim_weights, top_m)
    sim_weights_post = F.softmax(sim_weights, dim=-1)
    logits = torch.matmul(sim_weights_post, cache_values.to(device).float())

    if not is_mradft:
        anomaly_probs = logits[:, :, 1]
        th_t = torch.tensor(anomaly_threshold, device=anomaly_probs.device, dtype=anomaly_probs.dtype)
        anomaly_area = (anomaly_probs > th_t).float()
        normal_area = 1.0 - anomaly_area

        anomaly_mask = anomaly_area.unsqueeze(-1)
        normal_mask = normal_area.unsqueeze(-1)

        anomaly_feat_sum = (patch_projection * anomaly_mask).sum(dim=1)
        normal_feat_sum = (patch_projection * normal_mask).sum(dim=1)

        anomaly_count = anomaly_mask.sum(dim=1).clamp(min=1.0)
        normal_count = normal_mask.sum(dim=1).clamp(min=1.0)

        anomaly_token = anomaly_feat_sum / anomaly_count
        normal_token = normal_feat_sum / normal_count

        anomaly_token[anomaly_mask.sum(dim=1).squeeze(-1) == 0] = 0.0
        normal_token[normal_mask.sum(dim=1).squeeze(-1) == 0] = 0.0

        new_patch_features: Any = torch.stack([normal_token, anomaly_token], dim=1)
    else:
        new_patch_features = 0

    return logits, new_patch_features, ori_sim_weights_out, finetune_sim_weights


# ---------------------------------------------------------------------------
# Ablation (b): Warmup-Ramped EMA for Short Runs (~271 steps/epoch)
# ---------------------------------------------------------------------------

class WarmupRampedEMA:
    """FP32 exponential moving average with linear decay warmup tailored for short MRAD epochs."""

    def __init__(
        self,
        modules: Dict[str, nn.Module],
        *,
        decay_min: float = 0.90,
        decay_max: float = 0.995,
        warmup_steps: int = 100,
    ) -> None:
        if not (0.0 < float(decay_min) <= float(decay_max) < 1.0):
            raise ValueError(f"Invalid EMA decay range: min={decay_min}, max={decay_max}")
        self.decay_min = float(decay_min)
        self.decay_max = float(decay_max)
        self.warmup_steps = max(1, int(warmup_steps))
        self.num_updates = 0
        self.shadow: Dict[str, Dict[str, torch.Tensor]] = {}
        for mname, mod in modules.items():
            self.shadow[mname] = {
                k: v.detach().float().clone().cpu()
                for k, v in mod.state_dict().items()
            }

    def current_decay(self) -> float:
        frac = min(1.0, float(self.num_updates) / float(self.warmup_steps))
        return self.decay_min + (self.decay_max - self.decay_min) * frac

    @torch.no_grad()
    def update(self, modules: Dict[str, nn.Module]) -> float:
        decay = self.current_decay()
        one_m = 1.0 - decay
        for mname, mod in modules.items():
            if mname not in self.shadow:
                continue
            sd = mod.state_dict()
            sh = self.shadow[mname]
            for k, v in sd.items():
                if not torch.is_floating_point(v):
                    sh[k] = v.detach().clone().cpu()
                else:
                    sh[k].mul_(decay).add_(v.detach().float().cpu(), alpha=one_m)
        self.num_updates += 1
        return decay

    @torch.no_grad()
    def apply_to(self, modules: Dict[str, nn.Module]) -> None:
        for mname, mod in modules.items():
            if mname not in self.shadow:
                continue
            cur_sd = mod.state_dict()
            loaded = {
                k: self.shadow[mname][k].to(device=v.device, dtype=v.dtype)
                for k, v in cur_sd.items()
            }
            mod.load_state_dict(loaded, strict=True)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "decay_min": self.decay_min,
            "decay_max": self.decay_max,
            "warmup_steps": self.warmup_steps,
            "num_updates": self.num_updates,
            "shadow": {
                m: {k: v.clone().cpu() for k, v in sd.items()}
                for m, sd in self.shadow.items()
            },
        }

    def load_state_dict(self, st: Dict[str, Any]) -> None:
        self.decay_min = float(st["decay_min"])
        self.decay_max = float(st["decay_max"])
        self.warmup_steps = int(st["warmup_steps"])
        self.num_updates = int(st["num_updates"])
        self.shadow = {
            m: {k: v.clone().cpu() for k, v in sd.items()}
            for m, sd in st["shadow"].items()
        }


# ---------------------------------------------------------------------------
# Strict Isolated Memory-Bank Builder (Phase 2 Auxiliary Bank Isolation)
# ---------------------------------------------------------------------------

def _validate_bank_tensors_v2(keys: torch.Tensor, values: torch.Tensor, bank_name: str) -> Dict[str, Any]:
    if keys.ndim != 2 or values.ndim != 2 or values.shape[1] != 2:
        raise ValueError(f"[{bank_name}] Unexpected shapes: keys={tuple(keys.shape)}, values={tuple(values.shape)}")
    if keys.shape[0] != values.shape[0] or keys.shape[0] == 0:
        raise ValueError(f"[{bank_name}] Entry mismatch or empty")
    kf = keys.detach().cpu().float()
    vf = values.detach().cpu().float()
    if not torch.isfinite(kf).all() or not torch.isfinite(vf).all():
        raise ValueError(f"[{bank_name}] Contains NaN or Inf")
    norms = kf.norm(dim=-1)
    if not torch.allclose(norms, torch.ones_like(norms), atol=1e-3):
        raise ValueError(f"[{bank_name}] Non-unit L2 norms: [{norms.min().item():.5f}, {norms.max().item():.5f}]")
    n_norm = int((vf[:, 0] > 0.5).sum().item())
    n_anom = int((vf[:, 1] > 0.5).sum().item())
    if n_norm == 0 or n_anom == 0:
        raise ValueError(f"[{bank_name}] Degenerate bank: normal={n_norm}, anomaly={n_anom}")
    return {
        "shape_keys": list(keys.shape),
        "shape_values": list(values.shape),
        "entries": int(keys.shape[0]),
        "normal_count": n_norm,
        "anomaly_count": n_anom,
        "nan_or_inf": False,
    }


@torch.no_grad()
def build_isolated_memory_banks_v2(
    *,
    clip_model: nn.Module,
    dataset: Any,
    cache_dir: str,
    bank_tag: str,
    aux_dataset: str,
    split_kind: str,
    device: str,
    average_neighbor_fn: Any,
    forbidden_categories: Sequence[str] = (),
    forbidden_sample_ids: Sequence[str] = (),
    image_size: int = 518,
    batch_size: int = 8,
    seed: int = 111,
    features_list: Sequence[int] = (6, 12, 18, 24),
    dataset_manifest_hash: str = "unprovided",
    clip_weights_sha256: str = CLIP_SHA256,
    git_commit: str = PINNED_COMMIT,
    force_rebuild: bool = False,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], Dict[str, Any]]:
    """Build or reuse an isolated auxiliary memory bank with explicit leakage assertions & SHA-256 manifest."""
    os.makedirs(cache_dir, exist_ok=True)
    f_img = os.path.join(cache_dir, f"cache_model_{bank_tag}.pt")
    f_pat = os.path.join(cache_dir, f"cache_patch_model_{bank_tag}.pt")
    f_cnt = os.path.join(cache_dir, f"counts_{bank_tag}.json")

    # Strict pre-build bank-isolation check on dataset categories & sample_ids
    forb_cats = set(str(c) for c in forbidden_categories)
    forb_sids = set(str(s) for s in forbidden_sample_ids)
    inc_cats = sorted(set(str(c) for c in getattr(dataset, "obj_list", [])))
    leak_cats = sorted(forb_cats.intersection(inc_cats))
    if leak_cats:
        raise RuntimeError(f"BANK ISOLATION VIOLATION ({bank_tag}): forbidden categories present: {leak_cats}")

    ds_sids: List[str] = []
    if hasattr(dataset, "data_all"):
        for r in dataset.data_all:
            ds_sids.append(str(r.get("sample_id") or r.get("img_path", "")))
    else:
        for i in range(len(dataset)):
            it = dataset[i]
            ds_sids.append(str(it.get("sample_id") or it.get("img_path", str(i))))
    leak_sids = sorted(forb_sids.intersection(ds_sids))
    if leak_sids:
        raise RuntimeError(
            f"BANK ISOLATION VIOLATION ({bank_tag}): {len(leak_sids)} forbidden sample_id(s) present!"
        )
    sids_sha = hashlib.sha256(("\n".join(sorted(ds_sids)) + "\n").encode("utf-8")).hexdigest()

    if not force_rebuild and os.path.isfile(f_img) and os.path.isfile(f_pat) and os.path.isfile(f_cnt):
        try:
            meta = json.load(open(f_cnt, "r", encoding="utf-8"))
            if (
                meta.get("schema_version") == "mrad_cache_v2_isolated"
                and meta.get("bank_tag") == bank_tag
                and meta.get("aux_dataset") == aux_dataset
                and meta.get("split_kind") == split_kind
                and meta.get("bank_sample_ids_sha256") == sids_sha
                and meta.get("clip_weights_sha256") == clip_weights_sha256
                and int(meta.get("image_size", -1)) == int(image_size)
                and sha256_file(f_img) == meta.get("image_bank", {}).get("sha256")
                and sha256_file(f_pat) == meta.get("patch_bank", {}).get("sha256")
            ):
                d_img = torch_load_compat(f_img, map_location="cpu")
                d_pat = torch_load_compat(f_pat, map_location="cpu")
                return (
                    d_img["keys"].to(device),
                    d_img["values"].to(device),
                    d_pat["keys"].to(device),
                    d_pat["values"].to(device),
                ), meta
        except Exception:
            pass

    freeze_clip_backbone_v2(clip_model)
    clip_model.to(device)
    loader = torch.utils.data.DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)

    img_feats: List[torch.Tensor] = []
    img_lbls: List[torch.Tensor] = []
    pat_feats: List[torch.Tensor] = []
    pat_lbls: List[torch.Tensor] = []

    for items in loader:
        images = items["img"].to(device)
        labels = items["anomaly"].to(device).reshape(-1)
        gt = items["img_mask"].to(device)
        if gt.ndim == 4 and gt.shape[1] == 1:
            gt = gt.squeeze(1)
        elif gt.ndim == 2:
            gt = gt.unsqueeze(0)
        gt = (gt > 0.5).float()

        image_features, patch_features, _, _ = clip_model.encode_image(
            images, list(features_list), DPAM_layer=24
        )
        im_norm = image_features / image_features.norm(dim=-1, keepdim=True)
        img_feats.append(im_norm.detach().cpu())
        img_lbls.append(labels.detach().cpu())

        pf = average_neighbor_fn(patch_features[3])
        side = int(pf.shape[1] ** 0.5)
        gt_resized = F.interpolate(
            gt.unsqueeze(1), size=(side, side), mode="bilinear", align_corners=False
        ).squeeze(1)

        for i in range(images.size(0)):
            patch = pf[i].view(side, side, -1)
            mask = gt_resized[i]
            pos_mask = mask == 1
            neg_mask = mask == 0
            if pos_mask.sum() > 0:
                pos_f = patch[pos_mask].mean(dim=0, keepdim=True)
                pos_f = pos_f / pos_f.norm(dim=-1, keepdim=True)
                pat_feats.append(pos_f.detach().cpu())
                pat_lbls.append(torch.tensor([1], dtype=torch.int64))
            if neg_mask.sum() > 0:
                neg_f = patch[neg_mask].mean(dim=0, keepdim=True)
                neg_f = neg_f / neg_f.norm(dim=-1, keepdim=True)
                pat_feats.append(neg_f.detach().cpu())
                pat_lbls.append(torch.tensor([0], dtype=torch.int64))

    ck = torch.cat(img_feats, dim=0)
    cv = F.one_hot(torch.cat(img_lbls, dim=0).to(torch.int64), num_classes=2).float()
    pk = torch.cat(pat_feats, dim=0)
    pv = F.one_hot(torch.cat(pat_lbls, dim=0).to(torch.int64), num_classes=2).float()

    im_stats = _validate_bank_tensors_v2(ck, cv, "image_bank")
    pt_stats = _validate_bank_tensors_v2(pk, pv, "patch_bank")

    atomic_torch_save({"keys": ck, "values": cv}, f_img)
    atomic_torch_save({"keys": pk, "values": pv}, f_pat)
    im_stats["file"] = os.path.basename(f_img)
    im_stats["sha256"] = sha256_file(f_img)
    pt_stats["file"] = os.path.basename(f_pat)
    pt_stats["sha256"] = sha256_file(f_pat)

    manifest = {
        "schema_version": "mrad_cache_v2_isolated",
        "built_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "bank_tag": bank_tag,
        "aux_dataset": aux_dataset,
        "split_kind": split_kind,
        "bank_included_categories": inc_cats,
        "bank_excluded_categories": sorted(forb_cats),
        "bank_n_samples": len(ds_sids),
        "bank_sample_ids_sha256": sids_sha,
        "dataset_manifest_hash": dataset_manifest_hash,
        "clip_weights_sha256": clip_weights_sha256,
        "git_commit": git_commit,
        "image_size": int(image_size),
        "seed": int(seed),
        "features_list": list(features_list),
        "image": im_stats["shape_keys"],
        "patch": pt_stats["shape_keys"],
        "image_bank": im_stats,
        "patch_bank": pt_stats,
        "target_test_isolation_verified": True,
    }
    atomic_json_dump(f_cnt, manifest)
    return (ck.to(device), cv.to(device), pk.to(device), pv.to(device)), manifest


# ---------------------------------------------------------------------------
# Phase 2 Controlled Training Engine (MRAD-FT+ & MRAD-CLIP+)
# ---------------------------------------------------------------------------

def _validate_cls_probs_bce_v2(cls_probs: torch.Tensor) -> torch.Tensor:
    probs = cls_probs.reshape(-1, 2)
    if not torch.isfinite(probs).all():
        raise ValueError("Non-finite image retrieval probabilities")
    if probs.min().item() < -1e-5 or probs.max().item() > 1.0 + 1e-5:
        raise ValueError(f"Expected probabilities in [0,1], got [{probs.min().item():.5f}, {probs.max().item():.5f}]")
    return probs[:, 1].clamp(1e-6, 1.0 - 1e-6)


def _compute_cls_loss_v2(logits: torch.Tensor, label: torch.Tensor, cls_loss_mode: str, device: str) -> torch.Tensor:
    probs_2d = logits.reshape(-1, 2)
    if cls_loss_mode == "bce":
        p_anom = _validate_cls_probs_bce_v2(probs_2d)
        return F.binary_cross_entropy(p_anom, label.float().reshape(-1).to(device))
    if cls_loss_mode == "ce":
        return F.cross_entropy(probs_2d / 0.07, label.long().reshape(-1).to(device))
    raise ValueError(f"Unsupported cls_loss mode: {cls_loss_mode!r}")


def _normalize_gt_mask_v2(raw_mask: torch.Tensor, device: str) -> torch.Tensor:
    gt = raw_mask.to(device)
    if gt.ndim == 4 and gt.shape[1] == 1:
        gt = gt.squeeze(1)
    elif gt.ndim == 2:
        gt = gt.unsqueeze(0)
    if gt.ndim != 3:
        raise ValueError(f"Expected mask [B, 1, H, W] or [B, H, W], got {tuple(raw_mask.shape)}")
    return (gt > 0.5).float()


def _save_phase2_ckpt(path: str, payload: Dict[str, Any], meta: Dict[str, Any]) -> str:
    out = dict(payload)
    out["meta"] = meta
    atomic_torch_save(out, path)
    if not path.endswith("resume.pth"):
        sidecar = os.path.splitext(path)[0] + ".meta.json"
        atomic_json_dump(
            sidecar,
            {
                "checkpoint_file": os.path.basename(path),
                "checkpoint_sha256": sha256_file(path),
                "size_bytes": os.path.getsize(path),
                "meta": meta,
            },
        )
    return path


def _check_phase2_final_ckpt(
    final_path: str,
    expected_meta: Dict[str, Any],
    expected_modules: Sequence[str],
    *,
    force_retrain: bool = False,
) -> Tuple[bool, Optional[str]]:
    if force_retrain or not os.path.isfile(final_path):
        return False, None
    try:
        st = torch_load_compat(final_path, map_location="cpu")
        if not isinstance(st, dict) or not isinstance(st.get("meta"), dict):
            return False, None
        m = st["meta"]
        check_keys = (
            "schema_version",
            "exp_tag",
            "model_type",
            "aux_dataset",
            "split_kind",
            "seed",
            "protocol",
            "learning_rate",
            "cls_loss",
            "ft_epochs",
            "clip_epochs",
            "batch_size",
            "image_size",
            "use_ft_scheduler",
            "use_clip_scheduler",
            "use_ema",
            "ema_cfg",
            "top_m_train",
            "memory_bank_hashes",
            "dataset_manifest_hash",
            "clip_weights_sha256",
        )
        for k in check_keys:
            sv, ev = m.get(k), expected_meta.get(k)
            if isinstance(ev, float) and isinstance(sv, (int, float)):
                if abs(float(sv) - float(ev)) > 1e-12:
                    return False, None
            elif sv != ev:
                return False, None
        for mod_k in expected_modules:
            if mod_k not in st or not isinstance(st[mod_k], dict):
                return False, None
        return True, sha256_file(final_path)
    except Exception:
        return False, None


def run_phase2_training(
    *,
    exp_tag: str,
    model_type: str,
    aux_dataset: str,
    split_kind: str,
    save_dir: str,
    train_dataset: Any,
    clip_model: nn.Module,
    cache_tuple: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    bank_manifest: Dict[str, Any],
    repo_imports: Dict[str, Any],
    protocol: str = "paper_exact",
    learning_rate: Optional[float] = None,
    cls_loss: Optional[str] = None,
    ft_epochs: int = 1,
    clip_epochs: int = 5,
    batch_size: int = 8,
    image_size: int = 518,
    seed: int = 111,
    use_ft_scheduler: bool = True,
    use_clip_scheduler: bool = False,
    use_ema: bool = False,
    ema_decay_min: float = 0.90,
    ema_decay_max: float = 0.995,
    ema_warmup_steps: int = 100,
    top_m_train: Optional[int] = None,
    amp: bool = False,
    device: str = "cpu",
    n_ctx: int = 12,
    depth: int = 9,
    t_n_ctx: int = 4,
    features_list: Sequence[int] = (6, 12, 18, 24),
    feature_map_layer: Sequence[int] = (0, 1, 2, 3),
    ckpt_every: int = 200,
    resume: bool = True,
    force_retrain: bool = False,
    dataset_manifest_hash: str = "unprovided",
    clip_weights_sha256: str = CLIP_SHA256,
    git_commit: str = PINNED_COMMIT,
    stop_after_steps: int = 0,
    log_every: int = 50,
) -> Dict[str, Any]:
    """Train MRAD-FT+ or MRAD-CLIP+ under Phase 2 controlled experiment settings."""
    if model_type not in ("mrad-ft", "mrad-clip"):
        raise ValueError(f"Unsupported model_type: {model_type!r}")
    if protocol not in ("paper_exact", "repo_default", "custom"):
        raise ValueError(f"Unsupported protocol: {protocol!r}")

    if protocol == "paper_exact":
        lr_eff = 5e-4 if learning_rate is None else float(learning_rate)
        cls_loss_eff = "bce" if cls_loss is None else str(cls_loss)
    elif protocol == "repo_default":
        lr_eff = 4e-4 if learning_rate is None else float(learning_rate)
        cls_loss_eff = "ce" if cls_loss is None else str(cls_loss)
    else:
        lr_eff = 5e-4 if learning_rate is None else float(learning_rate)
        cls_loss_eff = "bce" if cls_loss is None else str(cls_loss)

    _setup_seed_v2(seed)
    os.makedirs(save_dir, exist_ok=True)
    dev = device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu"

    PromptLearnerCls = repo_imports["AnomalyCLIP_PromptLearner"]
    FocalLossCls = repo_imports["FocalLoss"]
    BinaryDiceLossCls = repo_imports["BinaryDiceLoss"]
    AnomalyMLPCls = repo_imports["AnomalyMLP"]
    MLPCls = repo_imports["MLP"]
    ProjectorCls = repo_imports["Projector"]
    avg_fn = repo_imports["average_neighbor"]
    get_sim_map_fn = repo_imports.get("get_similarity_map", _fallback_get_similarity_map)
    comp_sim_fn = repo_imports.get("compute_similarity", _fallback_compute_similarity)

    freeze_clip_backbone_v2(clip_model)
    cache_keys, cache_values, cache_keys_patch, cache_values_patch = cache_tuple
    cache_keys = cache_keys.to(dev)
    cache_values = cache_values.to(dev)
    cache_keys_patch = cache_keys_patch.to(dev)
    cache_values_patch = cache_values_patch.to(dev)

    bank_hashes = {
        "image_bank_sha256": str(bank_manifest.get("image_bank", {}).get("sha256", "synthetic")),
        "patch_bank_sha256": str(bank_manifest.get("patch_bank", {}).get("sha256", "synthetic")),
        "bank_sample_ids_sha256": str(bank_manifest.get("bank_sample_ids_sha256", "synthetic")),
    }
    ema_cfg = (
        {"decay_min": float(ema_decay_min), "decay_max": float(ema_decay_max), "warmup_steps": int(ema_warmup_steps)}
        if use_ema
        else None
    )

    stem = "mrad_ft_plus" if model_type == "mrad-ft" else "mrad_clip_plus"
    final_path = os.path.join(save_dir, f"{stem}_final.pth")
    resume_path = os.path.join(save_dir, "resume.pth")
    history_path = os.path.join(save_dir, "history.json")
    expected_modules = (
        ("image_proj", "patch_proj")
        if model_type == "mrad-ft"
        else ("prompt_learner", "prompt_proj", "image_proj", "patch_proj")
    )

    base_meta: Dict[str, Any] = {
        "schema_version": "mrad_phase2_ckpt_v1",
        "git_commit": str(git_commit),
        "exp_tag": str(exp_tag),
        "model_type": str(model_type),
        "aux_dataset": str(aux_dataset),
        "split_kind": str(split_kind),
        "seed": int(seed),
        "protocol": str(protocol),
        "learning_rate": float(lr_eff),
        "cls_loss": str(cls_loss_eff),
        "ft_epochs": int(ft_epochs),
        "clip_epochs": int(clip_epochs) if model_type == "mrad-clip" else 0,
        "batch_size": int(batch_size),
        "image_size": int(image_size),
        "features_list": [int(x) for x in features_list],
        "feature_map_layer": [int(x) for x in feature_map_layer],
        "n_ctx": int(n_ctx),
        "depth": int(depth),
        "t_n_ctx": int(t_n_ctx),
        "use_ft_scheduler": bool(use_ft_scheduler),
        "use_clip_scheduler": bool(use_clip_scheduler) if model_type == "mrad-clip" else False,
        "use_ema": bool(use_ema),
        "ema_cfg": ema_cfg,
        "top_m_train": None if (top_m_train is None or int(top_m_train) <= 0) else int(top_m_train),
        "amp": bool(amp and dev.startswith("cuda")),
        "memory_bank_hashes": bank_hashes,
        "bank_included_categories": list(bank_manifest.get("bank_included_categories", [])),
        "bank_excluded_categories": list(bank_manifest.get("bank_excluded_categories", [])),
        "dataset_manifest_hash": str(dataset_manifest_hash),
        "clip_weights_sha256": str(clip_weights_sha256),
    }

    can_reuse, existing_sha = _check_phase2_final_ckpt(
        final_path, base_meta, expected_modules, force_retrain=force_retrain
    )
    if can_reuse:
        hist = json.load(open(history_path, "r", encoding="utf-8")) if os.path.isfile(history_path) else None
        return {
            "status": "reused",
            "final_path": final_path,
            "final_sha256": existing_sha,
            "meta": base_meta,
            "history": hist,
        }

    if force_retrain and os.path.isfile(resume_path):
        os.remove(resume_path)

    # Instantiate trainable modules (exact original architecture preserved)
    patch_in_dim = int(cache_keys_patch.shape[1])
    img_dim = int(cache_keys.shape[1])
    patch_proj = ProjectorCls(patch_in_dim, img_dim, length=2).to(dev)
    image_proj = (
        MLPCls(d_model=img_dim).to(dev)
        if "d_model" in MLPCls.__init__.__code__.co_varnames
        else MLPCls().to(dev)
    )
    prompt_proj = None
    prompt_learner = None
    if model_type == "mrad-clip":
        design_details = {
            "Prompt_length": int(n_ctx),
            "learnabel_text_embedding_depth": int(depth),
            "learnabel_text_embedding_length": int(t_n_ctx),
        }
        prompt_proj = (
            AnomalyMLPCls(d_model=img_dim).to(dev)
            if "d_model" in AnomalyMLPCls.__init__.__code__.co_varnames
            else AnomalyMLPCls().to(dev)
        )
        prompt_learner = PromptLearnerCls(clip_model.to("cpu"), design_details).to(dev)

    clip_model.to(dev)
    freeze_clip_backbone_v2(clip_model)

    sampler = EpochSamplerV2(len(train_dataset), int(seed))
    loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=int(batch_size),
        sampler=sampler,
        num_workers=0,
        pin_memory=bool(dev.startswith("cuda")),
    )
    steps_per_epoch = max(1, math.ceil(len(train_dataset) / float(batch_size)))
    total_epochs = int(ft_epochs) if model_type == "mrad-ft" else (int(ft_epochs) + int(clip_epochs))

    optimizer_ft = torch.optim.Adam(
        list(patch_proj.parameters()) + list(image_proj.parameters()),
        lr=float(lr_eff),
        betas=(0.5, 0.999),
    )
    scheduler_ft = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer_ft, T_max=max(1, int(ft_epochs) * steps_per_epoch), eta_min=1e-6
        )
        if use_ft_scheduler
        else None
    )

    optimizer_clip = None
    scheduler_clip = None
    if model_type == "mrad-clip":
        optimizer_clip = torch.optim.Adam(
            list(prompt_learner.parameters()) + list(prompt_proj.parameters()),
            lr=float(lr_eff),
            betas=(0.5, 0.999),
        )
        if use_clip_scheduler and int(clip_epochs) > 0:
            scheduler_clip = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer_clip, T_max=max(1, int(clip_epochs) * steps_per_epoch), eta_min=1e-6
            )

    ema_ft = (
        WarmupRampedEMA(
            {"image_proj": image_proj, "patch_proj": patch_proj},
            decay_min=ema_decay_min,
            decay_max=ema_decay_max,
            warmup_steps=ema_warmup_steps,
        )
        if use_ema
        else None
    )
    ema_clip = (
        WarmupRampedEMA(
            {"prompt_learner": prompt_learner, "prompt_proj": prompt_proj},
            decay_min=ema_decay_min,
            decay_max=ema_decay_max,
            warmup_steps=ema_warmup_steps,
        )
        if (use_ema and model_type == "mrad-clip")
        else None
    )

    use_amp_eff = bool(amp and dev.startswith("cuda"))
    scaler = _make_grad_scaler(dev, use_amp_eff)
    loss_focal = FocalLossCls()
    loss_dice = BinaryDiceLossCls()

    start_epoch, start_step = 0, 0
    history: Dict[str, Any] = {
        "exp_tag": exp_tag,
        "model_type": model_type,
        "aux_dataset": aux_dataset,
        "split_kind": split_kind,
        "meta": base_meta,
        "epochs": [],
        "resumed_events": [],
    }

    if resume and os.path.isfile(resume_path):
        st = torch_load_compat(resume_path, map_location="cpu")
        if isinstance(st, dict) and st.get("meta", {}).get("exp_tag") == exp_tag and st.get("meta", {}).get("seed") == int(seed):
            patch_proj.load_state_dict(st["patch_proj"])
            image_proj.load_state_dict(st["image_proj"])
            optimizer_ft.load_state_dict(st["optimizer_ft"])
            if scheduler_ft is not None and st.get("scheduler_ft") is not None:
                scheduler_ft.load_state_dict(st["scheduler_ft"])
            if model_type == "mrad-clip":
                prompt_learner.load_state_dict(st["prompt_learner"])
                prompt_proj.load_state_dict(st["prompt_proj"])
                optimizer_clip.load_state_dict(st["optimizer_clip"])
                if scheduler_clip is not None and st.get("scheduler_clip") is not None:
                    scheduler_clip.load_state_dict(st["scheduler_clip"])
            if ema_ft is not None and st.get("ema_ft") is not None:
                ema_ft.load_state_dict(st["ema_ft"])
            if ema_clip is not None and st.get("ema_clip") is not None:
                ema_clip.load_state_dict(st["ema_clip"])
            if scaler is not None and st.get("scaler") is not None:
                scaler.load_state_dict(st["scaler"])
            start_epoch = int(st["epoch"])
            start_step = int(st["step"])
            if isinstance(st.get("history"), dict):
                history = st["history"]
            if "rng" in st:
                _set_rng_state_v2(st["rng"])
            history["resumed_events"].append({
                "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "epoch": start_epoch,
                "step": start_step,
            })

    def _weights_payload() -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "image_proj": image_proj.state_dict(),
            "patch_proj": patch_proj.state_dict(),
        }
        if model_type == "mrad-clip":
            d["prompt_learner"] = prompt_learner.state_dict()
            d["prompt_proj"] = prompt_proj.state_dict()
        return d

    def _save_resume(ep_i: int, st_i: int) -> None:
        rm = dict(base_meta)
        rm["checkpoint_kind"] = "resume"
        rm["epoch"] = int(ep_i)
        rm["step"] = int(st_i)
        payload = _weights_payload()
        payload.update({
            "epoch": int(ep_i),
            "step": int(st_i),
            "optimizer_ft": optimizer_ft.state_dict(),
            "scheduler_ft": scheduler_ft.state_dict() if scheduler_ft is not None else None,
            "optimizer_clip": optimizer_clip.state_dict() if optimizer_clip is not None else None,
            "scheduler_clip": scheduler_clip.state_dict() if scheduler_clip is not None else None,
            "ema_ft": ema_ft.state_dict() if ema_ft is not None else None,
            "ema_clip": ema_clip.state_dict() if ema_clip is not None else None,
            "scaler": scaler.state_dict() if scaler is not None else None,
            "history": history,
            "rng": _get_rng_state_v2(),
        })
        _save_phase2_ckpt(resume_path, payload, rm)

    top_m_eff = base_meta["top_m_train"]
    steps_run = 0
    interrupted = False
    t_train0 = time.perf_counter()

    for epoch in range(start_epoch, total_epochs):
        is_ft_stage = epoch < int(ft_epochs)
        set_stage_trainability_v2(
            model_type=model_type,
            is_ft_stage=is_ft_stage,
            clip_model=clip_model,
            patch_proj=patch_proj,
            image_proj=image_proj,
            prompt_learner=prompt_learner,
            prompt_proj=prompt_proj,
        )
        step = start_step if epoch == start_epoch else 0
        sampler.set_epoch(epoch, skip_samples=step * int(batch_size))
        ep_losses: List[float] = []
        ep_t0 = time.perf_counter()

        for items in loader:
            image = items["img"].to(dev, non_blocking=dev.startswith("cuda"))
            label = items["anomaly"]
            gt = _normalize_gt_mask_v2(items["img_mask"], dev)

            with torch.no_grad():
                image_features, patch_features, _, patch_projections = clip_model.encode_image(
                    image, list(features_list), DPAM_layer=24
                )

            patch_proj_norm = avg_fn(patch_projections[3])
            patch_proj_norm = patch_proj_norm / patch_proj_norm.norm(dim=-1, keepdim=True)
            patch_f_in = avg_fn(patch_features[3])
            patch_f_in = patch_f_in / patch_f_in.norm(dim=-1, keepdim=True)

            if is_ft_stage:
                with _make_amp_autocast(dev, use_amp_eff):
                    seg_logit, _, _, _ = compute_patch_socre_v2(
                        patch_f_in,
                        cache_keys_patch,
                        cache_values_patch,
                        device=dev,
                        proj=patch_proj,
                        need_mask=True,
                        patch_projection=patch_proj_norm,
                        is_mradft=True,
                        use_proj=True,
                        top_m=top_m_eff,
                    )
                    seg_sim_map = get_sim_map_fn(seg_logit, int(image_size)).permute(0, 3, 1, 2)
                    seg_loss = loss_focal(seg_sim_map, gt) + loss_dice(seg_sim_map[:, 1, :, :], gt)

                    im_norm = image_features / image_features.norm(dim=-1, keepdim=True)
                    cls_logits, _ = compute_socre_v2(
                        im_norm,
                        cache_keys,
                        cache_values,
                        dev,
                        proj=image_proj,
                        need_mask=True,
                        use_proj=True,
                        top_m=top_m_eff,
                    )
                    img_loss = _compute_cls_loss_v2(cls_logits, label, cls_loss_eff, dev)
                    total_loss = seg_loss + img_loss

                if not torch.isfinite(total_loss):
                    raise FloatingPointError(f"Non-finite Stage 1 loss at ep={epoch+1}, step={step}")

                optimizer_ft.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(total_loss).backward()
                    scaler.step(optimizer_ft)
                    scaler.update()
                else:
                    total_loss.backward()
                    optimizer_ft.step()

                if scheduler_ft is not None:
                    scheduler_ft.step()
                if ema_ft is not None:
                    ema_ft.update({"image_proj": image_proj, "patch_proj": patch_proj})
                ep_losses.append(float(total_loss.item()))
            else:
                with torch.no_grad():
                    _, patch_f_bia, _, _ = compute_patch_socre_v2(
                        patch_f_in,
                        cache_keys_patch,
                        cache_values_patch,
                        device=dev,
                        proj=patch_proj,
                        need_mask=True,
                        patch_projection=patch_proj_norm,
                        is_mradft=False,
                        use_proj=True,
                        top_m=top_m_eff,
                    )
                with _make_amp_autocast(dev, use_amp_eff):
                    bias = prompt_proj(patch_f_bia[:, 0, :], patch_f_bia[:, 1, :])
                    prompts, tokenized_prompts, compound_prompts_text = prompt_learner(cls_id=None, bias=bias)
                    text_features = clip_model.encode_text_learn(
                        prompts, tokenized_prompts, compound_prompts_text
                    ).float()
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

                    clip_loss = torch.tensor(0.0, device=dev)
                    for idx, pf_layer in enumerate(patch_projections):
                        if idx >= int(feature_map_layer[3]):
                            pf_avg = avg_fn(pf_layer)
                            pf_avg = pf_avg / pf_avg.norm(dim=-1, keepdim=True)
                            sim = comp_sim_fn(pf_avg, text_features)
                            sim_map = get_sim_map_fn(sim, int(image_size)).permute(0, 3, 1, 2)
                            clip_loss = clip_loss + loss_focal(sim_map, gt)
                            clip_loss = clip_loss + loss_dice(sim_map[:, 1, :, :], gt)
                            clip_loss = clip_loss + loss_dice(sim_map[:, 0, :, :], 1.0 - gt)

                if not torch.isfinite(clip_loss):
                    raise FloatingPointError(f"Non-finite Stage 2 loss at ep={epoch+1}, step={step}")

                optimizer_clip.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(clip_loss).backward()
                    scaler.step(optimizer_clip)
                    scaler.update()
                else:
                    clip_loss.backward()
                    optimizer_clip.step()

                if scheduler_clip is not None:
                    scheduler_clip.step()
                if ema_clip is not None:
                    ema_clip.update({"prompt_learner": prompt_learner, "prompt_proj": prompt_proj})
                ep_losses.append(float(clip_loss.item()))

            step += 1
            steps_run += 1
            if ckpt_every > 0 and step % ckpt_every == 0 and step < steps_per_epoch:
                _save_resume(epoch, step)
            if stop_after_steps > 0 and steps_run >= int(stop_after_steps):
                if step < steps_per_epoch:
                    _save_resume(epoch, step)
                else:
                    _save_resume(epoch + 1, 0)
                interrupted = True
                break

        if interrupted:
            return {"status": "interrupted", "resume_path": resume_path, "history": history}

        # Apply EMA weights right at the end of Stage 1 (so Stage 2 freezes smoothed FT weights)
        if is_ft_stage and (epoch + 1) == int(ft_epochs) and ema_ft is not None:
            ema_ft.apply_to({"image_proj": image_proj, "patch_proj": patch_proj})

        lr_end = float((optimizer_ft if is_ft_stage else optimizer_clip).param_groups[0]["lr"])
        history["epochs"].append({
            "epoch": epoch + 1,
            "stage": "ft" if is_ft_stage else "clip",
            "steps": step,
            "mean_loss": round(float(np.mean(ep_losses)), 6) if ep_losses else None,
            "lr_end": lr_end,
            "elapsed_s": round(time.perf_counter() - ep_t0, 3),
        })
        atomic_json_dump(history_path, history)
        _save_resume(epoch + 1, 0)
        start_step = 0

    # Apply Stage 2 EMA weights at end of CLIP training before saving final checkpoint
    if model_type == "mrad-clip" and ema_clip is not None:
        ema_clip.apply_to({"prompt_learner": prompt_learner, "prompt_proj": prompt_proj})

    final_meta = dict(base_meta)
    final_meta["checkpoint_kind"] = "final"
    final_meta["epoch"] = total_epochs
    final_meta["total_train_time_s"] = round(time.perf_counter() - t_train0, 3)
    final_meta["saved_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    _save_phase2_ckpt(final_path, _weights_payload(), final_meta)

    gc.collect()
    if dev.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "status": "trained",
        "final_path": final_path,
        "final_sha256": sha256_file(final_path),
        "meta": final_meta,
        "history": history,
    }


# ---------------------------------------------------------------------------
# Phase 2 Shared-Backbone Inference Enhancements: Multi-Percentile + H-Flip TTA + Top-M
# ---------------------------------------------------------------------------

def compute_multi_percentile_score(
    amap_2d: np.ndarray,
    *,
    top_percentiles: Sequence[float] = (0.01,),
    percentile_weights: Optional[Sequence[float]] = None,
) -> Tuple[float, Dict[str, float]]:
    """Compute weighted top-k percentile mean from a 2D anomaly map.

    When top_percentiles == (0.01,), matches Phase 1 torch.topk(flat, max(1, int(N * 0.01))).mean()
    within floating-point tolerance.
    """
    flat = torch.from_numpy(np.asarray(amap_2d, dtype=np.float32).reshape(-1))
    n = int(flat.shape[0])
    pcts = [float(p) for p in top_percentiles]
    if not pcts:
        raise ValueError("top_percentiles must be non-empty")
    if percentile_weights is None:
        w = [1.0 / float(len(pcts))] * len(pcts)
    else:
        w = [float(x) for x in percentile_weights]
        if len(w) != len(pcts):
            raise ValueError(f"percentile_weights len {len(w)} != top_percentiles len {len(pcts)}")
        s = sum(w)
        if s <= 0.0:
            raise ValueError("percentile_weights must sum to a positive number")
        w = [x / s for x in w]

    # Always compute canonical 0.5%, 1.0%, 2.0% components for zero-GPU CPU re-scoring / diagnostics
    diag_pcts: Dict[str, float] = {}
    for canonical_p, label in ((0.005, "topk_0p5"), (0.01, "topk_1p0"), (0.02, "topk_2p0")):
        kk = max(1, int(n * canonical_p))
        diag_pcts[label] = float(torch.topk(flat, kk)[0].mean().item())

    weighted_sum = 0.0
    for p, wt in zip(pcts, w):
        kk = max(1, int(n * p))
        if abs(p - 0.005) < 1e-9:
            val = diag_pcts["topk_0p5"]
        elif abs(p - 0.01) < 1e-9:
            val = diag_pcts["topk_1p0"]
        elif abs(p - 0.02) < 1e-9:
            val = diag_pcts["topk_2p0"]
        else:
            val = float(torch.topk(flat, kk)[0].mean().item())
        weighted_sum += wt * val
    return float(weighted_sum), diag_pcts


def _forward_single_view_phase2(
    *,
    head: str,
    shared: Dict[str, Any],
    clip_model: nn.Module,
    cache_keys: torch.Tensor,
    cache_values: torch.Tensor,
    cache_keys_patch: torch.Tensor,
    cache_values_patch: torch.Tensor,
    head_modules: Optional[Dict[str, Any]],
    average_neighbor_fn: Any,
    get_similarity_map_fn: Any,
    compute_similarity_fn: Any,
    feature_map_layer: Sequence[int],
    image_size: int,
    sigma: int,
    device: str,
    top_m: Optional[int] = None,
) -> Tuple[np.ndarray, float]:
    use_proj = head != "mrad-tf"
    mods = head_modules or {}
    patch_proj = mods.get("patch_proj") if use_proj else None
    image_proj = mods.get("image_proj") if use_proj else None

    seg_logit, patch_f_bia_out, _, _ = compute_patch_socre_v2(
        shared["patch_f_bia"],
        cache_keys_patch,
        cache_values_patch,
        device=device,
        proj=patch_proj,
        need_mask=False,
        patch_projection=shared["patch_projection_norm"],
        is_mradft=(head != "mrad-clip"),
        use_proj=use_proj,
        top_m=top_m,
    )
    seg_sim_map = get_similarity_map_fn(seg_logit, int(image_size))

    text_features = None
    if head == "mrad-clip":
        prompt_proj = mods["prompt_proj"]
        prompt_learner = mods["prompt_learner"]
        bias = prompt_proj(patch_f_bia_out[:, 0, :], patch_f_bia_out[:, 1, :])
        prompts, tokenized_prompts, compound_prompts_text = prompt_learner(cls_id=None, bias=bias)
        text_features = clip_model.encode_text_learn(prompts, tokenized_prompts, compound_prompts_text).float()
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    cache_logits, _ = compute_socre_v2(
        shared["image_features_norm"],
        cache_keys,
        cache_values,
        device,
        proj=image_proj,
        use_proj=use_proj,
        top_m=top_m,
    )
    y_cls_val = float(cache_logits.reshape(-1, 2)[0, 1].item())

    amap_list: List[torch.Tensor] = []
    for layer_idx, pf in enumerate(shared["patch_projections"]):
        if layer_idx >= int(feature_map_layer[3]):
            if head == "mrad-clip":
                pf_avg = average_neighbor_fn(pf)
                pf_avg = pf_avg / pf_avg.norm(dim=-1, keepdim=True)
                sim = compute_similarity_fn(pf_avg, text_features)
                sim_map = get_similarity_map_fn(sim, int(image_size))
                amap_list.append((sim_map[..., 1] + 1.0 - sim_map[..., 0]) / 2.0)
            else:
                amap_list.append(seg_sim_map[..., 1])

    amap_stack = torch.stack(amap_list)
    amap_smooth = torch.stack(
        [torch.from_numpy(gaussian_filter(i, sigma=int(sigma))) for i in amap_stack.detach().cpu()],
        dim=0,
    )
    amap = amap_smooth.sum(dim=0).detach().cpu().numpy().astype(np.float32, copy=False).reshape(image_size, image_size)
    return amap, y_cls_val


def forward_head_from_shared_phase2(
    *,
    head: str,
    shared_orig: Dict[str, Any],
    shared_hflip: Optional[Dict[str, Any]],
    clip_model: nn.Module,
    cache_keys: torch.Tensor,
    cache_values: torch.Tensor,
    cache_keys_patch: torch.Tensor,
    cache_values_patch: torch.Tensor,
    head_modules: Optional[Dict[str, Any]],
    repo_imports: Dict[str, Any],
    feature_map_layer: Sequence[int] = (0, 1, 2, 3),
    image_size: int = 518,
    sigma: int = 4,
    k: float = 0.5,
    top_m: Optional[int] = None,
    use_hflip_tta: bool = False,
    top_percentiles: Sequence[float] = (0.01,),
    percentile_weights: Optional[Sequence[float]] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Run one MRAD head with optional sparse Top-M, 2x H-Flip TTA, and multi-percentile fusion."""
    avg_fn = repo_imports["average_neighbor"]
    get_sim_map_fn = repo_imports.get("get_similarity_map", _fallback_get_similarity_map)
    comp_sim_fn = repo_imports.get("compute_similarity", _fallback_compute_similarity)

    amap, y_cls = _forward_single_view_phase2(
        head=head,
        shared=shared_orig,
        clip_model=clip_model,
        cache_keys=cache_keys,
        cache_values=cache_values,
        cache_keys_patch=cache_keys_patch,
        cache_values_patch=cache_values_patch,
        head_modules=head_modules,
        average_neighbor_fn=avg_fn,
        get_similarity_map_fn=get_sim_map_fn,
        compute_similarity_fn=comp_sim_fn,
        feature_map_layer=feature_map_layer,
        image_size=image_size,
        sigma=sigma,
        device=device,
        top_m=top_m,
    )

    if use_hflip_tta:
        if shared_hflip is None:
            raise ValueError("use_hflip_tta=True requires shared_hflip backbone features")
        amap_flip, y_cls_flip = _forward_single_view_phase2(
            head=head,
            shared=shared_hflip,
            clip_model=clip_model,
            cache_keys=cache_keys,
            cache_values=cache_values,
            cache_keys_patch=cache_keys_patch,
            cache_values_patch=cache_values_patch,
            head_modules=head_modules,
            average_neighbor_fn=avg_fn,
            get_similarity_map_fn=get_sim_map_fn,
            compute_similarity_fn=comp_sim_fn,
            feature_map_layer=feature_map_layer,
            image_size=image_size,
            sigma=sigma,
            device=device,
            top_m=top_m,
        )
        amap_unflipped = np.ascontiguousarray(np.flip(amap_flip, axis=-1), dtype=np.float32)
        amap = (0.5 * (amap + amap_unflipped)).astype(np.float32, copy=False)
        y_cls = float(0.5 * (y_cls + y_cls_flip))

    topk_mean, diag_pcts = compute_multi_percentile_score(
        amap, top_percentiles=top_percentiles, percentile_weights=percentile_weights
    )
    fused_score = float((1.0 - float(k)) * topk_mean + float(k) * y_cls)

    return {
        "amap": amap,
        "y_cls": y_cls,
        "topk_mean": topk_mean,
        "fused_score": fused_score,
        "topk_0p5": diag_pcts["topk_0p5"],
        "topk_1p0": diag_pcts["topk_1p0"],
        "topk_2p0": diag_pcts["topk_2p0"],
        "inference_cost_multiplier": 2.0 if use_hflip_tta else 1.0,
    }


def encode_shared_backbone_with_optional_tta(
    clip_model: nn.Module,
    img_tensor: torch.Tensor,
    *,
    features_list: Sequence[int],
    average_neighbor_fn: Any,
    use_hflip_tta: bool = False,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Encode original image (and horizontally flipped image if TTA enabled) once across all heads."""
    shared_orig = encode_shared_backbone_features(
        clip_model, img_tensor, features_list=features_list, average_neighbor_fn=average_neighbor_fn
    )
    shared_hflip = None
    if use_hflip_tta:
        img_flip = torch.flip(img_tensor, dims=[-1])
        shared_hflip = encode_shared_backbone_features(
            clip_model, img_flip, features_list=features_list, average_neighbor_fn=average_neighbor_fn
        )
    return shared_orig, shared_hflip
