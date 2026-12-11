"""Patched, reproducible MRAD training pipeline (MRAD-FT & MRAD-CLIP).

Fixes verified Phase 1 P0/P1 bugs while strictly preserving the immutable scientific baseline
under both PAPER_EXACT=True (LR=5e-4, BCE, k=0.5) and PAPER_EXACT=False (LR=4e-4, CE/0.07, k=0.7):
  - Explicit CLIP backbone freezing (requires_grad=False, .eval()) preserving prompt gradients.
  - Stage 2 freezing of patch_proj & image_proj BEFORE batch 0 and on mid-Stage-2 resume.
  - Stage 2 compute_patch_socre preserved under torch.no_grad() for patch_f_bia; unused 518x518
    seg_similarity_map and seg_loss moved strictly inside Stage 1.
  - Batch-size-1 safe tensor shapes across BCE, CE, FocalLoss, BinaryDiceLoss.
  - Source-verified BCE probability checks ([0,1], row-sum ~ 1.0, anomaly index 1).
  - Atomic metadata-embedded checkpoints for resume.pth, every epoch_*.pth, and *_final.pth.
  - Full RNG, optimizer, scheduler, sampler, and AMP scaler state restoration + history.json.
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.build_cache_mrad import validate_existing_memory_banks
from src.checkpoint_utils import (
    build_checkpoint_meta,
    check_existing_final_checkpoint,
    load_checkpoint_strict,
    save_checkpoint_atomic,
)
from src.env_utils import (
    CLIP_SHA256,
    PINNED_COMMIT,
    atomic_json_dump,
    get_rng_state,
    make_dataloader_generator,
    make_worker_init_fn,
    set_rng_state,
    setup_seed,
    sha256_file,
    str2bool,
)
from src.param_audit import (
    build_static_param_report,
    freeze_clip_backbone,
    set_stage_trainability,
)


class EpochSampler(torch.utils.data.Sampler):
    """Deterministic per-epoch shuffle sampler supporting exact mid-epoch skip on resume."""

    def __init__(self, n: int, seed: int):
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
        return iter(self.get_epoch_order()[self.skip:])

    def __len__(self) -> int:
        return max(0, self.n - self.skip)


def _setup_clean_logger(save_path: str, name: str = "mrad_train") -> logging.Logger:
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
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def validate_cls_probs_for_bce(cls_probs: torch.Tensor) -> torch.Tensor:
    """Source-verified validation for compute_socre() output before BCE loss.

    Verified in Phase 1 from mrad.py:128-130: compute_socre() multiplies softmax weights
    by one-hot cache_values ([normal=0, anomaly=1]), yielding a normalized 2-class
    probability distribution summing to 1.0 with anomaly probability at column index 1.
    """
    probs = cls_probs.reshape(-1, 2)
    if not torch.isfinite(probs).all():
        raise ValueError("Non-finite values in image-level retrieval probabilities.")
    if probs.min().item() < -1e-5 or probs.max().item() > 1.0 + 1e-5:
        raise ValueError(
            f"Expected normalized probabilities in [0, 1] for BCE mode, got "
            f"[{probs.min().item():.6f}, {probs.max().item():.6f}]."
        )
    row_sums = probs.sum(dim=-1)
    if not torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4):
        raise ValueError(
            f"Expected 2-class probability rows summing to 1.0 for BCE mode, got "
            f"min_sum={row_sums.min().item():.6f}, max_sum={row_sums.max().item():.6f}."
        )
    return probs[:, 1].clamp(1e-6, 1.0 - 1e-6)


def compute_image_classification_loss(
    logits: torch.Tensor,
    label: torch.Tensor,
    cls_loss_mode: str,
    device: str,
) -> torch.Tensor:
    """B=1-safe classification loss supporting PAPER_EXACT ('bce') and repo-official ('ce')."""
    probs_2d = logits.reshape(-1, 2)
    if cls_loss_mode == "bce":
        p_anom = validate_cls_probs_for_bce(probs_2d)
        target = label.float().reshape(-1).to(device)
        return F.binary_cross_entropy(p_anom, target)
    elif cls_loss_mode == "ce":
        scaled = probs_2d / 0.07
        target = label.long().reshape(-1).to(device)
        return F.cross_entropy(scaled, target)
    else:
        raise ValueError(f"Unsupported cls_loss mode: {cls_loss_mode!r}")


def _normalize_gt_mask(raw_mask: torch.Tensor, device: str) -> torch.Tensor:
    """B=1-safe mask normalization returning float tensor of shape [B, H, W] in {0.0, 1.0}."""
    gt = raw_mask.to(device)
    if gt.ndim == 4 and gt.shape[1] == 1:
        gt = gt.squeeze(1)
    elif gt.ndim == 2:
        gt = gt.unsqueeze(0)
    if gt.ndim != 3:
        raise ValueError(f"Expected mask tensor of shape [B, 1, H, W] or [B, H, W], got {tuple(raw_mask.shape)}")
    return (gt > 0.5).float()


def _fallback_get_similarity_map(sm: torch.Tensor, shape: int) -> torch.Tensor:
    side = int(sm.shape[1] ** 0.5)
    sm = sm.reshape(sm.shape[0], side, side, -1).permute(0, 3, 1, 2)
    sm = F.interpolate(sm, shape, mode="bilinear")
    return sm.permute(0, 2, 3, 1)


def _fallback_compute_similarity(image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
    similarity = torch.matmul(image_features, text_features.transpose(1, 2))
    return (similarity / 0.07).softmax(-1)


def run_training(
    args: argparse.Namespace,
    *,
    clip_model_override: Optional[torch.nn.Module] = None,
    dataset_override: Optional[torch.utils.data.Dataset] = None,
    cache_override: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    repo_imports_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute MRAD-FT or MRAD-CLIP training cleanly with optional dependency injection for local tests."""
    setup_seed(args.seed)
    os.makedirs(args.save_path, exist_ok=True)
    logger = _setup_clean_logger(args.save_path)
    device = args.device if (str(args.device).startswith("cuda") and torch.cuda.is_available()) else "cpu"
    model_type = args.model_type

    # Import repo components (or test overrides)
    if repo_imports_override is not None:
        PromptLearnerCls = repo_imports_override["AnomalyCLIP_PromptLearner"]
        FocalLossCls = repo_imports_override["FocalLoss"]
        BinaryDiceLossCls = repo_imports_override["BinaryDiceLoss"]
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
        from utils.loss import BinaryDiceLoss as BinaryDiceLossCls
        from utils.loss import FocalLoss as FocalLossCls
        from utils.transforms import get_transform as get_transform_fn

        get_similarity_map_fn = AnomalyCLIP_lib.get_similarity_map
        compute_similarity_fn = AnomalyCLIP_lib.compute_similarity
        load_clip_fn = AnomalyCLIP_lib.load

    design_details = {
        "Prompt_length": args.n_ctx,
        "learnabel_text_embedding_depth": args.depth,
        "learnabel_text_embedding_length": args.t_n_ctx,
    }

    # Load and EXPLICITLY FREEZE CLIP backbone immediately
    if clip_model_override is not None:
        model = clip_model_override
    else:
        model, _ = load_clip_fn("ViT-L/14@336px", device=device, design_details=design_details)
        model.visual.DAPM_replace(DPAM_layer=24)
    n_clip_frozen = freeze_clip_backbone(model)
    logger.info("CLIP backbone frozen explicitly: %s parameters (requires_grad=False, eval mode)", f"{n_clip_frozen:,}")

    # Dataset & deterministic resumable sampler
    if dataset_override is not None:
        train_data = dataset_override
    else:
        preprocess, target_transform = get_transform_fn(args)
        train_data = DatasetCls(
            root=args.data_path,
            transform=preprocess,
            target_transform=target_transform,
            dataset_name=args.dataset,
        )

    sampler = EpochSampler(len(train_data), args.seed)
    num_workers = int(args.num_workers)
    dl_kwargs: Dict[str, Any] = {
        "batch_size": args.batch_size,
        "sampler": sampler,
        "num_workers": num_workers,
        "pin_memory": bool(args.pin_memory and device.startswith("cuda")),
    }
    if num_workers > 0:
        dl_kwargs["worker_init_fn"] = make_worker_init_fn(args.seed)
        dl_kwargs["generator"] = make_dataloader_generator(args.seed)
    train_dataloader = torch.utils.data.DataLoader(train_data, **dl_kwargs)
    steps_per_epoch = math.ceil(len(train_data) / args.batch_size)

    # Load & validate memory bank hashes
    if cache_override is not None:
        cache_keys, cache_values, cache_keys_patch, cache_values_patch = cache_override
        cache_keys = cache_keys.to(device)
        cache_values = cache_values.to(device)
        cache_keys_patch = cache_keys_patch.to(device)
        cache_values_patch = cache_values_patch.to(device)
        memory_bank_hashes = {
            "image_bank_sha256": "synthetic_override",
            "patch_bank_sha256": "synthetic_override",
        }
    else:
        f_img = os.path.join(args.cache_dir, f"cache_model_{args.dataset}.pt")
        f_pat = os.path.join(args.cache_dir, f"cache_patch_model_{args.dataset}.pt")
        ok, bank_meta, reason = validate_existing_memory_banks(
            args.cache_dir,
            args.dataset,
            expected_dataset_manifest_hash=(
                args.dataset_manifest_hash if args.dataset_manifest_hash != "unprovided" else None
            ),
            expected_clip_sha=args.clip_weights_sha256,
            expected_git_commit=args.git_commit,
            expected_image_size=args.image_size,
        )
        if not ok:
            raise RuntimeError(
                f"Refusing to train with invalid/missing memory banks for {args.dataset}: {reason}. "
                "Run build_cache_mrad.py first."
            )
        memory_bank_hashes = {
            "image_bank_sha256": bank_meta["image_bank"]["sha256"],
            "patch_bank_sha256": bank_meta["patch_bank"]["sha256"],
        }
        cache_keys, cache_values = build_cache_fn(
            load_cache=True, clip_model=model, train_loader_cache=None, device=device, dir=f_img
        )
        cache_keys_patch, cache_values_patch = build_patch_cache_fn(
            load_cache=True, clip_model=model, train_loader_cache=None, device=device, dir=f_pat
        )

    # Initialize trainable modules (exact original architecture preserved!)
    patch_in_dim = int(cache_keys_patch.shape[1])
    img_dim = int(cache_keys.shape[1])
    patch_proj = ProjectorCls(patch_in_dim, img_dim, length=2).to(device)
    image_proj = MLPCls(d_model=img_dim).to(device) if "d_model" in MLPCls.__init__.__code__.co_varnames else MLPCls().to(device)

    prompt_proj = None
    prompt_learner = None
    if model_type == "mrad-clip":
        prompt_proj = (
            AnomalyMLPCls(d_model=img_dim).to(device)
            if "d_model" in AnomalyMLPCls.__init__.__code__.co_varnames
            else AnomalyMLPCls().to(device)
        )
        prompt_learner = PromptLearnerCls(model.to("cpu"), design_details).to(device)

    model.to(device)
    freeze_clip_backbone(model)

    total_epochs = args.ft_epochs if model_type == "mrad-ft" else (args.ft_epochs + args.clip_epochs)

    # Optimizers & scheduler (exact immutable baseline defaults; overridable only for explicit ablations)
    optimizer_ft = torch.optim.Adam(
        list(patch_proj.parameters()) + list(image_proj.parameters()),
        lr=args.learning_rate,
        betas=(0.5, 0.999),
    )

    if args.use_ft_scheduler == "auto":
        use_ft_scheduler = (model_type == "mrad-ft")
    else:
        use_ft_scheduler = str2bool(args.use_ft_scheduler)

    scheduler_ft = None
    scheduler_cfg: Dict[str, Any] = {"stage1_scheduler": None, "stage2_scheduler": None}
    if use_ft_scheduler:
        ft_total_steps = max(1, args.ft_epochs * steps_per_epoch)
        scheduler_ft = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer_ft, T_max=ft_total_steps, eta_min=1e-6
        )
        scheduler_cfg["stage1_scheduler"] = {
            "type": "CosineAnnealingLR",
            "T_max": ft_total_steps,
            "eta_min": 1e-6,
        }

    optimizer_clip = None
    if model_type == "mrad-clip":
        optimizer_clip = torch.optim.Adam(
            list(prompt_learner.parameters()) + list(prompt_proj.parameters()),
            lr=args.learning_rate,
            betas=(0.5, 0.999),
        )

    use_amp = bool(args.amp and device.startswith("cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.startswith("cuda") else None

    # Parameter audit summary (distinguishing architectural, Paper Table 4, dead, and active params)
    param_report = build_static_param_report(
        model_type=model_type,
        clip_model=model,
        patch_proj=patch_proj,
        image_proj=image_proj,
        prompt_learner=prompt_learner,
        prompt_proj=prompt_proj,
    )
    ps = param_report["summary_excluding_clip_backbone"]
    logger.info(
        "Parameter audit [%s]: architectural=%s | paper_table4=%s | expected_active=%s | dead_mlp=%s | dead_cpp=%s",
        model_type,
        f"{ps['architecturally_present_params']:,}",
        f"{ps['paper_table4_reported_params']:,}",
        f"{ps['expected_active_params_across_training']:,}",
        f"{ps['dead_prompt_learner_mlp_params']:,}",
        f"{ps['dead_compound_prompt_projections_params']:,}",
    )

    ablation_flags = {
        "use_ft_scheduler": bool(use_ft_scheduler),
        "use_bg_dice_stage1": bool(args.use_bg_dice_stage1),
        "amp": bool(use_amp),
    }
    optimizer_cfg = {"type": "Adam", "lr": float(args.learning_rate), "betas": [0.5, 0.999]}

    base_meta = build_checkpoint_meta(
        exp_tag=args.exp_tag,
        model_type=model_type,
        dataset=args.dataset,
        aux_dataset=args.dataset,
        seed=args.seed,
        paper_exact=args.paper_exact,
        learning_rate=args.learning_rate,
        cls_loss=args.cls_loss,
        ft_epochs=args.ft_epochs,
        clip_epochs=args.clip_epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        features_list=args.features_list,
        feature_map_layer=args.feature_map_layer,
        n_ctx=args.n_ctx,
        depth=args.depth,
        t_n_ctx=args.t_n_ctx,
        scheduler_cfg=scheduler_cfg,
        optimizer_cfg=optimizer_cfg,
        trainable_param_report=ps,
        dataset_manifest_hash=args.dataset_manifest_hash,
        memory_bank_hashes=memory_bank_hashes,
        clip_weights_sha256=args.clip_weights_sha256,
        git_commit=args.git_commit,
        ablation_flags=ablation_flags,
        checkpoint_kind="config",
    )

    stem = "mrad_ft" if model_type == "mrad-ft" else "mrad_clip"
    final_path = os.path.join(args.save_path, f"{stem}_final.pth")
    resume_path = args.resume_path or os.path.join(args.save_path, "resume.pth")
    history_path = os.path.join(args.save_path, "history.json")
    expected_modules = (
        ("image_proj", "patch_proj")
        if model_type == "mrad-ft"
        else ("prompt_learner", "prompt_proj", "image_proj", "patch_proj")
    )

    # STRICT TRUST CHECK: never skip training on bare file existence!
    action, _ = check_existing_final_checkpoint(
        final_path, base_meta, expected_modules=expected_modules, force_retrain=args.force_retrain
    )
    if action == "reuse":
        logger.info("VERIFIED existing final checkpoint matches all metadata -> reusing: %s", final_path)
        existing_hist = json.load(open(history_path, encoding="utf-8")) if os.path.isfile(history_path) else None
        for h in logger.handlers[:]:
            logger.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass
        return {
            "status": "reused",
            "final_path": final_path,
            "final_sha256": sha256_file(final_path),
            "history": existing_hist,
            "param_report": param_report,
        }

    # If force_retrain=True, remove stale resume.pth to avoid mixing states
    if args.force_retrain and os.path.exists(resume_path):
        os.remove(resume_path)
        logger.info("FORCE_RETRAIN=True: removed previous resume checkpoint %s", resume_path)

    # Save experiment metadata file
    atomic_json_dump(os.path.join(args.save_path, "exp_meta.json"), base_meta)

    loss_focal = FocalLossCls()
    loss_dice = BinaryDiceLossCls()

    # Resume restoration (strict metadata validation!)
    start_epoch, start_step = 0, 0
    loss_list: List[float] = []
    seg_loss_list: List[float] = []
    img_loss_list: List[float] = []
    clip_loss_list: List[float] = []
    epoch_elapsed_prior = 0.0
    history: Dict[str, Any] = {
        "exp_tag": args.exp_tag,
        "model_type": model_type,
        "dataset": args.dataset,
        "meta": base_meta,
        "epochs": [],
        "resumed_events": [],
    }

    if args.resume and os.path.exists(resume_path):
        st = load_checkpoint_strict(
            resume_path,
            expected_meta=base_meta,
            expected_modules=expected_modules,
            require_meta=True,
            map_location="cpu",
        )
        patch_proj.load_state_dict(st["patch_proj"])
        image_proj.load_state_dict(st["image_proj"])
        optimizer_ft.load_state_dict(st["optimizer_ft"])
        if scheduler_ft is not None and st.get("scheduler_ft") is not None:
            scheduler_ft.load_state_dict(st["scheduler_ft"])
        if model_type == "mrad-clip":
            prompt_learner.load_state_dict(st["prompt_learner"])
            prompt_proj.load_state_dict(st["prompt_proj"])
            optimizer_clip.load_state_dict(st["optimizer_clip"])
        if scaler is not None and st.get("scaler") is not None:
            scaler.load_state_dict(st["scaler"])
        start_epoch = int(st["epoch"])
        start_step = int(st["step"])
        loss_list = list(st.get("loss_list", []))
        seg_loss_list = list(st.get("seg_loss_list", []))
        img_loss_list = list(st.get("img_loss_list", []))
        clip_loss_list = list(st.get("clip_loss_list", []))
        epoch_elapsed_prior = float(st.get("epoch_elapsed_s", 0.0))
        if isinstance(st.get("history"), dict):
            history = st["history"]
        set_rng_state(st["rng"])
        history["resumed_events"].append({
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "resume_path": resume_path,
            "epoch": start_epoch,
            "step": start_step,
        })
        logger.info(
            "RESUMED (verified metadata) from %s -> epoch %d/%d, batch %d/%d",
            resume_path,
            start_epoch + 1,
            total_epochs,
            start_step,
            steps_per_epoch,
        )
        del st
    else:
        logger.info("Training from scratch (seed=%d, paper_exact=%s, lr=%g, cls_loss=%s)",
                    args.seed, args.paper_exact, args.learning_rate, args.cls_loss)

    def _model_weights_payload() -> Dict[str, Any]:
        d = {
            "image_proj": image_proj.state_dict(),
            "patch_proj": patch_proj.state_dict(),
        }
        if model_type == "mrad-clip":
            d["prompt_learner"] = prompt_learner.state_dict()
            d["prompt_proj"] = prompt_proj.state_dict()
        return d

    def _save_resume(epoch_idx: int, step_idx: int, ep_elapsed: float) -> None:
        meta = dict(base_meta)
        meta["checkpoint_kind"] = "resume"
        meta["epoch"] = int(epoch_idx)
        meta["step"] = int(step_idx)
        meta["saved_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        state = _model_weights_payload()
        state.update({
            "epoch": int(epoch_idx),
            "step": int(step_idx),
            "optimizer_ft": optimizer_ft.state_dict(),
            "scheduler_ft": scheduler_ft.state_dict() if scheduler_ft is not None else None,
            "optimizer_clip": optimizer_clip.state_dict() if optimizer_clip is not None else None,
            "scaler": scaler.state_dict() if scaler is not None else None,
            "loss_list": list(loss_list),
            "seg_loss_list": list(seg_loss_list),
            "img_loss_list": list(img_loss_list),
            "clip_loss_list": list(clip_loss_list),
            "epoch_elapsed_s": float(ep_elapsed),
            "sampler_state": sampler.state_dict(),
            "history": history,
            "rng": get_rng_state(),
        })
        save_checkpoint_atomic(resume_path, state, meta)

    trace_fp = open(args.trace_batches_path, "a", encoding="utf-8") if getattr(args, "trace_batches_path", None) else None
    steps_run_this_call = 0
    interrupted_early = False

    try:
        for epoch in range(start_epoch, total_epochs):
            is_ft_stage = epoch < args.ft_epochs
            # CRITICAL FIX (BUG-01 & BUG-02): set exact stage trainability BEFORE batch 0 & on resume!
            set_stage_trainability(
                model_type=model_type,
                is_ft_stage=is_ft_stage,
                clip_model=model,
                patch_proj=patch_proj,
                image_proj=image_proj,
                prompt_learner=prompt_learner,
                prompt_proj=prompt_proj,
            )

            resuming_mid_epoch = (epoch == start_epoch and start_step > 0)
            if not resuming_mid_epoch:
                loss_list, seg_loss_list, img_loss_list, clip_loss_list = [], [], [], []
                epoch_elapsed_prior = 0.0
            step = start_step if epoch == start_epoch else 0
            sampler.set_epoch(epoch, skip_samples=step * args.batch_size)

            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats(device)
            ep_t0 = time.perf_counter()

            for items in train_dataloader:
                image = items["img"].to(device, non_blocking=device.startswith("cuda"))
                label = items["anomaly"]
                gt = _normalize_gt_mask(items["img_mask"], device)

                with torch.no_grad():
                    image_features, patch_features, all_cls_tokens, patch_projections = model.encode_image(
                        image, args.features_list, DPAM_layer=24
                    )

                patch_pojection = average_neighbor_fn(patch_projections[3])
                patch_pojection = patch_pojection / patch_pojection.norm(dim=-1, keepdim=True)

                patch_f_in = average_neighbor_fn(patch_features[3])
                patch_f_in = patch_f_in / patch_f_in.norm(dim=-1, keepdim=True)

                amp_ctx = torch.amp.autocast("cuda", enabled=use_amp) if device.startswith("cuda") else _nullcontext()

                if is_ft_stage:
                    # Stage 1: train patch_proj (segmentation) + image_proj (classification)
                    with amp_ctx:
                        seg_logit, _, _, _ = compute_patch_socre_fn(
                            patch_f_in,
                            cache_keys_patch,
                            cache_values_patch,
                            device=device,
                            proj=patch_proj,
                            need_mask=True,
                            patch_projection=patch_pojection,
                            is_mradft=True,
                            use_proj=True,
                        )
                        seg_similarity_map = get_similarity_map_fn(seg_logit, args.image_size).permute(0, 3, 1, 2)
                        seg_loss = loss_focal(seg_similarity_map, gt) + loss_dice(seg_similarity_map[:, 1, :, :], gt)
                        if args.use_bg_dice_stage1:
                            seg_loss = seg_loss + loss_dice(seg_similarity_map[:, 0, :, :], 1.0 - gt)

                        img_feat_norm = image_features / image_features.norm(dim=-1, keepdim=True)
                        logits, _ = compute_socre_fn(
                            img_feat_norm,
                            cache_keys,
                            cache_values,
                            device,
                            proj=image_proj,
                            need_mask=True,
                            is_train=False,
                        )
                        image_loss = compute_image_classification_loss(logits, label, args.cls_loss, device)
                        total_loss = seg_loss + image_loss

                    if not torch.isfinite(total_loss):
                        raise FloatingPointError(f"Non-finite Stage 1 loss at epoch {epoch+1}, step {step}: {total_loss.item()}")

                    optimizer_ft.zero_grad(set_to_none=True)
                    if scaler is not None and use_amp:
                        scaler.scale(total_loss).backward()
                        scaler.step(optimizer_ft)
                        scaler.update()
                    else:
                        total_loss.backward()
                        optimizer_ft.step()

                    if scheduler_ft is not None:
                        scheduler_ft.step()

                    seg_val = float(seg_loss.item())
                    img_val = float(image_loss.item())
                    tot_val = float(total_loss.item())
                    seg_loss_list.append(seg_val)
                    img_loss_list.append(img_val)
                    loss_list.append(tot_val)
                    step_loss_val = tot_val
                else:
                    # Stage 2: patch_proj & image_proj are ALREADY frozen & .eval();
                    # compute_patch_socre runs under torch.no_grad() strictly to produce patch_f_bia;
                    # unused 518x518 seg_similarity_map and seg_loss are NOT computed!
                    with torch.no_grad():
                        _, patch_f_bia, _, _ = compute_patch_socre_fn(
                            patch_f_in,
                            cache_keys_patch,
                            cache_values_patch,
                            device=device,
                            proj=patch_proj,
                            need_mask=True,
                            patch_projection=patch_pojection,
                            is_mradft=False,
                            use_proj=True,
                        )

                    with amp_ctx:
                        bias = prompt_proj(patch_f_bia[:, 0, :], patch_f_bia[:, 1, :])
                        prompts, tokenized_prompts, compound_prompts_text = prompt_learner(cls_id=None, bias=bias)
                        text_features = model.encode_text_learn(prompts, tokenized_prompts, compound_prompts_text).float()
                        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

                        similarity_map_list = []
                        for idx, pf_layer in enumerate(patch_projections):
                            if idx >= args.feature_map_layer[3]:
                                pf_avg = average_neighbor_fn(pf_layer)
                                pf_avg = pf_avg / pf_avg.norm(dim=-1, keepdim=True)
                                similarity = compute_similarity_fn(pf_avg, text_features)
                                sim_map = get_similarity_map_fn(similarity, args.image_size).permute(0, 3, 1, 2)
                                similarity_map_list.append(sim_map)

                        clip_loss = torch.tensor(0.0, device=device)
                        for sim_map in similarity_map_list:
                            clip_loss = clip_loss + loss_focal(sim_map, gt)
                            clip_loss = clip_loss + loss_dice(sim_map[:, 1, :, :], gt)
                            clip_loss = clip_loss + loss_dice(sim_map[:, 0, :, :], 1.0 - gt)

                    if not torch.isfinite(clip_loss):
                        raise FloatingPointError(f"Non-finite Stage 2 loss at epoch {epoch+1}, step {step}: {clip_loss.item()}")

                    optimizer_clip.zero_grad(set_to_none=True)
                    if scaler is not None and use_amp:
                        scaler.scale(clip_loss).backward()
                        scaler.step(optimizer_clip)
                        scaler.update()
                    else:
                        clip_loss.backward()
                        optimizer_clip.step()

                    clip_val = float(clip_loss.item())
                    clip_loss_list.append(clip_val)
                    loss_list.append(clip_val)
                    step_loss_val = clip_val

                if trace_fp is not None:
                    raw_paths = items.get("img_path", [])
                    first_id = str(raw_paths[0]) if len(raw_paths) > 0 else f"batch_{step}"
                    all_ids = [str(p) for p in raw_paths]
                    trace_fp.write(
                        json.dumps({
                            "epoch": epoch,
                            "step": step,
                            "stage": "ft" if is_ft_stage else "clip",
                            "batch_size": int(image.size(0)),
                            "first_sample_id": first_id,
                            "sample_ids": all_ids,
                            "loss": step_loss_val,
                            "lr": float((optimizer_ft if is_ft_stage else optimizer_clip).param_groups[0]["lr"]),
                        }) + "\n"
                    )
                    trace_fp.flush()

                step += 1
                steps_run_this_call += 1
                elapsed_now = epoch_elapsed_prior + (time.perf_counter() - ep_t0)

                if args.log_every > 0 and (step % args.log_every == 0 or step == steps_per_epoch):
                    cur_lr = (optimizer_ft if is_ft_stage else optimizer_clip).param_groups[0]["lr"]
                    logger.info(
                        "epoch [%d/%d] [%s] step %d/%d | loss=%.4f | lr=%.6f | elapsed=%.1fs",
                        epoch + 1,
                        total_epochs,
                        "FT" if is_ft_stage else "CLIP",
                        step,
                        steps_per_epoch,
                        step_loss_val,
                        cur_lr,
                        elapsed_now,
                    )

                if args.ckpt_every > 0 and step % args.ckpt_every == 0 and step < steps_per_epoch:
                    _save_resume(epoch, step, elapsed_now)

                if args.stop_after_steps > 0 and steps_run_this_call >= args.stop_after_steps:
                    # Save exact resume state right at interruption point!
                    if step < steps_per_epoch:
                        _save_resume(epoch, step, elapsed_now)
                    else:
                        _save_resume(epoch + 1, 0, 0.0)
                    interrupted_early = True
                    logger.info(
                        "Intentional stop after %d steps (epoch=%d, next_step=%d) for resume test.",
                        steps_run_this_call,
                        epoch,
                        step,
                    )
                    break

            if interrupted_early:
                break

            ep_total_s = epoch_elapsed_prior + (time.perf_counter() - ep_t0)
            peak_vram_mb = (
                round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
                if device.startswith("cuda")
                else 0.0
            )
            lr_end = float((optimizer_ft if is_ft_stage else optimizer_clip).param_groups[0]["lr"])

            ep_record: Dict[str, Any] = {
                "epoch": epoch + 1,
                "total_epochs": total_epochs,
                "stage": "ft" if is_ft_stage else "clip",
                "steps": step,
                "lr_end": lr_end,
                "epoch_time_s": round(ep_total_s, 3),
                "peak_vram_mb": peak_vram_mb,
                "total_loss": float(np.mean(loss_list)) if loss_list else None,
                "seg_loss": float(np.mean(seg_loss_list)) if seg_loss_list else None,
                "image_loss": float(np.mean(img_loss_list)) if img_loss_list else None,
                "clip_loss": float(np.mean(clip_loss_list)) if clip_loss_list else None,
            }
            history["epochs"].append(ep_record)
            atomic_json_dump(history_path, history)

            if (epoch + 1) % args.print_freq == 0:
                if is_ft_stage:
                    logger.info(
                        "EPOCH DONE [%d/%d] [FT Stage] seg_loss=%.4f image_loss=%.4f total_loss=%.4f lr=%.6f time=%.1fs vram=%.1fMB",
                        epoch + 1,
                        total_epochs,
                        ep_record["seg_loss"],
                        ep_record["image_loss"],
                        ep_record["total_loss"],
                        lr_end,
                        ep_total_s,
                        peak_vram_mb,
                    )
                else:
                    logger.info(
                        "EPOCH DONE [%d/%d] [CLIP Stage] clip_loss=%.4f lr=%.6f time=%.1fs vram=%.1fMB",
                        epoch + 1,
                        total_epochs,
                        ep_record["clip_loss"],
                        lr_end,
                        ep_total_s,
                        peak_vram_mb,
                    )

            # Atomic metadata-embedded epoch checkpoint save
            if (epoch + 1) % args.save_freq == 0:
                ep_ckpt_path = os.path.join(args.save_path, f"{stem}_epoch_{epoch + 1}.pth")
                ep_meta = dict(base_meta)
                ep_meta["checkpoint_kind"] = f"epoch_{epoch + 1}"
                ep_meta["epoch"] = epoch + 1
                ep_meta["step"] = step
                ep_meta["saved_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
                save_checkpoint_atomic(ep_ckpt_path, _model_weights_payload(), ep_meta)

            # Atomic epoch-end resume save (next epoch, step 0)
            _save_resume(epoch + 1, 0, 0.0)
            start_step = 0

        if interrupted_early:
            return {
                "status": "interrupted_for_resume_test",
                "resume_path": resume_path,
                "history": history,
                "param_report": param_report,
            }

        # Atomic metadata-embedded final checkpoint save
        final_meta = dict(base_meta)
        final_meta["checkpoint_kind"] = "final"
        final_meta["epoch"] = total_epochs
        final_meta["step"] = steps_per_epoch
        final_meta["saved_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        save_checkpoint_atomic(final_path, _model_weights_payload(), final_meta)
        logger.info("%s final model saved atomically with full metadata -> %s", model_type.upper(), final_path)

        return {
            "status": "trained",
            "final_path": final_path,
            "final_sha256": sha256_file(final_path),
            "history": history,
            "param_report": param_report,
        }
    finally:
        if trace_fp is not None:
            trace_fp.close()
        for h in logger.handlers[:]:
            logger.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass


class _nullcontext:
    def __enter__(self):
        return None
    def __exit__(self, *exc):
        return False


def build_train_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("MRAD Engineered Training")
    p.add_argument("--repo_dir", type=str, required=True)
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--save_path", type=str, required=True)
    p.add_argument("--cache_dir", type=str, required=True)
    p.add_argument("--dataset", type=str, default="visa")
    p.add_argument("--exp_tag", type=str, default="default_exp")

    p.add_argument("--depth", type=int, default=9)
    p.add_argument("--n_ctx", type=int, default=12)
    p.add_argument("--t_n_ctx", type=int, default=4)
    p.add_argument("--feature_map_layer", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24])

    p.add_argument("--model_type", type=str, default="mrad-clip", choices=["mrad-ft", "mrad-clip"])
    p.add_argument("--ft_epochs", type=int, default=1)
    p.add_argument("--clip_epochs", type=int, default=5)
    p.add_argument("--learning_rate", type=float, default=5e-4)
    p.add_argument("--cls_loss", type=str, default="bce", choices=["bce", "ce"])
    p.add_argument("--paper_exact", type=str2bool, default=True)
    p.add_argument("--use_ft_scheduler", type=str, default="auto", help="'auto' (FT only), 'true', or 'false'")
    p.add_argument("--use_bg_dice_stage1", type=str2bool, default=False)
    p.add_argument("--amp", type=str2bool, default=False)

    p.add_argument("--ckpt_every", type=int, default=200)
    p.add_argument("--resume", type=str2bool, default=True)
    p.add_argument("--force_retrain", type=str2bool, default=False)
    p.add_argument("--resume_path", type=str, default=None)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--image_size", type=int, default=518)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--pin_memory", type=str2bool, default=True)
    p.add_argument("--print_freq", type=int, default=1)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--save_freq", type=int, default=1)
    p.add_argument("--seed", type=int, default=111)
    p.add_argument("--device", type=str, default="cuda:0")

    p.add_argument("--dataset_manifest_hash", type=str, default="unprovided")
    p.add_argument("--clip_weights_sha256", type=str, default=CLIP_SHA256)
    p.add_argument("--git_commit", type=str, default=PINNED_COMMIT)
    p.add_argument("--stop_after_steps", type=int, default=0)
    p.add_argument("--trace_batches_path", type=str, default=None)
    return p


def main() -> None:
    args = build_train_argparser().parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
