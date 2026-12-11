"""Self-contained synthetic mid-epoch resume parity smoke test (Part VI §17).

Runs BOTH:
  (A) Uninterrupted short training run (e.g., 1 FT epoch + 1 CLIP epoch, B=2, 11 samples -> 6 batches/epoch including B=1 final batch!)
  (B) Run interrupted mid-epoch (e.g., after 3 batches of epoch 0, AND again mid-epoch in Stage 2!) and resumed from resume.pth.

Verifies all 7 mandatory criteria and returns a structured PASS/FAIL report:
  1. Resumed batch index is exact.
  2. Zero completed batches are repeated.
  3. Remaining sample IDs appear in identical order.
  4. Loss values are consistent within tolerance.
  5. Model parameters match within tolerance.
  6. Optimizer, scheduler, and RNG states are restored properly.
  7. Final uninterrupted and resumed checkpoints match within tolerance.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.checkpoint_utils import load_checkpoint_strict
from src.env_utils import setup_seed
from src.train_mrad import build_train_argparser, run_training


class TinySyntheticCLIP(nn.Module):
    """Lightweight CPU-fast synthetic CLIP surrogate preserving exact MRAD tensor contracts."""

    def __init__(self, img_dim: int = 32, patch_dim: int = 48, grid: int = 4, ctx_len: int = 16):
        super().__init__()
        self.img_dim = img_dim
        self.patch_dim = patch_dim
        self.grid = grid
        self.ctx_len = ctx_len
        self.vis_enc = nn.Conv2d(3, patch_dim, kernel_size=4, stride=4)
        self.vis_proj = nn.Linear(patch_dim, img_dim)
        self.text_enc = nn.Linear(img_dim, img_dim)
        self.deep_text_blocks = nn.ModuleList([nn.Linear(img_dim, img_dim) for _ in range(3)])

    @torch.no_grad()
    def encode_image(self, image: torch.Tensor, features_list, DPAM_layer=24):
        b = image.size(0)
        feat = self.vis_enc(image)  # (B, patch_dim, H', W')
        feat = F.adaptive_avg_pool2d(feat, (self.grid, self.grid))
        patches = feat.flatten(2).transpose(1, 2)  # (B, grid^2, patch_dim)
        projs = self.vis_proj(patches)  # (B, grid^2, img_dim)
        cls_tok = projs.mean(dim=1)  # (B, img_dim)
        return cls_tok, [patches, patches, patches, patches], [cls_tok] * 4, [projs, projs, projs, projs]

    def encode_text_learn(self, prompts: torch.Tensor, tokenized_prompts: torch.Tensor, compound_prompts_text=None):
        # prompts: (B, 2, L, D) -> output: (B, 2, D); keeps grad w.r.t. prompts & compound_prompts_text even when CLIP weights are frozen!
        x = prompts.mean(dim=2)  # (B, 2, D)
        x = self.text_enc(x)
        if compound_prompts_text is not None:
            for blk, cp in zip(self.deep_text_blocks, compound_prompts_text):
                x = blk(x + cp.mean(dim=0).view(1, 1, -1))
        return x


class TinyPromptLearner(nn.Module):
    """Lightweight PromptLearner mirroring exact MRAD active + dead submodules."""

    def __init__(self, clip_model: TinySyntheticCLIP, design_details: Dict[str, Any]):
        super().__init__()
        d = clip_model.img_dim
        n_ctx = int(design_details.get("Prompt_length", 4))
        depth = int(design_details.get("learnabel_text_embedding_depth", 4))
        t_n_ctx = int(design_details.get("learnabel_text_embedding_length", 2))
        self.ctx_pos = nn.Parameter(torch.randn(1, 1, n_ctx, d) * 0.02)
        self.ctx_neg = nn.Parameter(torch.randn(1, 1, n_ctx, d) * 0.02)
        self.compound_prompts_text = nn.ParameterList([
            nn.Parameter(torch.randn(t_n_ctx, d) * 0.02) for _ in range(depth - 1)
        ])
        # Dead submodules preserved verbatim to mirror real AnomalyCLIP_PromptLearner
        self.compound_prompt_projections = nn.ModuleList([nn.Linear(d, d + 8) for _ in range(depth - 1)])
        self.mlp = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))
        self.register_buffer("tokenized_prompts", torch.zeros(2, n_ctx, dtype=torch.long))

    def forward(self, cls_id=None, bias=None):
        b = bias.shape[0]
        p_pos = self.ctx_pos.expand(b, -1, -1, -1) + bias[:, 0, :].unsqueeze(1).unsqueeze(2)
        p_neg = self.ctx_neg.expand(b, -1, -1, -1) + bias[:, 1, :].unsqueeze(1).unsqueeze(2)
        prompts = torch.cat([p_pos, p_neg], dim=1)  # (B, 2, n_ctx, d)
        return prompts, self.tokenized_prompts, self.compound_prompts_text


class TinySyntheticDataset(torch.utils.data.Dataset):
    """Deterministic synthetic dataset (default 11 samples so B=2 tests an incomplete B=1 final batch too!)."""

    def __init__(self, n_samples: int = 11, image_size: int = 32, categories=("cat_a", "cat_b"), seed: int = 777):
        g = torch.Generator().manual_seed(seed)
        self.samples: List[Dict[str, Any]] = []
        self.obj_list = list(categories)
        for i in range(n_samples):
            cls_name = categories[i % len(categories)]
            anom = 1 if ((i // len(categories)) % 2 == 1) else 0
            img = torch.randn(3, image_size, image_size, generator=g)
            mask = torch.zeros(1, image_size, image_size)
            if anom == 1:
                h0 = 4 + (i % 8)
                mask[0, h0 : h0 + 10, h0 : h0 + 10] = 1.0
            self.samples.append({
                "img": img,
                "img_mask": mask,
                "cls_name": cls_name,
                "anomaly": anom,
                "img_path": f"synthetic/{cls_name}/sample_{i:04d}.png",
                "cls_id": categories.index(cls_name),
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


def make_synthetic_components(repo_dir: str, seed: int = 111, image_size: int = 32, n_samples: int = 11):
    """Build synthetic CLIP, dataset, memory banks, and real repo math imports (MLP, Projector, mrad, loss)."""
    import sys
    if os.path.abspath(repo_dir) not in sys.path:
        sys.path.insert(0, os.path.abspath(repo_dir))
    from models.mlp import AnomalyMLP, MLP, Projector, average_neighbor
    from mrad import compute_patch_socre, compute_socre
    from utils.loss import BinaryDiceLoss, FocalLoss

    setup_seed(seed)
    clip = TinySyntheticCLIP(img_dim=32, patch_dim=48, grid=4)
    ds = TinySyntheticDataset(n_samples=n_samples, image_size=image_size, seed=seed + 500)
    g = torch.Generator().manual_seed(seed + 999)
    cache_keys = F.normalize(torch.randn(20, 32, generator=g), dim=-1)
    cache_values = F.one_hot(torch.tensor([i % 2 for i in range(20)]), num_classes=2).float()
    cache_keys_patch = F.normalize(torch.randn(24, 48, generator=g), dim=-1)
    cache_values_patch = F.one_hot(torch.tensor([i % 2 for i in range(24)]), num_classes=2).float()

    imports = {
        "AnomalyCLIP_PromptLearner": TinyPromptLearner,
        "FocalLoss": FocalLoss,
        "BinaryDiceLoss": BinaryDiceLoss,
        "AnomalyMLP": AnomalyMLP,
        "MLP": MLP,
        "Projector": Projector,
        "average_neighbor": average_neighbor,
        "compute_socre": compute_socre,
        "compute_patch_socre": compute_patch_socre,
    }
    return clip, ds, (cache_keys, cache_values, cache_keys_patch, cache_values_patch), imports


def _read_trace(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_mid_epoch_resume_smoke_test(
    repo_dir: str,
    *,
    model_type: str = "mrad-clip",
    cls_loss: str = "bce",
    seed: int = 111,
    interrupt_after_steps: int = 3,
    tol: float = 1e-5,
) -> Dict[str, Any]:
    """Run full uninterrupted vs. mid-epoch interrupted+resumed comparison and return 7-criterion PASS/FAIL report."""
    with tempfile.TemporaryDirectory(prefix="mrad_resume_smoke_") as tmpdir:
        dir_unint = os.path.join(tmpdir, "uninterrupted")
        dir_res = os.path.join(tmpdir, "resumed")
        os.makedirs(dir_unint, exist_ok=True)
        os.makedirs(dir_res, exist_ok=True)

        trace_unint = os.path.join(dir_unint, "trace.jsonl")
        trace_res = os.path.join(dir_res, "trace.jsonl")

        def _make_args(save_dir: str, trace_p: str, stop_after: int, resume: bool) -> argparse.Namespace:
            parser = build_train_argparser()
            return parser.parse_args([
                "--repo_dir", repo_dir,
                "--data_path", tmpdir,
                "--save_path", save_dir,
                "--cache_dir", tmpdir,
                "--dataset", "synthetic_aux",
                "--exp_tag", f"smoke_{model_type}_{cls_loss}_seed{seed}",
                "--model_type", model_type,
                "--ft_epochs", "1",
                "--clip_epochs", "1",
                "--learning_rate", "0.0005",
                "--cls_loss", cls_loss,
                "--paper_exact", "true" if cls_loss == "bce" else "false",
                "--batch_size", "2",
                "--image_size", "32",
                "--num_workers", "0",
                "--pin_memory", "false",
                "--ckpt_every", "2",
                "--log_every", "100",
                "--seed", str(seed),
                "--device", "cpu",
                "--depth", "4",
                "--n_ctx", "4",
                "--t_n_ctx", "2",
                "--resume", "true" if resume else "false",
                "--stop_after_steps", str(stop_after),
                "--trace_batches_path", trace_p,
            ])

        # (A) Uninterrupted run (11 samples, B=2 => 6 batches/epoch including a B=1 final batch!)
        clip_a, ds_a, cache_a, imp_a = make_synthetic_components(repo_dir, seed=seed)
        res_a = run_training(
            _make_args(dir_unint, trace_unint, stop_after=0, resume=False),
            clip_model_override=clip_a,
            dataset_override=ds_a,
            cache_override=cache_a,
            repo_imports_override=imp_a,
        )

        # (B1) Interrupted run: stop mid-epoch in Stage 1 (after 3 batches of epoch 0)
        clip_b1, ds_b1, cache_b1, imp_b1 = make_synthetic_components(repo_dir, seed=seed)
        res_b1 = run_training(
            _make_args(dir_res, trace_res, stop_after=interrupt_after_steps, resume=False),
            clip_model_override=clip_b1,
            dataset_override=ds_b1,
            cache_override=cache_b1,
            repo_imports_override=imp_b1,
        )
        assert res_b1["status"] == "interrupted_for_resume_test"

        # Inspect saved resume.pth mid-epoch state
        resume_ckpt_1 = load_checkpoint_strict(res_b1["resume_path"], require_meta=True)
        saved_step_1 = int(resume_ckpt_1["step"])

        # (B2) If mrad-clip, interrupt AGAIN mid-epoch in Stage 2 (after 5 more batches -> 3 remaining in ep0 + 2 in ep1)
        if model_type == "mrad-clip":
            clip_b2, ds_b2, cache_b2, imp_b2 = make_synthetic_components(repo_dir, seed=seed)
            res_b2 = run_training(
                _make_args(dir_res, trace_res, stop_after=5, resume=True),
                clip_model_override=clip_b2,
                dataset_override=ds_b2,
                cache_override=cache_b2,
                repo_imports_override=imp_b2,
            )
            assert res_b2["status"] == "interrupted_for_resume_test"

        # (B3) Resume to completion!
        clip_b3, ds_b3, cache_b3, imp_b3 = make_synthetic_components(repo_dir, seed=seed)
        res_b_final = run_training(
            _make_args(dir_res, trace_res, stop_after=0, resume=True),
            clip_model_override=clip_b3,
            dataset_override=ds_b3,
            cache_override=cache_b3,
            repo_imports_override=imp_b3,
        )
        assert res_b_final["status"] == "trained"

        tr_a = _read_trace(trace_unint)
        tr_b = _read_trace(trace_res)

        # Criterion 1: Resumed batch index is exact
        c1_exact_step = (
            saved_step_1 == interrupt_after_steps
            and len(tr_b) > interrupt_after_steps
            and tr_b[interrupt_after_steps]["step"] == interrupt_after_steps
            and tr_b[interrupt_after_steps]["epoch"] == 0
        )

        # Criterion 2: Zero completed batches repeated
        keys_a = [(r["epoch"], r["step"]) for r in tr_a]
        keys_b = [(r["epoch"], r["step"]) for r in tr_b]
        c2_zero_repeats = (len(keys_b) == len(set(keys_b))) and (keys_a == keys_b)

        # Criterion 3: Remaining sample IDs appear in identical order
        ids_a = [r["sample_ids"] for r in tr_a]
        ids_b = [r["sample_ids"] for r in tr_b]
        c3_identical_order = ids_a == ids_b

        # Criterion 4: Loss values consistent within tolerance
        max_loss_diff = max(abs(a["loss"] - b["loss"]) for a, b in zip(tr_a, tr_b))
        c4_loss_consistent = max_loss_diff <= tol

        # Criterion 5 & 7: Model parameters and final checkpoints match within tolerance
        ckpt_a = load_checkpoint_strict(res_a["final_path"], require_meta=True)
        ckpt_b = load_checkpoint_strict(res_b_final["final_path"], require_meta=True)
        max_param_diff = 0.0
        mod_keys = ("image_proj", "patch_proj") if model_type == "mrad-ft" else (
            "image_proj", "patch_proj", "prompt_proj", "prompt_learner"
        )
        for mk in mod_keys:
            for tk in ckpt_a[mk]:
                ta = ckpt_a[mk][tk].float()
                tb = ckpt_b[mk][tk].float()
                d = float((ta - tb).abs().max().item())
                if d > max_param_diff:
                    max_param_diff = d
        c5_params_match = max_param_diff <= tol
        c7_final_ckpts_match = c5_params_match and (ckpt_a["meta"]["seed"] == ckpt_b["meta"]["seed"])

        # Criterion 6: Optimizer, scheduler, and RNG states restored
        max_lr_diff = max(abs(a["lr"] - b["lr"]) for a, b in zip(tr_a, tr_b))
        has_rng_and_opt = (
            "optimizer_ft" in resume_ckpt_1
            and "rng" in resume_ckpt_1
            and "torch_cpu" in resume_ckpt_1["rng"]
            and (model_type != "mrad-ft" or resume_ckpt_1.get("scheduler_ft") is not None)
        )
        c6_state_restored = has_rng_and_opt and (max_lr_diff <= 1e-12) and c4_loss_consistent

        checks = {
            "1_resumed_batch_index_exact": c1_exact_step,
            "2_zero_completed_batches_repeated": c2_zero_repeats,
            "3_remaining_sample_ids_identical_order": c3_identical_order,
            "4_losses_consistent_within_tol": c4_loss_consistent,
            "5_model_parameters_match_within_tol": c5_params_match,
            "6_optimizer_scheduler_rng_restored": c6_state_restored,
            "7_final_checkpoints_match_within_tol": c7_final_ckpts_match,
        }
        all_pass = all(checks.values())
        return {
            "status": "PASS" if all_pass else "FAIL",
            "model_type": model_type,
            "cls_loss": cls_loss,
            "tolerance": tol,
            "total_batches_verified": len(tr_a),
            "interrupt_after_steps": interrupt_after_steps,
            "max_loss_abs_diff": max_loss_diff,
            "max_param_abs_diff": max_param_diff,
            "max_lr_abs_diff": max_lr_diff,
            "checks": checks,
            "batch_first_sample_ids_sample": [
                {"epoch": r["epoch"], "step": r["step"], "first_id": r["first_sample_id"], "bs": r["batch_size"]}
                for r in tr_b
            ],
        }
