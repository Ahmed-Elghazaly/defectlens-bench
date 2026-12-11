"""Explicit backbone/stage freezing helpers and empirical parameter & gradient-flow audit."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn


PAPER_TABLE4_PARAMS = {
    "mrad-tf": 0,
    "mrad-ft": 2_755_584,
    "mrad-clip": 9_491_968,
}


def freeze_clip_backbone(clip_model: nn.Module) -> int:
    """Explicitly freeze every CLIP backbone parameter and put backbone in eval mode.

    Note: Setting requires_grad=False on CLIP weights prevents gradient computation/storage
    on the 85.7M text-encoder weights while STILL propagating gradients backward through
    encode_text_learn with respect to learnable prompt inputs (prompts & compound_prompts_text).
    """
    n_frozen = 0
    for p in clip_model.parameters():
        p.requires_grad = False
        p.grad = None
        n_frozen += p.numel()
    clip_model.eval()
    return n_frozen


def set_stage_trainability(
    *,
    model_type: str,
    is_ft_stage: bool,
    clip_model: nn.Module,
    patch_proj: nn.Module,
    image_proj: nn.Module,
    prompt_learner: Optional[nn.Module] = None,
    prompt_proj: Optional[nn.Module] = None,
) -> None:
    """Set exact requires_grad & train/eval modes BEFORE any batch runs in the current stage.

    - CLIP backbone is ALWAYS frozen (requires_grad=False, .eval()).
    - Stage 1 (is_ft_stage=True): patch_proj & image_proj trainable (.train());
      prompt_learner & prompt_proj frozen (.eval()) if present.
    - Stage 2 (is_ft_stage=False): patch_proj & image_proj frozen (requires_grad=False, .eval())
      BEFORE batch 0 and immediately upon resuming inside Stage 2;
      prompt_learner & prompt_proj trainable (requires_grad=True, .train()).
    """
    freeze_clip_backbone(clip_model)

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


def _summarize_module_params(module: nn.Module, used_param_ids: Optional[Set[int]] = None) -> Dict[str, Any]:
    total = 0
    req_grad = 0
    frozen = 0
    fwd_used = 0 if used_param_ids is not None else None
    non_none_grad = 0
    nonzero_grad = 0

    for _, p in module.named_parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            req_grad += n
        else:
            frozen += n
        if used_param_ids is not None and id(p) in used_param_ids:
            fwd_used += n
        if p.grad is not None:
            non_none_grad += n
            if p.grad.abs().max().item() > 0:
                nonzero_grad += n

    pct_active = round((nonzero_grad / req_grad) * 100.0, 4) if req_grad > 0 else 0.0
    return {
        "total_params": total,
        "requires_grad_true": req_grad,
        "frozen_params": frozen,
        "forward_used_params": fwd_used,
        "non_none_grad_params": non_none_grad,
        "nonzero_grad_params": nonzero_grad,
        "pct_trainable_participating": pct_active,
    }


def _summarize_prompt_learner_submodules(
    prompt_learner: nn.Module, used_param_ids: Optional[Set[int]] = None
) -> Dict[str, Any]:
    sub: Dict[str, Any] = {}
    for pname in ("ctx_pos", "ctx_neg"):
        if hasattr(prompt_learner, pname):
            p = getattr(prompt_learner, pname)
            n = p.numel()
            has_g = p.grad is not None
            nz = bool(has_g and p.grad.abs().max().item() > 0)
            sub[pname] = {
                "total_params": n,
                "requires_grad_true": n if p.requires_grad else 0,
                "frozen_params": 0 if p.requires_grad else n,
                "forward_used_params": (n if id(p) in used_param_ids else 0) if used_param_ids is not None else None,
                "non_none_grad_params": n if has_g else 0,
                "nonzero_grad_params": n if nz else 0,
                "pct_trainable_participating": 100.0 if (p.requires_grad and nz) else 0.0,
            }
    for mname in ("compound_prompts_text", "compound_prompt_projections", "mlp"):
        if hasattr(prompt_learner, mname):
            sub[mname] = _summarize_module_params(getattr(prompt_learner, mname), used_param_ids)
    # Catch any additional dynamically added parameters/modules
    accounted = sum(v["total_params"] for v in sub.values())
    total_pl = sum(p.numel() for p in prompt_learner.parameters())
    if accounted != total_pl:
        sub["_other_unclassified"] = {"total_params": total_pl - accounted}
    return sub


def collect_forward_used_param_ids(
    modules_dict: Dict[str, nn.Module],
    forward_fn: Callable[[], List[torch.Tensor]],
) -> Tuple[Set[int], List[torch.Tensor]]:
    """Trace every parameter used during forward via leaf-module hooks + autograd graph."""
    used_ids: Set[int] = set()
    handles = []

    def _make_hook():
        def _hook(m, inp, out):
            for p in m.parameters(recurse=False):
                used_ids.add(id(p))
        return _hook

    for root in modules_dict.values():
        if root is None:
            continue
        for m in root.modules():
            handles.append(m.register_forward_hook(_make_hook()))

    try:
        outs = forward_fn()
    finally:
        for h in handles:
            h.remove()

    # Traverse autograd graph to include direct nn.Parameter leaves (ctx_pos, compound_prompts_text, etc.)
    known_ids = {id(p) for root in modules_dict.values() if root is not None for p in root.parameters()}
    visited: Set[int] = set()
    stack = [t.grad_fn for t in outs if torch.is_tensor(t) and t.grad_fn is not None]
    while stack:
        fn = stack.pop()
        if fn is None or id(fn) in visited:
            continue
        visited.add(id(fn))
        var = getattr(fn, "variable", None)
        if var is not None and id(var) in known_ids:
            used_ids.add(id(var))
        for nxt, _ in getattr(fn, "next_functions", []):
            if nxt is not None:
                stack.append(nxt)
    return used_ids, outs


def build_static_param_report(
    *,
    model_type: str,
    clip_model: Optional[nn.Module],
    patch_proj: Optional[nn.Module],
    image_proj: Optional[nn.Module],
    prompt_learner: Optional[nn.Module] = None,
    prompt_proj: Optional[nn.Module] = None,
    used_param_ids: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    """Generate structured per-module parameter audit + Paper Table 4 reconciliation."""
    mods: Dict[str, Any] = {}
    if clip_model is not None:
        mods["clip_backbone"] = _summarize_module_params(clip_model, used_param_ids)
    if patch_proj is not None:
        mods["patch_proj"] = _summarize_module_params(patch_proj, used_param_ids)
    if image_proj is not None:
        mods["image_proj"] = _summarize_module_params(image_proj, used_param_ids)
    if prompt_proj is not None:
        mods["prompt_proj"] = _summarize_module_params(prompt_proj, used_param_ids)
    if prompt_learner is not None:
        mods["prompt_learner"] = _summarize_module_params(prompt_learner, used_param_ids)
        mods["prompt_learner_submodules"] = _summarize_prompt_learner_submodules(prompt_learner, used_param_ids)

    non_clip_keys = [k for k in ("patch_proj", "image_proj", "prompt_proj", "prompt_learner") if k in mods]
    arch_total = sum(mods[k]["total_params"] for k in non_clip_keys)
    req_grad_total = sum(mods[k]["requires_grad_true"] for k in non_clip_keys)
    nonzero_grad_total = sum(mods[k]["nonzero_grad_params"] for k in non_clip_keys)

    dead_mlp = mods.get("prompt_learner_submodules", {}).get("mlp", {}).get("total_params", 0)
    dead_cpp = mods.get("prompt_learner_submodules", {}).get("compound_prompt_projections", {}).get("total_params", 0)
    paper_ref = PAPER_TABLE4_PARAMS.get(model_type, 0)

    return {
        "model_type": model_type,
        "modules": mods,
        "summary_excluding_clip_backbone": {
            "architecturally_present_params": arch_total,
            "requires_grad_true_params": req_grad_total,
            "nonzero_grad_params_observed": nonzero_grad_total,
            "dead_prompt_learner_mlp_params": dead_mlp,
            "dead_compound_prompt_projections_params": dead_cpp,
            "expected_active_params_across_training": arch_total - dead_mlp - dead_cpp,
            "paper_table4_reported_params": paper_ref,
            "arch_minus_paper_diff": arch_total - paper_ref,
            "reconciled_with_paper_table4": (arch_total - dead_mlp) == paper_ref,
        },
    }
