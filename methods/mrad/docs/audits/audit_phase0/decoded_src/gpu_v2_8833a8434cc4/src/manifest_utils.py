"""Reproducibility run manifest builder (JSON + human-readable Markdown summary)."""

from __future__ import annotations

import datetime
import json
import os
from typing import Any, Dict, List, Optional

from src.env_utils import atomic_json_dump, atomic_write_text


def summarize_training_history(history: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute scalar training duration and peak VRAM stats from a history.json dict."""
    if not isinstance(history, dict):
        return {"total_train_time_s": None, "peak_train_vram_mb": None, "num_epochs_recorded": 0}
    epochs = history.get("epochs") or []
    if not isinstance(epochs, list) or not epochs:
        return {"total_train_time_s": None, "peak_train_vram_mb": None, "num_epochs_recorded": 0}
    times = [float(e["epoch_time_s"]) for e in epochs if isinstance(e, dict) and e.get("epoch_time_s") is not None]
    vrams = [float(e["peak_vram_mb"]) for e in epochs if isinstance(e, dict) and e.get("peak_vram_mb") is not None]
    return {
        "total_train_time_s": round(sum(times), 3) if times else None,
        "peak_train_vram_mb": round(max(vrams), 2) if vrams else None,
        "num_epochs_recorded": len(epochs),
    }


def _enrich_training_summaries(training_summaries: Dict[str, Any]) -> Dict[str, Any]:
    """Preserve compact training summaries while ensuring total_train_time_s and peak_train_vram_mb are persisted."""
    out: Dict[str, Any] = {}
    for k, v in (training_summaries or {}).items():
        if not isinstance(v, dict):
            out[k] = v
            continue
        rec = {kk: vv for kk, vv in v.items() if kk != "history"}
        hist = v.get("history")
        if isinstance(hist, dict):
            stats = summarize_training_history(hist)
            if rec.get("total_train_time_s") is None and stats["total_train_time_s"] is not None:
                rec["total_train_time_s"] = stats["total_train_time_s"]
            if rec.get("peak_train_vram_mb") is None and stats["peak_train_vram_mb"] is not None:
                rec["peak_train_vram_mb"] = stats["peak_train_vram_mb"]
            if rec.get("num_epochs_recorded") is None:
                rec["num_epochs_recorded"] = stats["num_epochs_recorded"]
        out[k] = rec
    return out


def write_run_manifest(
    output_dir: str,
    *,
    exp_tag: str,
    git_commit: str,
    git_dirty: Optional[bool],
    env_info: Dict[str, Any],
    clip_weights_sha256: str,
    dataset_audits: Dict[str, Any],
    memory_bank_manifests: Dict[str, Any],
    config: Dict[str, Any],
    parameter_audits: Dict[str, Any],
    training_summaries: Dict[str, Any],
    evaluation_summaries: Dict[str, Any],
    extra_dataset_results: Optional[Dict[str, Any]] = None,
    test_statuses: Optional[Dict[str, Any]] = None,
    warnings: Optional[List[str]] = None,
) -> Dict[str, str]:
    """Write results/<EXP_TAG>/run_manifest.json and run_manifest.md."""
    os.makedirs(output_dir, exist_ok=True)
    clean_train = _enrich_training_summaries(training_summaries)
    manifest: Dict[str, Any] = {
        "schema_version": "mrad_run_manifest_v2",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "exp_tag": exp_tag,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "clip_weights_sha256": clip_weights_sha256,
        "config": config,
        "env_info": env_info,
        "dataset_audits": dataset_audits,
        "memory_bank_manifests": memory_bank_manifests,
        "parameter_audits": parameter_audits,
        "training_summaries": clean_train,
        "evaluation_summaries": evaluation_summaries or {},
        "extra_dataset_results": extra_dataset_results or {},
        "test_statuses": test_statuses or {},
        "warnings": warnings or [],
    }
    json_path = os.path.join(output_dir, "run_manifest.json")
    atomic_json_dump(json_path, manifest)

    lines = [
        f"# MRAD Reproducibility Manifest — `{exp_tag}`",
        "",
        f"- **Generated (UTC):** `{manifest['generated_at_utc']}`",
        f"- **Pinned Repo Commit:** `{git_commit}` (dirty: `{git_dirty}`)",
        f"- **CLIP ViT-L/14@336px SHA-256:** `{clip_weights_sha256}`",
        f"- **Runtime / PyTorch:** `{env_info.get('runtime')}` / `{env_info.get('pytorch_version')}` (CUDA: `{env_info.get('cuda_runtime_version')}`)",
        "",
        "## Configuration",
        "```json",
        json.dumps(config, indent=2),
        "```",
        "",
        "## Evaluation Summary",
        "| Run | Dataset | Memory | P-AUROC | PRO | I-AUROC | I-AP | Total Time (s) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for run_name, ev in (evaluation_summaries or {}).items():
        m = ev.get("mean", {})
        t = ev.get("timings_and_resources", {})
        lines.append(
            f"| {run_name} | {ev.get('dataset','-')} | {ev.get('memory_dataset','-')} | "
            f"{m.get('P-AUROC', '-')} | {m.get('PRO', '-')} | {m.get('I-AUROC', '-')} | "
            f"{m.get('I-AP', '-')} | {t.get('total_eval_time_s', '-')} |"
        )
    if extra_dataset_results:
        lines.extend([
            "",
            "## Extra Datasets Summary (Group B)",
            "| Dataset | Run | P-AUROC | PRO | I-AUROC | I-AP | Total Time (s) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for ds_name, ds_models in extra_dataset_results.items():
            if not isinstance(ds_models, dict):
                continue
            for run_name, ev in ds_models.items():
                if not isinstance(ev, dict):
                    continue
                m = ev.get("mean", {})
                t = ev.get("timings_and_resources", {})
                lines.append(
                    f"| {ds_name} | {run_name} | {m.get('P-AUROC', '-')} | {m.get('PRO', '-')} | "
                    f"{m.get('I-AUROC', '-')} | {m.get('I-AP', '-')} | {t.get('total_eval_time_s', '-')} |"
                )
    if warnings:
        lines.extend(["", "## Warnings"] + [f"- {w}" for w in warnings])

    md_path = os.path.join(output_dir, "run_manifest.md")
    atomic_write_text(md_path, "\n".join(lines) + "\n")
    return {"json": json_path, "markdown": md_path}
