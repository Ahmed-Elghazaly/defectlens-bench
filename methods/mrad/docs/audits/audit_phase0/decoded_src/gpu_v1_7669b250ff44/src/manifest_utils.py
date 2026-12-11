"""Reproducibility run manifest builder (JSON + human-readable Markdown summary)."""

from __future__ import annotations

import datetime
import json
import os
from typing import Any, Dict, List, Optional

from src.env_utils import atomic_json_dump, atomic_write_text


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
    test_statuses: Optional[Dict[str, Any]] = None,
    warnings: Optional[List[str]] = None,
) -> Dict[str, str]:
    """Write results/<EXP_TAG>/run_manifest.json and run_manifest.md."""
    os.makedirs(output_dir, exist_ok=True)
    manifest = {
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
        "training_summaries": training_summaries,
        "evaluation_summaries": evaluation_summaries,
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
    for run_name, ev in evaluation_summaries.items():
        m = ev.get("mean", {})
        t = ev.get("timings_and_resources", {})
        lines.append(
            f"| {run_name} | {ev.get('dataset','-')} | {ev.get('memory_dataset','-')} | "
            f"{m.get('P-AUROC', '-')} | {m.get('PRO', '-')} | {m.get('I-AUROC', '-')} | "
            f"{m.get('I-AP', '-')} | {t.get('total_eval_time_s', '-')} |"
        )
    if warnings:
        lines.extend(["", "## Warnings"] + [f"- {w}" for w in warnings])

    md_path = os.path.join(output_dir, "run_manifest.md")
    atomic_write_text(md_path, "\n".join(lines) + "\n")
    return {"json": json_path, "markdown": md_path}
