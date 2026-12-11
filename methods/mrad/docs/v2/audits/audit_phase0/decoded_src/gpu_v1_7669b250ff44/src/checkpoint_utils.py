"""Bulletproof checkpoint metadata, atomic saving, strict validation, and cross-session restore."""

from __future__ import annotations

import datetime
import glob
import json
import os
import shutil
from typing import Any, Dict, List, Optional, Tuple

from src.env_utils import (
    PINNED_COMMIT,
    atomic_json_dump,
    atomic_torch_save,
    sha256_file,
    torch_load_compat,
)


class CheckpointError(RuntimeError):
    """Base error for checkpoint integrity or trust violations."""


class CheckpointIntegrityError(CheckpointError):
    """Raised when a checkpoint file is corrupted or unreadable."""


class UntrustedCheckpointError(CheckpointError):
    """Raised when a checkpoint lacks required metadata and cannot be trusted."""


class CheckpointMismatchError(CheckpointError):
    """Raised when a checkpoint's embedded metadata disagrees with current configuration."""


REQUIRED_META_KEYS: Tuple[str, ...] = (
    "schema_version",
    "git_commit",
    "exp_tag",
    "model_type",
    "dataset",
    "aux_dataset",
    "seed",
    "paper_exact",
    "learning_rate",
    "cls_loss",
    "ft_epochs",
    "clip_epochs",
    "batch_size",
    "image_size",
    "features_list",
    "feature_map_layer",
    "n_ctx",
    "depth",
    "t_n_ctx",
    "scheduler_cfg",
    "optimizer_cfg",
    "trainable_param_report",
    "dataset_manifest_hash",
    "memory_bank_hashes",
    "clip_weights_sha256",
    "ablation_flags",
)

# Keys that MUST match identically for safe reuse / resume
STRICT_MATCH_KEYS: Tuple[str, ...] = (
    "git_commit",
    "exp_tag",
    "model_type",
    "dataset",
    "aux_dataset",
    "seed",
    "paper_exact",
    "learning_rate",
    "cls_loss",
    "ft_epochs",
    "clip_epochs",
    "batch_size",
    "image_size",
    "features_list",
    "feature_map_layer",
    "n_ctx",
    "depth",
    "t_n_ctx",
    "scheduler_cfg",
    "optimizer_cfg",
    "dataset_manifest_hash",
    "memory_bank_hashes",
    "clip_weights_sha256",
    "ablation_flags",
)


def build_checkpoint_meta(
    *,
    exp_tag: str,
    model_type: str,
    dataset: str,
    aux_dataset: str,
    seed: int,
    paper_exact: bool,
    learning_rate: float,
    cls_loss: str,
    ft_epochs: int,
    clip_epochs: int,
    batch_size: int,
    image_size: int,
    features_list: List[int],
    feature_map_layer: List[int],
    n_ctx: int,
    depth: int,
    t_n_ctx: int,
    scheduler_cfg: Dict[str, Any],
    optimizer_cfg: Dict[str, Any],
    trainable_param_report: Dict[str, Any],
    dataset_manifest_hash: str,
    memory_bank_hashes: Dict[str, str],
    clip_weights_sha256: str,
    git_commit: str = PINNED_COMMIT,
    ablation_flags: Optional[Dict[str, Any]] = None,
    checkpoint_kind: str = "model",
    epoch: Optional[int] = None,
    step: Optional[int] = None,
) -> Dict[str, Any]:
    return {
        "schema_version": "mrad_ckpt_v2",
        "saved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "checkpoint_kind": checkpoint_kind,
        "epoch": epoch,
        "step": step,
        "git_commit": str(git_commit),
        "exp_tag": str(exp_tag),
        "model_type": str(model_type),
        "dataset": str(dataset),
        "aux_dataset": str(aux_dataset),
        "seed": int(seed),
        "paper_exact": bool(paper_exact),
        "learning_rate": float(learning_rate),
        "cls_loss": str(cls_loss),
        "ft_epochs": int(ft_epochs),
        "clip_epochs": int(clip_epochs),
        "batch_size": int(batch_size),
        "image_size": int(image_size),
        "features_list": [int(x) for x in features_list],
        "feature_map_layer": [int(x) for x in feature_map_layer],
        "n_ctx": int(n_ctx),
        "depth": int(depth),
        "t_n_ctx": int(t_n_ctx),
        "scheduler_cfg": scheduler_cfg,
        "optimizer_cfg": optimizer_cfg,
        "trainable_param_report": trainable_param_report,
        "dataset_manifest_hash": str(dataset_manifest_hash),
        "memory_bank_hashes": dict(memory_bank_hashes),
        "clip_weights_sha256": str(clip_weights_sha256),
        "ablation_flags": dict(ablation_flags or {}),
    }


def validate_meta_schema(meta: Any, path: str = "<checkpoint>") -> Dict[str, Any]:
    if not isinstance(meta, dict):
        raise UntrustedCheckpointError(
            f"Checkpoint {path} has missing or non-dict metadata ('meta'). "
            "File existence alone is NEVER trusted; set FORCE_RETRAIN=True to retrain."
        )
    missing = [k for k in REQUIRED_META_KEYS if k not in meta]
    if missing:
        raise UntrustedCheckpointError(
            f"Checkpoint {path} is missing required metadata keys {missing}. "
            "Refusing silent reuse of untrusted checkpoint."
        )
    return meta


def compare_checkpoint_meta(
    saved_meta: Dict[str, Any],
    expected_meta: Dict[str, Any],
    keys: Tuple[str, ...] = STRICT_MATCH_KEYS,
    path: str = "<checkpoint>",
) -> None:
    diffs: Dict[str, Dict[str, Any]] = {}
    for k in keys:
        if k not in expected_meta:
            continue
        sv = saved_meta.get(k)
        ev = expected_meta.get(k)
        if isinstance(ev, float) and isinstance(sv, (int, float)):
            if abs(float(sv) - float(ev)) > 1e-12:
                diffs[k] = {"saved": sv, "expected": ev}
        elif sv != ev:
            diffs[k] = {"saved": sv, "expected": ev}
    if diffs:
        raise CheckpointMismatchError(
            f"Checkpoint {path} metadata mismatch (saved vs expected): {json.dumps(diffs, sort_keys=True)}"
        )


def save_checkpoint_atomic(path: str, payload: Dict[str, Any], meta: Dict[str, Any]) -> str:
    """Embed validated metadata into payload and save atomically via temp file + os.replace()."""
    validate_meta_schema(meta, path=path)
    out = dict(payload)
    out["meta"] = meta
    atomic_torch_save(out, path)
    # Also persist lightweight sidecar metadata JSON for inspection without loading large .pth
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


def load_checkpoint_strict(
    path: str,
    expected_meta: Optional[Dict[str, Any]] = None,
    expected_modules: Optional[Tuple[str, ...]] = None,
    require_meta: bool = True,
    map_location: Any = "cpu",
    match_keys: Tuple[str, ...] = STRICT_MATCH_KEYS,
) -> Dict[str, Any]:
    """Load checkpoint with corruption detection, mandatory metadata validation, and architecture checks."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        payload = torch_load_compat(path, map_location=map_location)
    except Exception as e:
        raise CheckpointIntegrityError(f"Corrupted or unreadable checkpoint {path}: {e!r}") from e

    if not isinstance(payload, dict):
        raise CheckpointIntegrityError(f"Checkpoint {path} did not deserialize to a dict (got {type(payload).__name__}).")

    if require_meta:
        saved_meta = validate_meta_schema(payload.get("meta"), path=path)
        if expected_meta is not None:
            compare_checkpoint_meta(saved_meta, expected_meta, keys=match_keys, path=path)
    elif expected_meta is not None and "meta" in payload:
        saved_meta = validate_meta_schema(payload["meta"], path=path)
        compare_checkpoint_meta(saved_meta, expected_meta, keys=match_keys, path=path)

    if expected_modules:
        missing_mods = [m for m in expected_modules if m not in payload or not isinstance(payload[m], dict)]
        if missing_mods:
            raise CheckpointIntegrityError(
                f"Checkpoint {path} is missing required module state_dicts: {missing_mods}"
            )
    return payload


def check_existing_final_checkpoint(
    final_path: str,
    expected_meta: Dict[str, Any],
    expected_modules: Tuple[str, ...],
    force_retrain: bool = False,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Decide whether to reuse or retrain a final checkpoint.

    STRICT TRUST RULE: File existence alone NEVER triggers reuse.
    - If force_retrain=True: always returns ('retrain', None).
    - If absent: returns ('retrain', None).
    - If present: validates full metadata + module keys; raises UntrustedCheckpointError or
      CheckpointMismatchError if invalid/incompatible (never silently reuses!).
    """
    if force_retrain or not os.path.exists(final_path):
        return "retrain", None
    payload = load_checkpoint_strict(
        final_path,
        expected_meta=expected_meta,
        expected_modules=expected_modules,
        require_meta=True,
        map_location="cpu",
    )
    return "reuse", payload


def restore_session_artifacts(
    search_roots: List[str],
    dest_ckpt_dir: str,
    dest_cache_dir: str,
    exp_tag: str,
    variant: str,
    aux_dataset: str,
    expected_meta: Optional[Dict[str, Any]] = None,
    expected_bank_manifest_hash: Optional[str] = None,
    expected_clip_sha: Optional[str] = None,
) -> Dict[str, List[str]]:
    """Restore checkpoints, intermediate epochs, logs, history, and validated caches across Kaggle sessions.

    Strictly scopes checkpoint lookup to `<EXP_TAG>/<variant>_<aux_dataset>/` and validates
    metadata before copying any `.pth` file, and validates SHA-256 checksums before copying
    any memory bank `.pt` files.
    """
    os.makedirs(dest_ckpt_dir, exist_ok=True)
    os.makedirs(dest_cache_dir, exist_ok=True)
    restored: Dict[str, List[str]] = {"checkpoints": [], "logs_and_history": [], "caches": [], "rejected": []}

    stem = "mrad_ft" if variant == "mrad-ft" else "mrad_clip"
    rel_sub = os.path.join(exp_tag, f"{variant}_{aux_dataset}")

    # 1. Restore all matching checkpoints & logs within the exact EXP_TAG directory
    candidate_dirs: List[str] = []
    for root in search_roots:
        if not root or not os.path.isdir(root):
            continue
        pattern = os.path.join(root, "**", exp_tag, f"{variant}_{aux_dataset}")
        for hit in sorted(glob.glob(pattern, recursive=True)):
            if os.path.isdir(hit) and os.path.abspath(hit) != os.path.abspath(dest_ckpt_dir):
                candidate_dirs.append(hit)

    pth_patterns = ("resume.pth", f"{stem}_final.pth", f"{stem}_epoch_*.pth")
    aux_files = ("history.json", "log.txt", "exp_meta.json", f"{stem}_final.meta.json")

    for cdir in candidate_dirs:
        for pat in pth_patterns:
            for src in sorted(glob.glob(os.path.join(cdir, pat))):
                fname = os.path.basename(src)
                dst = os.path.join(dest_ckpt_dir, fname)
                if os.path.exists(dst):
                    continue
                try:
                    load_checkpoint_strict(src, expected_meta=expected_meta, require_meta=True, map_location="cpu")
                    tmp = dst + ".restore.tmp"
                    shutil.copy2(src, tmp)
                    os.replace(tmp, dst)
                    restored["checkpoints"].append(dst)
                except Exception as e:
                    restored["rejected"].append(f"{src} ({e})")

        for af in aux_files:
            src = os.path.join(cdir, af)
            dst = os.path.join(dest_ckpt_dir, af)
            if os.path.isfile(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)
                restored["logs_and_history"].append(dst)

        for meta_sidecar in sorted(glob.glob(os.path.join(cdir, f"{stem}_epoch_*.meta.json"))):
            dst = os.path.join(dest_ckpt_dir, os.path.basename(meta_sidecar))
            if not os.path.exists(dst):
                shutil.copy2(meta_sidecar, dst)
                restored["logs_and_history"].append(dst)

    # 2. Restore validated memory banks + counts_<AUX>.json only when checksums & manifest match
    target_counts = os.path.join(dest_cache_dir, f"counts_{aux_dataset}.json")
    target_img = os.path.join(dest_cache_dir, f"cache_model_{aux_dataset}.pt")
    target_pat = os.path.join(dest_cache_dir, f"cache_patch_model_{aux_dataset}.pt")
    if not (os.path.isfile(target_counts) and os.path.isfile(target_img) and os.path.isfile(target_pat)):
        for root in search_roots:
            if not root or not os.path.isdir(root):
                continue
            for hit_cnt in sorted(glob.glob(os.path.join(root, "**", f"counts_{aux_dataset}.json"), recursive=True)):
                src_dir = os.path.dirname(hit_cnt)
                if os.path.abspath(src_dir) == os.path.abspath(dest_cache_dir):
                    continue
                src_img = os.path.join(src_dir, f"cache_model_{aux_dataset}.pt")
                src_pat = os.path.join(src_dir, f"cache_patch_model_{aux_dataset}.pt")
                if not (os.path.isfile(src_img) and os.path.isfile(src_pat)):
                    continue
                try:
                    meta = json.load(open(hit_cnt, encoding="utf-8"))
                    if expected_bank_manifest_hash and meta.get("dataset_manifest_hash") != expected_bank_manifest_hash:
                        raise ValueError("dataset_manifest_hash mismatch")
                    if expected_clip_sha and meta.get("clip_weights_sha256") != expected_clip_sha:
                        raise ValueError("clip_weights_sha256 mismatch")
                    if sha256_file(src_img) != meta.get("image_bank", {}).get("sha256"):
                        raise ValueError("image bank SHA-256 mismatch")
                    if sha256_file(src_pat) != meta.get("patch_bank", {}).get("sha256"):
                        raise ValueError("patch bank SHA-256 mismatch")
                    for s, d in ((src_img, target_img), (src_pat, target_pat), (hit_cnt, target_counts)):
                        tmp = d + ".restore.tmp"
                        shutil.copy2(s, tmp)
                        os.replace(tmp, d)
                        restored["caches"].append(d)
                    break
                except Exception as e:
                    restored["rejected"].append(f"{hit_cnt} ({e})")

    return restored
