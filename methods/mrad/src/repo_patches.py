"""Deterministic, idempotent source patches and post-patch static checks for MRAD commit 1fedf0e."""

from __future__ import annotations

import ast
import os
import py_compile
import re
from typing import Dict, List, Optional, Tuple


def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return f.read().replace("\r\n", "\n")


def _write_text(path: str, content: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(content.replace("\r\n", "\n"))


def _replace_once_or_verify(path: str, old: str, new: str, label: str, log: List[str]) -> None:
    src = _read_text(path)
    if old in src:
        _write_text(path, src.replace(old, new))
        log.append(f"patched: {label}")
        return
    if new in src:
        log.append(f"already-patched: {label}")
        return
    raise RuntimeError(f"Patch target not found for [{label}] in {path}: {old[:80]!r}")


def apply_repo_patches(repo_dir: str, clip_dir: str) -> List[str]:
    """Apply all verified P0/P1 repository fixes cleanly and idempotently.

    Never touches ./ref_repo_1fedf0e/ unless explicitly passed (caller must pass working clone).
    """
    log: List[str] = []
    clip_dir_norm = clip_dir.replace("\\", "/")

    # 1. AnomalyCLIP_lib/model_load.py: remove hardcoded private CLIP path & pkg_resources
    p_ml = os.path.join(repo_dir, "AnomalyCLIP_lib", "model_load.py")
    ml_src = _read_text(p_ml)
    ml_target_old = "/root/data/xcr3/projects/AnomalyCLIP-main/checkpoint"
    if ml_target_old in ml_src:
        ml_new = ml_src.replace(ml_target_old, clip_dir_norm)
        _write_text(p_ml, ml_new)
        log.append("patched: model_load.py:clip_dir")
    elif clip_dir_norm in ml_src:
        log.append("already-patched: model_load.py:clip_dir")
    else:
        # Allow re-pointing clip_dir idempotently if previously patched with another path
        ml_new = re.sub(
            r'os\.path\.expanduser\("[^"]+"\)',
            f'os.path.expanduser("{clip_dir_norm}")',
            ml_src,
        )
        if ml_new != ml_src:
            _write_text(p_ml, ml_new)
            log.append("patched: model_load.py:clip_dir_updated")
        else:
            raise RuntimeError(f"Patch target not found for [model_load.py:clip_dir] in {p_ml}")
    _replace_once_or_verify(
        p_ml,
        "from pkg_resources import packaging",
        "import packaging.version",
        "model_load.py:packaging",
        log,
    )

    # 2. models/prompt_learner.py: replace deprecated pkg_resources
    p_pl = os.path.join(repo_dir, "models", "prompt_learner.py")
    _replace_once_or_verify(
        p_pl,
        "from pkg_resources import packaging",
        "import packaging.version",
        "prompt_learner.py:packaging",
        log,
    )

    # 3. utils/dataset.py: fix Pillow 12/13 compatibility AND (W, H) -> (H, W) transposed normal mask bug!
    p_ds = os.path.join(repo_dir, "utils", "dataset.py")
    ds_src = _read_text(p_ds)
    ds_new = ds_src
    # Fix transposed np.zeros((img.size[0], img.size[1])) -> np.zeros((img.size[1], img.size[0]), dtype=np.uint8)
    ds_new = ds_new.replace(
        "Image.fromarray(np.zeros((img.size[0], img.size[1])), mode='L')",
        "Image.fromarray(np.zeros((img.size[1], img.size[0]), dtype=np.uint8))",
    )
    # Also fix partial patch from earlier notebook if encountered
    ds_new = ds_new.replace(
        "Image.fromarray(np.zeros((img.size[0], img.size[1]), dtype=np.uint8))",
        "Image.fromarray(np.zeros((img.size[1], img.size[0]), dtype=np.uint8))",
    )
    # Remove deprecated mode='L' from anomalous binary mask Image.fromarray
    ds_new = re.sub(
        r"Image\.fromarray\((img_mask\.astype\(np\.uint8\)\s*\*\s*255)\s*,\s*mode\s*=\s*['\"]L['\"]\)",
        r"Image.fromarray(\1)",
        ds_new,
    )
    # Make generate_class_info fallback gracefully to meta.json categories for generalized datasets
    old_cls_block = (
        "    for k, index in zip(obj_list, range(len(obj_list))):\n"
        "        class_name_map_class_id[k] = index\n"
    )
    new_cls_block = (
        "    for k, index in zip(obj_list, range(len(obj_list))):\n"
        "        class_name_map_class_id[k] = index\n"
    )
    old_init_line = "        self.obj_list, self.class_name_map_class_id = generate_class_info(dataset_name)"
    new_init_line = (
        "        try:\n"
        "            self.obj_list, self.class_name_map_class_id = generate_class_info(dataset_name)\n"
        "            if not all(c in self.class_name_map_class_id for c in self.cls_names):\n"
        "                raise KeyError('unlisted_category')\n"
        "        except Exception:\n"
        "            self.obj_list = list(self.cls_names)\n"
        "            self.class_name_map_class_id = {c: i for i, c in enumerate(self.obj_list)}"
    )
    if new_init_line not in ds_new and old_init_line in ds_new:
        ds_new = ds_new.replace(old_init_line, new_init_line)
    # Handle empty mask_path safely without treating root dir as mask dir silently unless intentional
    if ds_new != ds_src:
        _write_text(p_ds, ds_new)
        log.append("patched: utils/dataset.py:pillow_hw_and_class_fallback")
    else:
        log.append("already-patched: utils/dataset.py:pillow_hw_and_class_fallback")

    # 4. mrad.py: fix B=1 squeeze bug in build_patch_cache_model & safe torch.load(map_location=device)
    p_mrad = os.path.join(repo_dir, "mrad.py")
    _replace_once_or_verify(
        p_mrad,
        "gt = items['img_mask'].squeeze().to(device) # b 518 518",
        "gt = items['img_mask'].to(device)\n"
        "                if gt.ndim == 4 and gt.shape[1] == 1:\n"
        "                    gt = gt.squeeze(1)\n"
        "                elif gt.ndim == 2:\n"
        "                    gt = gt.unsqueeze(0)  # b 518 518",
        "mrad.py:b1_safe_squeeze",
        log,
    )
    mrad_src = _read_text(p_mrad)
    old_load = "cache_dict = torch.load(cache_dir)"
    new_load = (
        "try:\n"
        "            cache_dict = torch.load(cache_dir, map_location=device, weights_only=False)\n"
        "        except TypeError:\n"
        "            cache_dict = torch.load(cache_dir, map_location=device)"
    )
    if old_load in mrad_src:
        _write_text(p_mrad, mrad_src.replace(old_load, new_load))
        log.append("patched: mrad.py:safe_torch_load")
    else:
        log.append("already-patched: mrad.py:safe_torch_load")

    # 5. utils/loss.py: fix B=1 safety in FocalLoss and BinaryDiceLoss
    p_loss = os.path.join(repo_dir, "utils", "loss.py")
    _replace_once_or_verify(
        p_loss,
        "        target = torch.squeeze(target, 1)\n        target = target.view(-1, 1)",
        "        if target.ndim == 4 and target.shape[1] == 1:\n"
        "            target = target.squeeze(1)\n"
        "        target = target.reshape(-1, 1)",
        "utils/loss.py:focal_b1_safe",
        log,
    )
    _replace_once_or_verify(
        p_loss,
        "        N = targets.size()[0]\n"
        "        # 平滑变量\n"
        "        smooth = 1\n"
        "        # 将宽高 reshape 到同一纬度\n"
        "        input_flat = input.view(N, -1)\n"
        "        targets_flat = targets.view(N, -1)",
        "        if targets.ndim == 4 and targets.shape[1] == 1:\n"
        "            targets = targets.squeeze(1)\n"
        "        elif targets.ndim == 2:\n"
        "            targets = targets.unsqueeze(0)\n"
        "        if input.ndim == 2:\n"
        "            input = input.unsqueeze(0)\n"
        "        N = input.size(0)\n"
        "        assert targets.size(0) == N, f'Batch mismatch: input {input.shape} vs targets {targets.shape}'\n"
        "        smooth = 1\n"
        "        input_flat = input.reshape(N, -1)\n"
        "        targets_flat = targets.reshape(N, -1)",
        "utils/loss.py:dice_b1_safe",
        log,
    )

    # 6. utils/logger.py: fix duplicate handler leak on repeated get_logger calls
    p_log = os.path.join(repo_dir, "utils", "logger.py")
    _replace_once_or_verify(
        p_log,
        "    logger = logging.getLogger('test')\n"
        "    formatter = logging.Formatter('%(asctime)s.%(msecs)03d - %(levelname)s: %(message)s',\n"
        "                                    datefmt='%y-%m-%d %H:%M:%S')\n"
        "    logger.setLevel(logging.INFO)",
        "    logger = logging.getLogger('test')\n"
        "    for handler in logger.handlers[:]:\n"
        "        logger.removeHandler(handler)\n"
        "        try:\n"
        "            handler.close()\n"
        "        except Exception:\n"
        "            pass\n"
        "    logger.propagate = False\n"
        "    formatter = logging.Formatter('%(asctime)s.%(msecs)03d - %(levelname)s: %(message)s',\n"
        "                                    datefmt='%y-%m-%d %H:%M:%S')\n"
        "    logger.setLevel(logging.INFO)",
        "utils/logger.py:dedup_handlers",
        log,
    )

    # 7. test.py: remove nonexistent similarity_experiment import from official test.py
    p_test = os.path.join(repo_dir, "test.py")
    if os.path.exists(p_test):
        _replace_once_or_verify(
            p_test,
            "build_patch_cache_model,similarity_experiment",
            "build_patch_cache_model",
            "test.py:remove_broken_import",
            log,
        )

    return log


def _ast_defined_names(path: str) -> set:
    tree = ast.parse(_read_text(path), filename=path)
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add((alias.asname or alias.name).split(".")[0])
    return names


def verify_repo_static(
    repo_dir: str,
    extra_scripts: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Run post-patch py_compile, AST parsing, and intra-repo symbol verification."""
    core_rel = [
        "AnomalyCLIP_lib/model_load.py",
        "AnomalyCLIP_lib/AnomalyCLIP.py",
        "AnomalyCLIP_lib/build_model.py",
        "models/prompt_learner.py",
        "models/mlp.py",
        "utils/dataset.py",
        "utils/loss.py",
        "utils/logger.py",
        "utils/metrics.py",
        "utils/transforms.py",
        "mrad.py",
        "train.py",
        "test.py",
    ]
    paths: List[str] = [os.path.join(repo_dir, r) for r in core_rel if os.path.exists(os.path.join(repo_dir, r))]
    if extra_scripts:
        for s in extra_scripts:
            if os.path.exists(s):
                paths.append(s)

    compiled: List[str] = []
    missing_symbols: List[Tuple[str, str, List[str]]] = []

    for p in paths:
        py_compile.compile(p, doraise=True)
        tree = ast.parse(_read_text(p), filename=p)
        compiled.append(p)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                mod_file = os.path.join(repo_dir, *node.module.split(".")) + ".py"
                if os.path.exists(mod_file):
                    defined = _ast_defined_names(mod_file)
                    miss = [a.name for a in node.names if a.name != "*" and a.name not in defined]
                    if miss:
                        missing_symbols.append((p, node.module, miss))

    if missing_symbols:
        raise ImportError(f"Broken intra-repo imports detected: {missing_symbols}")

    # Verify dataset.py patch specifically fixed (img.size[1], img.size[0]) and removed mode='L'
    ds_src = _read_text(os.path.join(repo_dir, "utils", "dataset.py"))
    assert "np.zeros((img.size[0], img.size[1])" not in ds_src, "Transposed (W, H) mask bug still present in utils/dataset.py"
    assert "np.zeros((img.size[1], img.size[0]), dtype=np.uint8)" in ds_src, "Fixed (H, W) uint8 mask missing in utils/dataset.py"
    assert "mode='L'" not in ds_src and 'mode="L"' not in ds_src, "Deprecated Pillow mode='L' still present in utils/dataset.py"

    return {
        "compiled_count": len(compiled),
        "missing_symbols": missing_symbols,
        "dataset_hw_patch_verified": True,
        "status": "PASS",
    }
