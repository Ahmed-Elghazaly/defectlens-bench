"""Shared pytest fixtures for MRAD v2 Phase 1 verification (Python 3.11-3.13 compatible)."""

from __future__ import annotations

import os
import shutil
import sys
import types

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REF_REPO = os.path.join(ROOT, "ref_repo_1fedf0e")

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _install_local_optional_stubs() -> None:
    if "thop" not in sys.modules:
        try:
            import thop  # noqa: F401
        except ImportError:
            m = types.ModuleType("thop")
            m.profile = lambda *a, **kw: (0, 0)
            sys.modules["thop"] = m
    if "ftfy" not in sys.modules:
        try:
            import ftfy  # noqa: F401
        except ImportError:
            m = types.ModuleType("ftfy")
            m.fix_text = lambda s: s
            sys.modules["ftfy"] = m
    if "torchvision" not in sys.modules:
        try:
            import torchvision  # noqa: F401
        except ImportError:
            tv = types.ModuleType("torchvision")
            tv_t = types.ModuleType("torchvision.transforms")
            for name in ("Compose", "Resize", "ToTensor", "Normalize", "InterpolationMode", "CenterCrop", "RandomResizedCrop"):
                setattr(tv_t, name, type(name, (), {}))
            tv.transforms = tv_t
            sys.modules["torchvision"] = tv
            sys.modules["torchvision.transforms"] = tv_t


_install_local_optional_stubs()


@pytest.fixture(scope="session")
def workspace_root() -> str:
    return ROOT


@pytest.fixture(scope="session")
def patched_repo_dir(tmp_path_factory) -> str:
    """Disposable working copy of ref_repo_1fedf0e so ./ref_repo_1fedf0e stays untouched."""
    from src.repo_patches import apply_repo_patches

    dst_root = tmp_path_factory.mktemp("mrad_v2_ref_copy")
    repo_copy = os.path.join(str(dst_root), "MRAD")
    clip_dir = os.path.join(str(dst_root), "clip_ckpt")
    os.makedirs(clip_dir, exist_ok=True)
    shutil.copytree(
        REF_REPO,
        repo_copy,
        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "figures"),
    )
    apply_repo_patches(repo_copy, clip_dir)
    if repo_copy not in sys.path:
        sys.path.insert(0, repo_copy)
    return repo_copy
