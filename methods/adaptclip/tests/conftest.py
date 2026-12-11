"""Shared fixtures: the pinned upstream checkout (unpatched) and one patched copy built by our own prepare()."""

from pathlib import Path

import pytest

from adaptclip_repro.upstream import prepare

REPO = Path(__file__).resolve().parents[1]
UPSTREAM = REPO / "third_party" / "AdaptCLIP"


@pytest.fixture(scope="session")
def upstream_dir() -> Path:
    """The submodule at the pinned commit; tests never write into it."""
    if not (UPSTREAM / "test.py").is_file():
        pytest.fail("third_party/AdaptCLIP is empty: run `git submodule update --init`")
    return UPSTREAM


@pytest.fixture(scope="session")
def patched_dir(tmp_path_factory: pytest.TempPathFactory, upstream_dir: Path) -> Path:
    """A fresh copy of the pinned tree with all patches applied, exactly as Kaggle will build it."""
    dst = tmp_path_factory.mktemp("patched") / "AdaptCLIP"
    prepare(upstream_dir, dst)
    return dst
