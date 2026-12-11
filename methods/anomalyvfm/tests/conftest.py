"""Shared fixtures: the two pinned upstream checkouts (unpatched); tests never write into them."""

from pathlib import Path

import pytest

from anomalyvfm_repro.upstream import TREES


def _checkout(name: str) -> Path:
    path = TREES[name].checkout
    if not (path / ".git").exists():  # an uninitialised submodule is an empty folder without its .git link
        pytest.fail(f"third_party/{name} is empty: run `git submodule update --init`")
    return path


@pytest.fixture(scope="session")
def anomalyvfm_dir() -> Path:
    """third_party/AnomalyVFM at the pinned commit."""
    return _checkout("AnomalyVFM")


@pytest.fixture(scope="session")
def radio_dir() -> Path:
    """third_party/RADIO at the pinned commit."""
    return _checkout("RADIO")
