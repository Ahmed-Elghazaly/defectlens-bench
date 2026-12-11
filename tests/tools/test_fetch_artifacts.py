"""Tests for tools/fetch_artifacts.py (staging copies, fake downloads, hash checks, .gitignore block)."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("fetch_artifacts", ROOT / "tools" / "fetch_artifacts.py")
fa = importlib.util.module_from_spec(spec)
sys.modules["fetch_artifacts"] = fa
spec.loader.exec_module(fa)


def row(path: str, data: bytes) -> dict:
    return {"dest_path": path, "sha256": hashlib.sha256(data).hexdigest(), "bytes": str(len(data)),
            "hf_repo": "x/y"}


@pytest.fixture
def setup(tmp_path):
    root, staging = tmp_path / "repo", tmp_path / "stage"
    (staging / "m" / "r").mkdir(parents=True)
    (staging / "m" / "r" / "a.npz").write_bytes(b"AAA")
    root.mkdir()
    return root, staging


def test_copies_from_staging_and_reports(setup):
    root, staging = setup
    res = fa.fetch([row("m/r/a.npz", b"AAA")], root, staging, download=None)
    assert res["copied"] == ["m/r/a.npz"] and (root / "m/r/a.npz").read_bytes() == b"AAA"


def test_present_file_is_kept(setup):
    root, staging = setup
    (root / "m/r").mkdir(parents=True)
    (root / "m/r/a.npz").write_bytes(b"AAA")
    assert fa.fetch([row("m/r/a.npz", b"AAA")], root, staging, download=None)["present"] == ["m/r/a.npz"]


def test_missing_without_staging_or_download(setup):
    root, staging = setup
    assert fa.fetch([row("m/r/b.npz", b"B")], root, staging, download=None)["missing"] == ["m/r/b.npz"]


def test_download_is_used_and_checked(setup):
    root, staging = setup

    def fake(r, rt):
        p = rt / r["dest_path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"BBB")
        return p

    assert fa.fetch([row("m/r/b.npz", b"BBB")], root, staging, download=fake)["downloaded"] == ["m/r/b.npz"]


def test_hash_mismatch_raises_and_removes_the_file(setup):
    root, staging = setup
    with pytest.raises(RuntimeError, match="SHA-256"):
        fa.fetch([row("m/r/a.npz", b"different")], root, staging, download=None)
    assert not (root / "m/r/a.npz").exists()


def test_gitignore_block_skips_paths_covered_by_extension_patterns(tmp_path):
    gi = tmp_path / ".gitignore"
    gi.write_text("*.npz\n*.pdf\n")
    rows = [row("m/a.npz", b"1"), row("m/deck.pptx", b"2"), row("m/fig [1].png", b"3"), row("m/paper.pdf", b"4")]
    n = fa.write_gitignore(rows, gi)
    text = gi.read_text()
    assert n == 2 and "/m/deck.pptx" in text and "/m/fig \\[1\\].png" in text and "/m/a.npz" not in text


def test_gitignore_block_is_replaced_not_duplicated(tmp_path):
    gi = tmp_path / ".gitignore"
    gi.write_text("*.npz\n")
    fa.write_gitignore([row("m/x.png", b"1")], gi)
    fa.write_gitignore([row("m/y.png", b"1")], gi)
    text = gi.read_text()
    assert text.count(fa.BEGIN) == 1 and "/m/y.png" in text and "/m/x.png" not in text


def test_patterns_inside_the_block_are_ignored_when_reading(tmp_path):
    gi = tmp_path / ".gitignore"
    gi.write_text(f"*.npz\n{fa.BEGIN}\n*.weird\n{fa.END}\n")
    assert fa.ignore_patterns(gi) == ["*.npz"]
