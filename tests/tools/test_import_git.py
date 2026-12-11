"""Tests for tools/import_git.py on a throwaway git repository (committed bytes, exclusions, renames, provenance)."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("import_git", ROOT / "tools" / "import_git.py")
ig = importlib.util.module_from_spec(spec)
sys.modules["import_git"] = ig  # dataclasses look their module up here
spec.loader.exec_module(ig)


def run(cwd: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=env).stdout


@pytest.fixture
def source(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    run(src, "init", "-q", "-b", "main")
    (src / "a.txt").write_text("committed\n")
    (src / "run.sh").write_text("#!/bin/sh\necho hi\n")
    (src / "run.sh").chmod(0o755)
    (src / "sub").mkdir()
    (src / "sub" / "b c.txt").write_text("space in name\n")
    (src / ".claude").mkdir()
    (src / ".claude" / "x.json").write_text("{}\n")
    (src / "AGENTS.md").write_text("rules\n")
    (src / "tests" / "hooks").mkdir(parents=True)
    (src / "tests" / "hooks" / "test_h.py").write_text("x = 1\n")
    (src / "tests" / "test_keep.py").write_text("y = 2\n")
    run(src, "add", "-A")
    run(src, "update-index", "--add", "--cacheinfo", "160000,1234567890123456789012345678901234567890,third_party/up")
    run(src, "commit", "-q", "-m", "c1")
    (src / "a.txt").write_text("dirty working tree\n")  # must NOT be imported
    return src


def test_imports_committed_bytes_not_the_working_tree(source, tmp_path):
    dest, prov = tmp_path / "dest", tmp_path / "prov.csv"
    rows, _ = ig.import_repo(source, dest, "s", "u", provenance=prov)
    assert (dest / "a.txt").read_text() == "committed\n"
    assert len(rows) == 7


def test_exclusions_and_renames(source, tmp_path):
    dest, prov = tmp_path / "dest", tmp_path / "prov.csv"
    ig.import_repo(source, dest, "s", "u", exclude=[".claude/**", "tests/hooks/**"],
                   renames={"AGENTS.md": "docs/history/AGENTS.md", "sub/": "moved/"}, provenance=prov)
    assert not (dest / ".claude").exists() and not (dest / "tests" / "hooks").exists()
    assert (dest / "tests" / "test_keep.py").exists()
    assert (dest / "docs" / "history" / "AGENTS.md").read_text() == "rules\n" and not (dest / "AGENTS.md").exists()
    assert (dest / "moved" / "b c.txt").read_text() == "space in name\n"


def test_executable_bit_is_kept(source, tmp_path):
    ig.import_repo(source, tmp_path / "dest", "s", "u", provenance=tmp_path / "p.csv")
    assert os.access(tmp_path / "dest" / "run.sh", os.X_OK)
    assert not os.access(tmp_path / "dest" / "a.txt", os.X_OK)


def test_submodules_are_returned_not_copied(source, tmp_path):
    _, subs = ig.import_repo(source, tmp_path / "dest", "s", "u", provenance=tmp_path / "p.csv")
    assert [(s.path, s.oid, s.mode) for s in subs] == [("third_party/up", "1234567890123456789012345678901234567890",
                                                       "160000")]
    assert not (tmp_path / "dest" / "third_party").exists()


def test_provenance_rows_are_exact(source, tmp_path):
    prov = tmp_path / "p.csv"
    ig.import_repo(source, tmp_path / "dest", "sid", "https://x", provenance=prov)
    with open(prov, newline="") as f:
        rows = list(csv.DictReader(f))
    head = run(source, "rev-parse", "HEAD").strip()
    assert {r["commit"] for r in rows} == {head} and {r["source_id"] for r in rows} == {"sid"}
    a = next(r for r in rows if r["source_path"] == "a.txt")
    assert a["sha256"] == hashlib.sha256(b"committed\n").hexdigest() and a["bytes"] == str(len(b"committed\n"))
    assert list(rows[0]) == ig.FIELDS


def test_never_overwrites(source, tmp_path):
    dest = tmp_path / "dest"
    (dest).mkdir()
    (dest / "a.txt").write_text("existing\n")
    with pytest.raises(FileExistsError):
        ig.import_repo(source, dest, "s", "u", provenance=tmp_path / "p.csv")
    assert (dest / "a.txt").read_text() == "existing\n"


def test_provenance_header_written_once(source, tmp_path):
    prov = tmp_path / "p.csv"
    ig.import_repo(source, tmp_path / "d1", "s", "u", exclude=["sub/**"], provenance=prov)
    ig.import_repo(source, tmp_path / "d2", "s", "u", exclude=["sub/**"], provenance=prov)
    lines = prov.read_text().splitlines()
    assert sum(1 for line in lines if line.startswith("dest_path,")) == 1 and len(lines) == 1 + 2 * 6


@pytest.mark.parametrize("path,pattern,expected", [
    (".claude/hooks/a.py", ".claude/**", True), ("x/.claude/a", ".claude/**", False),
    ("tests/hooks/t.py", "tests/hooks/**", True), ("tests/hooksX/t.py", "tests/hooks/**", False),
    ("a.ipynb", "*.ipynb", True), ("a.py", "*.ipynb", False)])
def test_excluded(path, pattern, expected):
    assert ig.excluded(path, [pattern]) is expected


def test_longest_rename_wins():
    r = {"docs/": "d/", "docs/history/": "h/"}
    assert ig.renamed("docs/history/x.md", r) == "h/x.md" and ig.renamed("docs/y.md", r) == "d/y.md"
    assert ig.renamed("other.md", r) == "other.md"


def test_untracked_import_copies_working_tree_files_with_mtime(source, tmp_path):
    (source / "hidden.txt").write_text("never committed\n")
    prov = tmp_path / "p.csv"
    rows = ig.import_untracked(source, ["hidden.txt"], tmp_path / "dest", "s", "u", provenance=prov)
    assert (tmp_path / "dest" / "hidden.txt").read_text() == "never committed\n"
    assert rows[0]["commit"].startswith("working-tree 20") and rows[0]["commit"].endswith("Z")
    assert rows[0]["sha256"] == hashlib.sha256(b"never committed\n").hexdigest()


def test_untracked_import_refuses_tracked_files(source, tmp_path):
    with pytest.raises(ValueError, match="tracked"):
        ig.import_untracked(source, ["a.txt"], tmp_path / "dest", "s", "u", provenance=tmp_path / "p.csv")


def test_untracked_import_never_overwrites(source, tmp_path):
    (source / "hidden.txt").write_text("x\n")
    (tmp_path / "dest").mkdir()
    (tmp_path / "dest" / "hidden.txt").write_text("keep\n")
    with pytest.raises(FileExistsError):
        ig.import_untracked(source, ["hidden.txt"], tmp_path / "dest", "s", "u", provenance=tmp_path / "p.csv")
    assert (tmp_path / "dest" / "hidden.txt").read_text() == "keep\n"
