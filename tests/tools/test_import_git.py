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


def _ledgers(tmp_path, prov=None):
    """Ledgers and staging inside tmp_path, so tests never touch the repo's real ones."""
    return {"provenance": prov or tmp_path / "p.csv", "artifacts": tmp_path / "a.csv", "staging": tmp_path / "stage"}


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
    rows, _ = ig.import_repo(source, dest, "s", "u", **_ledgers(tmp_path, prov))
    assert (dest / "a.txt").read_text() == "committed\n"
    assert len(rows) == 7


def test_exclusions_and_renames(source, tmp_path):
    dest, prov = tmp_path / "dest", tmp_path / "prov.csv"
    ig.import_repo(source, dest, "s", "u", exclude=[".claude/**", "tests/hooks/**"],
                   renames={"AGENTS.md": "docs/history/AGENTS.md", "sub/": "moved/"}, **_ledgers(tmp_path, prov))
    assert not (dest / ".claude").exists() and not (dest / "tests" / "hooks").exists()
    assert (dest / "tests" / "test_keep.py").exists()
    assert (dest / "docs" / "history" / "AGENTS.md").read_text() == "rules\n" and not (dest / "AGENTS.md").exists()
    assert (dest / "moved" / "b c.txt").read_text() == "space in name\n"


def test_executable_bit_is_kept(source, tmp_path):
    ig.import_repo(source, tmp_path / "dest", "s", "u", **_ledgers(tmp_path))
    assert os.access(tmp_path / "dest" / "run.sh", os.X_OK)
    assert not os.access(tmp_path / "dest" / "a.txt", os.X_OK)


def test_submodules_are_returned_not_copied(source, tmp_path):
    _, subs = ig.import_repo(source, tmp_path / "dest", "s", "u", **_ledgers(tmp_path))
    assert [(s.path, s.oid, s.mode) for s in subs] == [("third_party/up", "1234567890123456789012345678901234567890",
                                                       "160000")]
    assert not (tmp_path / "dest" / "third_party").exists()


def test_provenance_rows_are_exact(source, tmp_path):
    prov = tmp_path / "p.csv"
    ig.import_repo(source, tmp_path / "dest", "sid", "https://x", **_ledgers(tmp_path, prov))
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
        ig.import_repo(source, dest, "s", "u", **_ledgers(tmp_path))
    assert (dest / "a.txt").read_text() == "existing\n"


def test_provenance_header_written_once(source, tmp_path):
    prov = tmp_path / "p.csv"
    ig.import_repo(source, tmp_path / "d1", "s", "u", exclude=["sub/**"], **_ledgers(tmp_path, prov))
    ig.import_repo(source, tmp_path / "d2", "s", "u", exclude=["sub/**"], **_ledgers(tmp_path, prov))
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
    rows = ig.import_untracked(source, ["hidden.txt"], tmp_path / "dest", "s", "u", **_ledgers(tmp_path, prov))
    assert (tmp_path / "dest" / "hidden.txt").read_text() == "never committed\n"
    assert rows[0]["commit"].startswith("working-tree 20") and rows[0]["commit"].endswith("Z")
    assert rows[0]["sha256"] == hashlib.sha256(b"never committed\n").hexdigest()


def test_untracked_import_refuses_tracked_files(source, tmp_path):
    with pytest.raises(ValueError, match="tracked"):
        ig.import_untracked(source, ["a.txt"], tmp_path / "dest", "s", "u", **_ledgers(tmp_path))


def test_untracked_import_never_overwrites(source, tmp_path):
    (source / "hidden.txt").write_text("x\n")
    (tmp_path / "dest").mkdir()
    (tmp_path / "dest" / "hidden.txt").write_text("keep\n")
    with pytest.raises(FileExistsError):
        ig.import_untracked(source, ["hidden.txt"], tmp_path / "dest", "s", "u", **_ledgers(tmp_path))
    assert (tmp_path / "dest" / "hidden.txt").read_text() == "keep\n"


# ---------------------------------------------------------------- artifact routing (big files go to staging + ledger)
def _nb(outputs: bool) -> bytes:
    import json as _json
    cell = {"cell_type": "code", "source": ["print(1)\n"], "metadata": {}, "execution_count": 3 if outputs else None,
            "outputs": [{"output_type": "stream", "name": "stdout", "text": ["1\n" * 10]}] if outputs else []}
    return _json.dumps({"cells": [cell, {"cell_type": "markdown", "source": ["# t"], "metadata": {}}],
                        "metadata": {"widgets": {"x": 1}, "kernelspec": {"name": "python3"}},
                        "nbformat": 4, "nbformat_minor": 5}).encode()


@pytest.fixture
def mixed_dir(tmp_path):
    d = tmp_path / "folder"
    (d / "sub").mkdir(parents=True)
    (d / "model.pth").write_bytes(b"\0" * 100)
    (d / "small.png").write_bytes(b"\x89PNG" + b"\0" * 100)
    (d / "big.png").write_bytes(b"\x89PNG" + b"\0" * (ig.IMAGE_LIMIT + 1))
    (d / "huge.csv").write_bytes(b"a,b\n" * (ig.SIZE_LIMIT // 4 + 1))
    (d / "sub" / "small.ipynb").write_bytes(_nb(True))
    (d / "sub" / "big.ipynb").write_bytes(_nb(True)[:-1] + b" " * (ig.NOTEBOOK_LIMIT + 1) + b"}")
    (d / "notes.md").write_text("hello\n")
    (d / ".DS_Store").write_bytes(b"x")
    return d


def test_import_dir_routes_big_files_to_staging(mixed_dir, tmp_path):
    led = _ledgers(tmp_path)
    ig.import_dir(mixed_dir, tmp_path / "dest", "comp", "local", **led)
    dest, stage = tmp_path / "dest", led["staging"]
    in_git = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
    assert in_git == ["notes.md", "small.png", "sub/big.stripped.ipynb", "sub/small.ipynb"]
    staged = sorted(p.name for p in stage.rglob("*") if p.is_file())
    assert staged == ["big.ipynb", "big.png", "huge.csv", "model.pth"]
    with open(led["artifacts"], newline="") as f:
        arts = list(csv.DictReader(f))
    assert len(arts) == 4 and all(a["hf_repo"] == ig.HF_REPO and a["uploaded"] == "" for a in arts)
    assert all(a["commit"].startswith("folder-copy ") for a in arts)


def test_big_notebook_gets_a_stripped_copy_with_transform(mixed_dir, tmp_path):
    led = _ledgers(tmp_path)
    ig.import_dir(mixed_dir, tmp_path / "dest", "comp", "local", **led)
    with open(led["provenance"], newline="") as f:
        prov = {r["source_path"]: r for r in csv.DictReader(f)}
    row = prov["sub/big.ipynb"]
    assert row["dest_path"].endswith("sub/big.stripped.ipynb") and row["transform"].startswith("strip-outputs of ")
    assert prov["notes.md"]["transform"] == ""


def test_strip_notebook_removes_outputs_counts_and_widgets():
    import json as _json
    nb = _json.loads(ig.strip_notebook(_nb(True)))
    code = nb["cells"][0]
    assert code["outputs"] == [] and code["execution_count"] is None and code["source"] == ["print(1)\n"]
    assert "widgets" not in nb["metadata"] and nb["metadata"]["kernelspec"] == {"name": "python3"}
    assert nb["cells"][1]["source"] == ["# t"]


def test_strip_notebook_accepts_a_utf8_bom():
    import json as _json
    assert _json.loads(ig.strip_notebook(b"\xef\xbb\xbf" + _nb(True)))["cells"][0]["outputs"] == []


def test_import_dir_only_and_renames(mixed_dir, tmp_path):
    led = _ledgers(tmp_path)
    ig.import_dir(mixed_dir, tmp_path / "dest", "comp", "local", only={"notes.md", "sub/small.ipynb"},
                  renames={"sub/": "notebooks/"}, **led)
    got = sorted(p.relative_to(tmp_path / "dest").as_posix() for p in (tmp_path / "dest").rglob("*") if p.is_file())
    assert got == ["notebooks/small.ipynb", "notes.md"]


def test_staged_file_is_never_overwritten(mixed_dir, tmp_path):
    led = _ledgers(tmp_path)
    ig.import_dir(mixed_dir, tmp_path / "d1", "comp", "local", only={"model.pth"}, **led)
    with pytest.raises(FileExistsError):
        ig.import_dir(mixed_dir, tmp_path / "d1", "comp", "local", only={"model.pth"}, **led)


def test_ledger_header_mismatch_is_refused(tmp_path):
    bad = tmp_path / "p.csv"
    bad.write_text("dest_path,other\n")
    with pytest.raises(ValueError, match="header"):
        ig.write_rows(bad, [{f: "x" for f in ig.FIELDS}], ig.FIELDS)


@pytest.mark.parametrize("name,size,expected", [
    ("w.pth", 10, True), ("x.npz", 10, True), ("deck.pptx", 10, True), ("paper.pdf", 10, True),
    ("fig.png", ig.IMAGE_LIMIT, False), ("fig.png", ig.IMAGE_LIMIT + 1, True), ("FIG.PNG", ig.IMAGE_LIMIT + 1, True),
    ("n.ipynb", ig.NOTEBOOK_LIMIT, False), ("n.ipynb", ig.NOTEBOOK_LIMIT + 1, True),
    ("t.csv", ig.SIZE_LIMIT, False), ("t.csv", ig.SIZE_LIMIT + 1, True), ("code.py", 100, False)])
def test_is_artifact(name, size, expected):
    assert ig.is_artifact(name, size) is expected


def test_big_notebook_without_outputs_stays_in_git_whole(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    big_template = _nb(False)[:-1] + b" " * (ig.NOTEBOOK_LIMIT + 1) + b"}"
    (src / "template.ipynb").write_bytes(big_template)
    led = _ledgers(tmp_path)
    ig.import_dir(src, tmp_path / "dest", "s", "u", **led)
    assert (tmp_path / "dest" / "template.ipynb").read_bytes() == big_template
    assert not (tmp_path / "dest" / "template.stripped.ipynb").exists() and not led["artifacts"].exists()


def test_has_outputs():
    assert ig.has_outputs(_nb(True)) and not ig.has_outputs(_nb(False)) and ig.has_outputs(b"not json")


def test_include_takes_only_matching_paths(source, tmp_path):
    rows, subs = ig.import_repo(source, tmp_path / "dest", "s", "u", include=["sub/**", "AGENTS.md"],
                                **_ledgers(tmp_path))
    got = sorted(p.relative_to(tmp_path / "dest").as_posix() for p in (tmp_path / "dest").rglob("*") if p.is_file())
    assert got == ["AGENTS.md", "sub/b c.txt"] and subs == []


def test_big_notebook_whose_size_is_not_outputs_stays_whole(tmp_path):
    import json as _json
    nb = _json.loads(_nb(True))
    nb["cells"][0]["source"] = ["x = '" + "a" * (ig.NOTEBOOK_LIMIT + 10) + "'\n"]  # big source, tiny output
    data = _json.dumps(nb).encode()
    assert ig.has_outputs(data) and ig.notebook_stays_whole(data)
    src = tmp_path / "src"
    src.mkdir()
    (src / "bundle.ipynb").write_bytes(data)
    led = _ledgers(tmp_path)
    ig.import_dir(src, tmp_path / "dest", "s", "u", **led)
    assert (tmp_path / "dest" / "bundle.ipynb").read_bytes() == data and not led["artifacts"].exists()


def test_big_notebook_whose_size_is_outputs_goes_to_staging():
    import json as _json
    nb = _json.loads(_nb(True))
    nb["cells"][0]["outputs"][0]["text"] = ["y" * (ig.NOTEBOOK_LIMIT + 10)]
    assert not ig.notebook_stays_whole(_json.dumps(nb).encode())


def test_untracked_import_checks_all_paths_before_writing(source, tmp_path):
    (source / "hidden.txt").write_text("x\n")
    with pytest.raises(ValueError, match="tracked"):
        ig.import_untracked(source, ["hidden.txt", "a.txt"], tmp_path / "dest", "s", "u", **_ledgers(tmp_path))
    assert not (tmp_path / "dest").exists()
