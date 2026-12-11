"""Tests for tools/check_provenance.py on a small fake repo tree (no git needed: tracked files are passed in)."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("check_provenance", ROOT / "tools" / "check_provenance.py")
cp = importlib.util.module_from_spec(spec)
sys.modules["check_provenance"] = cp
spec.loader.exec_module(cp)

HEADER = "dest_path,source_id,source_url,commit,source_path,sha256,bytes\n"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@pytest.fixture
def tree(tmp_path):
    (tmp_path / "ledgers").mkdir()
    (tmp_path / "methods" / "m").mkdir(parents=True)
    (tmp_path / "methods" / "m" / "a.py").write_bytes(b"a\n")
    (tmp_path / "methods" / "m" / "b.py").write_bytes(b"b\n")
    (tmp_path / "ledgers" / "PROVENANCE.csv").write_text(
        HEADER + f"methods/m/a.py,s,u,c,a.py,{sha(b'a' + bytes([10]))},2\n"
        f"methods/m/b.py,s,u,c,b.py,{sha(b'b' + bytes([10]))},2\n")
    return tmp_path


def test_clean_tree_reports_nothing(tree):
    rep = cp.check(tree, tracked=["methods/m/a.py", "methods/m/b.py", "README.md"])
    assert all(not v for v in rep.values())


def test_changed_file_without_adaptation_is_reported(tree):
    (tree / "methods" / "m" / "a.py").write_bytes(b"edited\n")
    assert cp.check(tree, tracked=["methods/m/a.py", "methods/m/b.py"])["changed"] == ["methods/m/a.py"]


def test_changed_file_with_adaptation_is_accepted(tree):
    (tree / "methods" / "m" / "a.py").write_bytes(b"edited\n")
    (tree / "ledgers" / "ADAPTATIONS.csv").write_text("dest_path,date,reason\nmethods/m/a.py,2026-12-11,why\n")
    assert cp.check(tree, tracked=["methods/m/a.py", "methods/m/b.py"])["changed"] == []


def test_missing_file_is_reported(tree):
    (tree / "methods" / "m" / "b.py").unlink()
    assert cp.check(tree, tracked=["methods/m/a.py"])["missing"] == ["methods/m/b.py"]


def test_unaccounted_tracked_file_is_reported_only_under_imported_folders(tree):
    (tree / "methods" / "m" / "new.py").write_text("x")
    rep = cp.check(tree, tracked=["methods/m/a.py", "methods/m/b.py", "methods/m/new.py", "tools/x.py"])
    assert rep["unaccounted"] == ["methods/m/new.py"]


def test_created_file_listed_in_adaptations_is_accounted(tree):
    (tree / "methods" / "m" / "new.py").write_text("x")
    (tree / "ledgers" / "ADAPTATIONS.csv").write_text("dest_path,date,reason\nmethods/m/new.py,2026-12-11,new file\n")
    assert cp.check(tree, tracked=["methods/m/a.py", "methods/m/b.py", "methods/m/new.py"])["unaccounted"] == []


def test_stale_adaptation_is_reported(tree):
    (tree / "ledgers" / "ADAPTATIONS.csv").write_text("dest_path,date,reason\nmethods/m/gone.py,2026-12-11,x\n")
    assert cp.check(tree, tracked=["methods/m/a.py", "methods/m/b.py"])["stale"] == ["methods/m/gone.py"]


def test_submodule_paths_are_not_unaccounted(tree):
    (tree / ".gitmodules").write_text('[submodule "x"]\n\tpath = methods/m/third_party/up\n\turl = https://u\n')
    rep = cp.check(tree, tracked=["methods/m/a.py", "methods/m/b.py", "methods/m/third_party/up"])
    assert rep["unaccounted"] == []
