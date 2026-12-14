"""Tests for tools/upload_artifacts.py (staged-copy checks, hash verification on a fake Hub, ledger marking)."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("upload_artifacts", ROOT / "tools" / "upload_artifacts.py")
ua = importlib.util.module_from_spec(spec)
sys.modules["upload_artifacts"] = ua
spec.loader.exec_module(ua)

FIELDS = ["dest_path", "sha256", "bytes", "source_id", "source_url", "commit", "source_path", "hf_repo", "uploaded"]


class FakeHub:
    """get_paths_info / create_commit over an in-memory store {path: bytes}; lfs=False keeps files 'in git'."""

    def __init__(self, files=None, lfs=True):
        self.files, self.lfs, self.commits = dict(files or {}), lfs, []

    def get_paths_info(self, repo, paths, repo_type=None):
        assert repo_type == "dataset"
        out = []
        for p in paths:
            if p in self.files:
                d = self.files[p]
                lfs = SimpleNamespace(sha256=hashlib.sha256(d).hexdigest(), size=len(d)) if self.lfs else None
                out.append(SimpleNamespace(path=p, size=len(d), lfs=lfs,
                                           blob_id=hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest()))
        return out

    def create_commit(self, repo_id, repo_type, operations, commit_message):
        self.commits.append((repo_id, repo_type, [op.path_in_repo for op in operations]))
        for op in operations:
            self.files[op.path_in_repo] = Path(op.path_or_fileobj).read_bytes()


def make(tmp_path, uploaded=("", "")):
    staging, ledger = tmp_path / "stage", tmp_path / "ARTIFACTS.csv"
    rows = []
    for (name, data), up in zip((("a/x.npz", b"AAA"), ("b/y.npz", b"BBBB")), uploaded, strict=True):
        (staging / name).parent.mkdir(parents=True, exist_ok=True)
        (staging / name).write_bytes(data)
        rows.append({"dest_path": name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": str(len(data)),
                     "source_id": "s", "source_url": "u", "commit": "c", "source_path": name, "hf_repo": "o/r",
                     "uploaded": up})
    ua.write_rows(ledger, FIELDS, rows)
    return staging, ledger


def ledger_rows(ledger):
    with open(ledger, newline="") as f:
        return list(csv.DictReader(f))


def test_git_blob_id_equals_git_hash_object(tmp_path):
    f = tmp_path / "t.csv"
    f.write_bytes(b"a,b\r\n1,2\r\n")
    git = subprocess.run(["git", "hash-object", str(f)], capture_output=True, text=True, check=True).stdout.strip()
    assert ua.git_blob_id(f) == git


def test_rewriting_the_ledger_keeps_its_bytes():
    fields, rows = ua.read_rows(ua.ARTIFACTS)
    out = Path(ROOT / "ledgers" / "ARTIFACTS.csv").read_bytes()
    import io

    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
    assert buf.getvalue().encode() == out


def test_upload_verifies_by_hash_and_marks_rows(tmp_path):
    staging, ledger = make(tmp_path)
    hub = FakeHub()
    assert ua.main([], api=hub, ledger=ledger, staging=staging) == 0
    assert hub.commits == [("o/r", "dataset", ["a/x.npz", "b/y.npz"])]
    assert all(r["uploaded"] for r in ledger_rows(ledger))


def test_dry_run_and_prefix_upload_nothing_else(tmp_path):
    staging, ledger = make(tmp_path)
    hub = FakeHub()
    assert ua.main(["--dry-run"], api=hub, ledger=ledger, staging=staging) == 0 and hub.commits == []
    assert ua.main(["b/"], api=hub, ledger=ledger, staging=staging) == 0
    assert [r["uploaded"] != "" for r in ledger_rows(ledger)] == [False, True]


def test_a_changed_staged_copy_stops_everything(tmp_path):
    staging, ledger = make(tmp_path)
    (staging / "a/x.npz").write_bytes(b"AAB")
    hub = FakeHub()
    assert ua.main([], api=hub, ledger=ledger, staging=staging) == 1
    assert hub.commits == [] and not any(r["uploaded"] for r in ledger_rows(ledger))


def test_wrong_bytes_on_the_hub_are_reported_and_rows_stay_unmarked(tmp_path):
    staging, ledger = make(tmp_path)

    class Corrupting(FakeHub):
        def create_commit(self, **kw):
            super().create_commit(**kw)
            self.files["a/x.npz"] = b"ZZZ"  # same size, other content

    assert ua.main([], api=Corrupting(), ledger=ledger, staging=staging) == 1
    assert not any(r["uploaded"] for r in ledger_rows(ledger))


@pytest.mark.parametrize("lfs", [True, False])
def test_verify_all_checks_uploaded_rows_by_lfs_sha_or_git_blob(tmp_path, lfs):
    staging, ledger = make(tmp_path, uploaded=("2026-12-13", "2026-12-13"))
    hub = FakeHub({"a/x.npz": b"AAA", "b/y.npz": b"BBBB"}, lfs=lfs)
    assert ua.main(["--verify-all"], api=hub, ledger=ledger, staging=staging) == 0
    hub.files["b/y.npz"] = b"BBBC"
    assert ua.main(["--verify-all"], api=hub, ledger=ledger, staging=staging) == 1
    del hub.files["b/y.npz"]
    assert ua.verify(hub, ledger_rows(ledger), staging) == ["b/y.npz: not on the Hub"]
