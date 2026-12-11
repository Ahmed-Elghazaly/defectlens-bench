"""The pinned trees are verified by hash, manifests are exact, and prepare() copies and patches safely (S2)."""

import hashlib
import shutil
import subprocess
from pathlib import Path

import pytest

from anomalyvfm_repro.upstream import (
    PATCH_RECORD,
    TREES,
    manifest_commit,
    patch_files,
    prepare,
    read_manifest,
    verify_tree,
    write_manifest,
)

REPO = Path(__file__).resolve().parents[1]


def git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


@pytest.mark.parametrize("name", sorted(TREES))
def test_submodule_is_the_pinned_commit(name):
    tree = TREES[name]
    # `git submodule status` prints ' <sha> <path> (...)'; a leading '+' would mean the checkout moved off the pin
    line = git("submodule", "status", f"third_party/{name}", cwd=REPO).strip()
    assert line.split()[0] == tree.sha
    assert git("rev-parse", "HEAD", cwd=tree.checkout).strip() == tree.sha
    assert manifest_commit(tree.manifest) == tree.sha


def test_gitmodules_urls_match_the_pins():
    # defectlens-bench: one .gitmodules at the top of the combined repo; paths there carry this folder's prefix
    top = Path(git("rev-parse", "--show-toplevel", cwd=REPO).strip())
    text = (top / ".gitmodules").read_text()
    prefix = REPO.relative_to(top).as_posix() + "/"
    for tree in TREES.values():
        assert f"path = {prefix}third_party/{tree.name}\n\turl = {tree.url}" in text


@pytest.mark.parametrize("name,count", [("AnomalyVFM", 289), ("RADIO", 95), ("dinov2", 203)])
def test_manifest_matches_submodule(name, count):
    tree = TREES[name]
    verify_tree(tree.checkout, tree.manifest)  # raises on any difference
    entries = read_manifest(tree.manifest)
    assert len(entries) == count
    tracked = git("ls-tree", "-r", "--name-only", "-z", tree.sha, cwd=tree.checkout).split("\0")
    assert sorted(entries) == sorted(n for n in tracked if n)


def test_manifest_holds_the_files_we_depend_on():
    vfm = read_manifest(TREES["AnomalyVFM"].manifest)
    for name in ("train.py", "test.py", "models/radio.py", "decoder.py", "aux_dataset.py",
                 "results/radio/industrial/mvtec_ad/result.csv", "results/radio/industrial/visa/result.csv"):
        assert name in vfm
    radio = read_manifest(TREES["RADIO"].manifest)
    assert "hubconf.py" in radio and "radio/common.py" in radio
    # the licence file every RADIO bundle must keep (K§3.1); hash read independently in S1
    assert radio["LICENSE"] == "b3db9dbff447fb349db6612474db9e0992333d09a685697381221812c0c1965c"


def test_write_manifest_on_a_toy_repo(tmp_path):
    repo = tmp_path / "toy"
    repo.mkdir()
    git("init", "-q", cwd=repo)
    (repo / "a b,c.txt").write_bytes(b"hello\n")  # space and comma: names must survive intact
    (repo / "sub").mkdir()
    (repo / "sub" / "x.py").write_bytes(b"print(1)\n")
    git("add", ".", cwd=repo)
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "c", cwd=repo)
    sha = git("rev-parse", "HEAD", cwd=repo).strip()
    (repo / "sub" / "x.py").write_bytes(b"edited later\n")  # working-tree edits must not leak into the manifest
    out = tmp_path / "m.sha256"
    assert write_manifest(repo, sha, out) == 2
    assert out.read_text() == (
        f"# upstream commit {sha}\n"
        f"{hashlib.sha256(b'hello' + bytes([10])).hexdigest()}  a b,c.txt\n"
        f"{hashlib.sha256(b'print(1)' + bytes([10])).hexdigest()}  sub/x.py\n"
    )
    assert manifest_commit(out) == sha


def test_manifest_commit_rejects_a_bad_header(tmp_path):
    bad = tmp_path / "m"
    bad.write_text("abc  file\n")
    with pytest.raises(ValueError, match="first line"):
        manifest_commit(bad)


@pytest.mark.parametrize("name", sorted(TREES))
def test_unpatched_copy_has_empty_record_and_only_pinned_files(tmp_path, name):
    tree = TREES[name]
    dst = tmp_path / name
    assert prepare(tree.checkout, dst, tree.manifest, patches=[]) == []
    assert (dst / PATCH_RECORD).read_text() == ""
    verify_tree(dst, tree.manifest)
    copied = {p.relative_to(dst).as_posix() for p in dst.rglob("*") if p.is_file()}
    assert copied == set(read_manifest(tree.manifest)) | {PATCH_RECORD}  # no .git file, no caches


def test_prepare_refuses_existing_destination(tmp_path, anomalyvfm_dir):
    (tmp_path / "exists").mkdir()
    with pytest.raises(FileExistsError):
        prepare(anomalyvfm_dir, tmp_path / "exists", TREES["AnomalyVFM"].manifest, patches=[])


def test_prepare_refuses_a_source_that_is_not_the_pin(tmp_path, anomalyvfm_dir):
    manifest = TREES["AnomalyVFM"].manifest
    src = tmp_path / "src"
    prepare(anomalyvfm_dir, src, manifest, patches=[])
    (src / "train.py").write_text("# edited\n")
    with pytest.raises(RuntimeError, match="changed: train.py"):
        prepare(src, tmp_path / "dst", manifest, patches=[])
    assert not (tmp_path / "dst").exists()


def test_verify_detects_a_changed_and_a_missing_file(tmp_path, anomalyvfm_dir):
    manifest = TREES["AnomalyVFM"].manifest
    dst = tmp_path / "copy"
    prepare(anomalyvfm_dir, dst, manifest, patches=[])
    (dst / "test.py").write_text("# edited\n")
    (dst / "train.py").unlink()
    with pytest.raises(RuntimeError, match=r"changed: test.py[\s\S]*missing: train.py"):
        verify_tree(dst, manifest)


def test_extra_files_are_allowed(tmp_path, radio_dir):
    manifest = TREES["RADIO"].manifest
    dst = tmp_path / "copy"
    prepare(radio_dir, dst, manifest, patches=[])
    (dst / "__pycache__").mkdir()
    (dst / "__pycache__" / "x.pyc").write_bytes(b"\0")
    verify_tree(dst, manifest)


def test_good_patch_applies_and_is_recorded(tmp_path, anomalyvfm_dir):
    manifest = TREES["AnomalyVFM"].manifest
    first = (anomalyvfm_dir / "utils.py").read_text().splitlines()[0]
    patch = tmp_path / "0001-toy.patch"
    patch.write_text(f"diff --git a/utils.py b/utils.py\n--- a/utils.py\n+++ b/utils.py\n@@ -1 +1,2 @@\n"
                     f"+# toy line\n {first}\n")
    dst = tmp_path / "copy"
    records = prepare(anomalyvfm_dir, dst, manifest, patches=[patch])
    assert records == [f"0001-toy.patch:{hashlib.sha256(patch.read_bytes()).hexdigest()}"]
    assert (dst / "utils.py").read_text().startswith("# toy line\n")
    assert (dst / PATCH_RECORD).read_text() == records[0] + "\n"


def test_failing_patch_leaves_tree_untouched(tmp_path, anomalyvfm_dir):
    manifest = TREES["AnomalyVFM"].manifest
    bad = tmp_path / "9999-bad.patch"
    bad.write_text("diff --git a/test.py b/test.py\n--- a/test.py\n+++ b/test.py\n@@ -1,1 +1,1 @@\n-nope\n+x\n")
    dst = tmp_path / "copy"
    with pytest.raises(RuntimeError, match="git apply --check"):
        prepare(anomalyvfm_dir, dst, manifest, patches=[bad])
    shutil.rmtree(dst / "__pycache__", ignore_errors=True)
    verify_tree(dst, manifest)  # nothing was modified
    assert not (dst / PATCH_RECORD).exists()


def test_patch_files_are_numbered_and_ordered(tmp_path):
    for n in ("0002-b.patch", "0001-a.patch", "notes.txt", "12-x.patch"):
        (tmp_path / n).write_text("")
    assert [p.name for p in patch_files(tmp_path)] == ["0001-a.patch", "0002-b.patch"]
