"""Code bundle: built from one commit with both pinned trees, verified by hash, materialized, remote-checked (S6)."""

import json
import subprocess

import pytest

from anomalyvfm_repro import bundle
from anomalyvfm_repro.upstream import REPO_ROOT, TREES, patch_files, prepare, verify_tree


@pytest.fixture()
def built(tmp_path, monkeypatch):
    """A bundle built from HEAD, as if the working tree were clean (tests run with uncommitted edits)."""
    real_git = bundle._git
    monkeypatch.setattr(bundle, "_git",
                        lambda *a, cwd=bundle.REPO_ROOT: b"" if a[0] == "status" else real_git(*a, cwd=cwd))
    out = tmp_path / "bundle"
    return out, bundle.build(out)


def test_layout_commit_and_verify(built):
    out, manifest = built
    head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    assert manifest["repo_commit"] == head == (out / "repo" / "REPO_COMMIT").read_text().strip()
    assert manifest["upstream"] == {t.name: t.sha for t in TREES.values()}
    for rel in ("repo/src/anomalyvfm_repro/replay.py", "repo/reference/synthetic_zip_index.csv",
                "repo/outputs/S5-replay-mac/code_config_samples.txt", "repo/patches/AnomalyVFM/0005-"
                "train-file-list-microbatch-checkpoint-resume-log.patch", "upstream/AnomalyVFM/train.py",
                "upstream/RADIO/hubconf.py", "upstream/RADIO/LICENSE",
                "upstream/dinov2/hubconf.py", "upstream/dinov2/LICENSE"):
        assert (out / rel).is_file(), rel
    assert not (out / "repo" / "third_party" / "AnomalyVFM" / "train.py").exists()  # submodules ship separately
    assert not list((out / "repo").rglob("*.pth.tar"))  # weights never enter the code bundle
    meta = json.loads((out / "dataset-metadata.json").read_text())
    assert meta["id"] == "nanonanite/anomalyvfm-repro-code" and meta["licenses"] == [{"name": "other"}]
    assert 6 <= len(meta["title"]) <= 50 and 20 <= len(meta["subtitle"]) <= 80  # Kaggle's documented limits
    assert "isPrivate" not in meta  # private is the CLI default for new datasets
    assert bundle.verify(out)["repo_commit"] == head
    assert bundle.find_bundle(out.parent) == out


def test_shipped_trees_prepare_with_all_patches(built, tmp_path):
    out, _ = built
    for tree in TREES.values():
        verify_tree(out / "upstream" / tree.name, tree.manifest)
    dst = tmp_path / "AnomalyVFM"
    records = prepare(out / "upstream" / "AnomalyVFM", dst, TREES["AnomalyVFM"].manifest,
                      patch_files(TREES["AnomalyVFM"].patch_dir))
    assert len(records) == 10 and (dst / "repro_train.py").is_file() and (dst / "repro_full.py").is_file()


def test_verify_detects_changed_missing_and_extra_files(built):
    out, _ = built
    (out / "repo" / "README.md").write_text("edited\n")
    (out / "upstream" / "RADIO" / "hubconf.py").unlink()
    (out / "upstream" / "extra.txt").write_text("x")
    with pytest.raises(RuntimeError) as err:
        bundle.verify(out)
    text = str(err.value)
    assert "changed repo/README.md" in text and "missing upstream/RADIO/hubconf.py" in text
    assert "unexpected upstream/extra.txt" in text


def test_materialize_round_trip(built, tmp_path):
    out, _ = built
    copy = bundle.materialize(out, tmp_path / "copy")
    assert bundle.verify(copy, materialized=True)["repo_commit"]
    with pytest.raises(FileExistsError):
        bundle.materialize(out, copy)


def test_hide_archives_and_restore(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "vocab.txt.gz").write_bytes(b"\x1f\x8b fake")
    (tmp_path / "a" / "plain.txt").write_text("x")
    stored = bundle.hide_archives(tmp_path, ["a/vocab.txt.gz", "a/plain.txt"])
    assert stored == {"a/vocab.txt.gz": "a/vocab.txt.gz.raw"}
    assert (tmp_path / "a" / "vocab.txt.gz.raw").is_file() and not (tmp_path / "a" / "vocab.txt.gz").exists()


def test_check_remote_and_listing_pages(built):
    out, _ = built
    files = {p.relative_to(out).as_posix(): p.stat().st_size for p in out.rglob("*") if p.is_file()}
    files.pop("dataset-metadata.json")
    assert bundle.check_remote(out, dict(files)) == []
    bad = dict(files)
    bad.pop("repo/README.md")
    bad["repo/README.txt"] = 1
    bad["MANIFEST.json"] += 1
    assert bundle.check_remote(out, bad) == ["missing on Kaggle: repo/README.md", "extra on Kaggle: repo/README.txt",
                                             "size differs: MANIFEST.json"]
    page = ("Next Page Token = CfDJ8abc\nname   size  creationDate\n------  ----  ------\n"
            "MANIFEST.json  88155  2026-11-22 13:34:26.671000\n")
    assert bundle.parse_listing(page) == ({"MANIFEST.json": 88155}, "CfDJ8abc")


def test_build_refuses_a_dirty_tree_and_an_existing_folder(tmp_path, monkeypatch):
    (tmp_path / "exists").mkdir()
    with pytest.raises(FileExistsError):
        bundle.build(tmp_path / "exists")
    monkeypatch.setattr(bundle, "_git", lambda *a, cwd=None: b" M x" if a[0] == "status" else b"")
    with pytest.raises(RuntimeError, match="uncommitted"):
        bundle.build(tmp_path / "b")
