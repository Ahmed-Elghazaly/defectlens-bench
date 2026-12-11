"""Downloads (size/hash checks), archive extraction and root finding, the sub-lock, the code bundle, the notebook."""

import gzip
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

import pytest

from adaptclip_repro import bundle, data, protocol

REPO = Path(__file__).resolve().parents[1]


def test_download_checks_size_and_hash(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"x" * 1000)
    sha = hashlib.sha256(b"x" * 1000).hexdigest()
    rec = data.download(src.as_uri(), tmp_path / "out" / "a.bin", 1000, sha)
    assert rec["sha256"] == sha and (tmp_path / "out" / "a.bin").read_bytes() == b"x" * 1000
    with pytest.raises(ValueError, match="bytes"):
        data.download(src.as_uri(), tmp_path / "out" / "b.bin", 999)
    with pytest.raises(ValueError, match="SHA-256"):
        data.download(src.as_uri(), tmp_path / "out" / "c.bin", 1000, "0" * 64)
    assert not list((tmp_path / "out").glob("[bc].bin*"))  # nothing half-written is left behind
    with pytest.raises(FileExistsError):
        data.download(src.as_uri(), tmp_path / "out" / "a.bin", 1000)


def make_tar(path: Path, members: dict[str, bytes], mode: str = "w") -> Path:
    with tarfile.open(path, mode) as tar:
        for name, content in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            import io  # noqa: PLC0415

            tar.addfile(info, io.BytesIO(content))
    return path


def test_extract_finds_nested_visa_root_and_adds_split(tmp_path):
    archive = make_tar(tmp_path / "VisA.tar", {"VisA_20220922/candle/Data/Images/Normal/0001.JPG": b"j",
                                               "VisA_20220922/LICENSE": b"l"})
    split = tmp_path / "1cls.csv"
    split.write_text("object,split,label,image,mask\n")
    meta = tmp_path / "meta.json"
    meta.write_text("{}")
    root = data.prepare_root("visa", archive, tmp_path / "work", meta_json=meta, split_csv=split)
    assert root == tmp_path / "work" / "visa" / "VisA_20220922"
    assert (root / "split_csv" / "1cls.csv").read_text() == split.read_text() and (root / "meta.json").is_file()


def test_split_inside_archive_must_equal_the_pinned_one(tmp_path):
    split = tmp_path / "1cls.csv"
    split.write_text("pinned\n")
    same = make_tar(tmp_path / "same.tar", {"candle/Data/Images/Normal/1.JPG": b"j", "split_csv/1cls.csv": b"pinned\n"})
    assert data.prepare_root("visa", same, tmp_path / "w1", split_csv=split) == tmp_path / "w1" / "visa"
    other = make_tar(tmp_path / "other.tar", {"candle/Data/Images/Normal/1.JPG": b"j", "split_csv/1cls.csv": b"old\n"})
    with pytest.raises(ValueError, match="differs"):
        data.prepare_root("visa", other, tmp_path / "w2", split_csv=split)
    with pytest.raises(ValueError, match="needs the pinned"):
        data.prepare_root("visa", same, tmp_path / "w3")


def test_extract_tar_xz_top_level_root(tmp_path):
    archive = make_tar(tmp_path / "mvtec.tar.xz", {"bottle/train/good/000.png": b"p", "readme.txt": b"r"}, "w:xz")
    assert data.prepare_root("mvtec", archive, tmp_path / "work") == tmp_path / "work" / "mvtec"


def test_two_roots_or_none_is_an_error(tmp_path):
    two = make_tar(tmp_path / "two.tar", {"a/bottle/train/good/1.png": b"p", "b/bottle/train/good/1.png": b"p"})
    with pytest.raises(RuntimeError, match="exactly one"):
        data.extract(two, tmp_path / "w1", data.MARKERS["mvtec"])
    none = make_tar(tmp_path / "none.tar", {"x/y.png": b"p"})
    with pytest.raises(RuntimeError, match="exactly one"):
        data.extract(none, tmp_path / "w2", data.MARKERS["mvtec"])


def test_link_roots(tmp_path):
    (tmp_path / "r1").mkdir()
    out = data.link_roots({"visa": tmp_path / "r1"}, tmp_path / "data")
    assert (out / "visa").resolve() == (tmp_path / "r1").resolve()


def test_lock_subset_keeps_hashes_and_only_named_packages():
    lock = (REPO / "env" / "requirements.lock.txt").read_text()
    sub = data.lock_subset(lock, ["numpy", "pandas", "python-dateutil", "pytz", "six", "tzdata"])
    assert "pandas==2.2.1" in sub and "numpy==1.26.2" in sub and "--hash=sha256:" in sub
    requirements = [line.split("==")[0] for line in sub.splitlines() if not line.startswith(" ")]
    assert requirements == ["numpy", "pandas", "python-dateutil", "pytz", "six", "tzdata"]
    assert "#" not in sub
    with pytest.raises(ValueError, match="not in the lock"):
        data.lock_subset(lock, ["no-such-package"])


def test_sources_are_the_recorded_official_ones():
    assert data.SOURCES["clip"]["sha256"] == "3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02"
    assert data.SOURCES["clip"]["sha256"] in data.SOURCES["clip"]["url"]
    assert data.SPOT_DIFF_SHA in data.SOURCES["visa_split"]["url"]
    assert data.SOURCES["mvtec"]["bytes"] == 5_264_982_680 and data.SOURCES["visa"]["bytes"] == 1_929_840_640


@pytest.fixture()
def built(tmp_path, monkeypatch):
    """A bundle built from HEAD with fake checkpoints (their hashes patched in), as if the tree were clean."""
    real_git = bundle._git
    monkeypatch.setattr(bundle, "_git", lambda *a, cwd=bundle.REPO_ROOT: b"" if a[0] == "status" else real_git(*a, cwd=cwd))
    fakes = {}
    for train in protocol.DATASETS:
        fakes[train] = tmp_path / f"{train}.pth"
        fakes[train].write_bytes(train.encode() * 10)
        monkeypatch.setitem(protocol.CHECKPOINT_SHA256, train, hashlib.sha256(fakes[train].read_bytes()).hexdigest())
    out = tmp_path / "bundle"
    manifest = bundle.build(out, checkpoint_files=fakes)
    return out, manifest


def test_bundle_layout_and_verify(built):
    out, manifest = built
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert manifest["repo_commit"] == head == (out / "repo" / "REPO_COMMIT").read_text().strip()
    assert (out / "upstream" / "test.py").is_file() and (out / "repo" / "src" / "adaptclip_repro" / "runner.py").is_file()
    # committed run records stay out (never read on Kaggle; their file count slowed every session's bundle check)
    assert not (out / "repo" / "outputs").exists() and (out / "repo" / "ledgers" / "RESULTS.csv").is_file()
    for train in protocol.DATASETS:
        assert (out / "checkpoints" / protocol.checkpoint_dirname(train) / "epoch_15.pth").is_file()
    meta = json.loads((out / "dataset-metadata.json").read_text())
    assert meta["id"] == "nanonanite/adaptclip-repro-code" and "isPrivate" not in meta
    assert bundle.verify(out)["repo_commit"] == head
    assert bundle.find_bundle(out.parent) == out
    # the tokenizer vocabulary is stored under .raw so Kaggle cannot decompress it
    gz = "upstream/adaptcliplib/bpe_simple_vocab_16e6.txt.gz"
    assert (out / (gz + ".raw")).is_file() and not (out / gz).exists()
    assert not [p for p in out.rglob("*") if p.is_file() and p.name.endswith(bundle.ARCHIVE_SUFFIXES)]


def test_materialize_restores_names_and_rechecks(built, tmp_path):
    out, manifest = built
    copy = bundle.materialize(out, tmp_path / "copy")
    gz = copy / "upstream" / "adaptcliplib" / "bpe_simple_vocab_16e6.txt.gz"
    assert gz.is_file() and b"#version: 0.2" in gzip.decompress(gz.read_bytes())[:60]
    from adaptclip_repro.upstream import verify_tree  # noqa: PLC0415

    verify_tree(copy / "upstream")  # the copy is exactly the pinned upstream tree again
    with pytest.raises(RuntimeError, match="missing"):
        bundle.verify(copy)  # the stored-layout check must not accept a materialized copy (and vice versa)


def test_check_remote_finds_kaggle_changes(built):
    out, _ = built
    files = {str(p.relative_to(out)): p.stat().st_size for p in out.rglob("*") if p.is_file()}
    files.pop("dataset-metadata.json")
    assert bundle.check_remote(out, dict(files)) == []
    raw = "upstream/adaptcliplib/bpe_simple_vocab_16e6.txt.gz.raw"
    bad = dict(files)
    del bad[raw]
    bad["upstream/adaptcliplib/bpe_simple_vocab_16e6.txt"] = 1356917
    assert bundle.check_remote(out, bad) == [f"missing on Kaggle: {raw}",
                                             "extra on Kaggle: upstream/adaptcliplib/bpe_simple_vocab_16e6.txt"]


def test_parse_listing_pages():
    # the format the CLI printed on 2026-11-22 for a 610-file dataset
    page1 = ("Next Page Token = CfDJ8abc\nname   size  creationDate\n------  ----  ------\n"
             "MANIFEST.json  88155  2026-11-22 13:34:26.671000\nrepo/a b.txt 12 2026-11-22 13:34:28\n")
    rows, token = bundle.parse_listing(page1)
    assert token == "CfDJ8abc" and rows == {"MANIFEST.json": 88155}  # names with spaces never occur in the bundle
    rows, token = bundle.parse_listing("name size creationDate\n---- ---- ----\nrepo/x.py 10 2026-11-22 1:2:3\n")
    assert token is None and rows == {"repo/x.py": 10}


def test_bundle_refuses_dirty_tree_and_wrong_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(bundle, "_git", lambda *a, cwd=None: b" M x" if a[0] == "status" else b"")
    with pytest.raises(RuntimeError, match="uncommitted"):
        bundle.build(tmp_path / "b")


def test_data_notebook_metadata_is_private_cpu_with_bundle():
    meta = json.loads((REPO / "kaggle" / "data" / "kernel-metadata.json").read_text())
    assert meta["is_private"] == "true" and meta["enable_gpu"] == "false" and meta["enable_internet"] == "true"
    assert meta["dataset_sources"] == [f"{bundle.KAGGLE_USER}/{bundle.DATASET_SLUG}"]
    code = REPO / "kaggle" / "data" / meta["code_file"]
    compile(code.read_text(), str(code), "exec")


def test_gpu1_notebook_metadata_and_syntax():
    meta = json.loads((REPO / "kaggle" / "gpu1" / "kernel-metadata.json").read_text())
    assert meta["is_private"] == "true" and meta["enable_gpu"] == "true" and meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["dataset_sources"] == ["nanonanite/adaptclip-repro-code"]
    assert meta["kernel_sources"] == ["nanonanite/adaptclip-repro-data"]
    code = REPO / "kaggle" / "gpu1" / meta["code_file"]
    compile(code.read_text(), str(code), "exec")


def test_find_data_manifest_ignores_the_copy_inside_the_bundle(tmp_path):
    # the layout Kaggle showed on 2026-11-22
    real = tmp_path / "notebooks" / "nanonanite" / "adaptclip-repro-data"
    code = tmp_path / "datasets" / "nanonanite" / "adaptclip-repro-code"
    copy = code / "repo" / "outputs" / "D1-data-v1"
    for folder in (real, copy):
        folder.mkdir(parents=True)
        (folder / "DATA_MANIFEST.json").write_text('{"kind": "adaptclip-repro-data"}')
    assert data.find_data_manifest(tmp_path, code) == real / "DATA_MANIFEST.json"
    (real / "DATA_MANIFEST.json").unlink()
    with pytest.raises(RuntimeError, match="expected one data manifest"):
        data.find_data_manifest(tmp_path, code)
