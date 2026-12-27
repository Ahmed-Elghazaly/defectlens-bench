"""Tests for the V1 twin-fetch notebook (experiments/enhance/v1_goodphoto/fetch_twins/main.py).

They check the twin derivation, the bundle checks, the pins against the owner's AnomalyVFM-Repro files (skipped when
that folder is absent), and rehearse main() end to end with a fake bundle and a fake zipfetch, so the glue code
runs once before the real Kaggle session.
"""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MAIN = ROOT / "experiments/enhance/v1_goodphoto/fetch_twins/main.py"
REPRO = Path(__file__).resolve().parents[3] / "methods/anomalyvfm"  # the AnomalyVFM reproduction, same files


@pytest.fixture(scope="module")
def ft():
    spec = importlib.util.spec_from_file_location("v1_fetch_twins", MAIN)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v1_fetch_twins"] = mod  # register before exec (dataclass-safe import, as in the T0 tests)
    spec.loader.exec_module(mod)
    return mod


def test_derive_twins_skips_twins_already_drawn(ft):
    samples = ["train/bad/00001.png", "train/ok/00001.png", "train/bad/00002.png", "train/ok/00003.png"]
    assert ft.derive_twins(samples) == ["train/ok/00002.png"]


def test_derive_twins_sorted_and_only_from_defects(ft):
    samples = ["train/bad/00009.png", "train/bad/00004.png", "train/ok/00007.png"]
    assert ft.derive_twins(samples) == ["train/ok/00004.png", "train/ok/00009.png"]


def test_derive_twins_rejects_duplicates(ft):
    with pytest.raises(ValueError):
        ft.derive_twins(["train/bad/00001.png", "train/bad/00001.png"])


def test_find_bundle_picks_the_one_of_our_kind(ft, tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a/MANIFEST.json").write_text(json.dumps({"kind": "something-else"}))
    (tmp_path / "b/x").mkdir(parents=True)
    (tmp_path / "b/x/MANIFEST.json").write_text(json.dumps({"kind": ft.BUNDLE_KIND}))
    assert ft.find_bundle(tmp_path) == tmp_path / "b/x"


@pytest.mark.parametrize("n_ours", [0, 2])
def test_find_bundle_needs_exactly_one(ft, tmp_path, n_ours):
    for i in range(n_ours):
        (tmp_path / str(i)).mkdir()
        (tmp_path / str(i) / "MANIFEST.json").write_text(json.dumps({"kind": ft.BUNDLE_KIND}))
    with pytest.raises(RuntimeError):
        ft.find_bundle(tmp_path)


def _fake_bundle(tmp_path, files, listed=None):
    """A bundle folder with the given {rel: bytes}; the manifest lists `listed` hashes (default: the true ones)."""
    hashes = {rel: hashlib.sha256(data).hexdigest() for rel, data in files.items()}
    for rel, data in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(data)
    manifest = {"kind": "anomalyvfm-repro-code-bundle", "repo_commit": "abc123", "files": listed or hashes}
    (tmp_path / "MANIFEST.json").write_text(json.dumps(manifest))
    return hashes


def test_check_bundle_accepts_matching_files(ft, tmp_path, monkeypatch):
    hashes = _fake_bundle(tmp_path, {"repo/a.py": b"print(1)\n", "repo/b.csv": b"x,y\n"})
    monkeypatch.setattr(ft, "PINNED", hashes)
    assert ft.check_bundle(tmp_path) == "abc123"


@pytest.mark.parametrize("which", ["pin", "manifest", "bytes"])
def test_check_bundle_rejects_any_disagreement(ft, tmp_path, monkeypatch, which):
    files = {"repo/a.py": b"print(1)\n"}
    hashes = _fake_bundle(tmp_path, files)
    pinned, listed = dict(hashes), dict(hashes)
    if which == "pin":
        pinned["repo/a.py"] = "0" * 64
    elif which == "manifest":
        listed["repo/a.py"] = "0" * 64
        _fake_bundle(tmp_path, files, listed=listed)
    else:
        (tmp_path / "repo/a.py").write_bytes(b"print(2)\n")
    monkeypatch.setattr(ft, "PINNED", pinned)
    with pytest.raises(RuntimeError):
        ft.check_bundle(tmp_path)


@pytest.mark.skipif(not REPRO.exists(), reason="owner's AnomalyVFM reproduction not in this checkout")
def test_pins_match_the_owner_files(ft):
    local = {"repo/src/anomalyvfm_repro/zipfetch.py": REPRO / "src/anomalyvfm_repro/zipfetch.py",
             "repo/reference/synthetic_zip_index.csv": REPRO / "reference/synthetic_zip_index.csv",
             "repo/outputs/S5-replay-mac/code_config_samples.txt":
                 REPRO / "outputs/S5-replay-mac/code_config_samples.txt"}
    for rel, path in local.items():
        assert ft.sha256_file(path) == ft.PINNED[rel], rel


@pytest.mark.skipif(not REPRO.exists(), reason="owner's AnomalyVFM reproduction not in this checkout")
def test_real_twin_list_matches_pin_and_size_estimate(ft):
    samples = (REPRO / "outputs/S5-replay-mac/code_config_samples.txt").read_text().split()
    twins = ft.derive_twins(samples)
    text = "\n".join(twins) + "\n"
    assert len(twins) == ft.TWIN_COUNT
    assert hashlib.sha256(text.encode()).hexdigest() == ft.TWIN_LIST_SHA256
    # every twin exists in the released zip (its central directory), and the total is the 4.72 GB the owner approved
    sizes = {}
    for line in (REPRO / "reference/synthetic_zip_index.csv").read_text().splitlines()[1:]:
        name, _off, csize, *_ = line.split(",")
        sizes[name] = int(csize)
    root = "synthetic_dataset_flux_filter_dinov3/"
    assert all(root + t in sizes for t in twins)
    assert 4.6e9 < sum(sizes[root + t] for t in twins) < 4.8e9


def test_main_rehearsal_with_fake_bundle(ft, tmp_path, monkeypatch):
    """Runs main() end to end: fake bundle, fake zipfetch that 'fetches' by writing files, pinned values patched."""
    inp, work = tmp_path / "input", tmp_path / "working"
    work.mkdir()
    bundle = inp / "datasets/nanonanite/anomalyvfm-repro-code"
    samples = ["train/bad/00001.png", "train/ok/00002.png", "train/bad/00003.png", "train/ok/00003.png"]
    fake_zipfetch = '''
import zlib
from pathlib import Path
ZIP_URL = "https://example.invalid/dataset.zip"
def load_index(path):
    return {line: len(line) for line in Path(path).read_text().split()}
def pull(names, dest, index, workers=16):
    for n in names:
        (Path(dest) / n).parent.mkdir(parents=True, exist_ok=True)
        (Path(dest) / n).write_bytes(b"png:" + n.encode())
    return {"requested": len(names), "fetched": len(names), "kept": 0, "bytes": 10, "failed": [], "seconds": 1.0}
def check_files(names, root, index, workers=8):
    return [n for n in names if not (Path(root) / n).is_file()]
'''
    files = {"repo/src/anomalyvfm_repro/zipfetch.py": fake_zipfetch.encode(),
             "repo/src/anomalyvfm_repro/__init__.py": b"",
             "repo/reference/synthetic_zip_index.csv": b"train/ok/00001.png\n",
             "repo/outputs/S5-replay-mac/code_config_samples.txt": ("\n".join(samples) + "\n").encode()}
    hashes = _fake_bundle(bundle, files)
    twins_text = "train/ok/00001.png\n"
    monkeypatch.setattr(ft, "PINNED", {k: v for k, v in hashes.items() if not k.endswith("__init__.py")})
    monkeypatch.setattr(ft, "TWIN_COUNT", 1)
    monkeypatch.setattr(ft, "TWIN_LIST_SHA256", hashlib.sha256(twins_text.encode()).hexdigest())
    monkeypatch.setattr(ft, "INPUT", inp)
    monkeypatch.setattr(ft, "WORK", work)
    monkeypatch.setattr(ft, "DEST", work / "twins")
    sys.modules.pop("anomalyvfm_repro", None)
    sys.modules.pop("anomalyvfm_repro.zipfetch", None)
    try:
        ft.main()
    finally:
        sys.path[:] = [p for p in sys.path if str(bundle) not in p]
        sys.modules.pop("anomalyvfm_repro", None)
        sys.modules.pop("anomalyvfm_repro.zipfetch", None)
    status = json.loads((work / "STATUS.json").read_text())
    assert status["ok"] is True and status["phase"] == "done"
    manifest = json.loads((work / "TWINS_MANIFEST.json").read_text())
    assert manifest["kind"] == "defectlens-v1-twins" and manifest["count"] == 1
    assert (work / "twins/train/ok/00001.png").read_bytes() == b"png:train/ok/00001.png"
    assert (work / "twin_list.txt").read_text() == twins_text


def test_main_records_failure(ft, tmp_path, monkeypatch):
    """No bundle in the inputs: main() writes STATUS.json with the error, then raises."""
    work = tmp_path / "working"
    work.mkdir()
    monkeypatch.setattr(ft, "INPUT", tmp_path / "empty")
    (tmp_path / "empty").mkdir()
    monkeypatch.setattr(ft, "WORK", work)
    with pytest.raises(RuntimeError):
        ft.main()
    status = json.loads((work / "STATUS.json").read_text())
    assert status["ok"] is False and "RuntimeError" in status["error"] and status["phase"] == "bundle"
