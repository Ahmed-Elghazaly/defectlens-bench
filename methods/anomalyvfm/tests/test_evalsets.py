"""Test-set preparation: counts, mask pairing, copy of the test split, reading through the official loaders (D3)."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from anomalyvfm_repro import evalsets, visa
from anomalyvfm_repro.upstream import TREES, patch_files, prepare


def safe_tmp() -> Path:
    while True:  # pytest's tmp_path contains 'pytest' -> 'test', which the loaders' str.replace would hit
        d = Path(tempfile.mkdtemp(prefix="vfm_"))
        if not any(w in str(d.resolve()) for w in visa.UNSAFE_WORDS):
            return d


@pytest.fixture()
def raw_mvtec():
    """Extracted-archive layout (nested one level, as tar files often are) for 2 classes."""
    base = safe_tmp()
    root = base / "extract" / "mvtec_anomaly_detection"
    rng = np.random.default_rng(0)
    for cls in ("bottle", "zipper"):
        (root / cls / "train" / "good").mkdir(parents=True)
        Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(root / cls / "train/good/000.png")
        for sub, n in (("good", 2), ("broken", 3)):
            (root / cls / "test" / sub).mkdir(parents=True)
            for i in range(n):
                Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(root / cls / "test" / sub / f"{i:03d}.png")
                if sub != "good":
                    (root / cls / "ground_truth" / sub).mkdir(parents=True, exist_ok=True)
                    m = np.zeros((32, 32), np.uint8)
                    m[4:20, 4:20] = 255
                    Image.fromarray(m).save(root / cls / "ground_truth" / sub / f"{i:03d}_mask.png")
    return base


def test_find_root_counts_and_copy(raw_mvtec):
    root = evalsets.find_root(raw_mvtec / "extract", "bottle/ground_truth")
    assert root == raw_mvtec / "extract" / "mvtec_anomaly_detection"
    counts = evalsets.mvtec_test_counts(root)
    assert counts["bottle"] == {"good": 2, "defective": 3} and counts["cable"] == {}
    n = evalsets.copy_test_split(root, raw_mvtec / "sets" / "mvtec", ["bottle", "zipper"])
    assert n == 2 * (5 + 3)
    assert not (raw_mvtec / "sets" / "mvtec" / "bottle" / "train").exists()  # training images are not needed


def test_missing_mask_is_an_error(raw_mvtec):
    root = evalsets.find_root(raw_mvtec / "extract", "bottle/ground_truth")
    (root / "zipper/ground_truth/broken/001_mask.png").unlink()
    with pytest.raises(RuntimeError, match="no mask"):
        evalsets.mvtec_test_counts(root)


def test_official_loaders_read_the_copy(raw_mvtec, anomalyvfm_dir):
    root = evalsets.find_root(raw_mvtec / "extract", "bottle/ground_truth")
    evalsets.copy_test_split(root, raw_mvtec / "sets" / "mvtec", ["bottle", "zipper"])
    tree = raw_mvtec / "AnomalyVFM"
    prepare(anomalyvfm_dir, tree, TREES["AnomalyVFM"].manifest, patch_files(TREES["AnomalyVFM"].patch_dir))
    out = raw_mvtec / "r.json"
    subprocess.run([sys.executable, "-W", "ignore", "-m", "anomalyvfm_repro.evalsets", str(tree),
                    str(raw_mvtec / "sets"), str(out), "mvtec_ad"], check=True, capture_output=True, text=True)
    r = json.loads(out.read_text())["mvtec_ad"]
    assert r["bottle"] == {"n": 5, "anomalous": 3, "anomalous_with_mask_pixels": 3} and r["cable"]["n"] == 0


def test_copy_refuses_an_unsafe_root(raw_mvtec):
    root = evalsets.find_root(raw_mvtec / "extract", "bottle/ground_truth")
    with pytest.raises(ValueError, match="contains"):
        evalsets.copy_test_split(root, raw_mvtec / "test_sets" / "mvtec", ["bottle"])


def test_archive_table_matches_knowledge():
    text = (Path(__file__).resolve().parents[1] / "docs" / "KNOWLEDGE.md").read_text()
    for path, nbytes, sha in evalsets.ARCHIVES.values():
        assert sha in text and f"{nbytes:,}" in text, path  # K§3.3 is the one place these facts live
