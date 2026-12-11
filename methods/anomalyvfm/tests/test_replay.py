"""Sampler replay = the order a real training run serves; deterministic; config-dependent (S5)."""

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from anomalyvfm_repro import zipfetch
from anomalyvfm_repro.upstream import TREES, patch_files, prepare

pytestmark = pytest.mark.slow  # real train.py runs on CPU
TREE = TREES["AnomalyVFM"]
HELPERS = Path(__file__).parent / "helpers"
ARGS = ["--no-evaluate", "--seed", "12", "--image-size", "32", "--train-steps", "4", "--batch-size", "8",
        "--accumulation-steps", "2"]
N_BATCHES = 4 * 2  # steps x accumulation; 4 samples per loader batch


@pytest.fixture(scope="module")
def patched(tmp_path_factory, anomalyvfm_dir) -> Path:
    dst = tmp_path_factory.mktemp("tree") / "AnomalyVFM"
    prepare(anomalyvfm_dir, dst, TREE.manifest, patch_files(TREE.patch_dir))
    return dst


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("synthetic") / "synth"
    rng = np.random.default_rng(1)
    for cls in ("ok", "bad"):
        (root / "train" / cls).mkdir(parents=True)
    (root / "ground_truth" / "bad").mkdir(parents=True)
    for i in range(16):
        for cls in ("ok", "bad"):
            Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(root / "train" / cls / f"{i:03d}.png")
        Image.fromarray(np.full((32, 32), 255 * (i % 2), np.uint8)).save(root / "ground_truth" / "bad" / f"{i:03d}.png")
    return root


def replay(tree: Path, out: Path, n: int, *argv: str) -> list[str]:
    cmd = [sys.executable, "-W", "ignore", str(HELPERS / "run_replay_tiny.py"), str(tree), str(out), str(n), "--", *argv]
    subprocess.run(cmd, cwd=tree, check=True, capture_output=True, text=True)
    return out.read_text().splitlines()


def test_replay_equals_the_order_a_real_run_serves(patched, data, tmp_path):
    log = tmp_path / "served.csv"
    cmd = [sys.executable, "-W", "ignore", str(HELPERS / "run_train_cpu.py"), str(patched), *ARGS, "-d", str(data),
           "-o", str(tmp_path / "out"), "--served-log", str(log)]
    subprocess.run(cmd, cwd=patched, check=True, capture_output=True, text=True)
    with open(log, newline="") as f:
        served = [Path(r["path"]).relative_to(data).as_posix() for r in csv.DictReader(f)]
    replayed = replay(patched, tmp_path / "r.txt", N_BATCHES, *ARGS, "-d", str(data))
    assert len(served) == 32 and replayed == served


def test_replay_of_the_full_list_is_deterministic_and_needs_no_files(patched, tmp_path):
    names = zipfetch.training_names(zipfetch.load_index())
    (tmp_path / "list.txt").write_text("\n".join(names) + "\n")
    argv = [*ARGS, "-d", str(tmp_path / "absent"), "--file-list", str(tmp_path / "list.txt")]
    a = replay(patched, tmp_path / "a.txt", 50, *argv)
    b = replay(patched, tmp_path / "b.txt", 50, *argv)
    assert a == b and len(a) == 200 and len(set(a)) == 200 and set(a) <= set(names)
    assert (tmp_path / "a.txt").read_bytes() == (tmp_path / "b.txt").read_bytes()
    # the decoder depth changes how many random numbers are drawn before the loader, hence the order
    c = replay(patched, tmp_path / "c.txt", 50, *argv, "--num-up-layers", "2")
    assert c != a and len(c) == 200
