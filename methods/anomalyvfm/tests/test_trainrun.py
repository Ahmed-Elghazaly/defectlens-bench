"""trainrun: runs the patched train.py in-process and records time, memory (on GPU) and OOM (G3)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from anomalyvfm_repro.upstream import TREES, patch_files, prepare

pytestmark = pytest.mark.slow  # real train.py runs on CPU
HELPERS = Path(__file__).parent / "helpers"


@pytest.fixture(scope="module")
def setup(tmp_path_factory, anomalyvfm_dir):
    root = tmp_path_factory.mktemp("runner")  # no "train" in the path: aux_dataset replaces it (K§2.1)
    tree = root / "AnomalyVFM"
    prepare(anomalyvfm_dir, tree, TREES["AnomalyVFM"].manifest, patch_files(TREES["AnomalyVFM"].patch_dir))
    data = root / "synth"
    for cls in ("ok", "bad"):
        (data / "train" / cls).mkdir(parents=True)
    (data / "ground_truth" / "bad").mkdir(parents=True)
    for i in range(8):
        for cls in ("ok", "bad"):
            Image.fromarray(np.full((32, 32, 3), i * 9, np.uint8)).save(data / "train" / cls / f"{i:03d}.png")
        Image.fromarray(np.full((32, 32), 255, np.uint8)).save(data / "ground_truth" / "bad" / f"{i:03d}.png")
    return tree, data, root


def run(setup, mode):
    tree, data, root = setup
    out = root / f"{mode}.json"
    argv = ["--no-evaluate", "--image-size", "32", "--train-steps", "2", "--batch-size", "4",
            "--accumulation-steps", "2", "-d", str(data), "-o", str(root / f"out_{mode}")]
    subprocess.run([sys.executable, "-W", "ignore", str(HELPERS / "run_trainrun_tiny.py"), str(tree), str(out), mode,
                    *argv], cwd=tree, check=True, capture_output=True, text=True)
    return json.loads(out.read_text())


def test_ok_run_is_timed(setup):
    r = run(setup, "ok")
    assert r["status"] == "ok" and r["seconds"] > 0 and "peak_mem_bytes" not in r  # no GPU on the Mac
    assert (setup[2] / "out_ok" / "model.pkl").is_file()


def test_oom_is_a_result_not_a_crash(setup):
    r = run(setup, "oom")
    assert r["status"] == "oom" and "simulated" in r["error"]
