"""Patch 0009: a training run split across ranks equals the one-process run bit for bit on CPU; misuse stops it."""

import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from anomalyvfm_repro import splitrun
from anomalyvfm_repro.upstream import TREES, patch_files, prepare

TREE = TREES["AnomalyVFM"]
DRIVER = Path(__file__).parent / "helpers" / "run_train_cpu.py"
N_PER_CLASS = 16  # 32 samples = one epoch of 4 steps x 4 micro-batches of 2: no loader restart
COMMON = ["--no-evaluate", "--seed", "12", "--image-size", "32", "--train-steps", "4", "--batch-size", "8",
          "--accumulation-steps", "4"]


def load_repro_split(tree: Path):
    sys.path.insert(0, str(tree))
    try:
        import repro_split
    finally:
        sys.path.remove(str(tree))
    return repro_split


@pytest.fixture(scope="module")
def patched(tmp_path_factory, anomalyvfm_dir) -> Path:
    dst = tmp_path_factory.mktemp("trees") / "AnomalyVFM"
    prepare(anomalyvfm_dir, dst, TREE.manifest, patch_files(TREE.patch_dir))
    return dst


# --- the gradient sum (no processes needed) ---------------------------------------------------------------------

def test_ordered_sum_adds_in_the_given_order_like_autograd(patched):
    ordered_sum = load_repro_split(patched).ordered_sum
    parts = [torch.tensor([1e8]), torch.tensor([1.0]), torch.tensor([-1e8]), torch.tensor([1.0])]
    sequential = torch.zeros(1)
    for p in parts:  # what .grad holds after four backward passes on one GPU
        sequential += p
    assert torch.equal(ordered_sum(parts), sequential) and float(sequential) == 1.0
    pairwise = (parts[0] + parts[1]) + (parts[2] + parts[3])  # float32 is not associative: order matters
    assert float(pairwise) == 0.0


def test_ordered_sum_skips_missing_parts_and_leaves_its_inputs_alone(patched):
    ordered_sum = load_repro_split(patched).ordered_sum
    a, b = torch.tensor([1.5, 2.0]), torch.tensor([0.25, -1.0])
    assert ordered_sum([None, None]) is None
    assert torch.equal(ordered_sum([None, a, None, b]), a + b)
    assert torch.equal(a, torch.tensor([1.5, 2.0]))  # the first part is copied, not added into


def test_split_needs_at_least_two_ranks(patched):
    with pytest.raises(ValueError, match="at least 2"):
        load_repro_split(patched).SplitAccumulation(0, 1)


# --- the launcher -----------------------------------------------------------------------------------------------

def test_launcher_gives_each_rank_its_environment(tmp_path):
    code = ("import os, sys; open(sys.argv[1], 'w').write(' '.join(os.environ.get(k, '-') for k in "
            "('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'MASTER_ADDR', 'CUDA_VISIBLE_DEVICES')))")
    codes = splitrun.launch([sys.executable, "-c", code, str(tmp_path / "env{rank}.txt")], 2, tmp_path / "logs",
                            gpus=["0", "1"])
    assert codes == [0, 0]
    assert (tmp_path / "env0.txt").read_text() == "0 2 0 127.0.0.1 0"
    assert (tmp_path / "env1.txt").read_text() == "1 2 0 127.0.0.1 1"
    assert sorted(p.name for p in (tmp_path / "logs").iterdir()) == ["rank0.log", "rank1.log"]


def test_launcher_stops_the_other_ranks_when_one_fails(tmp_path):
    code = "import os, sys, time; sys.exit(5) if os.environ['RANK'] == '1' else time.sleep(120)"
    codes = splitrun.launch([sys.executable, "-c", code], 2, tmp_path / "logs", poll_s=0.2)
    assert codes[1] == 5 and codes[0] != 0  # rank 0 was stopped, not left waiting for two minutes


def test_launcher_needs_one_gpu_per_rank(tmp_path):
    with pytest.raises(ValueError, match="2 ranks need 2 GPUs"):
        splitrun.launch([sys.executable, "-c", "pass"], 2, tmp_path, gpus=["0"])


# --- real training runs on CPU (tiny stand-in backbone) -----------------------------------------------------------

@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Path:
    """Tiny released-layout dataset; the folder name avoids 'bad' and 'train' (aux_dataset pitfall, K§2.1)."""
    root = tmp_path_factory.mktemp("synthetic") / "synth"
    rng = np.random.default_rng(0)
    for cls in ("ok", "bad"):
        (root / "train" / cls).mkdir(parents=True)
    (root / "ground_truth" / "bad").mkdir(parents=True)
    for i in range(N_PER_CLASS):
        for cls in ("ok", "bad"):
            Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(root / "train" / cls / f"{i:03d}.png")
        mask = np.zeros((32, 32), np.uint8)
        mask[4:12 + i % 8, 4:12] = 255
        Image.fromarray(mask).save(root / "ground_truth" / "bad" / f"{i:03d}.png")
    return root


def single(tree: Path, out: Path, data: Path, *extra: str) -> Path:
    cmd = [sys.executable, "-W", "ignore", str(DRIVER), str(tree), *COMMON, "-d", str(data), "-o", str(out), *extra]
    subprocess.run(cmd, cwd=tree, check=True, capture_output=True, text=True)
    return out


def split(tree: Path, out: Path, data: Path, world: int, *extra: str, env: dict | None = None) -> list[int]:
    cmd = [sys.executable, "-W", "ignore", str(DRIVER), str(tree), *COMMON, "-d", str(data), "-o", str(out),
           "--split-accumulation", *extra]
    return splitrun.launch(cmd, world, out.parent / f"{out.name}_logs", env=dict(os.environ, **(env or {})),
                           cwd=tree, poll_s=0.2)


def weights(path: Path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    flat = {}
    for part, sd in state.items():
        if isinstance(sd, dict):
            for k, v in sd.items():
                flat[f"{part}.{k}"] = v
    return flat


def same(a: dict, b: dict) -> bool:
    def eq(x, y):
        if isinstance(x, torch.Tensor):
            return isinstance(y, torch.Tensor) and torch.equal(x, y)
        if isinstance(x, dict):
            return isinstance(y, dict) and x.keys() == y.keys() and all(eq(x[k], y[k]) for k in x)
        if isinstance(x, (list, tuple)):
            return len(x) == len(y) and all(eq(i, j) for i, j in zip(x, y))
        return x == y
    return eq(a, b)


def rows(path: Path) -> list[list[str]]:
    with open(path, newline="") as f:
        return list(csv.reader(f))


@pytest.fixture(scope="module")
def runs(tmp_path_factory, patched, data):
    tmp = tmp_path_factory.mktemp("runs")
    logged = ["--checkpoint-every", "2"]
    out = {"tmp": tmp,
           "single": single(patched, tmp / "single", data, *logged, "--served-log", str(tmp / "single.csv"),
                            "--rng-log", str(tmp / "single_rng.csv"))}
    for world in (2, 4):
        codes = split(patched, tmp / f"split{world}", data, world, *logged, "--served-log",
                      str(tmp / f"split{world}.csv"), "--rng-log", str(tmp / f"split{world}_rng.csv"))
        assert codes == [0] * world, (tmp / f"split{world}_logs" / "rank0.log").read_text()[-3000:]
        out[f"split{world}"] = tmp / f"split{world}"
    return out


@pytest.mark.slow
@pytest.mark.parametrize("world", [2, 4])
def test_split_run_equals_the_one_process_run_bit_for_bit(runs, world):
    assert same(weights(runs["single"] / "model.pkl"), weights(runs[f"split{world}"] / "model.pkl"))


@pytest.mark.slow
@pytest.mark.parametrize("world", [2, 4])
def test_split_checkpoint_equals_the_one_process_checkpoint(runs, world):
    a = torch.load(runs["single"] / "checkpoint.pt", map_location="cpu", weights_only=True)
    b = torch.load(runs[f"split{world}"] / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert a["step"] == b["step"] == 2
    for key in ("model_trainable", "decoder", "predictor", "optimizer", "scheduler", "cpu_rng"):
        assert same(a[key], b[key]), key


@pytest.mark.slow
@pytest.mark.parametrize("world", [2, 4])
def test_split_run_serves_the_same_samples_and_logs_them_once(runs, world):
    tmp = runs["tmp"]
    assert rows(tmp / f"split{world}.csv") == rows(tmp / "single.csv")
    assert not list(tmp.glob(f"split{world}.csv.*"))  # only rank 0 writes the served log


@pytest.mark.slow
@pytest.mark.parametrize("world", [2, 4])
def test_every_micro_batch_is_computed_once_with_the_same_losses(runs, world):
    tmp = runs["tmp"]
    one = {(r[1], r[2]): r[5:] for r in rows(tmp / "single_rng.csv")[1:]}
    assert len(one) == 4 * 4
    seen = {}
    for rank in range(world):
        body = rows(tmp / f"split{world}_rng.csv.rank{rank}")[1:]
        assert {r[0] for r in body} == {str(rank)}
        assert sorted({int(r[2]) for r in body}) == list(range(rank * 4 // world, (rank + 1) * 4 // world))
        for r in body:
            assert (r[1], r[2]) not in seen
            seen[(r[1], r[2])] = r[5:]
    assert seen == one  # full-precision losses of every micro-batch, identical


@pytest.mark.slow
def test_split_flags_are_rejected_where_they_cannot_be_exact(patched, data, tmp_path):
    bad = [(["--resume", str(tmp_path / "x.pt")], "does not support --resume"),
           (["--micro-batch-size", "1"], "does not support --micro-batch-size")]
    for extra, message in bad:
        assert split(patched, tmp_path / "bad", data, 2, *extra) != [0, 0]
        assert message in (tmp_path / "bad_logs" / "rank0.log").read_text()
    evaluating = [a for a in COMMON if a != "--no-evaluate"]
    cmd = [sys.executable, "-W", "ignore", str(DRIVER), str(patched), *evaluating, "-d", str(data), "-o",
           str(tmp_path / "ev"), "--split-accumulation"]
    assert splitrun.launch(cmd, 2, tmp_path / "ev_logs", cwd=patched, poll_s=0.2) != [0, 0]
    assert "does not support --evaluate" in (tmp_path / "ev_logs" / "rank0.log").read_text()


@pytest.mark.slow
def test_accumulation_must_divide_among_the_ranks(patched, data, tmp_path):
    assert split(patched, tmp_path / "odd", data, 3) != [0, 0, 0]
    assert "must be divisible by the 3 ranks" in (tmp_path / "odd_logs" / "rank0.log").read_text()


@pytest.mark.slow
def test_without_the_launcher_the_split_stops_with_an_instruction(patched, data, tmp_path):
    cmd = [sys.executable, "-W", "ignore", str(DRIVER), str(patched), *COMMON, "-d", str(data), "-o",
           str(tmp_path / "x"), "--split-accumulation"]
    env = {k: v for k, v in os.environ.items() if k not in ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")}
    done = subprocess.run(cmd, cwd=patched, capture_output=True, text=True, env=env)
    assert done.returncode != 0 and "anomalyvfm_repro.splitrun" in done.stderr


@pytest.mark.slow
def test_a_forward_that_draws_cpu_randoms_stops_the_split(patched, data, tmp_path):
    assert split(patched, tmp_path / "rng", data, 2, env={"REPRO_TEST_CPU_RNG_IN_FORWARD": "1"}) != [0, 0]
    log = (tmp_path / "rng_logs" / "rank0.log").read_text()
    assert "drew from the CPU random generator" in log


@pytest.mark.slow
def test_a_failing_rank_stops_the_whole_split_run(patched, data, tmp_path):
    codes = split(patched, tmp_path / "dies", data, 2, env={"REPRO_TEST_FAIL_RANK": "1"})
    assert codes[1] != 0 and codes[0] != 0
    assert not (tmp_path / "dies" / "model.pkl").exists()


def test_launcher_stops_every_rank_at_the_deadline(tmp_path):
    import time

    t0 = time.time()
    codes = splitrun.launch([sys.executable, "-c", "import time; time.sleep(120)"], 2, tmp_path / "logs",
                            poll_s=0.2, deadline=t0 + 1)
    assert all(c != 0 for c in codes) and time.time() - t0 < 60
