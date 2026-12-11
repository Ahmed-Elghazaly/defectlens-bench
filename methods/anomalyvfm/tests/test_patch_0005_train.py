"""Patch 0005: defaults keep the official training bit for bit; file list, micro-batches, log and resume work (S4 e)."""

import csv
import importlib
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from anomalyvfm_repro.upstream import TREES, patch_files, prepare

pytestmark = pytest.mark.slow  # real training/evaluation runs on CPU
TREE = TREES["AnomalyVFM"]
DRIVER = Path(__file__).parent / "helpers" / "run_train_cpu.py"
N_PER_CLASS = 16  # 32 samples = exactly one epoch of 4 steps x 2 accumulation x 4 per batch: no loader restart
COMMON = ["--no-evaluate", "--seed", "12", "--image-size", "32", "--train-steps", "4", "--batch-size", "8",
          "--accumulation-steps", "2"]


@pytest.fixture(scope="module")
def trees(tmp_path_factory, anomalyvfm_dir):
    root = tmp_path_factory.mktemp("trees")
    official, patched = root / "official", root / "patched"
    prepare(anomalyvfm_dir, official, TREE.manifest, [])
    prepare(anomalyvfm_dir, patched, TREE.manifest, patch_files(TREE.patch_dir))
    return official, patched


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


def run(tree: Path, out: Path, data: Path, *extra: str) -> Path:
    cmd = [sys.executable, "-W", "ignore", str(DRIVER), str(tree), *COMMON, "-d", str(data), "-o", str(out), *extra]
    subprocess.run(cmd, cwd=tree, check=True, capture_output=True, text=True)
    return out


def weights(out: Path) -> dict:
    state = torch.load(out / "model.pkl", map_location="cpu", weights_only=True)
    return {f"{part}.{k}": v for part, sd in state.items() for k, v in sd.items()}


def same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def log_rows(path: Path) -> list[list[str]]:
    with open(path, newline="") as f:
        return list(csv.reader(f))


@pytest.fixture(scope="module")
def runs(tmp_path_factory, trees, data):
    official, patched = trees
    tmp = tmp_path_factory.mktemp("runs")
    out = {
        "official": run(official, tmp / "official", data),
        "patched": run(patched, tmp / "patched", data),
        "logged": run(patched, tmp / "logged", data, "--served-log", str(tmp / "logged.csv"), "--checkpoint-every", "2"),
        "micro": run(patched, tmp / "micro", data, "--micro-batch-size", "2"),
    }
    names = sorted(p.relative_to(data).as_posix() for p in data.glob("train/*/*.png"))
    (tmp / "list.txt").write_text("\n".join(names) + "\n")
    out["listed"] = run(patched, tmp / "listed", data, "--file-list", str(tmp / "list.txt"),
                        "--served-log", str(tmp / "listed.csv"))
    # resume: the step-2 checkpoint of the logged run, with a copy of its log, in a fresh output folder
    (tmp / "resumed").mkdir()
    shutil.copy(tmp / "logged.csv", tmp / "resumed.csv")
    out["resumed"] = run(patched, tmp / "resumed", data, "--resume", str(tmp / "logged" / "checkpoint.pt"),
                         "--served-log", str(tmp / "resumed.csv"), "--checkpoint-every", "2")
    out["tmp"] = tmp
    return out


def test_defaults_reproduce_the_official_training_bit_for_bit(runs):
    assert same(weights(runs["official"]), weights(runs["patched"]))


def test_log_and_checkpoint_flags_do_not_change_the_computation(runs):
    assert same(weights(runs["official"]), weights(runs["logged"]))
    assert (runs["logged"] / "checkpoint.pt").is_file()


def test_served_log_lists_every_sample_once_in_order(runs, data):
    rows = log_rows(runs["tmp"] / "logged.csv")
    assert rows[0] == ["step", "accumulation_index", "path"]
    body = rows[1:]
    assert len(body) == 4 * 2 * 4
    assert [(int(s), int(a)) for s, a, _ in body] == [(s, a) for s in range(4) for a in range(2) for _ in range(4)]
    assert sorted(p for _, _, p in body) == sorted(str(p) for p in data.glob("train/*/*.png"))  # one epoch, no repeat


def test_complete_file_list_equals_the_glob(runs):
    assert log_rows(runs["tmp"] / "listed.csv") == log_rows(runs["tmp"] / "logged.csv")
    assert same(weights(runs["official"]), weights(runs["listed"]))


def test_resume_equals_the_uninterrupted_run(runs):
    assert same(weights(runs["logged"]), weights(runs["resumed"]))
    assert log_rows(runs["tmp"] / "resumed.csv") == log_rows(runs["tmp"] / "logged.csv")


def test_micro_batches_give_the_same_result_up_to_rounding(runs):
    a, b = weights(runs["official"]), weights(runs["micro"])
    assert a.keys() == b.keys()
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=1e-4, atol=1e-6)


def test_resume_refuses_a_log_from_another_run(runs, trees, data, tmp_path):
    _, patched = trees
    rows = log_rows(runs["tmp"] / "logged.csv")
    rows[1][2], rows[2][2] = rows[2][2], rows[1][2]  # two served paths swapped
    with open(tmp_path / "bad.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)
    with pytest.raises(subprocess.CalledProcessError) as err:
        run(patched, tmp_path / "out", data, "--resume", str(runs["logged"] / "checkpoint.pt"),
            "--served-log", str(tmp_path / "bad.csv"))
    assert "re-read batches differ" in err.value.stderr


# ---- unit tests of repro_train.py (imported from the patched tree) ----

@pytest.fixture(scope="module")
def rt(trees):
    sys.path.insert(0, str(trees[1]))
    try:
        yield importlib.import_module("repro_train")
    finally:
        sys.path.remove(str(trees[1]))
        sys.modules.pop("repro_train", None)


def test_read_file_list_checks_order_uniqueness_and_shape(rt, tmp_path):
    good = tmp_path / "good.txt"
    good.write_text("train/bad/1.png\ntrain/ok/0.png\n\n")
    assert rt.read_file_list(good) == ["train/bad/1.png", "train/ok/0.png"]
    for text in ("train/ok/0.png\ntrain/bad/1.png\n", "train/ok/0.png\ntrain/ok/0.png\n",
                 "ground_truth/bad/1.png\n", "train/ok/x/0.png\n", ""):
        bad = tmp_path / "bad.txt"
        bad.write_text(text)
        with pytest.raises(ValueError):
            rt.read_file_list(bad)


def test_split_batch(rt):
    sample = {"image": torch.arange(8).reshape(8, 1), "path": [f"p{i}" for i in range(8)]}
    assert rt.split_batch(sample, None) == [sample]
    assert rt.split_batch(sample, 8) == [sample]
    parts = rt.split_batch(sample, 2)
    assert len(parts) == 4 and parts[3]["path"] == ["p6", "p7"] and parts[3]["image"].flatten().tolist() == [6, 7]
    for bad in (3, 0):
        with pytest.raises(ValueError):
            rt.split_batch(sample, bad)


def test_grad_checkpointing_gives_the_same_gradients(rt):
    import timm

    def grads(checkpointing: bool):
        torch.manual_seed(0)
        vit = timm.create_model("vit_tiny_patch16_224", pretrained=False, img_size=32, depth=2, num_classes=0)
        for p in vit.parameters():
            p.requires_grad = False
        vit.blocks[1].attn.qkv.weight.requires_grad = True  # a trainable weight inside a frozen, checkpointed block
        holder = torch.nn.Module()
        holder.net = torch.nn.Module()
        holder.net.model = vit
        if checkpointing:
            rt.enable_grad_checkpointing(holder)
            assert vit.grad_checkpointing
        vit.train()
        vit(torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(1))).sum().backward()
        return vit.blocks[1].attn.qkv.weight.grad

    plain, ckpt = grads(False), grads(True)
    assert plain is not None and ckpt is not None  # non-reentrant: gradients reach weights inside the blocks
    torch.testing.assert_close(plain, ckpt)


def test_grad_checkpointing_refuses_non_radio(rt):
    with pytest.raises(RuntimeError, match="RADIO backbone only"):
        rt.enable_grad_checkpointing(torch.nn.Linear(2, 2))
