"""The official few-shot reference sampler: per class torch.manual_seed(seed) then torch.randint(0, n, (k,)).

We check upstream PromptDataset against that rule on a fake meta.json, show that duplicates happen (with
replacement), and that the prompt list file it appends to is the record of the chosen references.
"""

import json
import sys

import pytest
import torch


def expected_choice(n: int, k: int, seed: int) -> list[int]:
    """Indices the official sampler draws for one class."""
    torch.manual_seed(seed)
    return torch.randint(0, n, (k,)).tolist()


@pytest.fixture()
def prompt_dataset_cls(upstream_dir, monkeypatch):
    monkeypatch.syspath_prepend(str(upstream_dir))
    for name in [m for m in sys.modules if m == "dataset" or m.startswith("dataset.")]:
        monkeypatch.delitem(sys.modules, name)
    from dataset.dataset import PromptDataset

    return PromptDataset


def fake_root(tmp_path, sizes: dict[str, int]):
    """meta.json with `n` normal train images per class (paths only; the sampler never opens them)."""
    def item(c: str, i: int) -> dict:
        return {"img_path": f"{c}/train/good/{i:03d}.png", "mask_path": "", "cls_name": c,
                "specie_name": "good", "anomaly": 0}

    meta = {"train": {c: [item(c, i) for i in range(n)] for c, n in sizes.items()},
            "test": {c: [] for c in sizes}}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    return tmp_path


@pytest.mark.parametrize("seed", [10, 20, 30])
@pytest.mark.parametrize("k", [1, 2, 4])
def test_prompt_dataset_follows_the_rule(prompt_dataset_cls, tmp_path, seed, k):
    sizes = {"bottle": 209, "cable": 224, "zipper": 240}
    root = fake_root(tmp_path, sizes)
    ds = prompt_dataset_cls(root=str(root), transform=None, target_transform=None, dataset_name="mvtec",
                            k_shots=k, save_dir=str(tmp_path), mode="test", seed=seed)
    expected = [f"{c}/train/good/{i:03d}.png" for c, n in sizes.items() for i in expected_choice(n, k, seed)]
    assert [d["img_path"] for d in ds.prompt_data_all] == expected
    written = (tmp_path / f"mvtec_{seed}seed_{k}shot_test_prompts.txt").read_text().splitlines()
    assert written == expected


def test_sampler_draws_with_replacement():
    # a class with 3 normal images and k=4 must repeat one; for larger n it can still repeat
    assert len(set(expected_choice(3, 4, 10))) < 4
    repeats = [s for s in range(100) if len(set(expected_choice(20, 4, s))) < 4]
    assert repeats, "with replacement: some seed repeats a reference"


def test_prompt_file_is_appended_not_overwritten(prompt_dataset_cls, tmp_path):
    root = fake_root(tmp_path, {"bottle": 10})
    for _ in range(2):  # KNOWLEDGE §2.4 item 7: a reused folder doubles the list
        prompt_dataset_cls(root=str(root), transform=None, target_transform=None, dataset_name="mvtec",
                           k_shots=1, save_dir=str(tmp_path), mode="test", seed=10)
    assert len((tmp_path / "mvtec_10seed_1shot_test_prompts.txt").read_text().splitlines()) == 2
