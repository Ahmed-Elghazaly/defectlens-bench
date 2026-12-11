"""The assumption behind patch 0004, checked on the pinned torch: restoring the RNG states saved at the end of an
epoch reproduces the next epoch's shuffle order and the reference images drawn inside DataLoader workers.

train.py uses DataLoader(shuffle=True, num_workers=4) and `random.choice` inside Dataset.__getitem__; both are
seeded from the main process torch RNG when each epoch's iterator starts. Workers are started with "fork", as on
Linux/Kaggle (macOS defaults to "spawn", which cannot re-import a pytest test module).
"""

import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class ToyDataset(Dataset):
    """Returns its index and a reference drawn with random.choice, like upstream Dataset in mode 'train'."""

    def __len__(self) -> int:
        return 16

    def __getitem__(self, index: int):
        return index, random.choice(range(1000))


def epoch_items(loader: DataLoader) -> list[tuple[int, int]]:
    return [(int(i), int(r)) for idx, ref in loader for i, r in zip(idx, ref)]


def snapshot() -> dict:
    return {"torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(), "python_rng": random.getstate()}


def restore(state: dict) -> None:
    torch.set_rng_state(state["torch_rng"])
    np.random.set_state(state["numpy_rng"])
    random.setstate(state["python_rng"])


def test_restored_state_reproduces_next_epoch():
    torch.manual_seed(10)
    random.seed(10)
    np.random.seed(10)
    loader = DataLoader(ToyDataset(), batch_size=8, shuffle=True, num_workers=2, multiprocessing_context="fork")
    epoch_items(loader)  # epoch 1
    saved = snapshot()  # what patch 0004 stores in state_1.pth
    uninterrupted = epoch_items(loader)  # epoch 2
    restore(saved)  # a resumed session
    resumed = epoch_items(DataLoader(ToyDataset(), batch_size=8, shuffle=True, num_workers=2, multiprocessing_context="fork"))
    assert resumed == uninterrupted
    assert sorted(i for i, _ in resumed) == list(range(16))
