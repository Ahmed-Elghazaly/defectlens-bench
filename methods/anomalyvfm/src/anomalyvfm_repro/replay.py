"""Replay the authors' training shuffle without training: run the patched train.py up to its DataLoader and record
the order in which it would serve samples.

Why: the owner chose the authors' exact training sample (DECISIONS 2026-11-29). It is fixed by the global CPU random
generator after torch_seed(12) and everything the script builds before its first batch (RADIO, PEFT, decoder,
predictor; K§2.2). So the real script runs unchanged up to that point; only three things are replaced, and none of
them draws a random number:
  - .cuda() is a no-op (no GPU needed; moving tensors draws nothing),
  - the dataset class returns each sample's path instead of reading the image (same file list, same length),
  - the infinite loader records N batches, then stops the run. It calls iter(loader) at the same moment as the
    official InfiniteDataloader (its first next()), so the loader draws its seeds from the same generator state.
Usage: python -m anomalyvfm_repro.replay <patched tree> <out.txt> <n_batches> -- <train.py args>
"""

import hashlib
import sys
from pathlib import Path

import torch


class ReplayDone(Exception):
    """Raised by the recording loader after the requested number of batches."""


class PathOnlyDataset(torch.utils.data.Dataset):
    """AuxilaryDataset's file list and length, without opening files. Defined here (an installed module) so the
    DataLoader's worker processes can unpickle it."""

    def __init__(self, path, transform=None, mask_transform=None, file_list=None):
        import aux_dataset  # the tree's module: same glob / file-list logic as the real run

        kwargs = {} if file_list is None else {"file_list": file_list}  # the official class has no file_list
        self.files = aux_dataset.AuxilaryDataset(path, transform, mask_transform, **kwargs).files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        return {"path": self.files[index]}


def replay(tree: Path, n_batches: int, train_argv: list[str], model_factory=None) -> list[str]:
    """The paths of the first `n_batches` loader batches, relative to --data-path. `model_factory` replaces
    FeatureExtractor (tests only)."""
    sys.path.insert(0, str(tree))
    torch.nn.Module.cuda = lambda self, *a, **k: self
    torch.Tensor.cuda = lambda self, *a, **k: self
    import train

    if model_factory is not None:
        train.FeatureExtractor = model_factory
    train.AuxilaryDataset = PathOnlyDataset
    served: list[str] = []

    def recording_loader(loader):
        iterator = iter(loader)  # official: `iterator = iter(loader)` on the generator's first next()
        for _ in range(n_batches):
            served.extend(next(iterator)["path"])
        raise ReplayDone
        yield  # makes this a generator, like the official InfiniteDataloader

    train.InfiniteDataloader = recording_loader
    saved_argv, sys.argv = sys.argv, ["train.py", *train_argv]  # train.get_args() parses sys.argv
    try:
        args = train.get_args()
        train.main(args)
    except ReplayDone:
        pass
    else:
        raise RuntimeError("train.main finished without asking for a batch: nothing was replayed")
    finally:
        sys.argv = saved_argv
    prefix = f"{args.data_path}/"
    if not all(p.startswith(prefix) for p in served):
        raise RuntimeError(f"served paths do not start with the data path {prefix!r}")
    return [p[len(prefix):] for p in served]


def write_list(names: list[str], out: Path) -> str:
    """Write one name per line; return the file's SHA-256 (recorded in the registry and RUNS.csv)."""
    text = "\n".join(names) + "\n"
    out.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def main() -> None:
    if len(sys.argv) < 5 or sys.argv[4] != "--":
        raise SystemExit(__doc__)
    tree, out, n_batches = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    names = replay(tree, n_batches, sys.argv[5:])
    print(f"{len(names)} samples ({len(set(names))} distinct) -> {out}  sha256 {write_list(names, out)}")


if __name__ == "__main__":
    main()
