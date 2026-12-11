"""Run an AnomalyVFM train.py (official or patched) on CPU with a tiny stand-in backbone.

Why: patch 0005 must leave the official computation unchanged and its resume must equal an uninterrupted run;
that can only be shown by running the real training loop. The stand-in is tiny_backbone.py. Patch 0009's tests start
it once per rank through anomalyvfm_repro.splitrun; two test-only switches make a rank fail or a forward draw from
the CPU random generator.
Usage: python run_train_cpu.py <tree> <train.py args...>
"""

import sys

tree = sys.argv[1]
sys.path.insert(0, tree)

import torch  # noqa: E402

# no GPU here: .cuda() becomes a no-op (it draws no random numbers, so the RNG sequence is unchanged)
torch.nn.Module.cuda = lambda self, *a, **k: self
torch.Tensor.cuda = lambda self, *a, **k: self

import train  # noqa: E402
from tiny_backbone import TinyFeatureExtractor  # noqa: E402


if __name__ == "__main__":  # DataLoader workers re-import this file (spawn on macOS): they must not train
    import os

    if os.environ.get("REPRO_TEST_FAIL_RANK") == os.environ.get("RANK", "-"):  # patch 0009 test: one rank dies
        raise SystemExit(f"test: rank {os.environ['RANK']} fails on purpose")
    if os.environ.get("REPRO_TEST_CPU_RNG_IN_FORWARD"):  # patch 0009 test: a forward that draws CPU randoms
        from tiny_backbone import TinyBackbone

        plain = TinyBackbone.forward
        TinyBackbone.forward = lambda self, x: (torch.rand(1), plain(self, x))[1]
    train.FeatureExtractor = TinyFeatureExtractor
    sys.argv = ["train.py", *sys.argv[2:]]
    train.main(train.get_args())
