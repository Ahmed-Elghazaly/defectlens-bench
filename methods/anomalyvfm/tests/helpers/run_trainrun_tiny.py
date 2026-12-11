"""anomalyvfm_repro.trainrun with the tiny stand-in backbone (tests only); 'oom' as 3rd arg simulates an OOM.
Usage: python run_trainrun_tiny.py <tree> <out.json> <ok|oom> <train.py args...>
"""

import json
import sys
from pathlib import Path

import torch

torch.nn.Module.cuda = lambda self, *a, **k: self  # no GPU on the Mac (draws no random numbers)
torch.Tensor.cuda = lambda self, *a, **k: self

from anomalyvfm_repro.trainrun import run  # noqa: E402
from tiny_backbone import TinyBackbone, TinyFeatureExtractor  # noqa: E402


class OOMBackbone(TinyBackbone):
    def forward(self, x):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")


class OOMFeatureExtractor:
    def __init__(self, model_name, height=768, use_local=False):
        self.model = OOMBackbone(height)


if __name__ == "__main__":  # DataLoader workers re-import this file (spawn on macOS): they must not train
    tree, out, mode, *argv = sys.argv[1:]
    factory = TinyFeatureExtractor if mode == "ok" else OOMFeatureExtractor
    Path(out).write_text(json.dumps(run(Path(tree), argv, model_factory=factory)))
