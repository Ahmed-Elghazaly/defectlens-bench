"""weights_check.reconcile with a tiny backbone whose PEFT step wraps (renames) a layer, like DINOv2's proj.
Usage: python run_reconcile_tiny.py <tree> <pkl> <out.pkl> <result.json>   (seed 0: known pretrained values)
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

from anomalyvfm_repro.weights_check import reconcile
from tiny_backbone import TinyBackbone


class Wrapped(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer, self.scale = layer, nn.Parameter(torch.ones(1))


class WrapBackbone(TinyBackbone):
    def __init__(self, height):
        super().__init__(height)
        self.proj = nn.Linear(4, 4)

    def add_peft(self, r=64, peft_type="lora"):
        self.proj = Wrapped(self.proj)  # proj.weight -> proj.layer.weight (as the 2026-04-20 PEFT wrappers do)


class WrapFeatureExtractor:
    def __init__(self, model_name, height=768, use_local=False):
        self.model = WrapBackbone(height)


if __name__ == "__main__":
    tree, pkl, out, result = sys.argv[1:]
    torch.manual_seed(0)
    try:
        r = reconcile(Path(tree), Path(pkl), Path(out), "radio", 32, model_factory=WrapFeatureExtractor)
    except (RuntimeError, ValueError) as e:
        r = {"error": str(e)}
    Path(result).write_text(json.dumps(r))
