"""Run an AnomalyVFM test.py (official or patched) end to end on CPU with the tiny stand-in backbone.

Why: patches 0006/0007 must not move a number; the only proof is running the real evaluation (data loading, fp16
autocast request, mean filter, ADEval accumulator, sklearn metrics, CSV logging) both ways and comparing files.
CPU shims, identical for both trees: .cuda() is a no-op, ADEval's two explicit device='cuda' allocations
(adeval/cuda_mem_effic.py lines 45 and 160 in ADEval 1.1.0) are created on the CPU instead, and its histc gets
a dtype-matched input (below). The numbers are therefore CPU numbers: valid only for comparing the two trees.
Usage: python run_test_cpu.py <tree> <test.py args...>   (cwd = the folder whose ./data/ holds the test sets)
"""

import sys
import types

tree = sys.argv[1]
sys.path.insert(0, tree)

import torch  # noqa: E402

torch.nn.Module.cuda = lambda self, *a, **k: self
torch.Tensor.cuda = lambda self, *a, **k: self

import adeval.cuda_mem_effic as cme  # noqa: E402


def _on_cpu(fn):
    return lambda *a, **k: fn(*a, **{**k, "device": "cpu"} if k.get("device") == "cuda" else k)


class _CpuTorch(types.ModuleType):
    """The torch module as ADEval sees it, except that zeros/tensor never allocate on CUDA."""

    def __getattr__(self, name):
        return getattr(torch, name)


cpu_torch = _CpuTorch("torch")
cpu_torch.zeros = _on_cpu(torch.zeros)
cpu_torch.tensor = _on_cpu(torch.tensor)
# CPU histc refuses a float input with the float64 `out` ADEval passes (CUDA accepts it): cast the input exactly.
# Bin edges may then round differently from the GPU, so CPU values are only compared CPU-to-CPU (both trees alike).
cpu_torch.histc = lambda input, *a, out=None, **k: torch.histc(
    input.to(out.dtype) if out is not None else input, *a, out=out, **k)
cme.torch = cpu_torch

import test as anomalyvfm_test  # noqa: E402  # the tree's test.py (sys.path[0]), not the stdlib package
from tiny_backbone import TinyFeatureExtractor  # noqa: E402

if __name__ == "__main__":  # DataLoader workers re-import this file (spawn on macOS): they must not evaluate
    anomalyvfm_test.FeatureExtractor = TinyFeatureExtractor
    sys.argv = ["test.py", *sys.argv[2:]]
    anomalyvfm_test.main(anomalyvfm_test.get_args())
