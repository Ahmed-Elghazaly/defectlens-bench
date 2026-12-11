"""Run one upstream Evaluator (patched or not) over saved fake results; print per-class metrics as JSON.

Why a separate process: the patched and unpatched trees both define top-level packages named `tools` and
`metrics`, so each must be imported in its own interpreter (run with cwd = that upstream tree).
Usage: python eval_metrics.py <upstream_dir> <results.pt> <metric> [<metric> ...]
"""

import json
import sys

import torch

sys.path.insert(0, sys.argv[1])
from tools.effecient_metric import Evaluator

results = torch.load(sys.argv[2], weights_only=False)
evaluator = Evaluator("cpu", metrics=sys.argv[3:])
out = {}
for cls in results["order"]:
    out[cls] = evaluator.run(results, cls)
# stored state left behind after all classes: number of tensors kept by the accumulating metrics
out["_state_tensors"] = sum(len(getattr(m, s)) for m in (evaluator.auroc, evaluator.aupr, evaluator.aupro)
                            for s in ("preds", "target"))
print(json.dumps(out))
