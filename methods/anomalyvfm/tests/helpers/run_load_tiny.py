"""weights_check.load_with_test_py with the tiny stand-in backbone (tests only).
Usage: python run_load_tiny.py <tree> <checkpoint> <out.json> [test.py args...]
"""

import json
import sys
from pathlib import Path

from anomalyvfm_repro.weights_check import load_with_test_py
from tiny_backbone import TinyFeatureExtractor

if __name__ == "__main__":
    tree, ckpt, out, *argv = sys.argv[1:]
    result = load_with_test_py(Path(tree), Path(ckpt), argv, model_factory=TinyFeatureExtractor)
    Path(out).write_text(json.dumps(result))
