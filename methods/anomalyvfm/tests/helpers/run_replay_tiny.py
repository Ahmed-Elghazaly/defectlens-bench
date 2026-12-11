"""Run anomalyvfm_repro.replay with the tiny stand-in backbone (tests only).
Usage: python run_replay_tiny.py <tree> <out.txt> <n_batches> -- <train.py args>
"""

import sys
from pathlib import Path

from anomalyvfm_repro.replay import replay, write_list
from tiny_backbone import TinyFeatureExtractor

if __name__ == "__main__":  # DataLoader workers re-import this file (spawn on macOS): they must not replay
    tree, out, n, sep, *train_argv = sys.argv[1:]
    assert sep == "--"
    names = replay(Path(tree), int(n), train_argv, model_factory=TinyFeatureExtractor)
    print(write_list(names, Path(out)))
