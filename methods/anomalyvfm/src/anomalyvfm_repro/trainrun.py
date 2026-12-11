"""Run the patched train.py's main() in this process and record wall time, peak GPU memory and out-of-memory.

Why: G3 must measure how much memory batch 8 at 768² needs on a T4, with and without gradient checkpointing,
before any long run is planned (PLAN G3, DECISIONS S4 memory order). Running main() in-process (not a subprocess)
lets us read torch.cuda's peak counter after it; an OOM is recorded as a result instead of a crash, so the
notebook can try the next setting. In a split run (patch 0009, anomalyvfm_repro.splitrun) every rank runs this
module with its own out.json; a rank that did not finish exits 3 so that the launcher stops the others.
Usage (venv, cwd = tree): python -m anomalyvfm_repro.trainrun <tree> <out.json> -- <train.py args>
"""

import json
import os
import sys
import time
from pathlib import Path

import torch


def run(tree: Path, train_argv: list[str], model_factory=None) -> dict:
    sys.path.insert(0, str(tree))
    import train

    if model_factory is not None:  # tests only
        train.FeatureExtractor = model_factory
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    saved, sys.argv = sys.argv, ["train.py", *train_argv]
    t0 = time.perf_counter()
    result = {"argv": train_argv}
    try:
        train.main(train.get_args())
        result["status"] = "ok"
    except torch.cuda.OutOfMemoryError as e:
        result["status"], result["error"] = "oom", str(e)[:500]
    finally:
        sys.argv = saved
    result["seconds"] = round(time.perf_counter() - t0, 1)
    if torch.cuda.is_available():
        result["peak_mem_bytes"] = torch.cuda.max_memory_allocated()
        result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        result["gpu"] = torch.cuda.get_device_name()
    return result


def main() -> None:
    tree, out, sep, *train_argv = sys.argv[1:]
    if sep != "--":
        raise SystemExit(__doc__)
    result = run(Path(tree), train_argv)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "argv"}))
    if result["status"] != "ok" and "WORLD_SIZE" in os.environ:
        sys.exit(3)  # a rank of a split run (patch 0009): fail, so splitrun stops the ranks waiting for this one


if __name__ == "__main__":
    main()
