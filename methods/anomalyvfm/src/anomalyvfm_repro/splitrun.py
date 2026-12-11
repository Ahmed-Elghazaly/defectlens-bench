"""Start one training run as W processes (ranks) for train.py --split-accumulation (patch 0009), one GPU each.

Why: inside each rank the run must be a plain one-GPU run on cuda:0 (same device code, one-GPU checkpoints), so
every rank gets CUDA_VISIBLE_DEVICES=<its GPU>; torchrun cannot set that per rank. If a rank fails, the others
are stopped at once: otherwise they would wait in a collective until gloo's timeout.
Usage: python -m anomalyvfm_repro.splitrun --world 2 [--gpus 0,1] --log-dir DIR -- <command; {rank} is replaced>
"""

import argparse
import os
import socket
import subprocess
import sys
import time
from pathlib import Path


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def rank_env(base: dict, rank: int, world: int, port: int, gpu: str | None) -> dict:
    env = dict(base, RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK="0", MASTER_ADDR="127.0.0.1",
               MASTER_PORT=str(port))
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    return env


def launch(cmd: list[str], world: int, log_dir: Path, gpus: list[str] | None = None, env: dict | None = None,
           cwd: Path | None = None, poll_s: float = 1.0, deadline: float | None = None) -> list[int]:
    """Run `cmd` once per rank (`{rank}` in an argument becomes the rank); return the exit codes in rank order.
    The first non-zero exit, or passing `deadline` (a time.time() value), stops the ranks still running (their
    code is then the signal's, e.g. -15)."""
    if gpus is not None and len(gpus) != world:
        raise ValueError(f"{world} ranks need {world} GPUs, got {gpus}")
    log_dir.mkdir(parents=True, exist_ok=True)
    port, base = free_port(), dict(os.environ if env is None else env)
    procs, logs = [], []
    for r in range(world):
        log = open(log_dir / f"rank{r}.log", "w")
        logs.append(log)
        procs.append(subprocess.Popen([a.replace("{rank}", str(r)) for a in cmd], stdout=log, stderr=subprocess.STDOUT,
                                      env=rank_env(base, r, world, port, gpus[r] if gpus else None), cwd=cwd))
    try:
        while True:
            states = [p.poll() for p in procs]  # poll every rank (any() would stop at the first running one)
            if None not in states:
                break
            if any(s not in (None, 0) for s in states) or (deadline is not None and time.time() >= deadline):
                for p in procs:
                    if p.poll() is None:
                        p.terminate()
                for p in procs:
                    try:
                        p.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()
                break
            time.sleep(poll_s)
    finally:
        for log in logs:
            log.close()
    return [p.returncode for p in procs]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=int, required=True)
    parser.add_argument("--gpus", default=None, help="comma-separated GPU ids, one per rank")
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    codes = launch(cmd, args.world, args.log_dir, args.gpus.split(",") if args.gpus else None)
    print({"exit_codes": codes})
    sys.exit(0 if all(c == 0 for c in codes) else 1)


if __name__ == "__main__":
    main()
