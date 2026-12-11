"""Run the official test.py / train.py with explicit, correct arguments and record everything about each run.

Why: the official shell scripts test MVTec->VisA twice and save the MVTec training run to a "-debug" folder
(KNOWLEDGE §2.4 items 1-2). This runner builds each command from protocol.py, refuses anything that could mix
up results (a checkpoint from the wrong training set, an output folder that already exists, unverified CLIP
weights, unpatched code without saying so), and writes per run: the exact command, console output, wall time,
exit code and the environment (python/torch/CUDA/driver/GPU, packages, lock hash, repo and upstream commits).

Usage (inside the locked venv; the upstream copy comes from `python -m adaptclip_repro.upstream prepare`):
  python -m adaptclip_repro.runner eval --direction mvtec2visa --upstream U --data-root D \
      --checkpoint C/12_4_128_train_on_mvtec_3adapters_batch8/epoch_15.pth --clip-weights W --out O [--dry-run]
  python -m adaptclip_repro.runner train --dataset mvtec --upstream U --data-root D --clip-weights W --out O
"""

import argparse
import datetime as dt
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import protocol
from .results import official_csv
from .upstream import PATCH_RECORD, REPO_ROOT, sha256_file

CLIP_FILENAME = "ViT-L-14-336px.pt"
# The OpenAI URL's folder name is the file's SHA-256 (KNOWLEDGE §2.6); upstream model_load.py checks the same.
CLIP_SHA256 = "3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02"
LOCK_FILE = REPO_ROOT / "env" / "requirements.lock.txt"


def repo_commit() -> dict:
    """Our repo's commit and whether the tree is clean; on Kaggle (no .git) read the shipped REPO_COMMIT file."""
    try:
        sha = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], check=True,
                             capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], check=True,
                               capture_output=True, text=True).stdout.strip() != ""
        return {"repo_commit": sha, "repo_dirty": dirty}
    except (subprocess.CalledProcessError, FileNotFoundError):
        marker = REPO_ROOT / "REPO_COMMIT"  # written by the D4 code-bundle step from a clean commit
        if not marker.is_file():
            raise RuntimeError("cannot tell which commit of our repo is running: no git and no REPO_COMMIT file")
        return {"repo_commit": marker.read_text().strip(), "repo_dirty": False}


def patch_record(upstream: Path) -> list[str]:
    """Patches the prepared upstream copy carries; refuses a folder that was not made by upstream.prepare."""
    record = upstream / PATCH_RECORD
    if not record.is_file():
        raise RuntimeError(f"{upstream} has no {PATCH_RECORD}: build it with `python -m adaptclip_repro.upstream "
                           "prepare` so the run records exactly which code ran")
    return [line for line in record.read_text().splitlines() if line]


def gpu_info() -> dict:
    """GPU names, driver and torch build facts; torch is imported here only (the dry-run tests avoid CUDA)."""
    import torch  # heavy import, only when a record is made

    info = {"torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        info["arch_list"] = torch.cuda.get_arch_list()
    smi = shutil.which("nvidia-smi")
    if smi:
        info["nvidia_smi"] = subprocess.run(
            [smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            check=False, capture_output=True, text=True).stdout.strip()  # a record, not a gate
    return info


def environment_record(upstream: Path) -> dict:
    """Everything AGENTS.md §5 asks each run to record, except per-run times (added by run_one)."""
    return {
        **repo_commit(),
        "upstream_commit": protocol.UPSTREAM_SHA,
        "patches": patch_record(upstream),
        "env_lock_sha256": sha256_file(LOCK_FILE),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()),
        **gpu_info(),
    }


def install_clip_weights(weights: Path, cache_dir: Path | None = None) -> Path:
    """Verify the CLIP file's SHA-256 and link it where upstream looks, so upstream never downloads by itself."""
    cache_dir = cache_dir or Path.home() / ".cache" / "clip"  # upstream's default download_root
    if not weights.is_file():
        raise FileNotFoundError(f"CLIP weights {weights} not found (attach the private weights dataset, D3)")
    digest = sha256_file(weights)
    if digest != CLIP_SHA256:
        raise ValueError(f"{weights} has SHA-256 {digest}, expected {CLIP_SHA256}")
    target = cache_dir / CLIP_FILENAME
    cache_dir.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or target.exists():
        if sha256_file(target) != CLIP_SHA256:
            raise ValueError(f"{target} exists with the wrong content; remove it by hand and rerun")
        return target
    target.symlink_to(weights.resolve())
    return target


def check_checkpoint(checkpoint: Path, train_dataset: str) -> None:
    """The checkpoint must sit in the folder named for its training set (prevents the scripts' swap bug)."""
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint {checkpoint} not found")
    expected = protocol.checkpoint_dirname(train_dataset)
    if checkpoint.parent.name != expected:
        raise ValueError(f"checkpoint folder is {checkpoint.parent.name!r}; a model trained on {train_dataset} "
                         f"must be in {expected!r}")


def eval_command(python: str, direction: protocol.Direction, data_root: Path, checkpoint: Path,
                 save_dir: Path, shots: int, seed: int, metrics: list[str] | None = None) -> list[str]:
    """test.py call of scripts/test_adaptclip.sh for one (shots, seed), with the train/test pair made explicit.

    metrics=None keeps test.py's default list (as the official script); otherwise --eval_metrics is passed.
    """
    extra = ["--eval_metrics", *metrics] if metrics else []
    return [python, "test.py", "--dataset", direction.test, "--test_data_path", str(data_root / direction.test),
            "--seed", str(seed), "--k_shots", str(shots), "--checkpoint_path", str(checkpoint),
            "--save_path", str(save_dir), "--features_list", *map(str, protocol.FEATURES_LIST),
            "--image_size", str(protocol.IMAGE_SIZE), "--batch_size", str(protocol.BATCH_SIZE),
            "--n_ctx", str(protocol.N_CTX), "--vl_reduction", str(protocol.VL_REDUCTION),
            "--pq_mid_dim", str(protocol.PQ_MID_DIM), *protocol.ADAPTER_FLAGS, *extra]


def train_command(python: str, dataset: str, data_root: Path, save_dir: Path, epochs: int,
                  resume_epoch: int, feature_cache: Path | None = None, seed: int = 10) -> list[str]:
    """train.py call of scripts/train_adaptclip.sh (both datasets saved to the non-debug folder name).

    feature_cache: a folder written by adaptclip_repro.feature_cache build (patch 0005, Phase 6 A1).
    seed: train.py's --seed; the official script leaves it at its default, 10 (other values: Phase 6 B3 only).
    """
    cmd = [python, "train.py", "--dataset", dataset, "--train_data_path", str(data_root / dataset),
           "--save_path", str(save_dir), "--features_list", *map(str, protocol.FEATURES_LIST),
           "--image_size", str(protocol.IMAGE_SIZE), "--batch_size", str(protocol.BATCH_SIZE),
           "--print_freq", "1", "--epoch", str(epochs), "--save_freq", "1",
           "--n_ctx", str(protocol.N_CTX), "--vl_reduction", str(protocol.VL_REDUCTION),
           "--pq_mid_dim", str(protocol.PQ_MID_DIM), *protocol.ADAPTER_FLAGS]
    if resume_epoch:
        cmd += ["--resume_epoch", str(resume_epoch)]  # patch 0004
    if feature_cache is not None:
        cmd += ["--feature_cache", str(feature_cache)]  # patch 0005
    if seed != 10:
        cmd += ["--seed", str(seed)]  # only when it differs, so the official command stays the official one
    return cmd


def run_one(cmd: list[str], cwd: Path, record_dir: Path, gpu: str | None, log_name: str = "console.log") -> dict:
    """Run one command, stream its output to a log file, and return start/end/wall time and exit code."""
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu  # one job per T4 when both directions run in parallel
    # our package must be importable from the upstream folder (multi_eval runs with cwd = upstream copy)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT / "src"), env.get("PYTHONPATH")]))
    # less fragmentation (run gpu1-v2 had 3.4 GB reserved but unused at its OOM); allocator only, values unchanged
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    start = dt.datetime.now(dt.UTC)
    t0 = time.perf_counter()
    with open(record_dir / log_name, "w") as log:
        returncode = subprocess.run(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    check=False).returncode  # exit code is recorded, then checked
    return {"cmd": cmd, "cwd": str(cwd), "gpu": gpu, "pytorch_cuda_alloc_conf": env["PYTORCH_CUDA_ALLOC_CONF"],
            "start_utc": start.isoformat(),
            "wall_seconds": time.perf_counter() - t0, "returncode": returncode}


def single_pass_command(python: str, direction: protocol.Direction, upstream: Path, data_root: Path,
                        checkpoint: Path, save_root: Path, pairs: list[tuple[int, int]],
                        metrics: list[str] | None = None, official: bool = True,
                        map_runs: list[tuple[int, int]] = ()) -> list[str]:
    """multi_eval call evaluating all (shots, seed) pairs of a direction with one CLIP pass (unit S7).
    Phase 7: official=False skips the official Evaluator; map_runs' maps go to <save_root>/maps/."""
    extra = ["--eval-metrics", *metrics] if metrics else []
    extra += [] if official else ["--no-official"]
    extra += ["--map-runs", *[f"{k}:{s}" for k, s in map_runs], "--map-root", str(save_root / "maps")] if map_runs else []
    return [python, "-m", "adaptclip_repro.multi_eval", "--upstream", str(upstream), "--dataset", direction.test,
            "--data-path", str(data_root / direction.test), "--checkpoint", str(checkpoint),
            "--runs", *[f"{k}:{s}" for k, s in pairs], "--save-root", str(save_root), *extra]


def finish_eval_dir(upstream: Path, save_dir: Path, dataset: str, shots: int, seed: int,
                    official: bool = True, full: bool = False) -> None:
    """Check a setting's outputs exist, then write the authors' CSV (named as compute_fs_mean_std.py expects).
    full: the single-pass engine always writes the shared-metrics CSV (multi_eval --full is on by default)."""
    missing = [p.name for p in expected_eval_outputs(save_dir, dataset, shots, seed, official, full)
               if not p.is_file()]
    if missing:
        raise RuntimeError(f"evaluation exited 0 but these outputs are missing in {save_dir}: {missing}")
    if not official:
        return
    stem = protocol.log_stem(dataset, seed, shots)
    official_csv(upstream, save_dir / f"{stem}_log.txt", save_dir / f"{dataset}_{seed}seed_{shots}shot.csv")


def expected_eval_outputs(save_dir: Path, dataset: str, shots: int, seed: int, official: bool = True,
                          full: bool = False) -> list[Path]:
    """Files a successful (patched) test.py run leaves behind; the prompt list only exists for few-shot runs.
    official=False (Phase 7 new datasets): no log table, no metrics_full.csv, but the shared-metrics CSV."""
    stem = protocol.log_stem(dataset, seed, shots)
    files = [f"{stem}_image_scores.csv", f"{stem}_run_info.json"]
    files += [f"{stem}_log.txt", f"{stem}_metrics_full.csv"] if official else []
    files += [f"{stem}_fullmetrics.csv"] if full or not official else []
    if shots > 0:
        files.append(f"{stem}_prompts.txt")
    return [save_dir / f for f in files]


def map_pairs(values: list[str]) -> list[tuple[int, int]]:
    """'0:10' -> (0, 10) for --map-runs."""
    return [tuple(int(x) for x in v.split(":")) for v in values]


def plan_eval(shots: list[int], seeds: list[int] | None) -> list[tuple[int, int]]:
    """(shots, seed) pairs; default seeds are the official ones for each shot count."""
    pairs = []
    for k in shots:
        if k not in protocol.SHOT_SEEDS:
            raise ValueError(f"shots {k} not in the official set {sorted(protocol.SHOT_SEEDS)}")
        pairs += [(k, s) for s in (seeds or protocol.SHOT_SEEDS[k])]
    return pairs


def cmd_eval(args: argparse.Namespace) -> None:
    """Evaluate one direction for every requested (shots, seed), each in its own fresh output folder."""
    direction = protocol.DIRECTIONS[args.direction]
    check_checkpoint(args.checkpoint, direction.train)
    if not (args.data_root / direction.test / "meta.json").is_file():
        raise FileNotFoundError(f"{args.data_root / direction.test / 'meta.json'} missing (D1/D2 write it)")
    pairs = plan_eval(args.shots, args.seeds)
    run_dirs = [args.out / direction.name / f"{k}shot_seed{s}" for k, s in pairs]
    clashes = [d for d in run_dirs if d.exists()]
    if clashes:  # upstream appends to log/prompt files, so a reused folder would mix two runs
        raise FileExistsError(f"output folders already exist: {clashes}")
    official = sorted(args.shots) == sorted(protocol.SHOT_SEEDS) and args.seeds is None
    single = args.engine == "single-pass"
    save_root = args.out / direction.name
    if args.dry_run:
        if single:
            print(" ".join(single_pass_command(sys.executable, direction, args.upstream, args.data_root,
                                               args.checkpoint, save_root, pairs, args.metrics, args.official,
                                               map_pairs(args.map_runs))))
        for (k, s), d in zip(pairs, run_dirs):
            if not single:
                print(" ".join(eval_command(sys.executable, direction, args.data_root, args.checkpoint, d, k, s,
                                              args.metrics)))
        return
    patch_record(args.upstream)  # fail before any GPU time if the upstream copy is not a prepared one
    env_rec = environment_record(args.upstream)
    if env_rec["repo_dirty"]:
        raise RuntimeError("our repo has uncommitted changes; commit first so the run is traceable")
    install_clip_weights(args.clip_weights)
    if not single and (not args.official or args.map_runs):
        raise ValueError("--no-official and --map-runs need --engine single-pass")
    common = dict(direction=direction.name, engine=args.engine, official_metrics=args.official,
                  map_runs=args.map_runs, metrics=args.metrics or "test.py default", checkpoint=str(args.checkpoint),
                  checkpoint_sha256=sha256_file(args.checkpoint), official_protocol=official,
                  data_root=str(args.data_root), environment=env_rec)
    if single:
        save_root.mkdir(parents=True, exist_ok=True)
        cmd = single_pass_command(sys.executable, direction, args.upstream, args.data_root, args.checkpoint,
                                  save_root, pairs, args.metrics, args.official, map_pairs(args.map_runs))
        rec = run_one(cmd, args.upstream, save_root, args.gpu, log_name="single_pass_console.log")
        rec.update(pairs=pairs, **common)
        (save_root / "single_pass_run.json").write_text(json.dumps(rec, indent=2))
        if rec["returncode"] != 0:
            raise RuntimeError(f"multi_eval failed (exit {rec['returncode']}); see {save_root}/single_pass_console.log")
        for (k, s), save_dir in zip(pairs, run_dirs):
            finish_eval_dir(args.upstream, save_dir, direction.test, k, s, args.official, full=True)
        print(f"done {direction.name}: {len(pairs)} settings in {rec['wall_seconds'] / 60:.1f} min (single pass)")
        return
    for (k, s), save_dir in zip(pairs, run_dirs):
        save_dir.mkdir(parents=True)
        cmd = eval_command(sys.executable, direction, args.data_root, args.checkpoint, save_dir, k, s, args.metrics)
        rec = run_one(cmd, args.upstream, save_dir, args.gpu)
        rec.update(shots=k, seed=s, **common)
        (save_dir / "run.json").write_text(json.dumps(rec, indent=2))
        if rec["returncode"] != 0:
            raise RuntimeError(f"test.py failed (exit {rec['returncode']}); see {save_dir / 'console.log'}")
        finish_eval_dir(args.upstream, save_dir, direction.test, k, s)
        print(f"done {direction.name} {k}-shot seed {s} in {rec['wall_seconds'] / 60:.1f} min")


def cmd_train(args: argparse.Namespace) -> None:
    """Train adapters on one dataset's test split (official recipe), or resume after a saved epoch."""
    if not (args.data_root / args.dataset / "meta.json").is_file():
        raise FileNotFoundError(f"{args.data_root / args.dataset / 'meta.json'} missing (D1/D2 write it)")
    save_dir = args.out / protocol.checkpoint_dirname(args.dataset)
    if args.resume_epoch == 0 and save_dir.exists():
        raise FileExistsError(f"{save_dir} exists; pass --resume-epoch N to continue it, or use a new --out")
    if args.resume_epoch and not (save_dir / f"state_{args.resume_epoch}.pth").is_file():
        raise FileNotFoundError(f"{save_dir / f'state_{args.resume_epoch}.pth'} missing; cannot resume exactly")
    if args.feature_cache and not (args.feature_cache / "info.json").is_file():
        raise FileNotFoundError(f"{args.feature_cache / 'info.json'} missing; build it with adaptclip_repro.feature_cache")
    cmd = train_command(sys.executable, args.dataset, args.data_root, save_dir, args.epochs, args.resume_epoch,
                        args.feature_cache, args.seed)
    if args.dry_run:
        print(" ".join(cmd))
        return
    patch_record(args.upstream)
    env_rec = environment_record(args.upstream)
    if env_rec["repo_dirty"]:
        raise RuntimeError("our repo has uncommitted changes; commit first so the run is traceable")
    install_clip_weights(args.clip_weights)
    save_dir.mkdir(parents=True, exist_ok=bool(args.resume_epoch))
    record_dir = save_dir / f"run_from_epoch{args.resume_epoch}"  # one record per (re)start
    record_dir.mkdir()
    rec = run_one(cmd, args.upstream, record_dir, args.gpu)
    rec.update(dataset=args.dataset, epochs=args.epochs, resume_epoch=args.resume_epoch,
               feature_cache=str(args.feature_cache) if args.feature_cache else None, seed=args.seed,
               official_protocol=args.epochs == protocol.EPOCHS, data_root=str(args.data_root),
               environment=env_rec)
    (record_dir / "run.json").write_text(json.dumps(rec, indent=2))
    if rec["returncode"] != 0:
        raise RuntimeError(f"train.py failed (exit {rec['returncode']}); see {record_dir / 'console.log'}")


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface (kept separate so tests can parse arguments without running anything)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--upstream", type=Path, required=True, help="prepared (patched) upstream copy")
    common.add_argument("--data-root", type=Path, required=True, help="folder holding mvtec/ and visa/")
    common.add_argument("--clip-weights", type=Path, help="ViT-L-14-336px.pt (required unless --dry-run)")
    common.add_argument("--out", type=Path, required=True)
    common.add_argument("--gpu", help="value for CUDA_VISIBLE_DEVICES, e.g. 0 or 1")
    common.add_argument("--dry-run", action="store_true", help="print the commands only")
    e = sub.add_parser("eval", parents=[common])
    e.add_argument("--direction", choices=sorted(protocol.DIRECTIONS), required=True)
    e.add_argument("--checkpoint", type=Path, required=True)
    e.add_argument("--shots", type=int, nargs="+", default=sorted(protocol.SHOT_SEEDS))
    e.add_argument("--seeds", type=int, nargs="+", help="override the official seeds (rehearsals only)")
    e.add_argument("--engine", choices=["single-pass", "official"], default="single-pass",
                   help="single-pass: one CLIP pass for all settings (S7); official: one test.py run per setting")
    e.add_argument("--metrics", nargs="+", help="metric list (default: test.py's seven, incl. the slow P-AUPRO)")
    e.add_argument("--official", action=argparse.BooleanOptionalAction, default=True,
                   help="run the official Evaluator too (off for Phase 7's new datasets); single-pass only")
    e.add_argument("--map-runs", nargs="*", default=[], help="shots:seed settings whose 256x256 maps are saved")
    t = sub.add_parser("train", parents=[common])
    t.add_argument("--dataset", choices=protocol.DATASETS, required=True)
    t.add_argument("--epochs", type=int, default=protocol.EPOCHS, help="fewer only for rehearsals")
    t.add_argument("--resume-epoch", type=int, default=0)
    t.add_argument("--feature-cache", type=Path, help="cached encoder outputs (Phase 6 A1, patch 0005)")
    t.add_argument("--seed", type=int, default=10, help="train.py --seed (official: 10; others for Phase 6 B3)")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point: parse, check the weights argument, dispatch."""
    args = build_parser().parse_args(argv)
    if not args.dry_run and args.clip_weights is None:
        raise SystemExit("--clip-weights is required for a real run")
    {"eval": cmd_eval, "train": cmd_train}[args.cmd](args)


if __name__ == "__main__":
    main()
