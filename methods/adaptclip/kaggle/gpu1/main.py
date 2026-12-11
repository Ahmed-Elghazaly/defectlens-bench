"""AdaptCLIP-Repro GPU notebook 1 (Kaggle, T4 x2): G1 environment, G2 rehearsal gate, G3 training rehearsal,
then A2 = the authors' checkpoints on both directions, all 10 (shots, seed) settings, one direction per T4.

Every step checks itself; the first failed check ends the work. The verdict is always written to
/kaggle/working/STATUS.json ({"ok": ..., "phase": ..., "error": ...}) and the script then exits normally, so
Kaggle keeps every log for diagnosis: read STATUS.json, never Kaggle's "complete" label.
Gate (G2), on 1 class x 8 images per direction, before any full run:
  (a) single-pass engine == official test.py (patched), every setting, byte for byte (7 metrics);
  (b) evaluator with patch 0001 == without it (settings 0:10 and 1:10).
  (b) failing stops everything. (a) failing makes A2 use the official engine (correct by definition, ~10x the
  CLIP compute), recorded in STATUS.json.
A2 computes the paper's six metrics (P-AUPRO skipped: not in the paper, very slow; DECISIONS 2026-11-22).
"""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

T0 = time.time()
OUT = Path("/kaggle/working")
R = Path("/tmp/r")
UV_VERSION = "0.13.8"
GATE_CLASS = {"visa": "candle", "mvtec": "bottle"}  # first class of each official list
GATE_IMAGES = (4, 4)  # normal, anomalous test images per gate class
GPU_OF = {"mvtec2visa": "0", "visa2mvtec": "1"}
PAPER_METRICS = ["I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max"]
status = {"ok": False, "phase": "start", "phases": {}, "notes": []}


def save_status() -> None:
    status["elapsed_s"] = round(time.time() - T0)
    (OUT / "STATUS.json").write_text(json.dumps(status, indent=1))


def phase(name: str) -> None:
    status["phase"] = name
    status["phases"][name] = {"start_s": round(time.time() - T0)}
    save_status()
    print(f"\n===== [{time.time() - T0:7.0f} s] {name} =====", flush=True)


def run(cmd: list[str], log: Path, env: dict | None = None) -> None:
    """Run a command with output to `log` (also kept in the output); raise with the log tail if it fails."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, check=False).returncode
    if code != 0:
        tail = "".join(log.read_text().splitlines(keepends=True)[-40:])
        raise RuntimeError(f"command failed (exit {code}): {' '.join(map(str, cmd))}\n--- {log} (tail) ---\n{tail}")


def parallel(jobs: dict[str, list[tuple[list[str], Path]]], env: dict) -> None:
    """Run each GPU's command list in its own thread (one job per T4); raise if any command failed."""
    errors = {}

    def worker(gpu: str, cmds: list) -> None:
        try:
            for cmd, log in cmds:
                run(cmd, log, dict(env, CUDA_VISIBLE_DEVICES=gpu))
        except Exception as e:  # noqa: BLE001  (collected and re-raised below)
            errors[gpu] = str(e)

    threads = [threading.Thread(target=worker, args=(g, c)) for g, c in jobs.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError("parallel jobs failed: " + json.dumps(errors, indent=1))


try:
    OUT.mkdir(exist_ok=True)
    R.mkdir(parents=True, exist_ok=False)
    # ---- inputs: code bundle and data -------------------------------------------------------------------
    phase("inputs")
    found = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json")
             if "adaptclip-repro-code-bundle" in p.read_text()]
    sys.path.insert(0, str(found[0] / "repo" / "src"))
    from adaptclip_repro import bundle, data, protocol  # noqa: E402

    B = bundle.materialize(bundle.find_bundle(Path("/kaggle/input")), R / "bundle")
    code = bundle.verify(B, materialized=True)
    status["repo_commit"] = code["repo_commit"]
    # the bundle's repo copy also holds a recorded manifest (outputs/D1-data-v1): look outside the bundle
    data_manifest = data.find_data_manifest(Path("/kaggle/input"), bundle.find_bundle(Path("/kaggle/input")))
    D = data_manifest.parent
    dm = json.loads(data_manifest.read_text())
    files = {"visa": D / "visa" / "VisA_20220922.tar", "visa_split": D / "visa" / "split_csv" / "1cls.csv",
             "mvtec": D / "mvtec" / "mvtec_anomaly_detection.tar.xz", "clip": D / "clip" / "ViT-L-14-336px.pt",
             "visa_meta": D / "visa" / "meta.json", "mvtec_meta": D / "mvtec" / "meta.json"}
    for key, path in files.items():
        if data.sha256_of(path) != dm["files"][key]["sha256"]:
            raise RuntimeError(f"{path} does not match DATA_MANIFEST.json")
    status["data_counts"] = dm["counts"]
    # /tmp: venv ~6 GB + uv cache ~4 GB + extracted data ~7.5 GB + margin; /kaggle/working: logs and CSVs only
    for path, need in ((Path("/tmp"), 25 * 2**30), (OUT, 2 * 2**30)):
        status.setdefault("free_gib", {})[str(path)] = round(data.free_bytes(path) / 2**30, 1)
        if data.free_bytes(path) < need:
            raise RuntimeError(f"only {data.free_bytes(path) / 2**30:.1f} GiB free at {path}")

    # ---- G1: locked Python 3.12 environment --------------------------------------------------------------
    phase("G1_environment")
    if shutil.which("git") is None:
        raise RuntimeError("git is missing (patches are applied with git apply)")
    run([sys.executable, "-m", "pip", "install", "-q", f"uv=={UV_VERSION}"], OUT / "logs" / "uv_install.log")
    venv = R / "venv"
    py = str(venv / "bin" / "python")
    run(["uv", "venv", "--python", "3.12", str(venv)], OUT / "logs" / "venv.log")
    run(["uv", "pip", "sync", "--python", py, "--require-hashes", str(B / "repo" / "env" / "requirements.lock.txt")],
        OUT / "logs" / "pip_sync.log")
    env = dict(os.environ, PYTHONPATH=str(B / "repo" / "src"))
    up = R / "upstream_patched"
    up_no0001 = R / "upstream_without_0001"
    run([py, "-m", "adaptclip_repro.upstream", "prepare", "--src", str(B / "upstream"), "--dst", str(up)],
        OUT / "logs" / "prepare_patched.log", env)
    run([py, "-m", "adaptclip_repro.upstream", "prepare", "--src", str(B / "upstream"), "--dst", str(up_no0001),
         "--exclude", "0001"], OUT / "logs" / "prepare_without_0001.log", env)
    run([py, "-c", "import json, sys, subprocess, torch, torchvision, torchmetrics, numpy, scipy, pandas, cv2, kornia; "
         "import adaptcliplib, dataset, tools, metrics; "
         "print(json.dumps({'python': sys.version, 'torch': torch.__version__, 'cuda': torch.version.cuda, "
         "'cudnn': torch.backends.cudnn.version(), 'gpus': [torch.cuda.get_device_name(i) for i in "
         "range(torch.cuda.device_count())], 'arch_list': torch.cuda.get_arch_list(), "
         "'numpy': numpy.__version__, 'torchmetrics': torchmetrics.__version__, 'nvidia_smi': subprocess.run("
         "['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'], "
         "capture_output=True, text=True).stdout}))"], OUT / "logs" / "G1_env.log",
        dict(env, PYTHONPATH=f"{env['PYTHONPATH']}:{up}"))  # upstream modules importable = G1's import check
    g1 = json.loads((OUT / "logs" / "G1_env.log").read_text().strip().splitlines()[-1])
    status["G1"] = g1
    if len(g1["gpus"]) != 2 or "sm_75" not in g1["arch_list"]:
        raise RuntimeError(f"expected 2 T4 GPUs and a torch build with sm_75: {g1['gpus']} {g1['arch_list']}")
    run([py, "-c", f"from pathlib import Path; from adaptclip_repro.runner import install_clip_weights; "
         f"print(install_clip_weights(Path('{files['clip']}')))"], OUT / "logs" / "clip_install.log", env)

    # ---- data roots and gate subsets -----------------------------------------------------------------------
    phase("data")
    roots = {ds: data.prepare_root(ds, files[ds], R / "extract", meta_json=files[f"{ds}_meta"],
                                   split_csv=files["visa_split"]) for ds in ("visa", "mvtec")}
    data_root = data.link_roots(roots, R / "data")
    run([py, "-c", "import json, sys; from pathlib import Path; from adaptclip_repro import meta; "
         f"[meta.check_meta(d, json.loads((Path('{data_root}') / d / 'meta.json').read_text()), "
         f"Path('{data_root}') / d) for d in ('visa', 'mvtec')]; print('meta OK')"], OUT / "logs" / "meta_check.log", env)
    sub_root = R / "gate_data"
    sub_root.mkdir()
    for ds in ("visa", "mvtec"):
        run([py, "-c", "from pathlib import Path; from adaptclip_repro.subset import make_subset_root; "
             f"print(make_subset_root(Path('{data_root / ds}'), Path('{sub_root / ds}'), ['{GATE_CLASS[ds]}'], "
             f"{GATE_IMAGES[0]}, {GATE_IMAGES[1]}))"], OUT / "logs" / f"subset_{ds}.log", env)

    # ---- G2: rehearsal gate ----------------------------------------------------------------------------
    phase("G2_gate")
    ckpt = {d: B / "checkpoints" / protocol.checkpoint_dirname(protocol.DIRECTIONS[d].train) / "epoch_15.pth"
            for d in GPU_OF}
    base = [py, "-m", "adaptclip_repro.runner", "eval"]
    G = OUT / "G2"
    jobs = {}
    for d, gpu in GPU_OF.items():
        common = ["--direction", d, "--data-root", str(sub_root), "--checkpoint", str(ckpt[d]),
                  "--clip-weights", str(files["clip"])]
        jobs[gpu] = [
            (base + common + ["--upstream", str(up), "--out", str(G / "official"), "--engine", "official"],
             G / "logs" / f"{d}_official.log"),
            (base + common + ["--upstream", str(up), "--out", str(G / "single"), "--engine", "single-pass"],
             G / "logs" / f"{d}_single.log"),
            (base + common + ["--upstream", str(up_no0001), "--out", str(G / "without_0001"), "--engine", "official",
                              "--shots", "0", "1", "--seeds", "10"], G / "logs" / f"{d}_without_0001.log"),
        ]
    parallel(jobs, env)
    all_pairs = ["0:10"] + [f"{k}:{s}" for k in (1, 2, 4) for s in (10, 20, 30)]
    verdicts = {}
    for d in GPU_OF:
        run([py, "-m", "adaptclip_repro.session", "gate", "--official", str(G / "official"), "--single",
             str(G / "single"), "--no0001", str(G / "without_0001"), "--out", str(G / f"gate_{d}.json"),
             "--direction", d, "--pairs", *all_pairs, "--no0001-pairs", "0:10", "1:10"], G / "logs" / f"gate_{d}.log", env)
        verdicts[d] = json.loads((G / f"gate_{d}.json").read_text())
    status["G2"] = {d: {k: v[k] for k in ("single_pass_identical", "patch_0001_identical")} for d, v in verdicts.items()}
    if not all(v["patch_0001_identical"] for v in verdicts.values()):
        raise RuntimeError("patch 0001 changed a number: see G2/gate_*.json")
    engine = "single-pass" if all(v["single_pass_identical"] for v in verdicts.values()) else "official"
    if engine == "official":
        status["notes"].append("single-pass engine differed from test.py on the gate: A2 uses the official engine")
    status["A2_engine"] = engine

    # ---- G3: training rehearsal (GPU 0; 2 epochs on 16 MVTec images vs 1 epoch + resume) --------------------
    phase("G3_training")
    train_root = R / "train_data"
    train_root.mkdir()
    run([py, "-c", "from pathlib import Path; from adaptclip_repro.subset import make_subset_root; "
         f"print(make_subset_root(Path('{data_root / 'mvtec'}'), Path('{train_root / 'mvtec'}'), ['bottle'], 8, 8))"],
        OUT / "logs" / "subset_train.log", env)
    T = OUT / "G3"
    tbase = [py, "-m", "adaptclip_repro.runner", "train", "--dataset", "mvtec", "--upstream", str(up),
             "--data-root", str(train_root), "--clip-weights", str(files["clip"]), "--gpu", "0"]
    run(tbase + ["--out", str(T / "uninterrupted"), "--epochs", "2"], T / "logs" / "uninterrupted.log", env)
    run(tbase + ["--out", str(T / "resumed"), "--epochs", "1"], T / "logs" / "resumed_part1.log", env)
    run(tbase + ["--out", str(T / "resumed"), "--epochs", "2", "--resume-epoch", "1"], T / "logs" / "resumed_part2.log", env)
    sub = protocol.checkpoint_dirname("mvtec")
    run([py, "-m", "adaptclip_repro.session", "resume-check", "--uninterrupted", str(T / "uninterrupted" / sub),
         "--resumed", str(T / "resumed" / sub), "--epoch", "2", "--out", str(T / "resume_check.json")],
        T / "logs" / "resume_check.log", env)
    status["G3"] = json.loads((T / "resume_check.json").read_text())
    if not status["G3"]["same_structure"]:
        raise RuntimeError("resumed checkpoint has a different structure: see G3/resume_check.json")
    for p in T.rglob("*.pth"):  # keep logs and the check, not 16 small checkpoints
        p.unlink()

    # ---- A2: authors' checkpoints, full test sets, both directions in parallel --------------------------
    phase("A2_full")
    A = OUT / "A2"
    jobs = {gpu: [(base + ["--direction", d, "--data-root", str(data_root), "--checkpoint", str(ckpt[d]),
                           "--clip-weights", str(files["clip"]), "--upstream", str(up), "--out", str(A),
                           "--engine", engine, "--metrics", *PAPER_METRICS], A / "logs" / f"{d}.log")]
            for d, gpu in GPU_OF.items()}
    parallel(jobs, env)
    for d in GPU_OF:
        run([py, "-m", "adaptclip_repro.session", "aggregate", "--root", str(A), "--direction", d, "--upstream",
             str(up), "--out", str(A / d / "summary")], A / "logs" / f"aggregate_{d}.log", env)
    phase("done")
    status["ok"] = True
except Exception as error:  # noqa: BLE001  (recorded in STATUS.json; Kaggle keeps the output)
    status["error"] = f"{type(error).__name__}: {error}"
    status["traceback"] = traceback.format_exc()
    print(status["traceback"], flush=True)
finally:
    save_status()
    print(json.dumps({k: status[k] for k in ("ok", "phase") if k in status}), flush=True)
