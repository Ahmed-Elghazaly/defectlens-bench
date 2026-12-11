"""AnomalyVFM-Repro GPU session 2 (Kaggle, 2×T4, internet on): Step B, retrain RADIO.
Registry entries: B1-split-gate, B2-code, B2-paper, B3-eval (DECISIONS 2026-11-30 "two-GPU accumulation split").

What it does (results in STATUS.json; a failed check stops the step that needs it, with its reason):
 1. code bundle, locked venv, patched tree (patches 0001-0009), GPU probe (two T4s);
 2. re-verify the RADIO base weights (D1 v2) and the code-config sample (D2 v2) against the manifests committed in
    the bundle; in a background thread, re-verify every evalsets file (D3 v1) and pull the paper config's files
    into /tmp (each CRC-checked against the zip index);
 3. B1 split gate (4 steps, code config): one-GPU runs A (T4 0) and B (T4 1) at the same time, then the same run
    split over both T4s; anomalyvfm_repro.splitgate applies the registered rule;
 4. B2: if the gate passed, the code config (200 steps) and then the paper config (500 steps), each split over both
    T4s; otherwise both at the same time, one T4 each. Checkpoints every 25 steps; a run still going at the
    training deadline (10.5 h after the start) is stopped and its last checkpoint kept for a resume session;
 5. B3: both models on MVTec AD + VisA with the patched test.py, as A1, one per T4, if started before 11.0 h.
The two model.pkl files (1.4 GB each) stay in the output for later evaluations; only small files go to the Mac.
Evaluation runs use cwd /tmp/vfm/run whose ./data/{mvtec,visa} link to the evalsets (no train/test/good/bad above
them, K§2.1), as in GPU session 1.
"""

import csv
import json
import os
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

T0 = time.time()
TRAIN_DEADLINE = T0 + 10.5 * 3600  # registry B2 stop rule: the notebook must end well inside Kaggle's 12 h
EVAL_LATEST = T0 + 11.0 * 3600  # registry B3 stop rule (one evaluation takes 12-19 min)
WORK = Path("/kaggle/working")
LOGS, GATE, B2, B3 = WORK / "logs", WORK / "B1", WORK / "B2", WORK / "B3"
TMP = Path("/tmp/vfm")
RUN = TMP / "run"  # cwd of every test.py run (./data/ lives here)
CODE = ["--model", "radio", "--image-size", "768", "--seed", "12", "--no-evaluate", "--grad-checkpoint"]  # G3
PAPER = ["--peft-type", "lora", "--num-up-layers", "2", "--no-l1-clip"]
STEPS = {"code": 200, "paper": 500}
GATE_STEPS = 4
MODELS: dict = {}  # config -> finished model.pkl

manifests = list(Path("/kaggle/input").rglob("MANIFEST.json"))
SRC = next(p.parent for p in manifests if "anomalyvfm-repro-code-bundle" in p.read_text())
sys.path.insert(0, str(SRC / "repo" / "src"))
from anomalyvfm_repro import assets, notebook, splitgate, splitrun, visa, zipfetch  # noqa: E402  (only after this)

status = notebook.Status(WORK)
background_done = threading.Event()
background_errors: list[str] = []


def same_manifest(found: Path, committed: Path) -> None:
    """An input notebook's manifest must equal the copy committed in our repo (= the run we recorded)."""
    if found.read_bytes() != committed.read_bytes():
        raise RuntimeError(f"{found} differs from the recorded {committed}: not the expected notebook version")


def trainrun_cmd(out_json, argv: list) -> list[str]:
    return [str(c) for c in [py, "-W", "ignore", "-m", "anomalyvfm_repro.trainrun", tree, out_json, "--", *argv]]


def one_gpu(out_json: Path, argv: list, gpu: str, log: Path, deadline: float | None = None) -> dict:
    """A one-GPU training run; its trainrun JSON (status, seconds, peak memory)."""
    timeout = None if deadline is None else max(1.0, deadline - time.time())
    notebook.run(trainrun_cmd(out_json, argv), log, dict(renv, CUDA_VISIBLE_DEVICES=gpu), cwd=tree, timeout=timeout)
    return json.loads(out_json.read_text())


def split_run(json_dir: Path, argv: list, log_dir: Path, deadline: float | None = None) -> dict:
    """The same run split over both T4s (patch 0009); exit codes and each rank's trainrun JSON."""
    codes = splitrun.launch(trainrun_cmd(json_dir / "rank{rank}.json", [*argv, "--split-accumulation"]), 2, log_dir,
                            gpus=["0", "1"], env=renv, cwd=tree, deadline=deadline)
    ranks = [json.loads(p.read_text()) if (p := json_dir / f"rank{r}.json").exists() else None for r in range(2)]
    out = {"exit_codes": codes, "ranks": [{k: r.get(k) for k in ("status", "seconds", "peak_mem_bytes", "gpu")}
                                          if r else None for r in ranks]}
    if any(codes):
        out["stopped_at_deadline"] = deadline is not None and time.time() >= deadline
    return out


def served(log: Path, data: Path) -> list[str]:
    with open(log, newline="") as f:
        paths = [r["path"] for r in csv.DictReader(f)]
    prefix = f"{data}/"
    if not all(p.startswith(prefix) for p in paths):
        raise RuntimeError(f"{log}: served paths outside {data}")
    return [p[len(prefix):] for p in paths]


def compare_pkl(a: Path, b: Path, name: str) -> dict:
    return notebook.last_json(notebook.run([py, "-m", "anomalyvfm_repro.weights_check", "compare-pkl", a, b,
                                            GATE / f"{name}.json"], LOGS / f"B1_{name}.log", renv))


def gate() -> bool:
    """B1-split-gate: one-GPU runs A and B (the GPU's noise), then the split run; the registered rule decides."""
    base = [*CODE, "--train-steps", str(GATE_STEPS), "--file-list", LIST, "-d", S / "synth"]

    def args(tag: str) -> list:
        return [*base, "-o", TMP / "gate" / tag, "--served-log", GATE / f"{tag}_served.csv", "--rng-log",
                GATE / f"{tag}_rng.csv"]

    runs: dict = {}

    def keep(tag: str, gpu: str) -> None:
        runs[tag] = one_gpu(GATE / f"{tag}.json", args(tag), gpu, LOGS / f"B1_{tag}.log")

    errors = notebook.parallel({"0": lambda g: keep("A", g), "1": lambda g: keep("B", g)})
    status.record("B1_runs", {k: {f: v.get(f) for f in ("status", "seconds", "peak_mem_bytes")} for k, v in runs.items()})
    if errors or any(runs[k]["status"] != "ok" for k in ("A", "B")):
        status.record("B1_gate", {"pass": False, "reason": f"one-GPU runs failed: {errors or runs}"})
        return False
    split = split_run(GATE / "split", args("split"), LOGS / "B1_split")
    status.record("B1_split_run", split)
    if any(split["exit_codes"]):
        status.record("B1_gate", {"pass": False, "reason": "the split run did not finish (see logs/B1_split)"})
        return False
    v = splitgate.verdict(splitgate.read_rng_logs([GATE / "A_rng.csv"]), splitgate.read_rng_logs([GATE / "B_rng.csv"]),
                          splitgate.read_rng_logs([GATE / f"split_rng.csv.rank{r}" for r in range(2)]),
                          compare_pkl(TMP / "gate" / "A" / "model.pkl", TMP / "gate" / "B" / "model.pkl", "pkl_B_vs_A"),
                          compare_pkl(TMP / "gate" / "A" / "model.pkl", TMP / "gate" / "split" / "model.pkl",
                                      "pkl_split_vs_A"))
    logs = [served(GATE / f"{t}_served.csv", S / "synth") for t in ("A", "B", "split")]
    v["checks"]["served_logs_equal_and_listed"] = (logs[0] == logs[1] == logs[2]
                                                   and logs[0] == code_list[: GATE_STEPS * 32])
    v["pass"] = all(v["checks"].values())
    status.record("B1_gate", v)
    return v["pass"]


def train_config(name: str, gpu: str | None = None) -> None:
    """B2: one config, split over both T4s (gpu None) or on one T4; keeps model.pkl, or the checkpoint if stopped."""
    if name == "paper":
        background_done.wait()
        if background_errors:
            raise RuntimeError(f"paper data not ready: {background_errors}")
    data, listed = (S / "synth", code_list) if name == "code" else (TMP / "paper_synth", paper_list)
    out, d = TMP / "b2" / name, B2 / name
    d.mkdir(parents=True, exist_ok=True)
    argv = [*CODE, *(PAPER if name == "paper" else []), "--train-steps", str(STEPS[name]), "--file-list", LIST,
            "-d", data, "-o", out, "--served-log", d / "served.csv", "--rng-log", d / "rng.csv",
            "--checkpoint-every", "25"]
    if gpu is None:
        result = {"mode": "split over T4 0 + T4 1", **split_run(d, argv, LOGS / f"B2_{name}", TRAIN_DEADLINE)}
        finished = not any(result["exit_codes"])
    else:
        result = {"mode": f"one GPU (T4 {gpu})"}
        try:
            r = one_gpu(d / "run.json", argv, gpu, LOGS / f"B2_{name}.log", TRAIN_DEADLINE)
            result["run"] = {k: r.get(k) for k in ("status", "seconds", "peak_mem_bytes", "gpu")}
            finished = r["status"] == "ok"
        except notebook.DeadlineReached as e:
            result["stopped_at_deadline"], finished = str(e)[:300], False
    finished = finished and (out / "model.pkl").is_file()
    got = served(d / "served.csv", data) if (d / "served.csv").is_file() else []  # absent if it died at start
    result["served_rows"] = len(got)
    result["served_equals_list"] = got == listed if finished else got == listed[: len(got)]
    if finished:
        shutil.copy(out / "model.pkl", d / "model.pkl")
        MODELS[name] = d / "model.pkl"
    elif (out / "checkpoint.pt").is_file():
        shutil.copy(out / "checkpoint.pt", d / "checkpoint.pt")  # every 25 steps; resumable in a later session
        result["checkpoint_kept"] = True
    result["finished"] = finished
    status.record("B2", result, sub=name)
    if not finished:
        raise RuntimeError(f"B2 {name} did not finish: {result}")


def evaluate(name: str, gpu: str) -> None:
    """B3: one retrained model on MVTec AD + VisA, exactly as A1 (patched test.py, defaults, 768)."""
    if time.time() >= EVAL_LATEST:
        status.record("B3_done", "skipped: past the evaluation deadline", sub=name)
        return
    out = B3 / name
    out.mkdir(parents=True, exist_ok=True)  # test.py opens --image-scores before it creates its out folder
    notebook.run([py, "-W", "ignore", tree / "test.py", "--model", "radio", "-p", MODELS[name], "-d", "mvtec_ad",
                  "visa", "--image-scores", out / "image_scores.csv", "--timing-json", out / "timing.json", "-o", out],
                 LOGS / f"B3_{name}.log", dict(renv, CUDA_VISIBLE_DEVICES=gpu), cwd=RUN)
    status.record("B3_done", "ok", sub=name)


def background() -> None:
    """Evalsets re-verified and the paper config's files pulled, while the GPUs start on the gate."""
    try:
        for rel, sha in json.loads((E / "EVALSETS_MANIFEST.json").read_text())["files"].items():
            if assets.sha256_file(E / "sets" / rel) != sha:
                raise RuntimeError(f"evalsets file {rel} differs from EVALSETS_MANIFEST.json")
        status.record("evalsets_verified", True)
        stats = zipfetch.pull(zipfetch.files_for_samples(paper_list), TMP / "paper_synth", index)
        status.record("paper_pull", {k: v for k, v in stats.items() if k != "failed"})
    except Exception as e:  # noqa: BLE001  (recorded; the steps that need these files stop on it)
        background_errors.append(f"{type(e).__name__}: {e}"[:1500])
        status.record("background_error", background_errors[-1])
    finally:
        background_done.set()


try:
    # 1. code, environment, tree, GPUs --------------------------------------------------------------------------
    status.phase("environment")
    TMP.mkdir(parents=True, exist_ok=False)
    for d in (GATE, B2, B3):
        d.mkdir(parents=True)  # train.py opens --served-log / --rng-log at its start
    B, code_manifest = notebook.materialize_bundle(TMP)
    status.data["repo_commit"], status.data["upstream"] = code_manifest["repo_commit"], code_manifest["upstream"]
    py, env = notebook.venv(B, TMP, LOGS)
    tree = notebook.patched_tree(py, env, B, TMP, LOGS)
    probe = ("import json, torch, subprocess; print(json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda,"
             " 'arch': torch.cuda.get_arch_list(), 'gpus': [torch.cuda.get_device_name(i) for i in"
             " range(torch.cuda.device_count())], 'driver': subprocess.run(['nvidia-smi',"
             " '--query-gpu=driver_version', '--format=csv,noheader'], capture_output=True, text=True).stdout.split()}))")
    status.data["probe"] = notebook.last_json(notebook.run([py, "-c", probe], LOGS / "probe.log", env))
    if status.data["probe"]["gpus"] != ["Tesla T4", "Tesla T4"]:
        raise RuntimeError(f"expected two Tesla T4s: {status.data['probe']}")
    status.save()

    # 2. inputs, re-verified against the manifests recorded in our repo -----------------------------------------
    status.phase("inputs")
    rec = B / "repo" / "outputs"
    W = notebook.find_output("anomalyvfm-repro-weights", "WEIGHTS_MANIFEST.json", exclude=(SRC,))
    same_manifest(W / "WEIGHTS_MANIFEST.json", rec / "D1-weights" / "v2" / "weights" / "WEIGHTS_MANIFEST.json")
    wm = json.loads((W / "WEIGHTS_MANIFEST.json").read_text())["files"]
    if assets.sha256_file(W / assets.BY_KEY["radio_base"].dest) != wm["radio_base"]["sha256"]:
        raise RuntimeError("radio_base does not match WEIGHTS_MANIFEST.json")
    S = notebook.find_output("anomalyvfm-repro-sample", "SAMPLE_MANIFEST.json", exclude=(SRC,))
    same_manifest(S / "SAMPLE_MANIFEST.json", rec / "D2-sample" / "v2" / "SAMPLE_MANIFEST.json")
    index = zipfetch.load_index(B / "repo" / "reference" / "synthetic_zip_index.csv")
    code_list = (S / "lists" / "code_config_samples.txt").read_text().split()
    paper_list = (S / "lists" / "paper_config_samples.txt").read_text().split()
    if (len(code_list), len(paper_list)) != (STEPS["code"] * 32, STEPS["paper"] * 32):
        raise RuntimeError(f"replay lists have {len(code_list)} / {len(paper_list)} names, not 6,400 / 16,000")
    bad = zipfetch.check_files(zipfetch.files_for_samples(code_list), S / "synth", index)
    if bad:
        raise RuntimeError(f"{len(bad)} sample files differ from the zip index, e.g. {bad[:3]}")
    E = notebook.find_output("anomalyvfm-repro-evalsets", "EVALSETS_MANIFEST.json", exclude=(SRC,))
    same_manifest(E / "EVALSETS_MANIFEST.json", rec / "D3-evalsets" / "v1" / "EVALSETS_MANIFEST.json")
    for p in (S / "synth", E / "sets", RUN, TMP / "paper_synth"):
        visa.check_data_root(p)
    status.data["inputs"] = {"weights": str(W), "sample": str(S), "evalsets": str(E)}
    status.save()

    # 3. links, training list, background work ------------------------------------------------------------------
    status.phase("prepare")
    th = TMP / "torch_home" / "hub" / "checkpoints"
    th.mkdir(parents=True)
    (th / "radio-v2.5-l_half.pth.tar").symlink_to(W / assets.BY_KEY["radio_base"].dest)
    (RUN / "data").mkdir(parents=True)
    for ds in ("mvtec", "visa"):
        (RUN / "data" / ds).symlink_to(E / "sets" / ds)
    LIST = TMP / "training_list.txt"
    LIST.write_text("\n".join(zipfetch.training_names(index)) + "\n")
    renv = dict(env, TORCH_HOME=str(TMP / "torch_home"), ANOMALYVFM_RADIO_DIR=str(B / "upstream" / "RADIO"))
    threading.Thread(target=background, daemon=True).start()
    status.save()

    # 4. B1 gate, then B2 ---------------------------------------------------------------------------------------
    status.phase("gate")
    split_ok = gate()
    status.phase("train")
    if split_ok:
        errors = {}
        for name in ("code", "paper"):
            try:
                train_config(name)
            except Exception as e:  # noqa: BLE001  (recorded; the other config still runs)
                errors[name] = f"{type(e).__name__}: {e}"[:1500]
    else:  # registered fallback: one T4 per config, at the same time
        errors = notebook.parallel({"0": lambda g: train_config("code", g), "1": lambda g: train_config("paper", g)})
    status.data["train_errors"] = errors

    # 5. B3 -------------------------------------------------------------------------------------------------------
    status.phase("evaluate")
    background_done.wait()
    if background_errors:
        raise RuntimeError(f"evalsets not verified: {background_errors}")
    queues = {gpu: (lambda g, n=name: evaluate(n, g)) for gpu, name in zip(("0", "1"), sorted(MODELS))}
    status.data["eval_errors"] = notebook.parallel(queues)

    status.data["ok"] = split_ok and not errors and not status.data["eval_errors"] and len(MODELS) == 2
    status.phase("done")
except Exception as e:  # noqa: BLE001  (recorded, then the notebook ends normally so every log is kept)
    status.data["error"] = f"{type(e).__name__}: {e}"
    status.data["traceback"] = traceback.format_exc()
    print(status.data["traceback"], flush=True)
finally:
    status.save()
    print(json.dumps({k: status.data.get(k) for k in ("ok", "phase", "error", "elapsed_s", "train_errors")}),
          flush=True)
    os.sync()
