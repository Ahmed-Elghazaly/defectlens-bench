"""AnomalyVFM-Repro GPU session 3 (Kaggle, 2×T4, internet on): evaluate the paper-config model; repeat one evaluation.
Registry entries: B3-eval-paper, B3-repeat (DECISIONS 2026-11-30 "paper model evaluation").

Why: GPU session 2 trained both configs, but evaluated the paper model (LoRA, 2 up layers) with test.py's defaults
(DoRA, 1 up layer), and load_state_dict refused it. Its two model.pkl files are in that notebook's output.
What it does (results in STATUS.json; a failed check stops the step that needs it, with its reason):
 1. code bundle, locked venv, patched tree (patches 0001-0009), GPU probe (two T4s);
 2. inputs re-verified: RADIO base weights (D1 v2), every evalsets file (D3 v1), and GPU session 2's output, found
    by its STATUS.json being byte-identical to the copy committed in outputs/B-gpu2/v1; SHA-256 of both model.pkl;
 3. T4 0: the paper model on MVTec AD + VisA with configs.eval_flags("paper") (B3-eval-paper);
    T4 1: the code model again, as session 2 did (B3-repeat): its results files must be byte-identical to session
    2's, the once-per-phase determinism check (AGENTS.md §5); if not, the largest difference is recorded.
Evaluation runs use cwd /tmp/vfm/run whose ./data/{mvtec,visa} link to the evalsets, as in GPU sessions 1 and 2.
"""

import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path

T0 = time.time()
EVAL_TIMEOUT = 2.0 * 3600  # registry stop rule: one evaluation took 12-19 min in sessions 1 and 2
WORK = Path("/kaggle/working")
LOGS, B3 = WORK / "logs", WORK / "B3"
TMP = Path("/tmp/vfm")
RUN = TMP / "run"  # cwd of every test.py run (./data/ lives here)
REPEATED = ("results.csv", "results_dataset.csv", "image_scores.csv")  # the files the determinism check compares

manifests = list(Path("/kaggle/input").rglob("MANIFEST.json"))
SRC = next(p.parent for p in manifests if "anomalyvfm-repro-code-bundle" in p.read_text())
sys.path.insert(0, str(SRC / "repo" / "src"))
from anomalyvfm_repro import assets, configs, notebook  # noqa: E402  (only after this)

status = notebook.Status(WORK)


def same_manifest(found: Path, committed: Path) -> None:
    """An input notebook's manifest must equal the copy committed in our repo (= the run we recorded)."""
    if found.read_bytes() != committed.read_bytes():
        raise RuntimeError(f"{found} differs from the recorded {committed}: not the expected notebook version")


def session2_output(committed: Path) -> Path:
    """The folder of GPU session 2's output: the one input STATUS.json byte-identical to the committed copy (the
    code bundle, which holds that copy, excluded)."""
    want = committed.read_bytes()
    hits = [p.parent for p in Path("/kaggle/input").rglob("STATUS.json")
            if not p.is_relative_to(SRC) and p.read_bytes() == want]
    if len(hits) != 1:
        raise RuntimeError(f"expected one input STATUS.json equal to {committed}, found {hits}")
    return hits[0]


def evaluate(name: str, model: Path, out: Path, gpu: str) -> None:
    """One model on MVTec AD + VisA, as A1 and B3-gpu2-v1 (patched test.py, defaults), with its config's model flags."""
    out.mkdir(parents=True, exist_ok=True)  # test.py opens --image-scores before it creates its out folder
    notebook.run([py, "-W", "ignore", tree / "test.py", *configs.eval_flags(name), "-p", model, "-d", "mvtec_ad",
                  "visa", "--image-scores", out / "image_scores.csv", "--timing-json", out / "timing.json", "-o", out],
                 LOGS / f"{out.name}.log", dict(renv, CUDA_VISIBLE_DEVICES=gpu), cwd=RUN, timeout=EVAL_TIMEOUT)
    status.record("B3_done", "ok", sub=out.name)


def largest_difference(a: Path, b: Path) -> dict:
    """Two CSVs with the same rows and columns: the largest absolute difference of their numeric cells."""
    with open(a, newline="") as fa, open(b, newline="") as fb:
        ra, rb = list(csv.reader(fa)), list(csv.reader(fb))
    if len(ra) != len(rb) or any(len(x) != len(y) for x, y in zip(ra, rb)):
        return {"same_shape": False}
    worst, where, text_differs = 0.0, None, 0
    for i, (x, y) in enumerate(zip(ra, rb)):
        for j, (u, v) in enumerate(zip(x, y)):
            if u == v:
                continue
            try:
                d = abs(float(u) - float(v))
            except ValueError:
                text_differs += 1
                continue
            if d > worst:
                worst, where = d, [i, ra[0][j] if ra else j]
    return {"same_shape": True, "max_abs_diff": worst, "at_row_column": where, "text_cells_differ": text_differs}


try:
    # 1. code, environment, tree, GPUs --------------------------------------------------------------------------
    status.phase("environment")
    TMP.mkdir(parents=True, exist_ok=False)
    B, code_manifest = notebook.materialize_bundle(TMP)
    status.data["repo_commit"], status.data["upstream"] = code_manifest["repo_commit"], code_manifest["upstream"]
    py, env = notebook.venv(B, TMP, LOGS)
    tree = notebook.patched_tree(py, env, B, TMP, LOGS)
    probe = ("import json, torch, subprocess; print(json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda,"
             " 'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], 'driver':"
             " subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],"
             " capture_output=True, text=True).stdout.split()}))")
    status.data["probe"] = notebook.last_json(notebook.run([py, "-c", probe], LOGS / "probe.log", env))
    if status.data["probe"]["gpus"] != ["Tesla T4", "Tesla T4"]:
        raise RuntimeError(f"expected two Tesla T4s: {status.data['probe']}")
    status.save()

    # 2. inputs, re-verified against the copies recorded in our repo ----------------------------------------------
    status.phase("inputs")
    rec = B / "repo" / "outputs"
    W = notebook.find_output("anomalyvfm-repro-weights", "WEIGHTS_MANIFEST.json", exclude=(SRC,))
    same_manifest(W / "WEIGHTS_MANIFEST.json", rec / "D1-weights" / "v2" / "weights" / "WEIGHTS_MANIFEST.json")
    wm = json.loads((W / "WEIGHTS_MANIFEST.json").read_text())["files"]
    if assets.sha256_file(W / assets.BY_KEY["radio_base"].dest) != wm["radio_base"]["sha256"]:
        raise RuntimeError("radio_base does not match WEIGHTS_MANIFEST.json")
    E = notebook.find_output("anomalyvfm-repro-evalsets", "EVALSETS_MANIFEST.json", exclude=(SRC,))
    same_manifest(E / "EVALSETS_MANIFEST.json", rec / "D3-evalsets" / "v1" / "EVALSETS_MANIFEST.json")
    for rel, sha in json.loads((E / "EVALSETS_MANIFEST.json").read_text())["files"].items():
        if assets.sha256_file(E / "sets" / rel) != sha:
            raise RuntimeError(f"evalsets file {rel} differs from EVALSETS_MANIFEST.json")
    G = session2_output(rec / "B-gpu2" / "v1" / "STATUS.json")
    MODELS = {name: G / "B2" / name / "model.pkl" for name in configs.CONFIGS}
    status.data["inputs"] = {"weights": str(W), "evalsets": str(E), "session2": str(G), "evalsets_verified": True,
                             "models": {n: {"sha256": assets.sha256_file(p), "bytes": p.stat().st_size}
                                        for n, p in MODELS.items()}}
    status.save()

    # 3. links ------------------------------------------------------------------------------------------------------
    status.phase("prepare")
    th = TMP / "torch_home" / "hub" / "checkpoints"
    th.mkdir(parents=True)
    (th / "radio-v2.5-l_half.pth.tar").symlink_to(W / assets.BY_KEY["radio_base"].dest)
    (RUN / "data").mkdir(parents=True)
    for ds in ("mvtec", "visa"):
        (RUN / "data" / ds).symlink_to(E / "sets" / ds)
    renv = dict(env, TORCH_HOME=str(TMP / "torch_home"), ANOMALYVFM_RADIO_DIR=str(B / "upstream" / "RADIO"))
    status.save()

    # 4. the paper model (T4 0) and the code model again (T4 1) -----------------------------------------------------
    status.phase("evaluate")
    status.data["eval_errors"] = notebook.parallel({
        "0": lambda g: evaluate("paper", MODELS["paper"], B3 / "paper", g),
        "1": lambda g: evaluate("code", MODELS["code"], B3 / "code_repeat", g)})

    # 5. determinism: the repeated code evaluation against session 2's files ------------------------------------
    status.phase("repeat_check")
    if (B3 / "code_repeat" / "results.csv").is_file():
        before = G / "B3" / "code"
        if any((before / f).read_bytes() != (rec / "B-gpu2" / "v1" / "B3" / "code" / f).read_bytes()
               for f in REPEATED):
            raise RuntimeError("session 2's B3/code files differ from the copies committed in outputs/B-gpu2/v1")
        same = {f: (before / f).read_bytes() == (B3 / "code_repeat" / f).read_bytes() for f in REPEATED}
        check = {"byte_identical": same}
        if not all(same.values()):
            check["differences"] = {f: largest_difference(before / f, B3 / "code_repeat" / f)
                                    for f, s in same.items() if not s}
        status.record("B3_repeat", check)

    status.data["ok"] = not status.data["eval_errors"] and all(
        status.data.get("B3_repeat", {}).get("byte_identical", {"missing": False}).values())
    status.phase("done")
except Exception as e:  # noqa: BLE001  (recorded, then the notebook ends normally so every log is kept)
    status.data["error"] = f"{type(e).__name__}: {e}"
    status.data["traceback"] = traceback.format_exc()
    print(status.data["traceback"], flush=True)
finally:
    status.save()
    print(json.dumps({k: status.data.get(k) for k in ("ok", "phase", "error", "elapsed_s", "eval_errors")}),
          flush=True)
    os.sync()
