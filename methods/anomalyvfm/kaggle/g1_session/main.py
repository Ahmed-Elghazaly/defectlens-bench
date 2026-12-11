"""AnomalyVFM-Repro GPU session 1 (Kaggle, 2×T4, internet on). Registry entries: G1-env, G2-gate, G3-train, A1-released.

What it does (results in STATUS.json; a failed check stops the step that needs it, with its reason):
 1. code bundle, locked venv, three trees (all patches / none = official / only 0004), G1 GPU probe;
 2. re-verify every input against the manifests committed in the bundle (weights D1 v2, sample D2 v2, evalsets
    D3 v1); fetch the DINOv2 base file and pre-fetch CLIP / SigLIP2 at their pinned revisions (hash-checked);
 3. GPU 1: RADIO released checkpoint (Drive .pkl; HF is bit-identical, D1) on MVTec AD + VisA with the UNCHANGED
    official test.py = the A1 RADIO result; the same run with the patched test.py must give byte-identical
    results files (G2 gate); only then DINOv2 and CLIP (HF safetensors, patched test.py);
 4. GPU 0: G3 training rehearsal (4 steps): code config without and with gradient checkpointing (peak memory, time),
    resume from step 2 vs the uninterrupted run, paper config; every served-sample log must equal the replay list's
    prefix; then SigLIP2 evaluation (after the gate passed);
 DINOv2 uses the Drive .pkl reconciled to the pinned code's names (48 duplicates of frozen pretrained tensors
 dropped, each proven equal; DECISIONS "dinov2 checkpoint reconciled"); CLIP and SigLIP2 use the HF safetensors.
Evaluation runs use cwd /tmp/vfm/run whose ./data/{mvtec,visa} link to the evalsets, so official and patched runs see
identical path strings (no train/test/good/bad above them, K§2.1).
"""

import csv
import json
import os
import shutil
import sys
import threading
import traceback
from pathlib import Path

WORK = Path("/kaggle/working")
LOGS, A1, G3 = WORK / "logs", WORK / "A1", WORK / "G3"
TMP = Path("/tmp/vfm")
RUN = TMP / "run"  # cwd of every test.py run (./data/ lives here)
CODE = ["--model", "radio", "--image-size", "768", "--seed", "12", "--no-evaluate"]  # README RADIO command
PAPER = ["--peft-type", "lora", "--num-up-layers", "2", "--no-l1-clip"]
REHEARSAL_STEPS = 4  # x accumulation 4 x loader batch 8 = 128 served samples
SIZES = {"dinov2": "672", "clip": "672", "siglip2": "768"}  # K§3.1 evaluation settings
CKPTS: dict = {}  # backbone -> checkpoint file, set in the prepare phase
DINOV2_RECONCILED_SHA256 = "99fa7157597ca5d8e66df1bae20aea631704833061ecde893a88eab9a7211350"  # made on the Mac

manifests = list(Path("/kaggle/input").rglob("MANIFEST.json"))
SRC = next(p.parent for p in manifests if "anomalyvfm-repro-code-bundle" in p.read_text())
sys.path.insert(0, str(SRC / "repo" / "src"))
from anomalyvfm_repro import assets, notebook, visa, zipfetch  # noqa: E402  (importable only after this)

status = notebook.Status(WORK)
gate_done, gate_ok = threading.Event(), threading.Event()


def same_manifest(found: Path, committed: Path) -> None:
    """An input notebook's manifest must equal the copy committed in our repo (= the run we recorded)."""
    if found.read_bytes() != committed.read_bytes():
        raise RuntimeError(f"{found} differs from the recorded {committed}: not the expected notebook version")


def test_py(tree: Path, out: Path, argv: list, env: dict, gpu: str, log: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)  # patched test.py opens --image-scores before it creates its out folder
    notebook.run([py, "-W", "ignore", tree / "test.py", *argv, "-o", out], log, dict(env, CUDA_VISIBLE_DEVICES=gpu),
                 cwd=RUN)


def train(name: str, argv: list, gpu: str) -> dict:
    out = G3 / f"{name}.json"
    notebook.run([py, "-W", "ignore", "-m", "anomalyvfm_repro.trainrun", tree, out, "--", *argv],
                 LOGS / f"G3_{name}.log", dict(renv, CUDA_VISIBLE_DEVICES=gpu), cwd=tree)
    r = json.loads(out.read_text())
    status.record("G3", {k: r.get(k) for k in ("status", "seconds", "peak_mem_bytes", "gpu")}, sub=name)
    return r


def served_prefix_ok(log: Path, data: Path, listed: list[str]) -> bool:
    with open(log, newline="") as f:
        served = [r["path"] for r in csv.DictReader(f)]
    prefix = f"{data}/"
    return len(served) > 0 and [s[len(prefix):] for s in served] == listed[: len(served)]


def gpu0(gpu: str) -> None:
    """G3 rehearsal, then the SigLIP2 evaluation once the gate passed."""
    code_list = (S / "lists" / "code_config_samples.txt").read_text().split()
    paper_list = (S / "lists" / "paper_config_samples.txt").read_text().split()
    base = [*CODE, "--train-steps", str(REHEARSAL_STEPS), "--file-list", TMP / "training_list.txt"]
    code = [*base, "-d", S / "synth"]
    plain = train("code_plain", [*code, "-o", TMP / "g3" / "code_plain", "--served-log", G3 / "code_plain.csv",
                                 "--checkpoint-every", "2"], gpu)
    ckpt = train("code_ckpt", [*code, "--grad-checkpoint", "-o", TMP / "g3" / "code_ckpt", "--served-log",
                               G3 / "code_ckpt.csv", "--checkpoint-every", "2"], gpu)
    fit = "code_plain" if plain["status"] == "ok" else "code_ckpt"
    if ckpt["status"] != "ok" and plain["status"] != "ok":
        raise RuntimeError("batch 8 at 768² does not fit a T4 even with gradient checkpointing (micro-batch next)")
    flags = [] if fit == "code_plain" else ["--grad-checkpoint"]
    shutil.copy(G3 / f"{fit}.csv", G3 / "code_resumed.csv")  # resume continues the uninterrupted run's log
    train("code_resumed", [*code, *flags, "-o", TMP / "g3" / "code_resumed", "--served-log", G3 / "code_resumed.csv",
                           "--resume", TMP / "g3" / fit / "checkpoint.pt"], gpu)
    r = notebook.run([py, "-m", "anomalyvfm_repro.weights_check", "compare-pkl", TMP / "g3" / fit / "model.pkl",
                      TMP / "g3" / "code_resumed" / "model.pkl", G3 / "resume_compare.json"],
                     LOGS / "G3_resume_compare.log", env)
    status.record("G3_resume", notebook.last_json(r))
    paper = train("paper", [*base, *PAPER, *flags, "-d", TMP / "paper_synth", "-o", TMP / "g3" / "paper",
                            "--served-log", G3 / "paper.csv"], gpu)
    if paper["status"] == "oom" and not flags:  # 2 decoder blocks need more memory than the code config
        (G3 / "paper.csv").unlink()
        paper = train("paper_ckpt", [*base, *PAPER, "--grad-checkpoint", "-d", TMP / "paper_synth", "-o",
                                     TMP / "g3" / "paper_ckpt", "--served-log", G3 / "paper.csv"], gpu)
    status.record("G3_served_prefix", {
        "code_plain": served_prefix_ok(G3 / "code_plain.csv", S / "synth", code_list) if plain["status"] == "ok" else None,
        "code_ckpt": served_prefix_ok(G3 / "code_ckpt.csv", S / "synth", code_list) if ckpt["status"] == "ok" else None,
        "code_resumed": served_prefix_ok(G3 / "code_resumed.csv", S / "synth", code_list),
        "paper": served_prefix_ok(G3 / "paper.csv", TMP / "paper_synth", paper_list) if paper["status"] == "ok" else None})
    for name in (n for n, model in (("code_plain", plain), ("code_ckpt", ckpt)) if model["status"] == "ok"):
        shutil.rmtree(TMP / "g3" / name)  # 1.4 GB model.pkl each; the comparison above already used them
    gate_done.wait()
    if gate_ok.is_set():
        evaluate("siglip2", gpu)


def evaluate(bb: str, gpu: str) -> None:
    """One backbone on MVTec AD + VisA; a failure is recorded and does not stop the next backbone in the queue."""
    if bb not in CKPTS:
        status.record("A1_done", "skipped: no loadable checkpoint (see prepare)", sub=bb)
        return
    try:
        test_py(tree, A1 / bb, ["--model", bb, "--image-size", SIZES[bb], "-p", CKPTS[bb], "-d",
                                "mvtec_ad", "visa", "--image-scores", A1 / bb / "image_scores.csv", "--timing-json",
                                A1 / bb / "timing.json"], renv, gpu, LOGS / f"A1_{bb}.log")
        status.record("A1_done", "ok", sub=bb)
    except Exception as e:  # noqa: BLE001  (the error text is the result for this backbone)
        status.record("A1_done", f"failed: {str(e)[-1500:]}", sub=bb)


def gpu1(gpu: str) -> None:
    """RADIO official (A1) and patched (G2 gate), then DINOv2 and CLIP if the gate passed."""
    pkl = W / assets.BY_KEY["drive_radio"].dest
    args = ["-p", pkl, "-d", "mvtec_ad", "visa"]
    try:
        try:
            test_py(official, A1 / "radio_official", args, oenv, gpu, LOGS / "A1_radio_official.log")
            ref = A1 / "radio_official"
        except RuntimeError as e:  # e.g. RADIO's GitHub main no longer imports: fall back as registered (G2-gate)
            with status.lock:
                status.data["notes"].append(f"official test.py failed, reference = official + 0004 only: {str(e)[:300]}")
            test_py(only0004, A1 / "radio_only0004", args, renv, gpu, LOGS / "A1_radio_only0004.log")
            ref = A1 / "radio_only0004"
        status.record("A1_radio_reference", ref.name)
        test_py(tree, A1 / "radio_patched", [*args, "--image-scores", A1 / "radio_patched" / "image_scores.csv",
                                             "--timing-json", A1 / "radio_patched" / "timing.json"], renv, gpu,
                LOGS / "A1_radio_patched.log")
        same = {f: (ref / f).read_bytes() == (A1 / "radio_patched" / f).read_bytes()
                for f in ("results.csv", "results_dataset.csv")}
        status.record("G2", {"reference": ref.name, "identical": same})
        if all(same.values()):
            gate_ok.set()
    finally:
        gate_done.set()
    if not gate_ok.is_set():
        raise RuntimeError("G2 gate failed: patched test.py differs from the reference; no patched evaluation runs")
    for bb in ("dinov2", "clip"):
        evaluate(bb, gpu)


try:
    # 1. code, environment, trees, GPUs ------------------------------------------------------------------------
    status.phase("environment")
    TMP.mkdir(parents=True, exist_ok=False)
    for d in (A1, G3):
        d.mkdir(parents=True)  # train.py opens --served-log at its start, before trainrun writes its JSON
    B, code_manifest = notebook.materialize_bundle(TMP)
    status.data["repo_commit"], status.data["upstream"] = code_manifest["repo_commit"], code_manifest["upstream"]
    py, env = notebook.venv(B, TMP, LOGS)
    tree = notebook.patched_tree(py, env, B, TMP, LOGS)
    official, only0004 = TMP / "official" / "AnomalyVFM", TMP / "only0004" / "AnomalyVFM"
    notebook.run([py, "-m", "anomalyvfm_repro.upstream", "prepare", "AnomalyVFM", "--src", B / "upstream" / "AnomalyVFM",
                  "--dst", official, "--exclude", *[f"{n:04d}" for n in range(1, 9)]], LOGS / "prepare_official.log",
                 env)
    notebook.run([py, "-m", "anomalyvfm_repro.upstream", "prepare", "AnomalyVFM", "--src", B / "upstream" / "AnomalyVFM",
                  "--dst", only0004, "--exclude", *[f"{n:04d}" for n in range(1, 9) if n != 4]],
                 LOGS / "prepare_only0004.log", env)
    probe = ("import json, torch, subprocess; print(json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda,"
             " 'arch': torch.cuda.get_arch_list(), 'gpus': [torch.cuda.get_device_name(i) for i in"
             " range(torch.cuda.device_count())], 'fp16_matmul_ok': all(bool(torch.allclose((torch.ones(64, 64,"
             " device=f'cuda:{i}', dtype=torch.float16) @ torch.ones(64, 64, device=f'cuda:{i}', dtype=torch.float16))"
             ".float().cpu(), torch.full((64, 64), 64.0))) for i in range(torch.cuda.device_count())), 'driver':"
             " subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], capture_output=True,"
             " text=True).stdout.split()}))")
    status.data["G1"] = notebook.last_json(notebook.run([py, "-c", probe], LOGS / "G1_probe.log", env))
    if len(status.data["G1"]["gpus"]) != 2 or "sm_75" not in status.data["G1"]["arch"] or not status.data["G1"][
            "fp16_matmul_ok"]:
        raise RuntimeError(f"G1 failed: {status.data['G1']}")
    status.save()

    # 2. inputs, re-verified against the manifests recorded in our repo ----------------------------------------
    status.phase("inputs")
    rec = B / "repo" / "outputs"
    W = notebook.find_output("anomalyvfm-repro-weights", "WEIGHTS_MANIFEST.json", exclude=(SRC,))
    same_manifest(W / "WEIGHTS_MANIFEST.json", rec / "D1-weights" / "v2" / "weights" / "WEIGHTS_MANIFEST.json")
    wm = json.loads((W / "WEIGHTS_MANIFEST.json").read_text())["files"]
    for key in ("drive_radio", "drive_dinov2", "hf_clip", "hf_siglip2", "radio_base"):  # the files used below
        if assets.sha256_file(W / assets.BY_KEY[key].dest) != wm[key]["sha256"]:
            raise RuntimeError(f"{key} does not match WEIGHTS_MANIFEST.json")
    S = notebook.find_output("anomalyvfm-repro-sample", "SAMPLE_MANIFEST.json", exclude=(SRC,))
    same_manifest(S / "SAMPLE_MANIFEST.json", rec / "D2-sample" / "v2" / "SAMPLE_MANIFEST.json")
    index = zipfetch.load_index(B / "repo" / "reference" / "synthetic_zip_index.csv")
    code_names = zipfetch.files_for_samples((S / "lists" / "code_config_samples.txt").read_text().split())
    bad = zipfetch.check_files(code_names, S / "synth", index)
    if bad:
        raise RuntimeError(f"{len(bad)} sample files differ from the zip index, e.g. {bad[:3]}")
    E = notebook.find_output("anomalyvfm-repro-evalsets", "EVALSETS_MANIFEST.json", exclude=(SRC,))
    same_manifest(E / "EVALSETS_MANIFEST.json", rec / "D3-evalsets" / "v1" / "EVALSETS_MANIFEST.json")
    for rel, sha in json.loads((E / "EVALSETS_MANIFEST.json").read_text())["files"].items():
        if assets.sha256_file(E / "sets" / rel) != sha:
            raise RuntimeError(f"evalsets file {rel} differs from EVALSETS_MANIFEST.json")
    for p in (S / "synth", E / "sets", RUN):
        visa.check_data_root(p)
    status.data["inputs"] = {"weights": str(W), "sample": str(S), "evalsets": str(E)}
    status.save()

    # 3. base files, data links, paper rehearsal files ---------------------------------------------------------
    status.phase("prepare")
    th = TMP / "torch_home" / "hub" / "checkpoints"
    th.mkdir(parents=True)
    (th / "radio-v2.5-l_half.pth.tar").symlink_to(W / assets.BY_KEY["radio_base"].dest)
    status.data["dinov2_base"] = assets.download(assets.BASE_ASSETS[0], TMP)
    hf_env = dict(env, HF_HOME=str(TMP / "hf"))
    status.data["hf_bases"] = {bb: notebook.last_json(notebook.run(
        [py, "-m", "anomalyvfm_repro.hfcache", *map(str, spec)], LOGS / f"hf_{bb}.log", hf_env))
        for bb, spec in assets.HF_BASES.items()}
    (RUN / "data").mkdir(parents=True)
    for ds in ("mvtec", "visa"):
        (RUN / "data" / ds).symlink_to(E / "sets" / ds)
    (TMP / "training_list.txt").write_text("\n".join(zipfetch.training_names(index)) + "\n")
    # 4 steps x 4 loader batches of 8, plus the 8 batches the 4 workers prefetch beyond them (prefetch_factor 2)
    paper_first = (S / "lists" / "paper_config_samples.txt").read_text().split()[: (REHEARSAL_STEPS * 4 + 8) * 8]
    status.data["paper_pull"] = {k: v for k, v in zipfetch.pull(zipfetch.files_for_samples(paper_first),
                                                                TMP / "paper_synth", index).items() if k != "failed"}
    common = dict(hf_env, TORCH_HOME=str(TMP / "torch_home"))
    oenv = common  # official code: its own sources (GitHub RADIO main, HF main), ./data/ from the cwd
    renv = dict(common, ANOMALYVFM_RADIO_DIR=str(B / "upstream" / "RADIO"),
                ANOMALYVFM_DINOV2_DIR=str(B / "upstream" / "dinov2"))
    CKPTS.update(clip=W / assets.BY_KEY["hf_clip"].dest, siglip2=W / assets.BY_KEY["hf_siglip2"].dest)
    try:  # a failure here only skips the DINOv2 evaluation
        dino_pkl = TMP / "derived" / "anomalyvfm_dinov2_reconciled.pkl"
        cpu = dict(renv, CUDA_VISIBLE_DEVICES="")
        status.data["dinov2_reconcile"] = notebook.last_json(notebook.run(
            [py, "-W", "ignore", "-m", "anomalyvfm_repro.weights_check", "reconcile", tree,
             W / assets.BY_KEY["drive_dinov2"].dest, dino_pkl, WORK / "dinov2_reconcile.json", "dinov2", SIZES["dinov2"]],
            LOGS / "dinov2_reconcile.log", cpu, cwd=tree))
        status.data["dinov2_reconcile"]["sha256"] = assets.sha256_file(dino_pkl)
        status.data["dinov2_reconcile"]["same_as_mac"] = status.data["dinov2_reconcile"]["sha256"] == DINOV2_RECONCILED_SHA256
        load = notebook.last_json(notebook.run(
            [py, "-W", "ignore", "-m", "anomalyvfm_repro.weights_check", "load", tree, dino_pkl, WORK / "dinov2_load.json",
             "--", "--model", "dinov2", "--image-size", SIZES["dinov2"]], LOGS / "dinov2_load.log", cpu, cwd=tree))
        status.data["dinov2_load"] = load
        if load["loaded"]:
            CKPTS["dinov2"] = dino_pkl
    except RuntimeError as e:
        status.data["dinov2_reconcile_error"] = str(e)[-1500:]
    status.save()

    # 4. both GPUs --------------------------------------------------------------------------------------------
    status.phase("gpus")
    errors = notebook.parallel({"0": gpu0, "1": gpu1})
    status.data["gpu_errors"] = errors

    status.data["ok"] = not errors
    status.phase("done")
except Exception as e:  # noqa: BLE001  (recorded, then the notebook ends normally so every log is kept)
    status.data["error"] = f"{type(e).__name__}: {e}"
    status.data["traceback"] = traceback.format_exc()
    print(status.data["traceback"], flush=True)
finally:
    status.save()
    print(json.dumps({k: status.data.get(k) for k in ("ok", "phase", "error", "elapsed_s", "gpu_errors")}), flush=True)
    os.sync()
