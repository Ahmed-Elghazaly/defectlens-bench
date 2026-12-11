"""AnomalyVFM-Repro GPU session 4 (Kaggle, 2×T4, internet on): Phase 4, four more industrial datasets.
Registry entries: P4-data-check, P4-eval (DECISIONS 2026-11-30 "Phase 4 starts with BTAD, MPDD, KSDD and DTD-Synthetic").

What it does (results in STATUS.json; a failed check stops the step that needs it, with its reason):
 1. code bundle, locked venv, patched tree (patches 0001-0009), GPU probe (two T4s);
 2. inputs re-verified: the released RADIO checkpoint and the RADIO base (D1 v2 manifest); GPU session 2's output,
    found by its STATUS.json being byte-identical to outputs/B-gpu2/v1/STATUS.json, with both model.pkl hashes equal
    to those GPU session 3 recorded (outputs/B-gpu3/v1/STATUS.json); AdaptCLIP-Repro's data2 output (attached
    read-only), its manifest byte-identical to outputs/P4-data/DATA2_MANIFEST.json and each archive's SHA-256 equal;
 3. the archives extracted to /tmp, linked as ./data/<folder datasets/dataset.py names>, then P4-data-check
    (anomalyvfm_repro.setcheck: the official loaders over the copies); only datasets that pass are evaluated;
 4. T4 0: the released RADIO checkpoint, then our paper-config model; T4 1: our code-config model; each on the
    datasets that passed, with configs.eval_flags (the released checkpoint has the code config's network).
"""

import json
import os
import sys
import tarfile
import time
import traceback
import zipfile
from pathlib import Path

T0 = time.time()
EVAL_TIMEOUT = 2.0 * 3600  # registry P4-eval stop rule
WORK = Path("/kaggle/working")
LOGS = WORK / "logs"
TMP = Path("/tmp/vfm")
SETS = TMP / "sets4"  # extracted archives; no word the loaders test for in this path (visa.check_data_root)
RUN = TMP / "run"  # cwd of every test.py run (./data/ lives here)
DATASETS = ["btad", "mpdd", "ksdd", "dtd"]
# dataset -> (manifest entry, archive path inside the data2 output, folder inside the archive or None = find kos01,
#             name datasets/dataset.py gives the folder under ./data/)
ARCHIVES = {"btad": ("btad", "btad/btad.zip", "BTech_Dataset_transformed", "BTech_Dataset_transformed"),
            "mpdd": ("mpdd", "mpdd/mpdd.tar", "MPDD", "MPDD"),
            "ksdd": ("ksdd_download", "ksdd/KolektorSDD.zip", None, "KSDD"),
            "dtd": ("dtd", "dtd/DTD-Synthetic.zip", "DTD-Synthetic", "DTD-Synthetic")}

manifests = list(Path("/kaggle/input").rglob("MANIFEST.json"))
SRC = next(p.parent for p in manifests if "anomalyvfm-repro-code-bundle" in p.read_text())
sys.path.insert(0, str(SRC / "repo" / "src"))
from anomalyvfm_repro import assets, configs, notebook, visa  # noqa: E402  (only after this)

status = notebook.Status(WORK)


def same_manifest(found: Path, committed: Path) -> None:
    """An input notebook's manifest must equal the copy committed in our repo (= the run we recorded)."""
    if found.read_bytes() != committed.read_bytes():
        raise RuntimeError(f"{found} differs from the recorded {committed}: not the expected notebook version")


def session2_output(committed: Path) -> Path:
    """GPU session 2's output folder: the one input STATUS.json byte-identical to the committed copy."""
    want = committed.read_bytes()
    hits = [p.parent for p in Path("/kaggle/input").rglob("STATUS.json")
            if not p.is_relative_to(SRC) and p.read_bytes() == want]
    if len(hits) != 1:
        raise RuntimeError(f"expected one input STATUS.json equal to {committed}, found {hits}")
    return hits[0]


def extract(archive: Path, dest: Path) -> None:
    """Unpack one archive; members may not leave dest (tar: the 'data' filter; zip: checked here)."""
    dest.mkdir(parents=True)
    if archive.suffix == ".tar":
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="data")
        return
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.startswith("/") or ".." in Path(name).parts:
                raise RuntimeError(f"{archive}: unsafe member {name}")
        z.extractall(dest)


def dataset_root(name: str, dest: Path, inner: str | None) -> Path:
    if inner is not None:
        root = dest / inner
    else:  # KolektorSDD: the folder holding kos01 ... kos50
        hits = [p.parent for p in dest.rglob("kos01") if p.is_dir()]
        if len(hits) != 1:
            raise RuntimeError(f"{name}: expected one folder holding kos01 under {dest}, found {hits}")
        root = hits[0]
    if not root.is_dir():
        raise RuntimeError(f"{name}: {root} not found after extraction")
    return root


def evaluate(name: str, model: Path, flags: list, datasets: list, gpu: str) -> None:
    out = WORK / name
    out.mkdir(parents=True, exist_ok=True)  # test.py opens --image-scores before it creates its out folder
    notebook.run([py, "-W", "ignore", tree / "test.py", *flags, "-p", model, "-d", *datasets, "--image-scores",
                  out / "image_scores.csv", "--timing-json", out / "timing.json", "-o", out],
                 LOGS / f"{name}.log", dict(renv, CUDA_VISIBLE_DEVICES=gpu), cwd=RUN, timeout=EVAL_TIMEOUT)
    status.record("P4_done", "ok", sub=name)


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
    for key in ("drive_radio", "radio_base"):
        if assets.sha256_file(W / assets.BY_KEY[key].dest) != wm[key]["sha256"]:
            raise RuntimeError(f"{key} does not match WEIGHTS_MANIFEST.json")
    G = session2_output(rec / "B-gpu2" / "v1" / "STATUS.json")
    hashed = json.loads((rec / "B-gpu3" / "v1" / "STATUS.json").read_text())["inputs"]["models"]
    MODELS = {"released": (W / assets.BY_KEY["drive_radio"].dest, configs.eval_flags("code")),
              **{n: (G / "B2" / n / "model.pkl", configs.eval_flags(n)) for n in configs.CONFIGS}}
    for n in configs.CONFIGS:
        if assets.sha256_file(MODELS[n][0]) != hashed[n]["sha256"]:
            raise RuntimeError(f"{n} model.pkl differs from the hash GPU session 3 recorded")
    D2 = notebook.find_output("adaptclip-repro-data2", "DATA2_MANIFEST.json", exclude=(SRC,))
    same_manifest(D2 / "DATA2_MANIFEST.json", rec / "P4-data" / "DATA2_MANIFEST.json")
    d2 = json.loads((D2 / "DATA2_MANIFEST.json").read_text())["files"]
    for ds, (entry, rel, _, _) in ARCHIVES.items():
        if assets.sha256_file(D2 / rel) != d2[entry]["sha256"]:
            raise RuntimeError(f"{ds}: {rel} differs from DATA2_MANIFEST.json")
    status.data["inputs"] = {"weights": str(W), "session2": str(G), "data2": str(D2), "archives_verified": True}
    status.save()

    # 3. extract, link, data check ------------------------------------------------------------------------------------
    status.phase("prepare")
    th = TMP / "torch_home" / "hub" / "checkpoints"
    th.mkdir(parents=True)
    (th / "radio-v2.5-l_half.pth.tar").symlink_to(W / assets.BY_KEY["radio_base"].dest)
    (RUN / "data").mkdir(parents=True)
    for ds, (_, rel, inner, folder) in ARCHIVES.items():
        extract(D2 / rel, SETS / ds)
        root = dataset_root(ds, SETS / ds, inner)
        seen = f"./data//{folder}"  # the prefix of every path the loader builds (datasets/dataset.py DATASET_ROOT)
        bad = [w for w in (*visa.UNSAFE_WORDS, "ok") if w in seen]  # "ok": BTAD's normal-sample test
        if bad:
            raise RuntimeError(f"{seen} contains {bad}: the loader would mislabel samples")
        (RUN / "data" / folder).symlink_to(root)
    renv = dict(env, TORCH_HOME=str(TMP / "torch_home"), ANOMALYVFM_RADIO_DIR=str(B / "upstream" / "RADIO"))
    notebook.run([py, "-W", "ignore", "-m", "anomalyvfm_repro.setcheck", tree, WORK / "data_check.json", *DATASETS],
                 LOGS / "data_check.log", renv, cwd=RUN)
    check = json.loads((WORK / "data_check.json").read_text())
    passed = [ds for ds in DATASETS if check[ds]["ok"]]
    status.record("data_check", {ds: {k: check[ds][k] for k in ("ok", "normal", "anomalous", "problems")}
                                 for ds in DATASETS})
    status.record("evaluated_datasets", passed)
    if not passed:
        raise RuntimeError("no dataset passed P4-data-check (see data_check.json)")

    # 4. evaluations --------------------------------------------------------------------------------------------------
    status.phase("evaluate")

    def gpu0(g: str) -> None:
        evaluate("released", *MODELS["released"], passed, g)
        evaluate("paper", *MODELS["paper"], passed, g)

    status.data["eval_errors"] = notebook.parallel({"0": gpu0, "1": lambda g: evaluate("code", *MODELS["code"],
                                                                                         passed, g)})
    status.data["ok"] = not status.data["eval_errors"] and passed == DATASETS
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
