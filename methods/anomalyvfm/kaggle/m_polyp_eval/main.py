"""AnomalyVFM-Repro GPU session 6 (Kaggle, 2×T4, internet on): ClinicDB and Kvasir on the whole sets.
Registry entries: M-polyp, M-eval-polyp (DECISIONS 2026-12-01 "ClinicDB and Kvasir").

Why: GPU session 5 scored PraNet's test splits of ClinicDB (62 images) and Kvasir (100); the benchmark uses the whole
sets (612, 1,000). This session uses the copy AnomalyCLIP's README links (figshare DataSet.zip, our private dataset).

What it does (results in STATUS.json; a failed check stops the step that needs it, with its reason):
 1. code bundle, locked venv, patched tree (patches 0001-0009), GPU probe (two T4s);
 2. inputs re-verified: the released RADIO checkpoint and the RADIO base (D1 v2 manifest); GPU session 2's output
    (STATUS.json byte-identical to the committed copy; both model.pkl hashes as GPU session 3 recorded them); the
    figshare file (size, published MD5, recorded SHA-256); PraNet's TestDataset.zip in the M-data output (its SHA-256
    as MEDICAL_MANIFEST.json records it; MEDICAL_MANIFEST.json byte-identical to the committed copy);
 3. per polyp set in the figshare file: images, masks, paired names (must equal medsets.POLYP_COUNTS); for the record,
    how many of PraNet's test files are in it with the same name, size and CRC-32; extracted to /tmp and linked as
    ./data/polyp; then the data check (the official loaders over the copy); only sets that pass are evaluated;
 4. T4 0: the released RADIO checkpoint, then our paper-config model; T4 1: our code-config model; each on the sets
    that passed, with configs.eval_flags (the released checkpoint has the code config's network).
"""

import json
import os
import sys
import time
import traceback
from pathlib import Path

T0 = time.time()
EVAL_TIMEOUT = 1.0 * 3600  # registry M-eval-polyp stop rule
WORK = Path("/kaggle/working")
LOGS = WORK / "logs"
TMP = Path("/tmp/vfm")
SETS = TMP / "sets6"  # the extracted figshare file; no word the loaders test for in this path
RUN = TMP / "run"  # cwd of every test.py run (./data/ lives here)
DATASETS = ["cvc_clinicdb", "kvasir"]
# for the record: PraNet folder (inside TestDataset.zip) -> the same set in the figshare file
OVERLAP = {"TestDataset/CVC-ClinicDB": "CVC-ClinicDB", "TestDataset/Kvasir": "Kvasir",
           "TestDataset/CVC-ColonDB": "CVC-ColonDB"}

manifests = list(Path("/kaggle/input").rglob("MANIFEST.json"))
SRC = next(p.parent for p in manifests if "anomalyvfm-repro-code-bundle" in p.read_text())
sys.path.insert(0, str(SRC / "repo" / "src"))
from anomalyvfm_repro import assets, configs, medsets, notebook, visa  # noqa: E402  (only after this)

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


def evaluate(name: str, model: Path, flags: list, datasets: list, gpu: str) -> None:
    out = WORK / name
    out.mkdir(parents=True, exist_ok=True)  # test.py opens --image-scores before it creates its out folder
    notebook.run([py, "-W", "ignore", tree / "test.py", *flags, "-p", model, "-d", *datasets, "--image-scores",
                  out / "image_scores.csv", "--timing-json", out / "timing.json", "-o", out],
                 LOGS / f"{name}.log", dict(renv, CUDA_VISIBLE_DEVICES=gpu), cwd=RUN, timeout=EVAL_TIMEOUT)
    status.record("M_done", "ok", sub=name)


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
    raw = [p for p in Path("/kaggle/input").rglob("DataSet.zip.raw") if not p.is_relative_to(SRC)]
    if len(raw) != 1:
        raise RuntimeError(f"expected one DataSet.zip.raw (dataset {medsets.POLYP_DATASET}) in the inputs, found {raw}")
    POLYP = raw[0]
    medsets.check_polyp_file(POLYP)
    M = notebook.find_output("anomalyvfm-repro-medical", "MEDICAL_MANIFEST.json", exclude=(SRC,))
    same_manifest(M / "MEDICAL_MANIFEST.json", rec / "M-data" / "v1" / "medical" / "MEDICAL_MANIFEST.json")
    pranet = json.loads((M / "MEDICAL_MANIFEST.json").read_text())["archives"]["polyp_testdataset"]
    if assets.sha256_file(M / pranet["file"]) != pranet["sha256"]:
        raise RuntimeError("PraNet's TestDataset.zip differs from MEDICAL_MANIFEST.json")
    status.data["inputs"] = {"weights": str(W), "session2": str(G), "polyp": str(POLYP), "polyp_verified": True,
                             "medical": str(M)}
    status.save()

    # 3. contents, overlap (record only), extract, link, data check --------------------------------------------------
    status.phase("prepare")
    counts = medsets.polyp_counts(POLYP)
    status.record("polyp_counts", counts)
    want = {s: {"images": n, "masks": n, "paired": True} for s, n in medsets.POLYP_COUNTS.items()}
    if counts != want:
        raise RuntimeError(f"figshare file contents {counts}, expected {want}")
    status.record("pranet_in_figshare", {
        f"{a}/{part}": medsets.zip_overlap(M / pranet["file"], f"{a}/{part}", POLYP, f"{b}/{part}")
        for a, b in OVERLAP.items() for part in ("images", "masks")})
    th = TMP / "torch_home" / "hub" / "checkpoints"
    th.mkdir(parents=True)
    (th / "radio-v2.5-l_half.pth.tar").symlink_to(W / assets.BY_KEY["radio_base"].dest)
    notebook.extract_archive(POLYP, SETS / "polyp")  # a zip despite the .raw name (zipfile reads by content)
    (RUN / "data").mkdir(parents=True)
    seen = "./data//polyp"  # the prefix of every path the loader builds (datasets/dataset.py DATASET_ROOT)
    words = [w for w in (*visa.UNSAFE_WORDS, "images") if w in seen]  # images: the loader's image -> mask rename
    if words:
        raise RuntimeError(f"{seen} contains {words}: the loader would mislabel samples or miss masks")
    (RUN / "data" / "polyp").symlink_to(SETS / "polyp")
    renv = dict(env, TORCH_HOME=str(TMP / "torch_home"), ANOMALYVFM_RADIO_DIR=str(B / "upstream" / "RADIO"))
    notebook.run([py, "-W", "ignore", "-m", "anomalyvfm_repro.setcheck", tree, WORK / "data_check.json", *DATASETS],
                 LOGS / "data_check.log", renv, cwd=RUN)
    check = json.loads((WORK / "data_check.json").read_text())
    passed = [ds for ds in DATASETS if check[ds]["ok"]]
    status.record("data_check", {ds: {k: check[ds][k] for k in ("ok", "normal", "anomalous", "problems")}
                                 for ds in DATASETS})
    status.record("evaluated_datasets", passed)
    if not passed:
        raise RuntimeError("no dataset passed the data check (see data_check.json)")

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
