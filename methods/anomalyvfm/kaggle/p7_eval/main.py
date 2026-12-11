"""AnomalyVFM-Repro GPU session 8 (Kaggle, 2×T4, internet on): Phase 7, 17 datasets, shared 10 metrics, maps.
Registry entries: P7-eval, P7-parity (owner 2026-12-07, DECISIONS 2026-12-07).

What it does (results in STATUS.json; a failed check stops the step that needs it, with its reason):
 1. code bundle, locked venv, patched tree (patches 0001-0010), GPU probe (two T4s);
 2. inputs re-verified as in GPU sessions 3-6: released RADIO + RADIO base (D1 v2), GPU session 2's output (code
    model, hash from session 3), evalsets (MVTec AD, VisA), AdaptCLIP-Repro data2 (BTAD, MPDD, KSDD, DTD), M-data
    (seven medical sets + PraNet's TestDataset), the figshare polyp file (ClinicDB, ColonDB, Kvasir whole sets),
    AdaptCLIP-Repro data3 (KSDD2 zip; DAGM's file list) and the attached DAGM copy; each manifest byte-identical to
    the copy committed in our repo;
 3. everything extracted to /tmp and linked as datasets/dataset.py names it, then the data check (setcheck: the
    official loaders over all 15 non-evalsets copies); a failed set stops the run (all 17 are needed);
 4. T4 0: the released RADIO checkpoint, T4 1: our code-config model (seed 12); one test.py call each over the 17
    sets (measured sets first) with --full-metrics and --maps-dir (patch 0010; 256x256 float16 maps), then ColonDB
    again on PraNet's copy (the copy GPU session 5 measured; same images, different mask files, K§3.4) for parity;
 5. parity gate (anomalyvfm_repro.parity, 0.2 points on every compared value) on the 15 measured sets per model.
"""

import json
import os
import sys
import time
import traceback
from pathlib import Path

T0 = time.time()
EVAL_TIMEOUT = 3.0 * 3600  # registry P7-eval stop rule (estimate ~1.2 h per model)
WORK = Path("/kaggle/working")
LOGS = WORK / "logs"
TMP = Path("/tmp/vfm")
SETS = TMP / "sets7"  # extracted archives; no word the loaders test for in this path
RUN = TMP / "run"  # cwd of the main test.py runs (./data/ lives here)
RUN_PRANET = TMP / "run_pranet"  # cwd of the ColonDB parity runs (./data/polyp -> PraNet's TestDataset)
MEASURED = ["mvtec_ad", "visa", "btad", "mpdd", "ksdd", "dtd", "headct", "brainmri", "br35h", "isic", "cvc_clinicdb",
            "cvc_colondb", "kvasir", "endo", "thyro"]
NEW = ["ksdd2", "dagm"]
DATASETS = MEASURED + NEW  # test.py runs them in this order
CHECKED = [d for d in DATASETS if d not in ("mvtec_ad", "visa")]  # evalsets: verified file by file instead
# data2 archives: dataset -> (manifest entry, path in the data2 output, folder inside or None = find kos01, ./data name)
ARCHIVES = {"btad": ("btad", "btad/btad.zip", "BTech_Dataset_transformed", "BTech_Dataset_transformed"),
            "mpdd": ("mpdd", "mpdd/mpdd.tar", "MPDD", "MPDD"),
            "ksdd": ("ksdd_download", "ksdd/KolektorSDD.zip", None, "KSDD"),
            "dtd": ("dtd", "dtd/DTD-Synthetic.zip", "DTD-Synthetic", "DTD-Synthetic")}
UNPACK = {"isic_test_data": "isbi/skin/test", "isic_test_gt": "isbi/skin", "polyp_testdataset": "pranet",
          "endotect_test": "endo", "tn3k": "tn3k"}  # M-data archive key -> folder under SETS (as GPU session 5)
LINKS = {"HeadCT": ("sets", "headct"), "BrainMRI": ("copy", "brainmri"), "Br35H": ("copy", "br35h"),
         "isbi": ("sets", "isbi"), "polyp": ("sets", "polyp"),
         "EndoTect_2020_Segmentation_Test_Dataset": ("sets", "endo/EndoTect_2020_Segmentation_Test_Dataset"),
         "thyro": ("sets", "tn3k/Thyroid Dataset"), "KSDD2": ("sets", "ksdd2"),
         "DAGM_split/DAGM_KaggleUpload": ("dagm", "")}
MODELS_RUN = {"0": "released", "1": "code"}

manifests = list(Path("/kaggle/input").rglob("MANIFEST.json"))
SRC = next(p.parent for p in manifests if "anomalyvfm-repro-code-bundle" in p.read_text())
sys.path.insert(0, str(SRC / "repo" / "src"))
from anomalyvfm_repro import assets, configs, medsets, notebook, parity, visa  # noqa: E402  (only after this)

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


def dagm_root(want_sha256: str) -> Path:
    """DAGM's root among the inputs: the Kaggle copy holds two trees (DAGM_KaggleUpload/ and
    dagm_kaggleupload/DAGM_KaggleUpload/, AdaptCLIP-Repro data3-v2); every copy must have data3's file list (names and
    sizes), then the shortest path is used, as data3 did. A differing copy stops the run."""
    found = sorted({p.parent for p in Path("/kaggle/input").rglob("Class1") if p.is_dir()
                    and (p.parent / "Class10").is_dir() and not p.is_relative_to(SRC)},
                   key=lambda p: (len(p.parts), str(p)))
    bad = {str(p): r for p in found if (r := medsets.dagm_list_record(p))["list_sha256"] != want_sha256}
    if not found or bad:
        raise RuntimeError(f"DAGM copies {found}; differing from DATA3_MANIFEST.json: {bad}")
    return found[0]


def link(run: Path, folder: str, target: Path) -> None:
    seen = f"./data//{folder}"  # the prefix of every path the loader builds (datasets/dataset.py DATASET_ROOT)
    words = [w for w in (*visa.UNSAFE_WORDS, "ok", "yes", "image") if w in seen]  # ok: BTAD; yes: Br35H; image: TN3K
    if words:
        raise RuntimeError(f"{seen} contains {words}: the loader would mislabel samples or miss masks")
    if not target.is_dir():
        raise RuntimeError(f"{target} not found")
    (run / "data" / folder).parent.mkdir(parents=True, exist_ok=True)
    (run / "data" / folder).symlink_to(target)


def evaluate(name: str, model: Path, flags: list, datasets: list, gpu: str, cwd: Path, maps: bool = True) -> None:
    out = WORK / name
    out.mkdir(parents=True, exist_ok=True)  # test.py opens --image-scores before it creates its out folder
    notebook.run([py, "-W", "ignore", tree / "test.py", *flags, "-p", model, "-d", *datasets, "--image-scores",
                  out / "image_scores.csv", "--timing-json", out / "timing.json", "-o", out,
                  "--full-metrics", out / "fullmetrics.csv", *(["--maps-dir", WORK / "maps" / name] if maps else [])],
                 LOGS / f"{name}.log", dict(renv, CUDA_VISIBLE_DEVICES=gpu), cwd=cwd, timeout=EVAL_TIMEOUT)
    status.record("P7_done", "ok", sub=name)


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
              "code": (G / "B2" / "code" / "model.pkl", configs.eval_flags("code"))}
    if assets.sha256_file(MODELS["code"][0]) != hashed["code"]["sha256"]:
        raise RuntimeError("code model.pkl differs from the hash GPU session 3 recorded")
    E = notebook.find_output("anomalyvfm-repro-evalsets", "EVALSETS_MANIFEST.json", exclude=(SRC,))
    same_manifest(E / "EVALSETS_MANIFEST.json", rec / "D3-evalsets" / "v1" / "EVALSETS_MANIFEST.json")
    for rel, sha in json.loads((E / "EVALSETS_MANIFEST.json").read_text())["files"].items():
        if assets.sha256_file(E / "sets" / rel) != sha:
            raise RuntimeError(f"evalsets file {rel} differs from EVALSETS_MANIFEST.json")
    D2 = notebook.find_output("adaptclip-repro-data2", "DATA2_MANIFEST.json", exclude=(SRC,))
    same_manifest(D2 / "DATA2_MANIFEST.json", rec / "P4-data" / "DATA2_MANIFEST.json")
    d2 = json.loads((D2 / "DATA2_MANIFEST.json").read_text())["files"]
    for ds, (entry, rel, _, _) in ARCHIVES.items():
        if assets.sha256_file(D2 / rel) != d2[entry]["sha256"]:
            raise RuntimeError(f"{ds}: {rel} differs from DATA2_MANIFEST.json")
    M = notebook.find_output("anomalyvfm-repro-medical", "MEDICAL_MANIFEST.json", exclude=(SRC,))
    same_manifest(M / "MEDICAL_MANIFEST.json", rec / "M-data" / "v1" / "medical" / "MEDICAL_MANIFEST.json")
    mm = json.loads((M / "MEDICAL_MANIFEST.json").read_text())
    bad = medsets.verify(M, mm)
    if bad:
        raise RuntimeError(f"M-data output differs from its manifest: {bad}")
    raw = [p for p in Path("/kaggle/input").rglob("DataSet.zip.raw") if not p.is_relative_to(SRC)]
    if len(raw) != 1:
        raise RuntimeError(f"expected one DataSet.zip.raw (dataset {medsets.POLYP_DATASET}) in the inputs, found {raw}")
    POLYP = raw[0]
    medsets.check_polyp_file(POLYP)
    D3 = notebook.find_output("adaptclip-repro-data3", "DATA3_MANIFEST.json", exclude=(SRC,))
    same_manifest(D3 / "DATA3_MANIFEST.json", rec / "P7-data" / "DATA3_MANIFEST.json")
    d3 = json.loads((D3 / "DATA3_MANIFEST.json").read_text())["files"]
    if assets.sha256_file(D3 / "ksdd2" / "KolektorSDD2.zip") != d3["ksdd2"]["sha256"]:
        raise RuntimeError("KolektorSDD2.zip differs from DATA3_MANIFEST.json")
    DAGM = dagm_root(d3["dagm"]["list_sha256"])
    status.data["inputs"] = {"weights": str(W), "session2": str(G), "evalsets": str(E), "data2": str(D2),
                             "medical": str(M), "polyp": str(POLYP), "data3": str(D3), "dagm": str(DAGM),
                             "all_verified": True}
    status.save()

    # 3. extract, arrange, link, data check -------------------------------------------------------------------------
    status.phase("prepare")
    th = TMP / "torch_home" / "hub" / "checkpoints"
    th.mkdir(parents=True)
    (th / "radio-v2.5-l_half.pth.tar").symlink_to(W / assets.BY_KEY["radio_base"].dest)
    for run in (RUN, RUN_PRANET):
        (run / "data").mkdir(parents=True)
    for ds in ("mvtec", "visa"):
        (RUN / "data" / ds).symlink_to(E / "sets" / ds)
    for ds, (_, rel, inner, folder) in ARCHIVES.items():
        notebook.extract_archive(D2 / rel, SETS / ds)
        if inner is None:  # KolektorSDD: the folder holding kos01 ... kos50
            hits = [p.parent for p in (SETS / ds).rglob("kos01") if p.is_dir()]
            if len(hits) != 1:
                raise RuntimeError(f"{ds}: expected one folder holding kos01, found {hits}")
            root = hits[0]
        else:
            root = SETS / ds / inner
        link(RUN, folder, root)
    for key, folder in UNPACK.items():
        notebook.extract_archive(M / mm["archives"][key]["file"], SETS / folder)
    status.record("headct_layout", medsets.headct_layout(M / "headct", SETS / "headct"))
    notebook.extract_archive(POLYP, SETS / "polyp")  # figshare: CVC-ClinicDB, CVC-ColonDB, Kvasir (whole sets)
    notebook.extract_archive(D3 / "ksdd2" / "KolektorSDD2.zip", SETS / "ksdd2_zip")
    hits = [p.parent for p in (SETS / "ksdd2_zip").rglob("test") if p.is_dir() and (p.parent / "train").is_dir()]
    if len(hits) != 1:
        raise RuntimeError(f"KSDD2: expected one folder holding train/ and test/, found {hits}")
    (SETS / "ksdd2").symlink_to(hits[0])
    for folder, (kind, rel) in LINKS.items():
        link(RUN, folder, {"sets": SETS, "copy": M, "dagm": DAGM}[kind] / rel)
    link(RUN_PRANET, "polyp", SETS / "pranet" / "TestDataset")
    renv = dict(env, TORCH_HOME=str(TMP / "torch_home"), ANOMALYVFM_RADIO_DIR=str(B / "upstream" / "RADIO"))
    notebook.run([py, "-W", "ignore", "-m", "anomalyvfm_repro.setcheck", tree, WORK / "data_check.json", *CHECKED],
                 LOGS / "data_check.log", renv, cwd=RUN)
    check = json.loads((WORK / "data_check.json").read_text())
    status.record("data_check", {ds: {k: check[ds][k] for k in ("ok", "normal", "anomalous", "problems")}
                                 for ds in CHECKED})
    failed = [ds for ds in CHECKED if not check[ds]["ok"]]
    if failed:
        raise RuntimeError(f"data check failed for {failed} (see data_check.json); all 17 sets are needed")
    status.save()

    # 4. evaluations: one model per T4 ---------------------------------------------------------------------------------
    status.phase("evaluate")

    def job(gpu: str) -> None:
        name = MODELS_RUN[gpu]
        evaluate(name, *MODELS[name], DATASETS, gpu, RUN)
        evaluate(f"{name}_pranet_colondb", *MODELS[name], ["cvc_colondb"], gpu, RUN_PRANET, maps=False)

    status.data["eval_errors"] = notebook.parallel({gpu: job for gpu in MODELS_RUN})
    if status.data["eval_errors"]:
        raise RuntimeError(f"evaluation failed: {status.data['eval_errors']}")

    # 5. parity gate (registry P7-parity) ------------------------------------------------------------------------------
    status.phase("parity")
    results = B / "repo" / "ledgers" / "RESULTS.csv"
    verdicts = {}
    for name in MODELS_RUN.values():
        v = parity.gate(WORK / name / "fullmetrics.csv", name, results)
        v.pop("cvc_colondb")  # figshare masks: compared on PraNet's copy, the one GPU session 5 measured
        v["cvc_colondb"] = parity.gate(WORK / f"{name}_pranet_colondb" / "fullmetrics.csv", name, results)["cvc_colondb"]
        verdicts[name] = v
    (WORK / "parity.json").write_text(json.dumps(verdicts, indent=1))
    status.data["parity"] = {n: {ds: {k: x[k] for k in ("reference_run", "n_compared", "n_fail", "max_abs_delta_pp",
                                                         "pass")} for ds, x in v.items()} for n, v in verdicts.items()}
    status.data["parity_pass"] = all(x["pass"] for v in verdicts.values() for x in v.values()) and all(
        sorted(v) == sorted(MEASURED) for v in verdicts.values())
    index = {}
    for manifest in sorted((WORK / "maps").rglob("MAPS_MANIFEST.json")):
        index[str(manifest.relative_to(WORK))] = {"sha256": assets.sha256_file(manifest),
                                                  "bytes": sum(p.stat().st_size for p in manifest.parent.glob("*.npz"))}
    (WORK / "maps" / "MAPS_INDEX.json").write_text(json.dumps(index, indent=1) + "\n")
    status.data["maps"] = {"manifests": len(index), "gb": round(sum(x["bytes"] for x in index.values()) / 1e9, 2)}
    status.data["ok"] = status.data["parity_pass"]
    status.phase("done")
except Exception as e:  # noqa: BLE001  (recorded, then the notebook ends normally so every log is kept)
    status.data["error"] = f"{type(e).__name__}: {e}"
    status.data["traceback"] = traceback.format_exc()
    print(status.data["traceback"], flush=True)
finally:
    status.save()
    print(json.dumps({k: status.data.get(k) for k in ("ok", "phase", "error", "elapsed_s", "parity_pass")}),
          flush=True)
    os.sync()
