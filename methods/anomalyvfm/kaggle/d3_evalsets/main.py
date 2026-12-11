"""AnomalyVFM-Repro D3 test-set notebook (Kaggle, CPU only). Registry entry: D3-evalsets.

What it does, in order (results in STATUS.json; a failed step stops the notebook with its reason):
 1. verify and materialize the code bundle; build the locked venv and the patched AnomalyVFM tree;
 2. find AdaptCLIP-Repro's data output (attached read-only, DECISIONS 2026-11-29) and re-check the SHA-256 of the
    MVTec AD archive, the VisA archive and the pinned VisA split (K§3.3);
 3. MVTec AD: extract, check every defective test image has its mask and the totals 467 good / 1,258 defective,
    keep <cls>/test and <cls>/ground_truth under /kaggle/working/sets/mvtec;
 4. VisA: extract, re-organise with spot-diff's own script into the 1cls layout (counts checked against the split:
    962 normal / 1,200 anomalous test images), keep test and ground_truth under /kaggle/working/sets/visa;
 5. read every test sample through AnomalyVFM's own dataset classes (patched root only, patch 0001);
 6. write EVALSETS_MANIFEST.json (counts, per-file SHA-256, source hashes).
The data root /kaggle/working/sets (later /kaggle/input/notebooks/.../sets) has no train/test/good/bad (K§2.1).
"""

import hashlib
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

WORK = Path("/kaggle/working")
LOGS, SETS = WORK / "logs", WORK / "sets"
TMP = Path("/tmp/vfm")

manifests = list(Path("/kaggle/input").rglob("MANIFEST.json"))
SRC = next(p.parent for p in manifests if "anomalyvfm-repro-code-bundle" in p.read_text())
sys.path.insert(0, str(SRC / "repo" / "src"))
from anomalyvfm_repro import assets, evalsets, notebook, visa  # noqa: E402  (importable only after this)

status = notebook.Status(WORK)
try:
    # 1. code and environment ------------------------------------------------------------------------------
    status.phase("bundle")
    TMP.mkdir(parents=True, exist_ok=False)
    B, code = notebook.materialize_bundle(TMP)
    status.data["repo_commit"], status.data["upstream"] = code["repo_commit"], code["upstream"]
    visa.check_data_root(SETS)
    status.phase("venv")
    py, env = notebook.venv(B, TMP, LOGS)
    tree = notebook.patched_tree(py, env, B, TMP, LOGS)

    # 2. archives from AdaptCLIP-Repro's data output -------------------------------------------------------
    status.phase("archives")
    A = notebook.find_output("adaptclip-repro-data", "DATA_MANIFEST.json", exclude=(SRC,))
    files = {}
    for key, (rel, nbytes, sha) in evalsets.ARCHIVES.items():
        path = A / rel
        if path.stat().st_size != nbytes or assets.sha256_file(path) != sha:
            raise RuntimeError(f"{path} does not match K§3.3 (size {path.stat().st_size}, expected {nbytes})")
        files[key] = path
    status.data["archives_input"] = str(A)

    # 3. MVTec AD -------------------------------------------------------------------------------------------
    status.phase("mvtec")
    (TMP / "x" / "mvtec").mkdir(parents=True)
    notebook.run(["tar", "-xJf", files["mvtec"], "-C", TMP / "x" / "mvtec"], LOGS / "extract_mvtec.log")
    mroot = evalsets.find_root(TMP / "x" / "mvtec", "bottle/ground_truth")
    mcounts = evalsets.mvtec_test_counts(mroot)
    mtotal = {k: sum(c[k] for c in mcounts.values()) for k in ("good", "defective")}
    if mtotal != evalsets.MVTEC_TEST:
        raise RuntimeError(f"MVTec AD test counts {mtotal} != official {evalsets.MVTEC_TEST}")
    status.data["mvtec"] = {"per_class": {c: dict(v) for c, v in mcounts.items()}, "total": mtotal,
                            "files_copied": evalsets.copy_test_split(mroot, SETS / "mvtec", evalsets.MVTEC_CLASSES)}
    shutil.rmtree(TMP / "x" / "mvtec")
    status.save()

    # 4. VisA (spot-diff's script, in the venv: pinned Pillow/numpy write the binarised masks) --------------
    status.phase("visa")
    (TMP / "x" / "visa").mkdir(parents=True)
    notebook.run(["tar", "-xf", files["visa"], "-C", TMP / "x" / "visa"], LOGS / "extract_visa.log")
    vroot = evalsets.find_root(TMP / "x" / "visa", "candle/Data/Masks/Anomaly")
    notebook.run([py, "-m", "anomalyvfm_repro.visa", "--visa-root", vroot, "--split-csv", files["visa_split"],
                  "--save-folder", TMP / "visa_1cls"], LOGS / "visa_prepare.log", env)
    status.data["visa"] = {"files_copied": evalsets.copy_test_split(TMP / "visa_1cls" / "1cls", SETS / "visa",
                                                                    visa.CLASSES)}
    shutil.rmtree(TMP / "x" / "visa")
    shutil.rmtree(TMP / "visa_1cls")
    status.save()

    # 5. every sample through the official loaders ---------------------------------------------------------
    status.phase("loaders")
    r = notebook.run([py, "-W", "ignore", "-m", "anomalyvfm_repro.evalsets", tree, SETS, WORK / "loader_check.json",
                      "mvtec_ad", "visa"], LOGS / "loader_check.log", env, cwd=tree)
    summary = notebook.last_json(r)
    status.data["loaders"] = summary
    expected = {"mvtec_ad": {"n": 1725, "anomalous": 1258}, "visa": {"n": 2162, "anomalous": 1200}}
    if summary != expected:
        raise RuntimeError(f"official loaders read {summary}, expected {expected}")

    # 6. manifest -------------------------------------------------------------------------------------------
    status.phase("manifest")
    per_file = {p.relative_to(SETS).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(SETS.rglob("*")) if p.is_file()}
    tree_hash = hashlib.sha256("".join(f"{k} {v}\n" for k, v in per_file.items()).encode()).hexdigest()
    (WORK / "EVALSETS_MANIFEST.json").write_text(json.dumps({
        "kind": "anomalyvfm-repro-evalsets", "repo_commit": code["repo_commit"], "data_root": "sets",
        "sources": {k: v[2] for k, v in evalsets.ARCHIVES.items()}, "mvtec": status.data["mvtec"],
        "visa": status.data["visa"], "loaders": summary, "n_files": len(per_file), "tree_sha256": tree_hash,
        "files": per_file, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1) + "\n")
    status.data["tree_sha256"], status.data["n_files"] = tree_hash, len(per_file)
    shutil.rmtree(TMP)
    status.data["ok"] = True
    status.phase("done")
except Exception as e:  # noqa: BLE001  (recorded, then the notebook ends normally so every log is kept)
    status.data["error"] = f"{type(e).__name__}: {e}"
    status.data["traceback"] = traceback.format_exc()
    print(status.data["traceback"], flush=True)
finally:
    status.save()
    print(json.dumps({k: status.data.get(k) for k in ("ok", "phase", "error", "elapsed_s")}), flush=True)
