"""AdaptCLIP-Repro data notebook (Kaggle, CPU only, internet on): units D1 (VisA), D2 (MVTec AD), D3 (CLIP).

What it does, in order; any failed check stops it with the reason (nothing is half-saved silently):
 1. find and verify the private code bundle (every file's SHA-256 against its manifest);
 2. download the official VisA archive, the pinned VisA split file, the MVTec AD archive and the CLIP weights
    into /kaggle/working (they become this notebook's output), checking sizes and the CLIP SHA-256;
 3. extract each dataset in /tmp and write meta.json with the OFFICIAL writers, in a Python 3.12 venv with the
    pinned pandas/numpy (hashed sub-lock of env/requirements.lock.txt); counts and mask pairing are checked
    against the paper's Table 7;
 4. write DATA_MANIFEST.json (sources, sizes, SHA-256, counts, versions) next to the files.
Output (~8.1 GB, under Kaggle's 20 GB): visa/{VisA_20220922.tar, split_csv/1cls.csv, meta.json},
mvtec/{mvtec_anomaly_detection.tar.xz, meta.json}, clip/ViT-L-14-336px.pt, DATA_MANIFEST.json.
"""

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
WORK = Path("/kaggle/working")
TMP = Path("/tmp/adaptclip_data")
UV_VERSION = "0.13.8"  # same uv as on the Mac (KNOWLEDGE §4.1)


def step(msg: str) -> None:
    print(f"[{time.time() - T0:7.0f} s] {msg}", flush=True)


# 1. code bundle -------------------------------------------------------------------------------------------
manifests = [p for p in Path("/kaggle/input").rglob("MANIFEST.json")]
sys.path.insert(0, str(next(p.parent for p in manifests if "adaptclip-repro-code-bundle" in p.read_text())
                       / "repo" / "src"))
from adaptclip_repro import bundle, data, meta  # noqa: E402  (importable only after the bundle was found)

TMP.mkdir(parents=True, exist_ok=False)
# verify the read-only input, then work from a local copy with original file names (see bundle.py docstring)
BUNDLE = bundle.materialize(bundle.find_bundle(Path("/kaggle/input")), TMP / "bundle")
code = bundle.verify(BUNDLE, materialized=True)
step(f"code bundle OK: repo {code['repo_commit']}, upstream {code['upstream_commit']}")

need = sum(s["bytes"] for s in data.SOURCES.values())
for path, bytes_needed in ((WORK, need + 2**30), (Path("/tmp"), 2 * need)):
    if data.free_bytes(path) < bytes_needed:
        raise SystemExit(f"not enough disk at {path}: {data.free_bytes(path)} free, need {bytes_needed}")

# 2. downloads ---------------------------------------------------------------------------------------------
targets = {"visa": WORK / "visa" / "VisA_20220922.tar", "visa_split": WORK / "visa" / "split_csv" / "1cls.csv",
           "mvtec": WORK / "mvtec" / "mvtec_anomaly_detection.tar.xz", "clip": WORK / "clip" / "ViT-L-14-336px.pt"}
records = {}
for key, dest in targets.items():
    src = data.SOURCES[key]
    step(f"downloading {key} ({src['bytes'] / 1e9:.2f} GB)")
    records[key] = data.download(src["url"], dest, src["bytes"], src["sha256"])
    step(f"  ok {key}: sha256 {records[key]['sha256']}")

# 3. meta.json with the official writers, pinned pandas ------------------------------------------------------
subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"uv=={UV_VERSION}"], check=True)
lock = (BUNDLE / "repo" / "env" / "requirements.lock.txt").read_text()
sublock = TMP / "meta-requirements.txt"
sublock.write_text(data.lock_subset(lock, ["numpy", "pandas", "python-dateutil", "pytz", "six", "tzdata"]))
venv = TMP / "venv"
subprocess.run(["uv", "venv", "--python", "3.12", str(venv)], check=True)
subprocess.run(["uv", "pip", "sync", "--python", str(venv / "bin" / "python"), "--require-hashes", str(sublock)],
               check=True)
env = dict(os.environ, PYTHONPATH=str(BUNDLE / "repo" / "src"))
counts = {}
for dataset in ("visa", "mvtec"):
    step(f"extracting {dataset}")
    root = data.prepare_root(dataset, targets[dataset], TMP / "extract", split_csv=targets["visa_split"])
    step(f"writing meta.json for {dataset} at root {root}")
    out = subprocess.run([str(venv / "bin" / "python"), "-m", "adaptclip_repro.meta", dataset, "--root", str(root),
                          "--upstream", str(BUNDLE / "upstream")], env=env, check=True, capture_output=True, text=True)
    print(out.stdout, flush=True)
    counts[dataset] = meta.count_meta(json.loads((root / "meta.json").read_text()))
    shutil.copyfile(root / "meta.json", WORK / dataset / "meta.json")
    records[f"{dataset}_meta"] = {"file": f"{dataset}/meta.json", "sha256": data.sha256_of(WORK / dataset / "meta.json"),
                                  "root_inside_archive": str(root.relative_to(TMP / "extract" / dataset))}
    shutil.rmtree(TMP / "extract" / dataset)  # free /tmp before the next dataset

# 4. manifest ----------------------------------------------------------------------------------------------
pandas_version = subprocess.run([str(venv / "bin" / "python"), "-c", "import pandas; print(pandas.__version__)"],
                                check=True, capture_output=True, text=True).stdout.strip()
manifest = {"kind": "adaptclip-repro-data", "repo_commit": code["repo_commit"], "files": records, "counts": counts,
            "python": platform.python_version(), "meta_venv_pandas": pandas_version,
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seconds": round(time.time() - T0)}
(WORK / "DATA_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
step("DONE: " + json.dumps(counts))
