"""AdaptCLIP-Repro data notebook data2 (Kaggle, CPU only, internet on): Phase 5 small industrial datasets.

Registry entry P5-industrial-data. What it does, in order; any failed check stops it with the reason:
 1. find and verify the private code bundle (every file's SHA-256 against its manifest);
 2. download BTAD, KolektorSDD and DTD-Synthetic from their original sources (sizes checked) and copy MPDD from
    its authors' shared OneDrive folder (every file's size checked; file count and total size checked);
 3. in a Python 3.12 venv with the pinned numpy / OpenCV / scikit-learn (hashed sub-lock of
    env/requirements.lock.txt): cut KolektorSDD into the paper's KSDD strips (adaptclip_repro.ksdd), then write
    meta.json for each dataset and check it against Table 7 (counts) and by mask name (pairing);
 4. write DATA2_MANIFEST.json (sources, sizes, SHA-256, counts, versions) next to the files.
Output (~3.6 GB, under Kaggle's 20 GB): btad/{btad.zip, meta.json}, mpdd/{mpdd.tar, MPDD_FILES.json, meta.json},
ksdd/{KolektorSDD.zip, ksdd_prepared.tar, meta.json}, dtd/{DTD-Synthetic.zip, meta.json}, DATA2_MANIFEST.json.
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
TMP = Path("/tmp/adaptclip_data2")
UV_VERSION = "0.13.8"  # same uv as on the Mac (KNOWLEDGE §4.1)
# tar options that make the archive depend only on the files (sorted names, fixed times and owners)
REPRO_TAR = ["--sort=name", "--mtime=@0", "--owner=0", "--group=0", "--numeric-owner"]


def step(msg: str) -> None:
    print(f"[{time.time() - T0:7.0f} s] {msg}", flush=True)


# 1. code bundle -------------------------------------------------------------------------------------------
manifests = [p for p in Path("/kaggle/input").rglob("MANIFEST.json")]
sys.path.insert(0, str(next(p.parent for p in manifests if "adaptclip-repro-code-bundle" in p.read_text())
                       / "repo" / "src"))
from adaptclip_repro import bundle, data, meta  # noqa: E402  (importable only after the bundle was found)

TMP.mkdir(parents=True, exist_ok=False)
BUNDLE = bundle.materialize(bundle.find_bundle(Path("/kaggle/input")), TMP / "bundle")
code = bundle.verify(BUNDLE, materialized=True)
step(f"code bundle OK: repo {code['repo_commit']}, upstream {code['upstream_commit']}")

need = sum(s["bytes"] for s in data.EXTRA_SOURCES.values()) + data.MPDD_BYTES
for path, bytes_needed in ((WORK, need + 2**30), (Path("/tmp"), 3 * need)):
    if data.free_bytes(path) < bytes_needed:
        raise SystemExit(f"not enough disk at {path}: {data.free_bytes(path)} free, need {bytes_needed}")

# 2. downloads ---------------------------------------------------------------------------------------------
records = {}
for key, src in data.EXTRA_SOURCES.items():
    step(f"downloading {key} ({src['bytes'] / 1e9:.2f} GB)")
    records[key] = data.download(src["url"], WORK / key / src["file"], src["bytes"], src["sha256"])
    step(f"  ok {key}: sha256 {records[key]['sha256']}")
step(f"copying MPDD from its shared folder ({data.MPDD_BYTES / 1e9:.2f} GB)")
mpdd_files = data.download_sharepoint_folder(data.MPDD_SHARE, data.MPDD_SITE, data.MPDD_FOLDER, TMP / "mpdd_src" / "MPDD")
total = sum(r["bytes"] for r in mpdd_files)
if (len(mpdd_files), total) != (data.MPDD_FILES, data.MPDD_BYTES):
    raise SystemExit(f"MPDD: {len(mpdd_files)} files / {total} bytes, expected {data.MPDD_FILES} / {data.MPDD_BYTES}")
(WORK / "mpdd").mkdir()
(WORK / "mpdd" / "MPDD_FILES.json").write_text(json.dumps(mpdd_files, indent=0) + "\n")
subprocess.run(["tar", "-cf", str(WORK / "mpdd" / "mpdd.tar"), *REPRO_TAR, "-C", str(TMP / "mpdd_src"), "MPDD"],
               check=True)
shutil.rmtree(TMP / "mpdd_src")
records["mpdd"] = {"url": data.MPDD_SHARE, "file": "mpdd.tar", "files": len(mpdd_files), "bytes_of_files": total,
                   "sha256": data.sha256_of(WORK / "mpdd" / "mpdd.tar"),
                   "file_list_sha256": data.sha256_of(WORK / "mpdd" / "MPDD_FILES.json")}
step(f"  ok mpdd: {len(mpdd_files)} files, tar sha256 {records['mpdd']['sha256']}")

# 3. venv, KSDD strips, meta.json ---------------------------------------------------------------------------
subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"uv=={UV_VERSION}"], check=True)
lock = (BUNDLE / "repo" / "env" / "requirements.lock.txt").read_text()
sublock = TMP / "prep-requirements.txt"
sublock.write_text(data.lock_subset(lock, ["numpy", "opencv-python-headless", "scikit-learn", "scipy", "joblib",
                                           "threadpoolctl"]))
venv = TMP / "venv"
subprocess.run(["uv", "venv", "--python", "3.12", str(venv)], check=True)
subprocess.run(["uv", "pip", "sync", "--python", str(venv / "bin" / "python"), "--require-hashes", str(sublock)],
               check=True)
vpy = str(venv / "bin" / "python")
env = dict(os.environ, PYTHONPATH=str(BUNDLE / "repo" / "src"))

step("cutting KolektorSDD into KSDD strips")
raw = data.extract(WORK / "ksdd" / "KolektorSDD.zip", TMP / "ksdd_raw", data.MARKERS["ksdd_raw"])
out = subprocess.run([vpy, "-m", "adaptclip_repro.ksdd", "--src", str(raw), "--dst", str(TMP / "ksdd_prep" / "ksdd")],
                     env=env, check=True, capture_output=True, text=True)
records["ksdd_strips"] = json.loads(out.stdout.strip().splitlines()[-1])
subprocess.run(["tar", "-cf", str(WORK / "ksdd" / "ksdd_prepared.tar"), *REPRO_TAR, "-C", str(TMP / "ksdd_prep"),
                "ksdd"], check=True)
shutil.rmtree(TMP / "ksdd_raw")
shutil.rmtree(TMP / "ksdd_prep")
records["ksdd_prepared"] = {"file": "ksdd/ksdd_prepared.tar", "sha256": data.sha256_of(WORK / "ksdd" / "ksdd_prepared.tar")}
step(f"  ok ksdd strips: {records['ksdd_strips']}")

archives = {"btad": WORK / "btad" / "btad.zip", "mpdd": WORK / "mpdd" / "mpdd.tar",
            "dtd": WORK / "dtd" / "DTD-Synthetic.zip", "ksdd": WORK / "ksdd" / "ksdd_prepared.tar"}
counts = {}
for dataset, archive in archives.items():
    step(f"extracting {dataset}")
    root = data.prepare_root(dataset, archive, TMP / "extract")
    step(f"writing meta.json for {dataset} at root {root}")
    out = subprocess.run([vpy, "-m", "adaptclip_repro.meta", dataset, "--root", str(root), "--upstream",
                          str(BUNDLE / "upstream")], env=env, check=True, capture_output=True, text=True)
    print(out.stdout, flush=True)
    counts[dataset] = meta.count_meta(json.loads((root / "meta.json").read_text()))
    shutil.copyfile(root / "meta.json", WORK / dataset / "meta.json")
    records[f"{dataset}_meta"] = {"file": f"{dataset}/meta.json", "sha256": data.sha256_of(WORK / dataset / "meta.json"),
                                  "root_inside_archive": str(root.relative_to(TMP / "extract" / dataset))}
    shutil.rmtree(TMP / "extract" / dataset)
# GPU notebooks look files up by dataset name: the archive each one extracts
records["ksdd_download"] = records.pop("ksdd")
records["ksdd"] = dict(records["ksdd_prepared"], note="KolektorSDD cut by adaptclip_repro.ksdd (see ksdd_download)")

# 4. manifest ----------------------------------------------------------------------------------------------
versions = subprocess.run([vpy, "-c", "import cv2, numpy, sklearn; print(cv2.__version__, numpy.__version__, "
                           "sklearn.__version__)"], check=True, capture_output=True, text=True).stdout.split()
manifest = {"kind": "adaptclip-repro-data2", "repo_commit": code["repo_commit"], "files": records, "counts": counts,
            "python": platform.python_version(), "prep_venv": dict(zip(("opencv", "numpy", "scikit-learn"), versions)),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - T0)}
(WORK / "DATA2_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
step("DONE: " + json.dumps(counts))
