"""AdaptCLIP-Repro data notebook data3 (Kaggle, CPU only, internet on): Phase 7 KSDD2 and DAGM.

Registry entry P7-data. In order; any failed check stops it with the reason:
 1. find and verify the private code bundle (every file's SHA-256 against its manifest);
 2. download KolektorSDD2.zip from vicos.si (size checked), record its SHA-256, extract it, write meta.json
    (adaptclip_repro.meta.write_ksdd2_meta: defective = non-empty _GT mask) and check counts (vicos.si page:
    test 894 + 110, train normals 2,085) and mask pairing;
 3. DAGM 2007 from the attached Kaggle dataset (owner 2026-12-07; read only, never copied): write meta.json
    (Labels.txt per split) and check counts (8,050 test = 7,000 + 1,050; 7,000 train normals) and pairing;
    record the SHA-256 of the sorted list of (path, size) of every file used;
 4. write DATA3_MANIFEST.json. Output (~0.9 GB): ksdd2/{KolektorSDD2.zip, meta.json}, dagm/meta.json, manifest.
Runs in Kaggle's own Python: the writers need only numpy and Pillow, which it has.
"""

import json
import platform
import sys
import time
import zipfile
from pathlib import Path

T0 = time.time()
WORK = Path("/kaggle/working")
TMP = Path("/tmp/adaptclip_data3")


def step(msg: str) -> None:
    print(f"[{time.time() - T0:7.0f} s] {msg}", flush=True)


manifests = [p for p in Path("/kaggle/input").rglob("MANIFEST.json")]
sys.path.insert(0, str(next(p.parent for p in manifests if "adaptclip-repro-code-bundle" in p.read_text())
                       / "repo" / "src"))
from adaptclip_repro import bundle, data, meta  # noqa: E402  (importable only after the bundle was found)

TMP.mkdir(parents=True, exist_ok=False)
BUNDLE = bundle.materialize(bundle.find_bundle(Path("/kaggle/input")), TMP / "bundle")
code = bundle.verify(BUNDLE, materialized=True)
step(f"code bundle OK: repo {code['repo_commit']}")
records, counts = {}, {}

# 2. KSDD2 ---------------------------------------------------------------------------------------------------
src = data.KSDD2_SOURCE
step(f"downloading KSDD2 ({src['bytes'] / 1e9:.2f} GB)")
records["ksdd2"] = data.download(src["url"], WORK / "ksdd2" / src["file"], src["bytes"], src["sha256"])
step(f"  ok: sha256 {records['ksdd2']['sha256']}")
with zipfile.ZipFile(WORK / "ksdd2" / src["file"]) as z:
    bad = [n for n in z.namelist() if n.startswith("/") or ".." in Path(n).parts]
    if bad:
        raise SystemExit(f"unsafe zip members: {bad[:5]}")
    z.extractall(TMP / "ksdd2")
root = data.find_root_with(TMP / "ksdd2", ("train", "test"))
for copy, original in meta.KSDD2_DUPLICATES.items():  # skipped by the writer only if they are true copies
    if (root / copy).read_bytes() != (root / original).read_bytes():
        raise SystemExit(f"{copy} differs from {original}")
info = meta.write_ksdd2_meta(root)
counts["ksdd2"] = meta.check_meta("ksdd2", info, root)
(WORK / "ksdd2" / "meta.json").write_bytes((root / "meta.json").read_bytes())
records["ksdd2_meta"] = {"file": "ksdd2/meta.json", "sha256": data.sha256_of(WORK / "ksdd2" / "meta.json"),
                         "root_inside_archive": str(root.relative_to(TMP / "ksdd2"))}
step(f"  ksdd2 counts {counts['ksdd2']}")

# 3. DAGM ----------------------------------------------------------------------------------------------------
droot, copies = data.dagm_root(Path("/kaggle/input"))  # two identical trees in the Kaggle copy (data3-v2)
step(f"DAGM root {droot}")
linked = data.link_dagm(droot, TMP / "dagm")  # writable folder of links to the read-only class folders
label_counts = meta.dagm_label_counts(linked)
meta.check_dagm_description(label_counts)  # per-class totals and the 50/50 image split, as the description states
info = meta.write_dagm_meta(linked)
counts["dagm"] = meta.check_meta("dagm", info, linked)
(WORK / "dagm").mkdir()
(WORK / "dagm" / "meta.json").write_bytes((linked / "meta.json").read_bytes())
records["dagm"] = {"kaggle_dataset": data.DAGM_KAGGLE, "root": str(droot), **copies[str(droot)],
                   "copies": copies}
records["dagm_labels"] = label_counts
records["dagm_meta"] = {"file": "dagm/meta.json", "sha256": data.sha256_of(WORK / "dagm" / "meta.json")}
step(f"  dagm counts {counts['dagm']}; {records['dagm']['files']} files")

# 4. manifest --------------------------------------------------------------------------------------------------
manifest = {"kind": "adaptclip-repro-data3", "repo_commit": code["repo_commit"], "files": records, "counts": counts,
            "python": platform.python_version(),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - T0)}
(WORK / "DATA3_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
step("DONE: " + json.dumps(counts))
