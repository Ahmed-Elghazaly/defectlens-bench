"""AnomalyVFM-Repro medical data notebook (Kaggle, CPU only, internet on). Registry entry: M-data.

What it does, in order (results in STATUS.json; a failed check stops the notebook with its reason):
 1. find and verify the private code bundle (every file's SHA-256);
 2. download the five archives of anomalyvfm_repro.medsets.ARCHIVES from their sources into this notebook's output
    (/kaggle/working/medical, about 1.0 GB), each checked for its registered size; SHA-256 computed and recorded;
 3. record what each archive holds (folders, file counts, suffixes) and that no member escapes its folder;
 4. copy BrainMRI, Br35H and HeadCT from the Kaggle datasets their authors published (attached as inputs), with
    per-file SHA-256 and the registered file counts;
 5. write MEDICAL_MANIFEST.json (sources, sizes, hashes, listings, copies).
GPU session 5 attaches this output read-only; the layout for the loaders is made there (registry M-eval).
"""

import json
import sys
import time
import traceback
from pathlib import Path

T0 = time.time()
WORK = Path("/kaggle/working")
OUT = WORK / "medical"
TMP = Path("/tmp/vfm")
status = {"ok": False, "phase": "start", "steps": {}}


def save() -> None:
    status["elapsed_s"] = round(time.time() - T0)
    (WORK / "STATUS.json").write_text(json.dumps(status, indent=1))


def phase(name: str) -> None:
    status["phase"] = name
    status["steps"][name] = {"start_s": round(time.time() - T0)}
    save()
    print(f"\n===== [{time.time() - T0:7.0f} s] {name} =====", flush=True)


def input_root(slug: str, src: Path) -> Path:
    """The mounted folder of a Kaggle dataset input: the one directory named after its slug (code bundle excluded)."""
    name = slug.split("/")[1]
    hits = [p for p in Path("/kaggle/input").rglob(name) if p.is_dir() and not p.is_relative_to(src)]
    if len(hits) != 1:
        raise RuntimeError(f"expected one input folder named {name}, found {hits}")
    return hits[0]


try:
    phase("bundle")
    manifests = [p for p in Path("/kaggle/input").rglob("MANIFEST.json")]
    SRC = next(p.parent for p in manifests if "anomalyvfm-repro-code-bundle" in p.read_text())
    sys.path.insert(0, str(SRC / "repo" / "src"))
    from anomalyvfm_repro import assets, medsets, notebook  # noqa: E402  (importable only after the bundle is found)

    B, code_manifest = notebook.materialize_bundle(TMP)
    status["repo_commit"] = code_manifest["repo_commit"]
    save()

    phase("download")
    OUT.mkdir(parents=True)
    status["archives"] = {}
    for a in medsets.ARCHIVES:
        status["archives"][a.key] = {**assets.download(a, OUT, tries=4, timeout=300.0), "url": a.url}
        save()

    phase("listings")
    status["listings"] = {a.key: medsets.zip_listing(OUT / a.dest) for a in medsets.ARCHIVES}
    unsafe = {k: v["unsafe_members"] for k, v in status["listings"].items() if v["unsafe_members"]}
    if unsafe:
        raise RuntimeError(f"archive members that leave their folder: {unsafe}")
    save()

    phase("copies")
    status["copies"] = {}
    for ds, (slug, parts) in medsets.KAGGLE_COPIES.items():
        src = input_root(slug, SRC)
        status["copies"][ds] = {"kaggle_dataset": slug, "parts": medsets.copy_parts(src, parts, OUT / ds)}
        save()
    problems = medsets.check_counts({ds: v["parts"] for ds, v in status["copies"].items()})
    if problems:
        raise RuntimeError(f"copies differ from the published file lists: {problems}")

    phase("manifest")
    medsets.write_manifest(OUT / "MEDICAL_MANIFEST.json", {
        "repo_commit": status["repo_commit"], "archives": status["archives"], "listings": status["listings"],
        "copies": status["copies"], "python": sys.version.split()[0],
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    status["ok"] = True
    phase("done")
except Exception as e:  # noqa: BLE001  (recorded, then the notebook ends normally so every log is kept)
    status["error"] = f"{type(e).__name__}: {e}"
    status["traceback"] = traceback.format_exc()
    print(status["traceback"], flush=True)
finally:
    save()
    print(json.dumps({k: status.get(k) for k in ("ok", "phase", "error", "elapsed_s")}), flush=True)
