"""Download the official data and weights with size/hash checks, and extract the archives to dataset roots.

Why: the data notebook (CPU) and every GPU notebook must start from byte-identical official files, so every file
is checked against the size the server reported on 2026-11-22 (and its SHA-256 where the source publishes one;
otherwise our own SHA-256 is recorded once and checked ever after). Extraction finds each dataset root by a marker
folder, and stops if the marker is missing or found twice, so a changed archive layout cannot go unnoticed.
"""

import hashlib
import http.cookiejar
import json
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

SPOT_DIFF_SHA = "2a692ab575001cbde74d402d897a7286086c6199"  # amazon-science/spot-diff, pinned (KNOWLEDGE §3.2)

# Official sources (KNOWLEDGE §2.6, §3.1, §3.2). bytes = Content-Length on 2026-11-22.
SOURCES = {
    "visa": {"url": "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar",
             "file": "VisA_20220922.tar", "bytes": 1_929_840_640, "sha256": None},
    "visa_split": {"url": f"https://raw.githubusercontent.com/amazon-science/spot-diff/{SPOT_DIFF_SHA}/split_csv/1cls.csv",
                   "file": "1cls.csv", "bytes": 660_329, "sha256": None},
    "mvtec": {"url": "https://www.mydrive.ch/shares/163178/c8212c2166a9e4dfe22dd1bed476a345/download/"
                     "420938113-1629960298/mvtec_anomaly_detection.tar.xz",
              "file": "mvtec_anomaly_detection.tar.xz", "bytes": 5_264_982_680, "sha256": None},
    "clip": {"url": "https://openaipublic.azureedge.net/clip/models/"
                    "3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt",
             "file": "ViT-L-14-336px.pt", "bytes": 934_088_680,
             "sha256": "3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02"},
}

# Phase 5 sources (small industrial group, owner decision 2026-11-30; KNOWLEDGE §3.3). bytes = Content-Length
# read on 2026-11-30. DTD-Synthetic: the authors' Google Drive folder named in their WACV 2023 paper (footnote 1),
# file DTD-Synthetic.zip; `confirm=t` skips Drive's "cannot scan for viruses" page for files over 100 MB.
EXTRA_SOURCES = {
    "btad": {"url": "https://avires.dimi.uniud.it/papers/btad/btad.zip", "file": "btad.zip",
             "bytes": 1_229_193_337, "sha256": None},
    "ksdd": {"url": "https://data.vicos.si/datasets/KSDD/KolektorSDD.zip", "file": "KolektorSDD.zip",
             "bytes": 101_831_129, "sha256": None},
    "dtd": {"url": "https://drive.usercontent.google.com/download?id=1_8Puv1Hh0lpISDGx683_077NLkrWNhLE"
                   "&export=download&confirm=t", "file": "DTD-Synthetic.zip", "bytes": 356_827_011, "sha256": None},
}
# Phase 7 (DECISIONS 2026-12-07): KolektorSDD2 from its publisher (go.vicos.si/kolektorsdd2 redirects here; size =
# HTTP Content-Length on 2026-12-07); DAGM 2007 is the attached Kaggle dataset below (5.90 GB, never downloaded).
KSDD2_SOURCE = {"url": "https://data.vicos.si/datasets/KSDD/KolektorSDD2.zip", "file": "KolektorSDD2.zip",
                "bytes": 853_126_555,  # SHA-256 first measured in data3-v1 (Kaggle, 2026-12-07); later downloads must match
                "sha256": "edcdb486809b24f1d17b785e30c52fafc5999554dd5fe18ddf77b61ceb6f36a8"}
DAGM_KAGGLE = "mhskjelvareid/dagm-2007-competition-dataset-optical-inspection"


def find_root_with(search_root: Path, children: tuple[str, ...]) -> Path:
    """The single folder under search_root holding every name in `children` (e.g. train/ and test/); raises
    unless exactly one exists, so a second copy can never be picked silently."""
    found = sorted({p.parent for p in search_root.rglob(children[0])
                    if p.is_dir() and all((p.parent / c).exists() for c in children)})
    if len(found) != 1:
        raise FileNotFoundError(f"need one folder holding {children} under {search_root}; found {found}")
    return found[0]


def link_dagm(dagm_root: Path, dest: Path) -> Path:
    """dest/Class<n> -> dagm_root/Class<n> for the 10 classes: meta.json can then be written next to them (the
    attached Kaggle dataset is read-only). Returns dest."""
    classes = sorted(p.name for p in dagm_root.iterdir() if p.is_dir() and p.name.startswith("Class"))
    if sorted(classes) != sorted(f"Class{i}" for i in range(1, 11)):
        raise FileNotFoundError(f"{dagm_root}: expected Class1..Class10, found {classes}")
    dest.mkdir(parents=True)
    for cls in classes:
        (dest / cls).symlink_to(dagm_root / cls, target_is_directory=True)
    return dest


def dagm_list_record(dagm_root: Path) -> dict:
    """Files, bytes and the SHA-256 of the sorted "<path>\t<size>\n" lines of every file in the 10 class folders
    (sizes, not contents: hashing 5.9 GB in every GPU session would cost minutes; data3 and the GPU notebooks use the
    same record, so a changed or missing file is still caught)."""
    files = sorted((p.relative_to(dagm_root).as_posix(), p.stat().st_size) for p in dagm_root.rglob("*")
                   if p.is_file() and p.relative_to(dagm_root).parts[0].startswith("Class"))
    listing = "".join(f"{name}\t{size}\n" for name, size in files)
    return {"files": len(files), "bytes": sum(s for _, s in files),
            "list_sha256": hashlib.sha256(listing.encode()).hexdigest()}


def dagm_root(search_root: Path) -> tuple[Path, dict]:
    """The DAGM root (folder holding Class1..Class10) to use, and the record of every copy found.

    The Kaggle copy holds two trees (DAGM_KaggleUpload/ and dagm_kaggleupload/DAGM_KaggleUpload/, data3-v2). Every
    copy must have the same file list (names and sizes, dagm_list_record); then the shortest path is used. Copies
    that differ stop the run: choosing one would be a silent decision."""
    found = sorted({p.parent for p in search_root.rglob("Class1")
                    if p.is_dir() and (p.parent / "Class10").is_dir()}, key=lambda p: (len(p.parts), str(p)))
    if not found:
        raise FileNotFoundError(f"no folder holding Class1 and Class10 under {search_root}")
    records = {str(p): dagm_list_record(p) for p in found}
    if len({r["list_sha256"] for r in records.values()}) != 1:
        raise RuntimeError(f"DAGM copies differ: {records}")
    return found[0], records


# MPDD is published only as a shared OneDrive folder (github.com/stepanje/MPDD README "Download link"). The guest
# link grants an anonymous session cookie; SharePoint's REST API then lists and serves the files (checked
# 2026-11-30: 1,628 PNG files, 1,824,764,281 bytes, counts = Table 7).
MPDD_SHARE = ("https://vutbr-my.sharepoint.com/:f:/g/personal/xjezek16_vutbr_cz/"
              "EhHS_ufVigxDo3MC6Lweau0BVMuoCmhMZj6ddamiQ7-FnA?e=oHKCxI")
MPDD_SITE = "https://vutbr-my.sharepoint.com/personal/xjezek16_vutbr_cz"
MPDD_FOLDER = "/personal/xjezek16_vutbr_cz/Documents/MPDD"
MPDD_FILES, MPDD_BYTES = 1628, 1_824_764_281

# A path that exists exactly once inside each extracted dataset; its parent chain gives the dataset root.
MARKERS = {"visa": "candle/Data/Images/Normal", "mvtec": "bottle/train/good", "btad": "01/train/ok",
           "mpdd": "bracket_black/train/good", "dtd": "Blotchy_099/train/good",
           "ksdd": "electrical commutators/train/good", "ksdd_raw": "kos01",
           # medical archives: figshare's Polyp DataSet.zip (also CVC-ClinicDB, CVC-ColonDB, CVC-300) and EndoTect
           "polyp": "Kvasir/images", "endo": "EndoTect_2020_Segmentation_Test_Dataset/images"}


def sha256_of(path: Path) -> str:
    """Hex SHA-256 in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path, expected_bytes: int, expected_sha256: str | None = None, tries: int = 3) -> dict:
    """Stream `url` to `dest`; check the size (and hash if known); retry on network errors; return a record."""
    if dest.exists():
        raise FileExistsError(f"{dest} exists; downloads always go to a fresh path")
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error = None
    for attempt in range(1, tries + 1):
        partial = dest.with_name(dest.name + ".partial")
        digest, size, t0 = hashlib.sha256(), 0, time.perf_counter()
        try:
            with urllib.request.urlopen(url, timeout=120) as response, open(partial, "wb") as out:
                for chunk in iter(lambda: response.read(1 << 20), b""):
                    out.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
        except OSError as error:  # network trouble: retry; a wrong file is NOT retried (checked below)
            last_error = error
            partial.unlink(missing_ok=True)
            time.sleep(10 * attempt)
            continue
        if size != expected_bytes:
            partial.unlink()
            raise ValueError(f"{url}: got {size} bytes, expected {expected_bytes}")
        sha = digest.hexdigest()
        if expected_sha256 and sha != expected_sha256:
            partial.unlink()
            raise ValueError(f"{url}: SHA-256 {sha}, expected {expected_sha256}")
        partial.rename(dest)
        return {"url": url, "file": dest.name, "bytes": size, "sha256": sha, "attempts": attempt,
                "seconds": round(time.perf_counter() - t0, 1)}
    raise RuntimeError(f"{url}: download failed {tries} times, last error: {last_error}")


def find_root(extracted: Path, marker: str) -> Path:
    """The single folder R under `extracted` (depth <= 2) such that R/marker exists."""
    candidates = [extracted] + [p for p in extracted.iterdir() if p.is_dir()]
    candidates += [q for p in candidates[1:] for q in p.iterdir() if q.is_dir()]
    roots = [c for c in candidates if (c / marker).is_dir()]
    if len(roots) != 1:
        raise RuntimeError(f"expected exactly one dataset root containing {marker} under {extracted}, found {roots}")
    return roots[0]


def extract(archive: Path, dest: Path, marker: str) -> Path:
    """Extract a .zip (Python's zipfile, which refuses paths leaving dest) or a .tar / .tar.xz (system tar: fast,
    multi-core xz where available); return the root."""
    if dest.exists():
        raise FileExistsError(f"{dest} exists; extraction always goes to a fresh folder")
    dest.mkdir(parents=True)
    if archive.suffix == ".zip" or zipfile.is_zipfile(archive):  # by content: a .zip stored as .raw on Kaggle
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    else:
        subprocess.run(["tar", "-xf", str(archive), "-C", str(dest)], check=True)
    return find_root(dest, marker)


def download_sharepoint_folder(share_url: str, site: str, folder: str, dest: Path, tries: int = 3) -> list[dict]:
    """Copy a shared OneDrive/SharePoint folder to dest (same relative paths); return one record per file.

    Each file's size is checked against the size the server lists; sizes and SHA-256 are returned for the manifest.
    """
    if dest.exists():
        raise FileExistsError(f"{dest} exists; downloads always go to a fresh path")
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    opener.open(share_url, timeout=120).read()  # sets the guest session cookie (FedAuth)

    def api(path: str, what: str):
        url = f"{site}/_api/web/GetFolderByServerRelativeUrl('{urllib.parse.quote(path)}')/{what}"
        request = urllib.request.Request(url, headers={"Accept": "application/json;odata=nometadata"})
        return json.load(opener.open(request, timeout=120))["value"]

    records, pending = [], [folder]
    while pending:
        current = pending.pop()
        pending += [f"{current}/{sub['Name']}" for sub in api(current, "Folders")]
        for f in api(current, "Files"):
            rel = f"{current}/{f['Name']}"[len(folder) + 1:]
            url = f"{site}/_api/web/GetFileByServerRelativeUrl('{urllib.parse.quote(f'{current}/{f['Name']}')}')/$value"
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            for attempt in range(1, tries + 1):
                try:
                    payload = opener.open(url, timeout=120).read()
                    break
                except OSError:
                    if attempt == tries:
                        raise
                    time.sleep(10 * attempt)
            if len(payload) != int(f["Length"]):
                raise ValueError(f"{rel}: got {len(payload)} bytes, the folder lists {f['Length']}")
            target.write_bytes(payload)
            records.append({"file": rel, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()})
    return sorted(records, key=lambda r: r["file"])


def free_bytes(path: Path) -> int:
    """Free disk space where `path` lives (for an early, explicit stop instead of a full disk mid-run)."""
    return shutil.disk_usage(path).free


def prepare_root(dataset: str, archive: Path, work: Path, meta_json: Path | None = None,
                 split_csv: Path | None = None) -> Path:
    """Extract one dataset under `work`, add the split file (VisA) and an existing meta.json; return its root.

    The data notebook calls it without meta_json (and then writes meta.json with the official writer); GPU
    notebooks call it with the saved meta.json, so every run uses the same image order.
    """
    root = extract(archive, work / dataset, MARKERS[dataset])
    if dataset == "visa":
        if split_csv is None:
            raise ValueError("VisA needs the pinned split_csv/1cls.csv (the official VisASolver reads it)")
        inside = root / "split_csv" / "1cls.csv"
        if inside.exists() and inside.read_bytes() != split_csv.read_bytes():
            # two different official splits would make "which split did the authors use?" ambiguous: stop
            raise ValueError(f"{archive} contains a split_csv/1cls.csv that differs from the pinned spot-diff file")
        inside.parent.mkdir(exist_ok=True)
        shutil.copyfile(split_csv, inside)
    if meta_json is not None:
        shutil.copyfile(meta_json, root / "meta.json")
    return root


# Medical sets (owner 2026-12-01): AnomalyVFM-Repro's verified copies on the same Kaggle account, read only.
# Notebook output nanonanite/anomalyvfm-repro-medical (run M-data v1): medical/MEDICAL_MANIFEST.json with the
# Br35H folders (per-folder list hashes) and the EndoTect zip (SHA-256); dataset nanonanite/anomalyvfm-repro-polyp:
# figshare's Polyp DataSet.zip stored as DataSet.zip.raw (Kvasir/images, Kvasir/masks at its top level).
# Values from that project's ledgers/DATA.csv and docs/KNOWLEDGE.md §3.4, read 2026-12-01.
MEDICAL_MANIFEST_KIND = "anomalyvfm-repro-medical"
POLYP_FILE = {"name": "DataSet.zip.raw", "bytes": 583_433_585,
              "sha256": "002f6dbe0116e8901ebeeb9e757b8b65f056a86f432393986861f048332357a8"}


def folder_list_record(folder: Path) -> dict:
    """{"files": n, "list_sha256": h} of a folder, computed as AnomalyVFM-Repro's medsets.part_record does:
    the SHA-256 of the sorted lines "<path relative to folder>\t<file SHA-256>\n"."""
    files = {p.relative_to(folder).as_posix(): sha256_of(p) for p in sorted(folder.rglob("*")) if p.is_file()}
    text = "".join(f"{k}\t{v}\n" for k, v in sorted(files.items()))
    return {"files": len(files), "list_sha256": hashlib.sha256(text.encode()).hexdigest()}


# Phase 7 (owner 2026-12-07): the same notebook output also holds the HeadCT and BrainMRI copies (per-part list
# hashes) and the ISIC and TN3K zips (SHA-256); its manifest records each (AnomalyVFM-Repro outputs/M-data/v1,
# read 2026-12-07). The polyp file also holds CVC-ClinicDB (612) and CVC-ColonDB (380) next to Kvasir.
MEDICAL_COPIES = ("br35h", "brainmri", "headct")
MEDICAL_ARCHIVES = {"endo": ("endotect_test",), "isic": ("isic_test_data", "isic_test_gt"), "tn3k": ("tn3k",)}
POLYP_SETS = ("kvasir", "clinicdb", "colondb")
POLYP_FOLDERS = {"kvasir": "Kvasir", "clinicdb": "CVC-ClinicDB", "colondb": "CVC-ColonDB"}


def part_record(root: Path, part: str) -> dict:
    """AnomalyVFM-Repro's medsets.part_record: a folder's list record, or for a single file the hash of its one
    line "<part>\t<file SHA-256>\n" (HeadCT's labels.csv)."""
    p = root / part
    if p.is_dir():
        return folder_list_record(p)
    return {"files": 1, "list_sha256": hashlib.sha256(f"{part}\t{sha256_of(p)}\n".encode()).hexdigest()}


def find_medical_inputs(search_root: Path, datasets: tuple[str, ...] = ("br35h", "kvasir", "endo")
                        ) -> tuple[Path, dict, Path | None]:
    """(folder of MEDICAL_MANIFEST.json, the manifest, DataSet.zip.raw or None), each found exactly once and
    verified for the sets asked for: copied folders/files by list hash, zips by SHA-256, the polyp file by size and
    SHA-256 (needed only for Kvasir, ClinicDB, ColonDB)."""
    manifests = [p for p in search_root.rglob("MEDICAL_MANIFEST.json")
                 if json.loads(p.read_text()).get("kind") == MEDICAL_MANIFEST_KIND]
    polyp = any(d in POLYP_SETS for d in datasets)
    raws = list(search_root.rglob(POLYP_FILE["name"])) if polyp else [None]
    if len(manifests) != 1 or len(raws) != 1:
        raise FileNotFoundError(f"need one MEDICAL_MANIFEST.json (attach notebook output anomalyvfm-repro-medical) "
                                f"and one {POLYP_FILE['name']} (dataset anomalyvfm-repro-polyp); found {manifests}, {raws}")
    M, manifest, raw = manifests[0].parent, json.loads(manifests[0].read_text()), raws[0]
    problems = [f"{d}/{part}" for d in datasets if d in MEDICAL_COPIES
                for part, rec in manifest["copies"][d]["parts"].items() if part_record(M / d, part) != rec]
    for d in datasets:
        for key in MEDICAL_ARCHIVES.get(d, ()):
            rec = manifest["archives"][key]
            if sha256_of(M / rec["file"]) != rec["sha256"]:
                problems.append(rec["file"])
    if polyp and (raw.stat().st_size != POLYP_FILE["bytes"] or sha256_of(raw) != POLYP_FILE["sha256"]):
        problems.append(str(raw))
    if problems:
        raise RuntimeError(f"medical inputs differ from their records: {problems}")
    return M, manifest, raw


def link_roots(roots: dict[str, Path], data_root: Path) -> Path:
    """data_root/<dataset> -> each dataset root (the layout the runner expects: <data-root>/visa/meta.json)."""
    data_root.mkdir(parents=True, exist_ok=False)
    for dataset, root in roots.items():
        (data_root / dataset).symlink_to(root, target_is_directory=True)
    return data_root


def lock_subset(lock_text: str, names: list[str]) -> str:
    """The blocks of a hashed requirements lock (uv export format) for the given package names only."""
    blocks, current = {}, None
    for line in lock_text.splitlines():
        if line and not line[0].isspace() and not line.startswith("#"):
            current = line.split("==")[0].strip().lower()
            blocks[current] = [line]
        elif current is not None and line.startswith("    ") and not line.strip().startswith("#"):
            blocks[current].append(line)  # hash lines; "# via ..." comments are dropped
    missing = [n for n in names if n.lower() not in blocks]
    if missing:
        raise ValueError(f"not in the lock: {missing}")
    return "\n".join(line for n in names for line in blocks[n.lower()]) + "\n"


def find_data_manifest(search_root: Path, code_bundle: Path, name: str = "DATA_MANIFEST.json",
                       kind: str = "adaptclip-repro-data") -> Path:
    """A data notebook's manifest (default: D1-D3's DATA_MANIFEST.json, kind 'adaptclip-repro-data'; Phase 5:
    DATA2_MANIFEST.json, kind 'adaptclip-repro-data2'), outside the code bundle (whose repo copy holds recorded
    manifests under outputs/). Exactly one must exist."""
    bundle_root = code_bundle.resolve()
    hits = [p for p in search_root.rglob(name)
            if bundle_root not in p.resolve().parents and json.loads(p.read_text()).get("kind") == kind]
    if len(hits) != 1:
        raise RuntimeError(f"expected one data manifest under {search_root} outside {code_bundle}, found {hits}")
    return hits[0]
