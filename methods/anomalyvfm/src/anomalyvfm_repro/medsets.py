"""The paper's nine medical test sets: where each copy comes from, and the records that pin what we used (Phase 4,
medical part; registry M-data).

Why these copies: AnomalyVFM's loaders (datasets/dataset.py) name folders that identify them (K§3.4, read
2026-12-01): ISIC 2016 Part 1 test data and ground truth (official ISIC S3, CC-0), PraNet's TestDataset
(polyp/CVC-ClinicDB, CVC-ColonDB, Kvasir; PraNet README Google Drive), EndoTect_2020_Segmentation_Test_Dataset.zip
(the Google Drive file AnomalyCLIP's README links; that exact name), TN3K ("Thyroid Dataset.zip", TRFE-Net README
Google Drive); BrainMRI, Br35H and HeadCT are published on Kaggle by their authors and are copied from there.
Google Drive and S3 publish no hash: sizes were read on 2026-12-01 (HTTP Content-Length) and are checked; the
SHA-256 is computed on download and recorded. Runs on Kaggle's own Python (stdlib only).
"""

import csv
import hashlib
import json
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from .assets import DRIVE, Asset, sha256_file


def _drive(file_id: str) -> str:
    """Direct Drive download; confirm=t skips the virus-scan page (served the file for all four, 2026-12-01)."""
    return f"{DRIVE}?id={file_id}&export=download&confirm=t"


ISIC = "https://isic-archive.s3.amazonaws.com/challenges/2016"
ARCHIVES = [
    Asset("isic_test_data", "isic/ISBI2016_ISIC_Part1_Test_Data.zip", 242_932_767, None,
          f"{ISIC}/ISBI2016_ISIC_Part1_Test_Data.zip"),
    Asset("isic_test_gt", "isic/ISBI2016_ISIC_Part1_Test_GroundTruth.zip", 2_376_407, None,
          f"{ISIC}/ISBI2016_ISIC_Part1_Test_GroundTruth.zip"),
    Asset("polyp_testdataset", "polyp/TestDataset.zip", 343_133_116, None, _drive("1Y2z7FD5p5y31vkZwQQomXFRB0HutHyao")),
    Asset("endotect_test", "endo/EndoTect_2020_Segmentation_Test_Dataset.zip", 43_793_457, None,
          _drive("1LNpLkv5ZlEUzr_RPN5rdOHaqk0SkZa3m")),
    Asset("tn3k", "tn3k/Thyroid Dataset.zip", 394_984_103, None, _drive("1reHyY5eTZ5uePXMVMzFOq5j3eFOSp50F")),
]
# dataset -> (Kaggle dataset its authors published, the parts we copy); counts measured from the file lists
KAGGLE_COPIES = {
    "brainmri": ("navoneel/brain-mri-images-for-brain-tumor-detection", ["yes", "no"]),
    "br35h": ("ahmedhamada0/brain-tumor-detection", ["yes", "no"]),
    "headct": ("felipekitamura/head-ct-hemorrhage", ["head_ct/head_ct", "labels.csv"]),
}
COPY_COUNTS = {"brainmri": {"yes": 155, "no": 98}, "br35h": {"yes": 1500, "no": 1500},
               "headct": {"head_ct/head_ct": 200, "labels.csv": 1}}

# The whole ClinicDB (612) and Kvasir (1,000) sets (DECISIONS 2026-12-01 "ClinicDB and Kvasir"; K§3.4): PraNet's
# TestDataset above holds only their test splits. AnomalyCLIP's README links all three polyp sets to this figshare
# file (article 21221579, CC BY 4.0, research use). figshare answers scripts with a bot check, so the owner
# downloaded it in a browser (2026-12-01); size and MD5 = figshare's record, SHA-256 computed on that download.
# Inside: CVC-300, CVC-ClinicDB, CVC-ColonDB, Kvasir, each images/*.png + masks/*.png with the same names.
POLYP_FIGSHARE = Asset("polyp_figshare", "polyp/DataSet.zip", 583_433_585,
                       "002f6dbe0116e8901ebeeb9e757b8b65f056a86f432393986861f048332357a8",
                       "https://figshare.com/ndownloader/files/37636550")
POLYP_FIGSHARE_MD5 = "0f544b107acb7c40af06a7961906f193"  # figshare API, computed_md5 = supplied_md5
POLYP_DATASET = "anomalyvfm-repro-polyp"  # our private Kaggle dataset holding the file as DataSet.zip.raw
POLYP_COUNTS = {"CVC-ClinicDB": 612, "CVC-ColonDB": 380, "Kvasir": 1000, "CVC-300": 60}  # images = masks, per set


def zip_listing(path: Path) -> dict:
    """What an archive holds, by folder (file count and suffixes), and whether every member stays inside it."""
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
    folders: Counter = Counter()
    suffixes: dict = defaultdict(Counter)
    for n in names:
        p = PurePosixPath(n)
        folders[str(p.parent)] += 1
        suffixes[str(p.parent)][p.suffix.lower()] += 1
    unsafe = [n for n in names if n.startswith("/") or ".." in PurePosixPath(n).parts]
    return {"files": len(names), "unsafe_members": unsafe,
            "folders": {d: {"files": c, "suffixes": dict(suffixes[d])} for d, c in sorted(folders.items())}}


def file_list(root: Path) -> dict[str, str]:
    """relative path -> SHA-256 of every file under root."""
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file()}


def list_sha256(files: dict[str, str]) -> str:
    """One hash for a whole copy: of its sorted "path<TAB>sha256" lines."""
    text = "".join(f"{k}\t{v}\n" for k, v in sorted(files.items()))
    return hashlib.sha256(text.encode()).hexdigest()


def part_record(root: Path, part: str) -> dict:
    """File count and list hash of one copied part (a folder, or a single file keyed by its name)."""
    p = root / part
    files = file_list(p) if p.is_dir() else {part: sha256_file(p)}
    return {"files": len(files), "list_sha256": list_sha256(files)}


def copy_parts(src: Path, parts: list[str], dest: Path) -> dict:
    """Copy each part (folder or file) of a Kaggle input into dest; per part: file count and list hash."""
    for part in parts:
        s, d = src / part, dest / part
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(s, d) if s.is_dir() else shutil.copy2(s, d)
    return {part: part_record(dest, part) for part in parts}


def verify(root: Path, manifest: dict) -> list[str]:
    """Problems: an archive or a copied part under root (the M-data output) that differs from the manifest."""
    problems = [f"{k}: SHA-256 differs" for k, a in manifest["archives"].items()
                if sha256_file(root / a["file"]) != a["sha256"]]
    problems += [f"{ds}/{part}: list hash differs" for ds, c in manifest["copies"].items()
                 for part, rec in c["parts"].items() if part_record(root / ds, part) != rec]
    return problems


def check_counts(copied: dict, expected: dict = COPY_COUNTS) -> list[str]:
    """Problems: a copied part whose file count differs from the published list's count."""
    return [f"{ds}/{part}: {copied[ds][part]['files']} files, expected {n}"
            for ds, parts in expected.items() for part, n in parts.items() if copied[ds][part]["files"] != n]


def write_manifest(path: Path, data: dict) -> None:
    path.write_text(json.dumps({"kind": "anomalyvfm-repro-medical", **data}, indent=1))


def md5_file(path: Path) -> str:
    h = hashlib.md5(usedforsecurity=False)  # only to compare with the MD5 figshare publishes
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_polyp_file(path: Path) -> None:
    """Stop unless `path` is exactly figshare's DataSet.zip (size, published MD5, recorded SHA-256)."""
    got = (path.stat().st_size, md5_file(path), sha256_file(path))
    want = (POLYP_FIGSHARE.nbytes, POLYP_FIGSHARE_MD5, POLYP_FIGSHARE.sha256)
    if got != want:
        raise RuntimeError(f"{path}: (size, MD5, SHA-256) = {got}, expected {want}: not figshare's DataSet.zip")


def polyp_counts(path: Path) -> dict[str, dict]:
    """Per polyp set in the zip: image and mask counts, and whether every image has a mask of the same name."""
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
    out = {}
    for s in POLYP_COUNTS:
        images = {n.rsplit("/", 1)[1] for n in names if n.startswith(f"{s}/images/")}
        masks = {n.rsplit("/", 1)[1] for n in names if n.startswith(f"{s}/masks/")}
        out[s] = {"images": len(images), "masks": len(masks), "paired": images == masks}
    return out


def polyp_upload_dir(path: Path, out: Path, user: str) -> None:
    """Folder for `kaggle datasets create -r tar`: the checked zip stored as DataSet.zip.raw (Kaggle unpacks uploaded
    archives, K§4) and its dataset-metadata.json (private by default)."""
    check_polyp_file(path)
    out.mkdir(parents=True)
    shutil.copyfile(path, out / "DataSet.zip.raw")
    (out / "dataset-metadata.json").write_text(json.dumps({
        "title": POLYP_DATASET, "id": f"{user}/{POLYP_DATASET}", "licenses": [{"name": "other"}],
        "subtitle": "Private: figshare Polyp DataSet (CVC-ClinicDB, CVC-ColonDB, Kvasir, CVC-300)",
        "description": "Private copy for AnomalyVFM-Repro of figshare article 21221579 (Fang Wang, Weibin Hong), "
                       "DataSet.zip stored as DataSet.zip.raw, unchanged (MD5 0f544b107acb7c40af06a7961906f193). "
                       "Licence: CC BY 4.0; the authors ask for research use only.",
    }, indent=1) + "\n")


def zip_overlap(a: Path, a_dir: str, b: Path, b_dir: str) -> dict:
    """Files under a_dir/ in zip a: how many exist under b_dir/ in zip b with the same name, size and CRC-32."""
    def files(path: Path, d: str) -> dict:
        with zipfile.ZipFile(path) as z:
            return {i.filename[len(d) + 1:]: (i.file_size, i.CRC) for i in z.infolist()
                    if i.filename.startswith(d + "/") and not i.is_dir()}
    fa, fb = files(a, a_dir), files(b, b_dir)
    return {"files": len(fa), "same_name": sum(n in fb for n in fa),
            "same_size_crc32": sum(fb.get(n) == v for n, v in fa.items())}


def headct_layout(copy: Path, dest: Path) -> dict:
    """HeadCT as AnomalyVFM's loader reads it: dest/test/good/NNN.png (label 0) and dest/test/hemorrhage/NNN.png
    (label 1), as links to the copied images. labels.csv reads "id, hemorrhage"; id N is head_ct/head_ct/NNN.png
    (felipekitamura/head-ct-hemorrhage). The loader calls an image normal when "good" is in its path."""
    with open(copy / "labels.csv", newline="") as f:
        rows = [(int(r[0]), int(r[1])) for r in list(csv.reader(f))[1:]]
    if sorted(i for i, _ in rows) != list(range(len(rows))) or {x for _, x in rows} - {0, 1}:
        raise ValueError(f"{copy / 'labels.csv'}: expected ids 0..{len(rows) - 1} with labels 0/1")
    for i, label in rows:
        d = dest / "test" / ("hemorrhage" if label else "good")
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{i:03d}.png").symlink_to(copy / "head_ct" / "head_ct" / f"{i:03d}.png")
    return {"good": sum(1 for _, x in rows if not x), "hemorrhage": sum(1 for _, x in rows if x)}


def dagm_list_record(dagm_root: Path) -> dict:
    """Phase 7: files, bytes and the SHA-256 of the sorted "<path>\\t<size>\\n" lines of every file in DAGM's 10
    class folders: the record AdaptCLIP-Repro's data3 notebook wrote in DATA3_MANIFEST.json (its
    data.dagm_list_record, same lines), so the attached read-only Kaggle copy is checked without re-hashing 5.9 GB."""
    files = sorted((p.relative_to(dagm_root).as_posix(), p.stat().st_size) for p in dagm_root.rglob("*")
                   if p.is_file() and p.relative_to(dagm_root).parts[0].startswith("Class"))
    listing = "".join(f"{name}\t{size}\n" for name, size in files)
    return {"files": len(files), "bytes": sum(s for _, s in files),
            "list_sha256": hashlib.sha256(listing.encode()).hexdigest()}
