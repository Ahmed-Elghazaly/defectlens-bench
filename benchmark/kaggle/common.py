"""Shared Kaggle setup of the benchmark runs: the verified data copies and the canonical test lists.

What: setup(status, extract_d1) runs, in /tmp, the data preparation of AnomalyVFM-Repro's phase-7 run (code bundle,
locked venv, patched official tree; every input checked against the manifests recorded in that repo; archives
extracted and linked where the official loaders look; its data check), optionally extracts AdaptCLIP's D1 archives
(MVTec AD and VisA training images), and lists every class's test images with the official loaders (no image is
decoded). Returns {"roots": dataset roots, "tests": {loader name: {class: [[id, absolute file], ...]}},
"clip": AdaptCLIP's verified ViT-L-14-336px.pt, "py" / "env": the locked venv's python and environment, "tree": the
patched official tree, "bundle": the materialized AnomalyVFM-Repro bundle}. build_jobs(prep, data) turns the lists into
one job per class with the canonical labels and, for the few-shot sets, the checked reference images of every standard
draw (benchmark/draws.csv).
add_liver(prep, data) adds Liver CT (BMAD copy, every file checked against benchmark_data/liver_manifest.json);
only(prep, keep) limits the test lists to some datasets (the gap-filling runs).
Why: every benchmark run reads the same verified copies in the same order (benchmark/README.md). Every runner imports
this module from the bundle; SubspaceAD runs v1-v3 carried an inline copy (identical statements, checked by a test
that git history keeps).
"""

import csv
import json
import sys
import tarfile
from pathlib import Path

WORK = Path("/kaggle/working")
LOGS = WORK / "logs"
TMP = Path("/tmp/vfm")
SETS = TMP / "sets7"
RUN = TMP / "run"
LOADER_SETS = ["mvtec_ad", "visa", "btad", "mpdd", "ksdd", "dtd", "headct", "brainmri", "br35h", "isic",
               "cvc_clinicdb", "cvc_colondb", "kvasir", "endo", "thyro", "ksdd2", "dagm"]
CHECKED = [d for d in LOADER_SETS if d not in ("mvtec_ad", "visa")]
ARCHIVES = {"btad": ("btad", "btad/btad.zip", "BTech_Dataset_transformed", "BTech_Dataset_transformed"),
            "mpdd": ("mpdd", "mpdd/mpdd.tar", "MPDD", "MPDD"),
            "ksdd": ("ksdd_download", "ksdd/KolektorSDD.zip", None, "KSDD"),
            "dtd": ("dtd", "dtd/DTD-Synthetic.zip", "DTD-Synthetic", "DTD-Synthetic")}
UNPACK = {"isic_test_data": "isbi/skin/test", "isic_test_gt": "isbi/skin", "polyp_testdataset": "pranet",
          "endotect_test": "endo", "tn3k": "tn3k"}
LINKS = {"HeadCT": ("sets", "headct"), "BrainMRI": ("copy", "brainmri"), "Br35H": ("copy", "br35h"),
         "isbi": ("sets", "isbi"), "polyp": ("sets", "polyp"),
         "EndoTect_2020_Segmentation_Test_Dataset": ("sets", "endo/EndoTect_2020_Segmentation_Test_Dataset"),
         "thyro": ("sets", "tn3k/Thyroid Dataset"), "KSDD2": ("sets", "ksdd2"),
         "DAGM_split/DAGM_KaggleUpload": ("dagm", "")}

LIST_CHILD = r'''
"""venv, cwd = RUN: the official loaders' file lists (no image is decoded)."""
import json, sys
from pathlib import Path
tree, out, names = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(",")
sys.path.insert(0, str(tree))
from datasets.dataset import DATASET_RESOURCES
props = {p.name: p for p in DATASET_RESOURCES}
lists = {}
for name in names:
    p = props[name]
    for cls in p.class_names:
        ds = p.init_class(p.path, cls)
        lists.setdefault(name, {})[cls] = [[f.replace(ds.path, ""), str(Path(f).resolve())] for f in ds.files]
out.write_text(json.dumps(lists))
'''


# ================================================================ setup (as benchmark/kaggle/canonical_masks)
def bundle_dir(kind_test) -> Path:
    hits = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json") if kind_test(p)]
    if len(hits) != 1:
        raise RuntimeError(f"expected one matching bundle, found {hits}")
    return hits[0]


def setup(status, extract_d1: bool = True) -> dict:
    """See the module docstring. status: anomalyvfm_repro.notebook.Status of the calling run."""
    global notebook, assets, medsets, visa
    src = bundle_dir(lambda p: "anomalyvfm-repro-code-bundle" in p.read_text())
    sys.path.insert(0, str(src / "repo" / "src"))
    from anomalyvfm_repro import assets, medsets, notebook, visa  # noqa: F401

    status.phase("environment")
    TMP.mkdir(parents=True, exist_ok=False)
    B, code_manifest = notebook.materialize_bundle(TMP)
    status.data["repo_commit"] = code_manifest["repo_commit"]
    py, env = notebook.venv(B, TMP, LOGS)
    tree = notebook.patched_tree(py, env, B, TMP, LOGS)
    status.save()

    status.phase("inputs")
    rec = B / "repo" / "outputs"
    E = notebook.find_output("anomalyvfm-repro-evalsets", "EVALSETS_MANIFEST.json", exclude=(src,))
    same_manifest(E / "EVALSETS_MANIFEST.json", rec / "D3-evalsets" / "v1" / "EVALSETS_MANIFEST.json")
    for rel, sha in json.loads((E / "EVALSETS_MANIFEST.json").read_text())["files"].items():
        if assets.sha256_file(E / "sets" / rel) != sha:
            raise RuntimeError(f"evalsets file {rel} differs from EVALSETS_MANIFEST.json")
    D2 = notebook.find_output("adaptclip-repro-data2", "DATA2_MANIFEST.json", exclude=(src,))
    same_manifest(D2 / "DATA2_MANIFEST.json", rec / "P4-data" / "DATA2_MANIFEST.json")
    d2 = json.loads((D2 / "DATA2_MANIFEST.json").read_text())["files"]
    for ds, (entry, rel, _, _) in ARCHIVES.items():
        if assets.sha256_file(D2 / rel) != d2[entry]["sha256"]:
            raise RuntimeError(f"{ds}: {rel} differs from DATA2_MANIFEST.json")
    M = notebook.find_output("anomalyvfm-repro-medical", "MEDICAL_MANIFEST.json", exclude=(src,))
    same_manifest(M / "MEDICAL_MANIFEST.json", rec / "M-data" / "v1" / "medical" / "MEDICAL_MANIFEST.json")
    mm = json.loads((M / "MEDICAL_MANIFEST.json").read_text())
    bad = medsets.verify(M, mm)
    if bad:
        raise RuntimeError(f"M-data output differs from its manifest: {bad}")
    raw = [p for p in Path("/kaggle/input").rglob("DataSet.zip.raw") if not p.is_relative_to(src)]
    if len(raw) != 1:
        raise RuntimeError(f"expected one DataSet.zip.raw in the inputs, found {raw}")
    polyp = raw[0]
    medsets.check_polyp_file(polyp)
    D3 = notebook.find_output("adaptclip-repro-data3", "DATA3_MANIFEST.json", exclude=(src,))
    same_manifest(D3 / "DATA3_MANIFEST.json", rec / "P7-data" / "DATA3_MANIFEST.json")
    d3 = json.loads((D3 / "DATA3_MANIFEST.json").read_text())["files"]
    if assets.sha256_file(D3 / "ksdd2" / "KolektorSDD2.zip") != d3["ksdd2"]["sha256"]:
        raise RuntimeError("KolektorSDD2.zip differs from DATA3_MANIFEST.json")
    dagm = dagm_root(src, d3["dagm"]["list_sha256"])
    D1 = notebook.find_output("adaptclip-repro-data", "DATA_MANIFEST.json", exclude=(src,))
    d1 = json.loads((D1 / "DATA_MANIFEST.json").read_text())["files"]
    d1_files = {"visa": D1 / "visa" / "VisA_20220922.tar", "visa_split": D1 / "visa" / "split_csv" / "1cls.csv",
                "mvtec": D1 / "mvtec" / "mvtec_anomaly_detection.tar.xz"}
    for key, f in d1_files.items():
        if assets.sha256_file(f) != d1[key]["sha256"]:
            raise RuntimeError(f"AdaptCLIP D1 {key} differs from its DATA_MANIFEST.json")
    status.data["inputs"] = {"evalsets": str(E), "data2": str(D2), "medical": str(M), "polyp": str(polyp),
                             "data3": str(D3), "dagm": str(dagm), "d1": str(D1), "all_verified": True}
    status.save()

    status.phase("prepare")
    (RUN / "data").mkdir(parents=True)
    for ds in ("mvtec", "visa"):
        (RUN / "data" / ds).symlink_to(E / "sets" / ds)
    roots = {}
    for ds, (_, rel, inner, folder) in ARCHIVES.items():
        notebook.extract_archive(D2 / rel, SETS / ds)
        root = single([p.parent for p in (SETS / ds).rglob("kos01") if p.is_dir()], ds) if inner is None \
            else SETS / ds / inner
        link(RUN, folder, root)
        roots[ds] = root
    for key, folder in UNPACK.items():
        notebook.extract_archive(M / mm["archives"][key]["file"], SETS / folder)
    status.record("headct_layout", medsets.headct_layout(M / "headct", SETS / "headct"))
    notebook.extract_archive(polyp, SETS / "polyp")
    notebook.extract_archive(D3 / "ksdd2" / "KolektorSDD2.zip", SETS / "ksdd2_zip")
    hits = [p.parent for p in (SETS / "ksdd2_zip").rglob("test") if p.is_dir() and (p.parent / "train").is_dir()]
    (SETS / "ksdd2").symlink_to(single(hits, "KSDD2 train/ + test/"))
    for folder, (kind, rel) in LINKS.items():
        link(RUN, folder, {"sets": SETS, "copy": M, "dagm": dagm}[kind] / rel)
    notebook.run([py, "-W", "ignore", "-m", "anomalyvfm_repro.setcheck", tree, WORK / "data_check.json", *CHECKED],
                 LOGS / "data_check.log", env, cwd=RUN)
    check = json.loads((WORK / "data_check.json").read_text())
    failed = [ds for ds in CHECKED if not check[ds]["ok"]]
    if failed:
        raise RuntimeError(f"data check failed for {failed} (see data_check.json)")
    if extract_d1:  # training images for the references (AdaptCLIP's copies, as draws.csv names them)
        for key in ("visa", "mvtec"):
            with tarfile.open(d1_files[key]) as t:  # .tar and .tar.xz (extract_archive reads .xz as a zip)
                t.extractall(SETS / f"d1_{key}", filter="data")  # as extract_archive: no member leaves the folder
        roots["mvtec"] = single([p.parent for p in (SETS / "d1_mvtec").rglob("bottle")
                                 if (p / "train" / "good").is_dir()], "MVTec AD root")
        roots["visa"] = single([p.parent for p in (SETS / "d1_visa").rglob("candle") if (p / "Data").is_dir()],
                               "VisA root")
    roots["ksdd2"], roots["dagm"], roots["dtd_synthetic"] = SETS / "ksdd2", dagm, roots.pop("dtd")  # canonical names
    status.phase("lists")
    child = TMP / "list_tests.py"
    child.write_text(LIST_CHILD)
    notebook.run([py, "-W", "ignore", child, tree, TMP / "tests.json", ",".join(LOADER_SETS)], LOGS / "lists.log", env,
                 cwd=RUN)
    status.save()
    clip = D1 / "clip" / "ViT-L-14-336px.pt"
    if assets.sha256_file(clip) != d1["clip"]["sha256"]:
        raise RuntimeError("CLIP weights differ from AdaptCLIP's DATA_MANIFEST.json")
    return {"roots": {k: str(v) for k, v in roots.items()}, "tests": json.loads((TMP / "tests.json").read_text()),
            "clip": str(clip), "py": str(py), "env": dict(env), "tree": str(tree), "bundle": str(B)}


def add_liver(prep: dict, data: Path) -> None:
    """Add Liver CT (BMAD; Kaggle duongkaiba/bmad-aaclip, Liver_AD/hist_DIY) to prep in place: roots["liver_ct"] and
    tests["liver_ct"] = {"liver_ct": [[path below hist_DIY, absolute file], ...]} (test/good/img then
    test/ungood/img, each sorted by name). Every file of the copy must match the manifest that
    benchmark/kaggle/liver_prep recorded (benchmark_data/liver_manifest.json in the code bundle)."""
    import hashlib

    want = json.loads((data / "liver_manifest.json").read_text())["files"]
    root = single([p for p in Path("/kaggle/input").rglob("hist_DIY") if p.parent.name == "Liver_AD" and p.is_dir()],
                  "Liver_AD/hist_DIY")
    found = {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()}
    if set(found) != set(want):
        raise RuntimeError(f"Liver CT copy: {len(set(found) ^ set(want))} files differ from liver_manifest.json")
    for rel, p in found.items():
        if p.stat().st_size != want[rel]["bytes"] or hashlib.sha256(p.read_bytes()).hexdigest() != want[rel]["sha256"]:
            raise RuntimeError(f"Liver CT copy: {rel} differs from liver_manifest.json")
    items = [[f"test/{folder}/img/{p.name}", str(p.resolve())] for folder in ("good", "ungood")
             for p in sorted((root / "test" / folder / "img").iterdir()) if p.is_file()]
    prep["roots"]["liver_ct"] = str(root)
    prep["tests"]["liver_ct"] = {"liver_ct": items}


def only(prep: dict, keep: set[str] | None) -> dict:
    """prep with its test lists limited to the canonical datasets in keep (None: all), for the gap-filling runs."""
    if keep is None:
        return prep
    from defectlens_bench.eval.protocol import canonical

    tests = {n: c for n, c in prep["tests"].items() if canonical(n, next(iter(c)))[0] in keep}
    if {canonical(n, next(iter(c)))[0] for n, c in tests.items()} != keep:
        raise RuntimeError(f"datasets {keep} requested, prepared: {sorted(tests)}")
    return {**prep, "tests": tests}


def same_manifest(found: Path, committed: Path) -> None:
    if found.read_bytes() != committed.read_bytes():
        raise RuntimeError(f"{found} differs from the recorded {committed}: not the expected notebook version")


def dagm_root(src: Path, want_sha256: str) -> Path:
    found = sorted({p.parent for p in Path("/kaggle/input").rglob("Class1") if p.is_dir()
                    and (p.parent / "Class10").is_dir() and not p.is_relative_to(src)},
                   key=lambda p: (len(p.parts), str(p)))
    bad = {str(p): r for p in found if (r := medsets.dagm_list_record(p))["list_sha256"] != want_sha256}
    if not found or bad:
        raise RuntimeError(f"DAGM copies {found}; differing from DATA3_MANIFEST.json: {bad}")
    return found[0]


def link(run: Path, folder: str, target: Path) -> None:
    seen = f"./data//{folder}"
    words = [w for w in (*visa.UNSAFE_WORDS, "ok", "yes", "image") if w in seen]
    if words:
        raise RuntimeError(f"{seen} contains {words}: the loader would mislabel samples or miss masks")
    if not target.is_dir():
        raise RuntimeError(f"{target} not found")
    (run / "data" / folder).parent.mkdir(parents=True, exist_ok=True)
    (run / "data" / folder).symlink_to(target)


def single(hits: list, what: str):
    if len(hits) != 1:
        raise RuntimeError(f"expected one {what}, found {hits}")
    return hits[0]


def build_jobs(prep: dict, data: Path) -> list[dict]:
    """One job per class: test images (canonical order of the loader, labels from benchmark/testsets) and, for the 7
    few-shot sets, the reference images of every (k, seed) from benchmark/draws.csv, all checked."""
    from defectlens_bench.eval.protocol import FEW_SHOT_DATASETS, canonical, norm_id
    from defectlens_bench.eval.score import load_testsets

    testsets = load_testsets(data / "testsets")
    draws: dict = {}
    with open(data / "draws.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            draws.setdefault((r["dataset"], r["class"]), {}).setdefault((int(r["shots"]), r["seed"]), []).append(
                (int(r["rank"]), r["path"]))
    jobs = []
    for name, classes in prep["tests"].items():
        for cls, items in classes.items():
            ds, c = canonical(name, cls)
            canon = testsets[(ds, c)]
            ids = [norm_id(i, ds) for i, _ in items]
            if sorted(ids) != sorted(canon) or len(set(ids)) != len(ids):
                raise RuntimeError(f"{ds}/{c}: the loader's images are not the canonical test set")
            job = {"loader": name, "cls": cls, "ds": ds, "c": c, "ids": [i for i, _ in items],
                   "files": [f for _, f in items], "labels": [canon[i] for i in ids], "refs": {}}
            if ds in FEW_SHOT_DATASETS:
                root = Path(prep["roots"][ds])
                test_files = {str(Path(f).resolve()) for f in job["files"]}
                for (k, seed), ranked in sorted(draws[(ds, c)].items()):
                    paths = [str((root / p).resolve()) for _, p in sorted(ranked)]
                    for p in paths:
                        check_reference(ds, Path(p), test_files)
                    job["refs"][f"{k}_{seed}"] = paths
            jobs.append(job)
    return jobs


def check_reference(ds: str, p: Path, test_files: set) -> None:
    if not p.is_file():
        raise RuntimeError(f"reference {p} missing")
    if str(p) in test_files:
        raise RuntimeError(f"reference {p} is a test image")
    if ds == "ksdd2":
        import numpy as np
        from PIL import Image

        gt = p.with_name(p.stem + "_GT.png")
        if gt.exists() and np.asarray(Image.open(gt)).any():
            raise RuntimeError(f"KSDD2 reference {p} is defective")
    if ds == "dagm" and (p.parent / "Label" / f"{p.stem}_label.PNG").exists():
        raise RuntimeError(f"DAGM reference {p} has a defect label")
    if "/train/" not in str(p).lower() and "/data/images/normal/" not in str(p).lower():
        raise RuntimeError(f"reference {p} is not a training / normal image")
