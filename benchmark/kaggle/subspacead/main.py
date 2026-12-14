"""SubspaceAD under the benchmark protocol (Kaggle, 2 x T4, internet on for the locked venv and the DINOv2 weights).

What it runs: SubspaceAD's own functions (feature extraction with DINOv2-giant + registers, PCA from sufficient
statistics, residual scoring, official post-processing) taken unchanged from its notebook
(methods/subspacead/notebooks/industrial_6datasets.stripped.ipynb, shipped in the eval-code bundle), on
  - few-shot "R-standard-draws": the 7 sets with a training pool, k = 1, 2, 4, seeds 10 / 20 / 30, the reference
    images of benchmark/draws.csv (+ 30 random rotations each, none for transistor, as SubspaceAD);
  - batch zero-shot "T-batch-zero-shot-rerun": all 17 sets of our copies (PCA fitted on the class's test images).
Test images: every class's canonical test set, in the order of AnomalyVFM's official loaders on our verified copies
(the same data preparation as benchmark/kaggle/canonical_masks); labels from benchmark/testsets.
Scoring: the shared evaluator against the canonical masks (score.score_file with MaskStore), per class and setting.
Outputs (/kaggle/working/subspacead/): per_class.csv, summary.csv, RUN.json, maps/ (compact files of seed 10 and of
batch zero-shot; the other seeds are scored and then dropped, so the output stays below Kaggle's 20 GB).
Checks before any GPU minute: every input against the manifests recorded in the repo; every reference image exists,
is a normal training image (KSDD2: empty _GT mask; DAGM: no label image) and is not a test image; every test id is in
the canonical test set and every canonical id is listed.
"""

import ast
import csv
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

T0 = time.time()
WORK = Path("/kaggle/working")
LOGS = WORK / "logs"
OUT = WORK / "subspacead"
TMP = Path("/tmp/vfm")
SETS = TMP / "sets7"
RUN = TMP / "run"
COMPACT = Path("/tmp/compact")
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
SUBSPACEAD_FUNCS = {"load_view", "ViewDataset", "make_loader", "rotation_angles", "_raw_features", "prepare_backbone",
                    "load_backbone", "get_model", "extract", "fit_pca", "score_batch", "_gauss_kernel", "postprocess"}
KEEP_SEED = "10"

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


def setup() -> dict:
    """Steps 1-3 of the masks job (+ AdaptCLIP's D1 archives for MVTec AD / VisA training images). Returns paths."""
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
    for key in ("visa", "mvtec"):  # training images for the references (AdaptCLIP's copies, as draws.csv names them)
        with tarfile.open(d1_files[key]) as t:  # .tar and .tar.xz (extract_archive reads .xz as a zip)
            t.extractall(SETS / f"d1_{key}", filter="data")  # as extract_archive: no member leaves the folder
    roots["mvtec"] = single([p.parent for p in (SETS / "d1_mvtec").rglob("bottle") if (p / "train" / "good").is_dir()],
                            "MVTec AD root")
    roots["visa"] = single([p.parent for p in (SETS / "d1_visa").rglob("candle") if (p / "Data").is_dir()],
                           "VisA root")
    roots["ksdd2"], roots["dagm"], roots["dtd_synthetic"] = SETS / "ksdd2", dagm, roots.pop("dtd")  # canonical names
    status.phase("lists")
    child = TMP / "list_tests.py"
    child.write_text(LIST_CHILD)
    notebook.run([py, "-W", "ignore", child, tree, TMP / "tests.json", ",".join(LOADER_SETS)], LOGS / "lists.log", env,
                 cwd=RUN)
    status.save()
    return {"roots": {k: str(v) for k, v in roots.items()}, "tests": json.loads((TMP / "tests.json").read_text())}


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


# ================================================================ jobs: test lists, references, checks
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


# ================================================================ GPU worker
def load_subspacead(nb_path: Path) -> dict:
    """SubspaceAD's own functions and settings, taken from its notebook's code (no re-implementation)."""
    import zlib  # noqa: F401  (rotation_angles)

    nb = json.loads(nb_path.read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    tree = ast.parse(src)
    cfg = next(n for n in tree.body if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "CFG")
    funcs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in SUBSPACEAD_FUNCS]
    grid = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "grid")
    missing = SUBSPACEAD_FUNCS - {n.name for n in funcs}
    if missing:
        raise RuntimeError(f"not found in SubspaceAD's notebook: {missing}")
    head = ("import os, threading, zlib\nfrom pathlib import Path\n"
            "from typing import Any, Dict, List, Optional, Sequence, Tuple\n"
            "import numpy as np\nimport torch\nimport torch.nn.functional as F\nfrom PIL import Image\n"
            "from torch.utils.data import DataLoader, Dataset\n"
            "N_CUDA = torch.cuda.device_count() if torch.cuda.is_available() else 0\n"
            "IMAGENET_MEAN = (0.485, 0.456, 0.406)\nIMAGENET_STD = (0.229, 0.224, 0.225)\n"
            "_MODELS = {}\n_MODEL_LOCK = threading.Lock()\ndef log(*a, **k):\n    print(*a, flush=True)\n")
    ns: dict = {}
    exec(compile(head, "subspacead_head", "exec"), ns)
    exec(compile(ast.Module(body=[cfg, grid, *funcs], type_ignores=[]), str(nb_path), "exec"), ns)
    cfg_vals = ns["CFG"]
    cfg_vals.update(NUM_WORKERS=2, ALLOW_CPU=False, TRUNCATE_UNUSED_BLOCKS=cfg_vals.get("TRUNCATE_UNUSED_BLOCKS", True))
    return ns


def worker(gpu: int, jobs_path: Path, code: Path, data: Path, masks: Path) -> None:
    import numpy as np
    import torch

    sys.path.insert(0, str(code))
    from defectlens_bench.eval import compact
    from defectlens_bench.eval.score import MaskStore, load_testsets, score_file

    S = load_subspacead(data / "subspacead.ipynb")
    CFG = S["CFG"]
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # cpu only in the local rehearsal
    model = S["get_model"](dev)
    G, D = S["grid"](), model.config.hidden_size
    store, testsets = MaskStore(masks), load_testsets(data / "testsets")
    jobs = json.loads(jobs_path.read_text())
    out_rows = OUT / f"rows_gpu{gpu}.jsonl"
    done = {json.loads(x)["_job"] for x in out_rows.read_text().splitlines()} if out_rows.exists() else set()

    def feats(items):
        """Yield (indices, (B, N, D) float32 features) over (path, angle) items in batches of CFG['BATCH']."""
        bs = int(CFG["BATCH"])
        batches = [list(range(i, min(len(items), i + bs))) for i in range(0, len(items), bs)]
        loader = S["make_loader"](S["ViewDataset"](items, CFG["IMG_SIZE"]), batches, dev)
        for b, xb in zip(batches, loader, strict=True):
            yield b, S["extract"](model, xb, dev)

    for job in jobs:
        key = f"{job['ds']}/{job['c']}"
        if key in done:
            continue
        t0 = time.time()
        # R: one PCA model per (k, seed) from the references' sufficient statistics (+ rotations)
        n_aug = 0 if job["cls"] in CFG["NO_AUG_CATEGORIES"] else int(CFG["N_AUG"])
        stats = {}
        for p in sorted({p for ps in job["refs"].values() for p in ps}):
            rel = os.path.relpath(p, "/")
            views = [(Path(p), a) for a in S["rotation_angles"](f"{job['ds']}/{job['c']}/{rel}", n_aug)]
            S1 = torch.zeros(D, dtype=torch.float64, device=dev)
            S2 = torch.zeros(D, D, dtype=torch.float64, device=dev)
            n = 0
            for _, f in feats(views):
                X = f.reshape(-1, D).double()
                S1 += X.sum(0)
                S2 += X.T @ X
                n += X.shape[0]
            stats[p] = (S1, S2, n)
        cfgs = sorted(job["refs"])
        models = []
        for c in cfgs:
            sel = job["refs"][c]
            mu, C, r = S["fit_pca"](sum(stats[p][0] for p in sel), sum(stats[p][1] for p in sel),
                                    sum(stats[p][2] for p in sel), CFG["TAU"], dev)
            models.append((mu.to(dev), C.to(dev), r))
        # pass 1: R maps + T statistics; pass 2: T maps
        items = [(Path(f), None) for f in job["files"]]
        n_test = len(items)
        raw = np.zeros((n_test, len(models) + 1, G, G), dtype=np.float32)
        T1 = torch.zeros(D, dtype=torch.float64, device=dev)
        T2 = torch.zeros(D, D, dtype=torch.float64, device=dev)
        tn = 0
        for b, f in feats(items):
            if models:
                res = S["score_batch"](f, [m[0] for m in models], [m[1] for m in models])
                raw[b, :len(models)] = res.reshape(len(b), len(models), G, G).float().cpu().numpy()
            X = f.reshape(-1, D).double()
            T1 += X.sum(0)
            T2 += X.T @ X
            tn += X.shape[0]
        muT, CT, rT = S["fit_pca"](T1, T2, tn, CFG["TAU"], dev)
        for b, f in feats(items):
            raw[b, -1] = S["score_batch"](f, [muT.to(dev)], [CT.to(dev)]).reshape(len(b), G, G).float().cpu().numpy()
        rows = []
        settings = [(c, *c.split("_")) for c in cfgs] + [("T", "0", "0")]
        for j, (name, k, seed) in enumerate(settings):
            scores, maps = S["postprocess"](raw[:, j], dev, 256)
            variant = "T-batch-zero-shot-rerun" if name == "T" else "R-standard-draws"
            path = COMPACT / variant / job["ds"] / f"{k}shot_seed{seed}" / f"{job['c'].replace(' ', '_')}.npz"
            maps16, scale_log2 = compact.to_float16(maps)  # power-of-two factor: metric-neutral, avoids underflow
            entry = compact.save(path, job["ids"], scores, job["labels"], maps16)
            note = ("SubspaceAD functions from its notebook; DINOv2-g/reg 672 px; "
                    + ("PCA on the class's test images" if name == "T" else f"references benchmark/draws.csv k={k}"))
            row = score_file(path, source="subspacead", variant=variant, dataset=job["loader"], cls=job["cls"],
                             shots=int(k), seed=seed, note=note, testsets=testsets, masks=store)
            row["pca_rank"] = int(rT if name == "T" else models[j][2])
            row["map_scale_log2"] = scale_log2
            row["map_kept"] = name == "T" or seed == KEEP_SEED
            if row["map_kept"]:
                dest = OUT / "maps" / path.relative_to(COMPACT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(path, dest)  # /tmp and /kaggle/working are different disks (os.replace fails)
                row["file"] = str(dest.relative_to(OUT))
                row["file_sha256"] = entry["sha256"]
            else:
                path.unlink()
            rows.append(row)
        with open(out_rows, "a") as fh:
            for r in rows:
                fh.write(json.dumps({**r, "_job": key}, default=float) + "\n")
        print(f"[gpu{gpu}] {key}: {n_test} images, {len(settings)} settings, {time.time() - t0:.0f} s", flush=True)


# ================================================================ main
def main() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    code = bundle_dir(lambda p: (p.parent / "defectlens_bench").is_dir())
    man = json.loads((code / "MANIFEST.json").read_text())
    import hashlib

    bad = [f for f, h in man["files"].items() if hashlib.sha256((code / f).read_bytes()).hexdigest() != h]
    if bad:
        raise RuntimeError(f"eval-code bundle differs from its manifest: {bad}")
    sys.path.insert(0, str(code))
    data = code / "benchmark_data"
    masks = single([p.parent for p in Path("/kaggle/input").rglob("MASKS_MANIFEST.json")], "canonical-mask store")
    status.data["eval_code_commit"] = man["commit"]
    prep = setup()
    jobs = build_jobs(prep, data)
    status.record("jobs", {"classes": len(jobs), "images": sum(len(j["files"]) for j in jobs),
                           "few_shot_classes": sum(bool(j["refs"]) for j in jobs)})
    # two GPUs: largest classes first, each to the less loaded GPU (cost ~ test images x passes + references)
    load, split = [0, 0], [[], []]
    for j in sorted(jobs, key=lambda j: -len(j["files"])):
        g = load.index(min(load))
        split[g].append(j)
        load[g] += 2 * len(j["files"]) + 31 * len({p for ps in j["refs"].values() for p in ps})
    status.phase("gpu")
    from huggingface_hub import snapshot_download  # once, before the two workers (no concurrent downloads)

    status.data["backbone_path"] = snapshot_download("facebook/dinov2-with-registers-giant")
    status.save()
    procs = []
    for g in (0, 1):
        jp = TMP / f"jobs_gpu{g}.json"
        jp.write_text(json.dumps(split[g]))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONPATH=str(code))
        log = open(LOGS / f"gpu{g}.log", "w")  # noqa: SIM115  (stays open while the worker runs; closed below)
        procs.append((subprocess.Popen([sys.executable, __file__, "--worker", str(g), str(jp), str(code), str(data),
                                        str(masks)], env=env, stdout=log, stderr=subprocess.STDOUT), log))
    codes = [p.wait() for p, _ in procs]
    for _, log in procs:
        log.close()
    if any(codes):
        raise RuntimeError(f"GPU workers exited with {codes} (see logs/gpu*.log)")
    status.phase("summary")
    from defectlens_bench.eval.score import ROW_FIELDS, SUMMARY_FIELDS, aggregate, write_csv

    rows = [json.loads(x) for g in (0, 1) for x in (OUT / f"rows_gpu{g}.jsonl").read_text().splitlines()]
    write_csv(OUT / "per_class.csv", rows, [*ROW_FIELDS, "pca_rank", "map_scale_log2", "map_kept"])
    write_csv(OUT / "summary.csv", aggregate(rows), SUMMARY_FIELDS)
    (OUT / "RUN.json").write_text(json.dumps({
        "eval_code_commit": man["commit"], "anomalyvfm_repo_commit": status.data.get("repo_commit"),
        "rows": len(rows), "classes": len(jobs), "non_canonical_rows": sum(r["testset"] != "canonical" for r in rows),
        "mask_sources": sorted({r["mask_source"] for r in rows}), "wall_min": round((time.time() - T0) / 60, 1)},
        indent=1))
    status.phase("done")
    status.save()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6]))
    else:
        sys.path.insert(0, str(bundle_dir(lambda p: "anomalyvfm-repro-code-bundle" in p.read_text()) / "repo" / "src"))
        from anomalyvfm_repro import notebook as _nb

        status = _nb.Status(WORK)
        try:
            main()
        except Exception:
            status.data["error"] = traceback.format_exc()
            status.save()
            raise
