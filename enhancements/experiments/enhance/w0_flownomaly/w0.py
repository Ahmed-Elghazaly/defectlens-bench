"""W0 · Flownomaly (best reported few-shot results) re-run under our protocol with V1's good photos; 2 x T4.

What: Flownomaly (arXiv 2610.32964, WACV 2027; official code github.com/b-rbmp/Flownomaly, Apache-2.0) reports 1-shot
image AUROC 97.8 (MVTec AD) and 95.3 (VisA). Our evaluator scores the same checkpoint differently from its paper for
other models (AnomalyVFM: up to 2.4 points), so a claim against it needs its own numbers on our data, photos and
metric. This notebook runs its released code unchanged (pinned commit, its own uv lock) on MVTec AD, VisA, MPDD and
BTAD at 1 shot with seeds 42-44, with one substitution: its support photos are V1's good photos (V1's pick_references,
draws 42-44), so every test photo is scored by Flownomaly and by V1 with the same good photo (paired comparison, and
the input of the offline fusion check W2a). Registry EXP-W0-flownomaly, backlog TASK-64. ENHANCE.md §10 W0.
How: data are prepared as the pack prepared them; BTAD is copied into the MVTec layout Flownomaly reads (good/ for ok/,
PNG files, <stem>_mask.png masks), with a map back to our ids. Flownomaly's generate_supports is replaced in its
workflow module by one that returns V1's photos (matched by file stem); train and infer are its own functions; the
image score is its own top_one_percent_score on its own maps. Two T4 adaptations (smoke run v1): its inference batch
falls from 128 to INFER_BATCH photos (a protocol constant; inference draws its noise per batch, so seeded scores differ
slightly from an H100 run's), and each dataset gets its own output folder (MVTec AD, MPDD and BTAD all use its
'mvtec' loader, and it refuses to mix runs in one folder). One worker per GPU (GPU 0: VisA + MPDD, GPU 1: MVTec AD
+ BTAD). Our metrics are computed on the Mac from the per-photo scores (rank AUROC, = sklearn's).
Outputs (/kaggle/working/w0): STATUS.json, logs/, w0/ w1/ (scores/<dataset>__<class>.npz: ids in our format, labels,
seeds, scores (seeds, N), maps (seeds, N, 48, 48) float16; flow/<dataset>/ its own checkpoints' metrics), timing.csv.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.util
import json
import os
import sys
import tarfile
import time
import traceback
import zipfile
from pathlib import Path

MODE = "full"  # "smoke": the first class of each dataset, seed 42; "full": every class, seeds 42-44
DATASETS = ("mpdd", "visa", "mvtec_ad", "btad")
GPU_DATASETS = {"0": ("visa", "mpdd"), "1": ("mvtec_ad", "btad")}  # = the pack's split
FLOW_DATASET = {"mvtec_ad": "mvtec", "mpdd": "mvtec", "btad": "mvtec", "visa": "visa"}  # Flownomaly's loaders
SEEDS = (42, 43, 44)  # Flownomaly's protocol seeds = V1's first three draws
RUN_SEEDS = SEEDS  # this notebook's seeds; make_kernel.py writes one seed per full notebook (all three take ~10.5 h on 2 x T4, near Kaggle's 12-h cutoff, and results are saved per dataset only at the end)
SHOT = 1
INFER_BATCH = 8  # Flownomaly infers 128 photos per batch (an H100); at 672 px DINOv2-G needs 8 on a 16 GB T4
FLOW_REPO = "https://github.com/b-rbmp/Flownomaly.git"
FLOW_COMMIT = "683a54d09303598f82d39c617e094ad7131edd80"  # main on 2026-12-09 (pushed 2026-11-19)
NORMAL_DIRS = ("good", "ok")
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
MVTEC_TAR_SHA256 = "cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d"  # = T0b, V1b, pack, probe
BTAD_ZIP_SHA256 = "461c9387e515bfed41ecaae07c50cf6b10def647b36c9e31d239ab2736b10d2a"  # = T0b, V1b, pack, probe
V1_FILE_SHA256 = "a300bc7b1aa97ee09f7ce4e4e0067711256148b520e9dae749925b7c28a6e468"  # train_eval/main.py at fd8212d
V1_SOURCE_B64 = None  # make_kernel.py writes V1's file here; None in the repository copy, which the tests import
WORK = Path("/kaggle/working/w0")
TMP = Path("/kaggle/temp/w0") if Path("/kaggle/temp").exists() else Path("/tmp/w0")


# ------------------------------------------------------------------ copied from the pack (pack.py)
# Byte-identical copies (a test checks): MVTec AD and BTAD are unpacked and checked as the pack did, and V1's file is
# loaded under the same SHA-256 check (V1 supplies pick_references, prepare_visa and prepare_mpdd).
def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def single(paths: list[Path], what: str) -> Path:
    if len(paths) != 1:
        raise RuntimeError(f"expected exactly one {what}, found {paths}")
    return paths[0]


def extract_tar(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as t:
        t.extractall(dest, filter="data")


def extract_zip(archive: Path, dest: Path) -> None:
    """Unzip into dest; stops if a member would leave dest."""
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        bad = [m for m in z.namelist() if m.startswith("/") or ".." in Path(m).parts]
        if bad:
            raise RuntimeError(f"{archive}: members that leave the folder: {bad[:3]}")
        z.extractall(dest)


def prepare_mvtec(tar: Path, work: Path) -> Path:
    """MVTec AD's official archive: <cls>/{train/good, test/<defect>, ground_truth} under one root."""
    extract_tar(tar, work / "mvtec_x")
    return single([p.parent for p in (work / "mvtec_x").rglob("bottle") if (p / "train" / "good").is_dir()],
                  "MVTec AD root")


def prepare_btad(zip_path: Path, work: Path) -> Path:
    """BTAD as AdaptCLIP-Repro's data2 stored it: BTech_Dataset_transformed/<cls>/{train/ok, test/ok, test/ko}."""
    extract_zip(zip_path, work / "btad_x")
    return single([p for p in (work / "btad_x").rglob("BTech_Dataset_transformed") if p.is_dir()], "BTAD root")


def image_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in IMAGE_EXT)


def normal_train_dir(root: Path, cls: str) -> Path:
    """The folder of normal training photos (good/ for MVTec AD, ok/ for BTAD); exactly one must exist."""
    return single([root / cls / "train" / d for d in NORMAL_DIRS if (root / cls / "train" / d).is_dir()],
                  f"{cls} normal training folder")


def load_v1(path: Path, name: str = "v1_main"):
    """V1's notebook file as a module, after checking it is byte for byte the file that produced V1's result.

    Registered in sys.modules first, as V1's own load_module does (dataclasses need it)."""
    if sha256_of(path) != V1_FILE_SHA256:
        raise RuntimeError(f"{path}: not V1's notebook file at fd8212d (SHA-256 differs)")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ new for W0
def btad_to_mvtec(src: Path, dest: Path) -> dict[str, str]:
    """BTAD (BTech_Dataset_transformed/<cls>/{train/ok, test/ok, test/ko, ground_truth/ko}) copied into the MVTec
    layout Flownomaly's mvtec loader reads: train/good, test/good, test/ko as PNG files, masks ground_truth/ko/
    <stem>_mask.png (0/255). Returns {Flownomaly's key 'cls/test/<type>/<stem>.png': our id '/cls/test/<ok|ko>/<file>'}
    for every test photo. A defect photo without a mask stops the run."""
    from PIL import Image

    keys: dict[str, str] = {}
    for cls_dir in sorted(p for p in src.iterdir() if p.is_dir()):
        cls = cls_dir.name
        for split, sub, out_sub in (("train", "ok", "good"), ("test", "ok", "good"), ("test", "ko", "ko")):
            folder = cls_dir / split / sub
            if not folder.is_dir():
                continue
            (dest / cls / split / out_sub).mkdir(parents=True, exist_ok=True)
            for img in image_files(folder):
                with Image.open(img) as im:
                    im.convert("RGB").save(dest / cls / split / out_sub / f"{img.stem}.png")
                if split != "test":
                    continue
                keys[f"{cls}/test/{out_sub}/{img.stem}.png"] = f"/{cls}/test/{sub}/{img.name}"
                if sub == "ko":
                    masks = [m for m in (cls_dir / "ground_truth" / "ko").glob(f"{img.stem}.*")
                             if m.suffix.lower() in IMAGE_EXT]
                    mask = single(masks, f"BTAD mask of {cls}/{img.name}")
                    (dest / cls / "ground_truth" / "ko").mkdir(parents=True, exist_ok=True)
                    with Image.open(mask) as m:
                        m.convert("L").point(lambda v: 255 if v > 0 else 0).save(
                            dest / cls / "ground_truth" / "ko" / f"{img.stem}_mask.png")
    return keys


def support_stems(v1, root: Path, classes: list[str], seeds, shot: int) -> dict[str, dict[str, list[str]]]:
    """{seed: {class: file stems}} of V1's good photos (pick_references on the class's normal training folder)."""
    return {str(seed): {cls: [p.stem for p in v1.pick_references(normal_train_dir(root, cls), seed, shot)]
                        for cls in classes} for seed in seeds}


def our_supports(picks: dict, shot: int):
    """A replacement for Flownomaly's generate_supports(dataset, indexed_train, shot, seed) returning V1's photos."""
    def generate(dataset, indexed_train, shot_arg, seed):
        if shot_arg != shot:
            raise RuntimeError(f"Flownomaly asked for {shot_arg} shots, the plan has {shot}")
        out = {}
        for category, samples in sorted(indexed_train.items()):
            by_stem = {s.stem: s for s in samples if s.anomaly_type == "good"}
            stems = picks[str(seed)][category][:shot]
            missing = [s for s in stems if s not in by_stem]
            if missing:
                raise RuntimeError(f"{category}: V1's good photos {missing} are not among Flownomaly's training photos")
            out[category] = [by_stem[s] for s in stems]
        return out
    return generate


def our_id(sample, id_map: dict | None) -> str:
    """Flownomaly's image_key 'cls/test/<type>/<file>' as our id '/cls/test/<type>/<file>' (BTAD through id_map)."""
    return id_map[sample.image_key] if id_map is not None else "/" + sample.image_key


def small_batches(batch: int) -> None:
    """Flownomaly's frozen PROTOCOL with inference_batch_size = batch, set in every loaded flownomaly module that
    holds the original object (each imported it by name), so its own code reads the new value at call time."""
    import dataclasses

    from flownomaly import calibration, detector, evaluation, protocol, workflow  # noqa: F401  (load before patching)

    old = protocol.PROTOCOL
    new = dataclasses.replace(old, inference_batch_size=batch)
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] == "flownomaly" and getattr(module, "PROTOCOL", None) is old:
            module.PROTOCOL = new


def flow_role(args) -> dict:  # runs inside Flownomaly's own venv
    """Train and infer one dataset with Flownomaly's own workflow and V1's photos; save per-photo scores and maps."""
    import h5py
    import numpy as np
    from flownomaly import workflow as wf
    from flownomaly.data import index_dataset
    from flownomaly.evaluation import top_one_percent_score
    from PIL import Image

    plan = json.loads(Path(args.plan).read_text())
    flow_ds, root, seeds = plan["flow_dataset"], plan["root"], plan["seeds"]
    out = Path(args.out)
    flow_out = str(out / "flow" / plan["dataset"])  # one folder per dataset: three of them use the 'mvtec' loader
    wf.generate_supports = our_supports(plan["supports"], plan["shot"])  # the one substitution (module global)
    small_batches(INFER_BATCH)
    t0 = time.time()
    wf.train_main_results(flow_ds, root, flow_out, plan["shot"], seeds, 2)
    t1 = time.time()
    wf.infer_main_results(flow_ds, root, flow_out, plan["shot"], seeds, 2)
    t2 = time.time()
    maps_dir = wf.result_directory(flow_out, flow_ds, plan["shot"]) / "anomaly_maps"
    indexed = index_dataset(flow_ds, root, "test")
    (out / "scores").mkdir(parents=True, exist_ok=True)
    counts = {}
    for category, samples in sorted(indexed.items()):
        order = [s for group in wf._anomaly_groups(samples) for s in group]  # the order infer wrote the maps in
        sizes = []
        for s in order:
            with Image.open(s.image_path) as im:
                sizes.append(im.size)  # PIL's (width, height), the convention of Flownomaly's own evaluation
        scores, maps = [], []
        for seed in seeds:
            with h5py.File(maps_dir / f"seed={seed}.h5", "r") as f:
                m = np.asarray(f[category])
            if len(m) != len(order):
                raise RuntimeError(f"{category} seed {seed}: {len(m)} maps for {len(order)} photos")
            scores.append([top_one_percent_score(m[i], sizes[i]) for i in range(len(order))])
            maps.append(m.astype(np.float16))
        np.savez(out / "scores" / f"{plan['dataset']}__{category}.npz",
                 ids=np.asarray([our_id(s, plan.get("id_map")) for s in order], dtype=str),
                 labels=np.asarray([int(s.anomaly_type != "good") for s in order], dtype=np.uint8),
                 seeds=np.asarray(seeds), scores=np.asarray(scores, dtype=np.float64), maps=np.stack(maps))
        counts[category] = len(order)
    return {"dataset": plan["dataset"], "classes": counts, "train_s": round(t1 - t0), "infer_s": round(t2 - t1)}


def worker(argv: list[str]) -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--role", choices=["flow"], required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--out", required=True)
    print(json.dumps({"result": flow_role(p.parse_args(argv))}, default=str), flush=True)


def subset_root(root: Path, classes: list[str], dest: Path, flow_dataset: str) -> Path:
    """A data root holding only `classes` (symlinks), for smoke runs; Flownomaly's loaders read every class folder."""
    base = root
    if flow_dataset == "visa" and (root / "1cls").is_dir():
        base = root / "1cls"
    dest.mkdir(parents=True, exist_ok=True)
    for cls in classes:
        link = dest / cls
        if not link.exists():
            link.symlink_to(base / cls, target_is_directory=True)
    return dest


def orchestrate() -> None:  # pragma: no cover  (Kaggle only; its pieces are tested one by one)
    WORK.mkdir(parents=True, exist_ok=True)
    logs = WORK / "logs"
    inp = Path("/kaggle/input")
    status = {"ok": False, "phase": "start", "mode": MODE, "flow_commit": FLOW_COMMIT,
              "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ")}
    t_start = time.time()

    def save(phase: str) -> None:
        status["phase"], status["elapsed_s"] = phase, round(time.time() - t_start)
        (WORK / "STATUS.json").write_text(json.dumps(status, indent=1, default=str))
        print(f"===== [{status['elapsed_s']:6d} s] {phase}", flush=True)

    try:
        save("V1 file")
        TMP.mkdir(parents=True, exist_ok=True)
        if V1_SOURCE_B64 is None:
            raise RuntimeError("V1_SOURCE_B64 is empty: run make_kernel.py")
        v1_path = TMP / "v1_main.py"
        v1_path.write_bytes(base64.b64decode(V1_SOURCE_B64))
        v1 = load_v1(v1_path, "v1_orch")
        save("bundle")
        bundle_in = single([p.parent for p in inp.rglob("MANIFEST.json")
                            if json.loads(p.read_text()).get("kind") == v1.BUNDLE_KIND], "code bundle")
        status["bundle_commit"] = v1.check_bundle(bundle_in)
        sys.path.insert(0, str(bundle_in / "repo" / "src"))
        from anomalyvfm_repro import notebook

        B, _ = notebook.materialize_bundle(TMP, inp)
        save("Flownomaly venv")
        flow = TMP / "Flownomaly"
        notebook.run(["git", "clone", "--quiet", FLOW_REPO, flow], logs / "flow_clone.log")
        notebook.run(["git", "-C", flow, "checkout", "--quiet", FLOW_COMMIT], logs / "flow_clone.log")
        notebook.run([sys.executable, "-m", "pip", "install", "-q", f"uv=={notebook.UV_VERSION}"], logs / "uv.log")
        fenv = dict(os.environ, UV_PROJECT_ENVIRONMENT=str(flow / ".venv"), TORCH_HOME=str(TMP / "torch_home"),
                    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        notebook.run(["uv", "sync", "--frozen", "--project", flow], logs / "flow_sync.log", fenv, cwd=flow)
        fpy = flow / ".venv" / "bin" / "python"
        torch_check = "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
        status["flow_torch"] = notebook.run([fpy, "-c", torch_check], logs / "flow_torch.log", fenv).strip()
        save("DINOv2-G (one download for both workers)")
        hub = "import torch; torch.hub.load('facebookresearch/dinov2:main', 'dinov2_vitg14_reg', source='github')"
        notebook.run([fpy, "-c", hub], logs / "dinov2.log", fenv, cwd=flow, timeout=3600)
        save("inputs")
        data = notebook.find_output("adaptclip-repro-data", "DATA_MANIFEST.json", inp, exclude=(bundle_in,))
        data2 = notebook.find_output("adaptclip-repro-data2", "DATA2_MANIFEST.json", inp, exclude=(bundle_in,))
        visa_tar, visa_split = data / "visa" / "VisA_20220922.tar", data / "visa" / "split_csv" / "1cls.csv"
        mpdd_tar = data2 / "mpdd" / "mpdd.tar"
        mvtec_tar, btad_zip = data / "mvtec" / "mvtec_anomaly_detection.tar.xz", data2 / "btad" / "btad.zip"
        pins = {visa_tar: v1.VISA_TAR_SHA256, visa_split: v1.VISA_SPLIT_SHA256,
                mpdd_tar: json.loads((data2 / "DATA2_MANIFEST.json").read_text())["files"]["mpdd"]["sha256"],
                mvtec_tar: MVTEC_TAR_SHA256, btad_zip: BTAD_ZIP_SHA256}
        for path, want in pins.items():
            if sha256_of(path) != want:
                raise RuntimeError(f"{path}: SHA-256 differs from {want}")
        save("data")
        btad_src = prepare_btad(btad_zip, TMP)
        ours = {"visa": v1.prepare_visa(visa_tar, visa_split, B / v1.SPOTDIFF_REL, TMP), "mpdd": v1.prepare_mpdd(mpdd_tar, TMP),
                "mvtec_ad": prepare_mvtec(mvtec_tar, TMP), "btad": btad_src}
        btad_keys = btad_to_mvtec(btad_src, TMP / "btad_mvtec")
        flow_roots = {"visa": ours["visa"], "mpdd": ours["mpdd"], "mvtec_ad": ours["mvtec_ad"],
                      "btad": TMP / "btad_mvtec"}
        classes = {ds: sorted(p.name for p in (ours[ds]).iterdir() if p.is_dir() and (p / "test").is_dir())
                   for ds in DATASETS}
        seeds = list(RUN_SEEDS)
        if MODE == "smoke":
            classes, seeds = {ds: c[:1] for ds, c in classes.items()}, [SEEDS[0]]
            flow_roots = {ds: subset_root(flow_roots[ds], classes[ds], TMP / "smoke" / ds, FLOW_DATASET[ds])
                          for ds in DATASETS}
        status["classes"], status["seeds"] = classes, seeds
        me = TMP / "w0_main.py"
        me.write_bytes(Path(__file__).read_bytes())
        plans = {}
        for ds in DATASETS:
            plan = {"dataset": ds, "flow_dataset": FLOW_DATASET[ds], "root": str(flow_roots[ds]), "shot": SHOT,
                    "seeds": seeds, "supports": support_stems(v1, ours[ds], classes[ds], seeds, SHOT),
                    "id_map": btad_keys if ds == "btad" else None}
            plans[ds] = TMP / f"plan_{ds}.json"
            plans[ds].write_text(json.dumps(plan))

        save("train + infer (GPU 0: VisA + MPDD, GPU 1: MVTec AD + BTAD)")
        results: dict = {}

        def job(gpu: str) -> None:
            for ds in GPU_DATASETS[gpu]:
                text = notebook.run([fpy, me, "--role", "flow", "--plan", plans[ds], "--out", WORK / f"w{gpu}"],
                                    logs / f"{ds}.log", dict(fenv, CUDA_VISIBLE_DEVICES=gpu), cwd=flow,
                                    timeout=11 * 3600)
                results[ds] = [json.loads(line) for line in text.splitlines() if line.startswith('{"result"')][-1]

        errors = notebook.parallel({gpu: job for gpu in GPU_DATASETS})
        status["results"] = results
        if errors:
            raise RuntimeError(f"worker errors: {errors}")
        status["ok"] = True
        save("done")
    except Exception as e:  # recorded in STATUS.json, then re-raised so Kaggle marks the run failed
        status["error"] = f"{type(e).__name__}: {e}"
        status["traceback"] = traceback.format_exc()
        save(status["phase"])
        raise


if __name__ == "__main__":
    if "--role" in sys.argv:
        worker(sys.argv[1:])
    else:
        orchestrate()
