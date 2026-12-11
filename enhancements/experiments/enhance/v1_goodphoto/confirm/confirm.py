"""V1 held-out confirmation (registry EXP-V1b-confirm): V1's trained weights, evaluation only, on MVTec AD and BTAD.

What: V1, the good-photo path inside AnomalyVFM (a zero-initialised compare block trained once on synthetic pairs in
Kaggle run defectlens-v1-goodphoto v3, commit fd8212d), passed its registered rule on the development datasets MPDD and
VisA. The same rule must now hold on datasets that no V1 design choice has seen. This notebook trains nothing: it loads
V1's weights from that run's output and evaluates k = 0, 1, 2, 4 good photos on MVTec AD (15 classes) and BTAD (3).
Why this shape: V1's own notebook file (experiments/enhance/v1_goodphoto/train_eval/main.py) is embedded byte for byte
(make_kernel.py writes it in base64; SHA-256 checked) and loaded as a module, so the evaluation is exactly the code that
produced V1's result. One function is swapped: V1's check_ids counts only good/ folders as normal, while BTAD keeps its
normal photos in ok/ (defects in ko/); T0b's check_ids (the same check with NORMAL_DIRS = good, ok) replaces it. V1 reads
good photos from <class>/train/good, so BTAD's train/ok is exposed under that name through a symlinked view.
Pairing: V1 draws good photos with the same shuffle as T0/T0b (random.Random(seed), draws 42-46), so V1's k = 1 photo is
T0b's SubspaceAD photo; the notebook checks this against T0b's references.csv before evaluating anything.
Gates (registry stop rule; any failure stops the run): SHA-256 pins (archives, V1's file, T0b's references), the V1
run identity (its STATUS.json next to the weights), identical references, and parity of the released checkpoint with
the P7 maps on one class of each dataset.
Outputs (/kaggle/working/v1b): STATUS.json, metrics_image.csv, metrics_pixel.csv, parity/parity.json, summary.json and
logs/. The decision rule is applied on the Mac by experiments/enhance/v1_goodphoto/verdict.py with T0b's numbers.
Kaggle: GPU T4 (as V1, so the arithmetic matches), internet on (the released checkpoint for the parity gate).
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

MODE = "full"  # "smoke": every gate, then the first class of each dataset; "full": every class
DATASETS = ("mvtec_ad", "btad")
PARITY_CLASSES = {"mvtec_ad": ["bottle"], "btad": ["01"]}  # one class per dataset: both data paths are checked
NORMAL_DIRS = ("good", "ok")  # MVTec AD keeps normal photos in good/, BTAD in ok/ (its defects in ko/)
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
MVTEC_TAR_SHA256 = "cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d"  # = T0b (test checks)
BTAD_ZIP_SHA256 = "461c9387e515bfed41ecaae07c50cf6b10def647b36c9e31d239ab2736b10d2a"  # = T0b (test checks)
V1_FILE_SHA256 = "a300bc7b1aa97ee09f7ce4e4e0067711256148b520e9dae749925b7c28a6e468"  # train_eval/main.py at fd8212d
V1_RUN = {"kernel": "defectlens-v1-goodphoto", "started_utc": "2026-12-08T17:45:01Z"}  # run v3, the measured one
T0B_KERNEL = "defectlens-t0b-gated"
T0B_REFS_SHA256 = "61d1c8e80a18fbd1a7e9e00f644e9c787524a1c6e81f54230fb37dcb66a3307a"  # t0b/references.csv of run v3
V1_SOURCE_B64 = None  # make_kernel.py writes V1's file here; None in the repository copy, which the tests import
WORK = Path("/kaggle/working/v1b")
TMP = Path("/kaggle/temp/v1b") if Path("/kaggle/temp").exists() else Path("/tmp/v1b")


# ------------------------------------------------------------------ data (copied from the frozen T0b code)
# These functions are byte-identical copies of experiments/enhance/t0b_gated/main.py (a test checks), so
# MVTec AD and BTAD are unpacked and checked exactly as T0b did.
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


def check_ids(root: Path, cls: str, ids, labels) -> list[Path]:
    """The test images of `cls` in the order of the AnomalyVFM maps; stops unless both id sets are identical.

    T0's check with one change: a photo is normal when its folder is any of NORMAL_DIRS (BTAD uses ok/ko)."""
    on_disk = {"/" + p.relative_to(root).as_posix() for d in sorted((root / cls / "test").glob("*")) if d.is_dir()
               for p in image_files(d)}
    ids = [str(i) for i in ids]
    if set(ids) != on_disk or len(ids) != len(on_disk):
        only_maps, only_disk = sorted(set(ids) - on_disk)[:3], sorted(on_disk - set(ids))[:3]
        raise RuntimeError(f"{cls}: ids differ (only in maps {only_maps}, only on disk {only_disk})")
    for i, y in zip(ids, labels):
        if int(y) != int(Path(i).parts[-2] not in NORMAL_DIRS):
            raise RuntimeError(f"{cls}: label {y} disagrees with the path {i}")
    return [root / i.lstrip("/") for i in ids]


def normal_train_dir(root: Path, cls: str) -> Path:
    """The folder of normal training photos (good/ for MVTec AD, ok/ for BTAD); exactly one must exist."""
    return single([root / cls / "train" / d for d in NORMAL_DIRS if (root / cls / "train" / d).is_dir()],
                  f"{cls} normal training folder")


# ------------------------------------------------------------------ new for the confirmation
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


def patched_v1(path: Path, name: str = "v1_main"):
    """V1's module with T0b's check_ids (normal = good/ or ok/) in place of its own; nothing else changes.

    eval_worker looks check_ids up in its module's globals at call time, so the swap reaches it."""
    v1 = load_v1(path, name)
    v1.check_ids = check_ids
    return v1


def _link(link: Path, target: Path) -> None:
    """Symlink link -> target; a second call with the same target is a no-op, another target is an error."""
    if link.is_symlink():
        if link.resolve() != target.resolve():
            raise RuntimeError(f"{link} already points to {link.resolve()}, not {target}")
        return
    link.symlink_to(target, target_is_directory=True)


def btad_view(root: Path, view: Path) -> Path:
    """BTAD in the layout V1 reads: <cls>/train/good -> the real train/ok and <cls>/test -> the real test.

    root: BTech_Dataset_transformed with <cls>/{train/ok, test/ok, test/ko}. No file is copied or renamed, so test
    ids keep their ok/ko folders and still match the P7 maps' ids ('/01/test/ok/0000.bmp')."""
    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        dst = view / cls_dir.name
        (dst / "train").mkdir(parents=True, exist_ok=True)
        _link(dst / "train" / "good", normal_train_dir(root, cls_dir.name))
        _link(dst / "test", cls_dir / "test")
    return view


def check_references(refs_csv: Path, roots: dict, pick, k_max: int) -> int:
    """Each of T0b's draws: V1's k = 1 photo must be T0b's photo for that dataset, class and seed.

    pick: V1's pick_references; V1's eval_worker calls pick(train_dir, seed, k_max)[:k], so [0] is its k = 1 photo.
    refs_csv: T0b's references.csv (dataset, class, seed, references = the photo's file name). Returns the number of
    draws checked; raises on a missing dataset or the first mismatch."""
    with open(refs_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"{refs_csv}: no draws")
    for r in rows:
        if r["dataset"] not in roots:
            raise RuntimeError(f"{refs_csv}: dataset {r['dataset']} has no data root")
        train_dir = Path(roots[r["dataset"]]) / r["class"] / "train" / "good"
        got = pick(train_dir, int(r["seed"]), k_max)[0].name
        if got != r["references"]:
            raise RuntimeError(f"{r['dataset']}/{r['class']} seed {r['seed']}: V1 would use {got}, "
                               f"T0b used {r['references']}")
    return len(rows)


def worker(argv: list[str]) -> None:
    """A worker process: V1's own worker_main, with check_ids swapped (V1B_V1_MAIN names V1's file)."""
    patched_v1(Path(os.environ["V1B_V1_MAIN"])).worker_main(argv)


def orchestrate() -> None:  # pragma: no cover  (Kaggle only; its pieces are tested one by one)
    WORK.mkdir(parents=True, exist_ok=True)
    logs = WORK / "logs"
    inp = Path("/kaggle/input")
    status = {"ok": False, "phase": "start", "mode": MODE, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ")}
    t_start = time.time()

    def save(phase: str) -> None:
        status["phase"], status["elapsed_s"] = phase, round(time.time() - t_start)
        (WORK / "STATUS.json").write_text(json.dumps(status, indent=1, default=str))
        print(f"===== [{status['elapsed_s']:6d} s] {phase}", flush=True)

    try:
        save("V1 file")
        TMP.mkdir(parents=True, exist_ok=True)
        v1_path = TMP / "v1_main.py"
        v1_path.write_bytes(base64.b64decode(V1_SOURCE_B64))
        v1 = load_v1(v1_path, "v1_orch")
        save("bundle")
        bundle_in = single([p.parent for p in inp.rglob("MANIFEST.json")
                            if json.loads(p.read_text()).get("kind") == v1.BUNDLE_KIND], "code bundle")
        status["bundle_commit"] = v1.check_bundle(bundle_in)
        sys.path.insert(0, str(bundle_in / "repo" / "src"))
        from anomalyvfm_repro import assets, notebook

        B, _ = notebook.materialize_bundle(TMP, inp)
        save("venv")
        py, env = notebook.venv(B, TMP, logs)
        tree = notebook.patched_tree(py, env, B, TMP, logs)
        save("inputs")
        W = notebook.find_output("anomalyvfm-repro-weights", "WEIGHTS_MANIFEST.json", inp, exclude=(bundle_in,))
        radio = W / assets.BY_KEY["radio_base"].dest
        if assets.sha256_file(radio) != assets.BY_KEY["radio_base"].sha256:
            raise RuntimeError(f"{radio}: RADIO base weights differ from the published SHA-256")
        data = notebook.find_output("adaptclip-repro-data", "DATA_MANIFEST.json", inp, exclude=(bundle_in,))
        data2 = notebook.find_output("adaptclip-repro-data2", "DATA2_MANIFEST.json", inp, exclude=(bundle_in,))
        mvtec_tar, btad_zip = data / "mvtec" / "mvtec_anomaly_detection.tar.xz", data2 / "btad" / "btad.zip"
        for path, want in {mvtec_tar: MVTEC_TAR_SHA256, btad_zip: BTAD_ZIP_SHA256}.items():
            if sha256_of(path) != want:
                raise RuntimeError(f"{path}: SHA-256 differs from {want}")
        weights = single([p for p in inp.rglob("v1_trainable.pt") if V1_RUN["kernel"] in p.as_posix()], "V1 weights")
        run = json.loads((weights.parent / "STATUS.json").read_text())
        if not (run.get("ok") is True and run.get("started_utc") == V1_RUN["started_utc"]):
            raise RuntimeError(f"{weights}: not from V1 run v3 (started {run.get('started_utc')}, ok {run.get('ok')})")
        status["v1_weights"] = {"path": str(weights), "sha256": sha256_of(weights), "run_started_utc": run["started_utc"]}
        refs_csv = single([p for p in inp.rglob("references.csv") if T0B_KERNEL in p.as_posix()], "T0b references")
        if sha256_of(refs_csv) != T0B_REFS_SHA256:
            raise RuntimeError(f"{refs_csv}: SHA-256 differs from T0b run v3's references.csv")
        zmaps = {ds: str(single([p.parent for p in inp.rglob("MAPS_MANIFEST.json")
                                 if not p.is_relative_to(bundle_in)
                                 and p.parent.as_posix().endswith(f"maps/released/{ds}")], f"P7 maps {ds}"))
                 for ds in DATASETS}
        renv = dict(env, ANOMALYVFM_RADIO_DIR=str(B / "upstream" / "RADIO"), TORCH_HOME=str(W / "torch_home"),
                    PYTHONPATH=os.pathsep.join([str(tree), env.get("PYTHONPATH", "")]), V1B_V1_MAIN=str(v1_path))
        save("data")
        roots = {"mvtec_ad": str(prepare_mvtec(mvtec_tar, TMP)),
                 "btad": str(btad_view(prepare_btad(btad_zip, TMP), TMP / "btad_view"))}
        save("references (V1's k = 1 photo = T0b's photo)")
        status["references_checked"] = check_references(refs_csv, roots, v1.pick_references, max(v1.K_LIST))
        me = TMP / "v1b_main.py"
        me.write_bytes(Path(__file__).read_bytes())
        fm_path = B / "repo" / "src" / "anomalyvfm_repro" / "fullmetrics.py"
        classes = {ds: sorted(json.loads((Path(zmaps[ds]) / "MAPS_MANIFEST.json").read_text())["classes"])
                   for ds in DATASETS}
        if MODE == "smoke":
            classes = {ds: [c[0]] for ds, c in classes.items()}

        save("parity gate (released checkpoint, k = 0)")
        status["released_weights"] = assets.download(assets.BY_KEY["hf_radio"], TMP / "weights")
        notebook.run([py, me, "--role", "eval", "--tree", tree, "--out", WORK / "parity", "--fm", fm_path,
                      "--weights", TMP / "weights" / assets.BY_KEY["hf_radio"].dest, "--roots", json.dumps(roots),
                      "--zmaps", json.dumps(zmaps), "--classes", json.dumps(PARITY_CLASSES)],
                     logs / "parity.log", renv, cwd=tree)
        parity = json.loads((WORK / "parity" / "parity.json").read_text())
        ok, why = v1.parity_verdict(parity)
        status["parity"] = {"ok": ok, "why": why, "rows": parity}
        if not ok or len(parity) != sum(len(c) for c in PARITY_CLASSES.values()):
            raise RuntimeError(f"parity gate failed: {why} (registry stop rule: V1 is not evaluated)")

        save("evaluate V1 (k = 0, 1, 2, 4)")
        notebook.run([py, me, "--role", "eval", "--tree", tree, "--out", WORK, "--fm", fm_path, "--weights", weights,
                      "--roots", json.dumps(roots), "--zmaps", json.dumps(zmaps), "--classes", json.dumps(classes)],
                     logs / "eval.log", renv, cwd=tree)
        save("summary")
        import numpy as np

        fm = v1.load_module(fm_path, "fullmetrics_orch")
        p7 = {}
        for ds in DATASETS:
            man = json.loads((Path(zmaps[ds]) / "MAPS_MANIFEST.json").read_text())
            vals = []
            for cls in classes[ds]:
                zz = fm.load_maps(Path(zmaps[ds]) / man["classes"][cls]["file"])
                vals.append(100 * fm.image_metrics(np.asarray(zz["scores"]), np.asarray(zz["labels"]))["I-AUROC"])
            p7[ds] = sum(vals) / len(vals)
        summary = v1.summarise(WORK / "metrics_image.csv", p7)
        summary["anomalyvfm_released"] = p7
        (WORK / "summary.json").write_text(json.dumps(summary, indent=1))
        status["summary"] = summary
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
