"""Building blocks shared by the GPU notebooks (they run in Kaggle's own Python; heavy work runs in the venv).

Why one module: each notebook is then a short, readable list of steps, and the parts that can be tested on the
Mac (training schedule, resume discovery) are tested. Every step raises on failure; the notebook records the
verdict in STATUS.json (see Status) and exits normally so Kaggle keeps every log.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import bundle, data, meta, protocol, subset

UV_VERSION = "0.13.8"
GATE_CLASS = {"visa": "candle", "mvtec": "bottle", "btad": "02", "mpdd": "tubes", "dtd": "Woven_001",
              "ksdd": "electrical commutators", "ksdd2": "ksdd2", "dagm": "Class1",
              **{d: d for d in ("br35h", "kvasir", "endo", "headct", "brainmri", "isic", "clinicdb", "colondb",
                                "tn3k")}}
GATE_IMAGES = (4, 4)
# The pixel-only sets hold no normal image: their gate subsets are 8 anomalous images (pixel metrics need only masks)
GATE_IMAGES_FOR = {d: (0, 8) for d in protocol.PIXEL_ONLY}
PAPER_METRICS = ["I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max"]
ALL_PAIRS = ["0:10"] + [f"{k}:{s}" for k in (1, 2, 4) for s in (10, 20, 30)]


class Status:
    """STATUS.json: ok flag, current phase, phase start times and anything a step records."""

    def __init__(self, out: Path):
        self.out, self.t0 = out, time.time()
        self.data = {"ok": False, "phase": "start", "phases": {}, "notes": []}
        self.lock = threading.Lock()  # both GPU threads record progress

    def elapsed(self) -> float:
        return time.time() - self.t0

    def save(self) -> None:
        with self.lock:
            self.data["elapsed_s"] = round(self.elapsed())
            (self.out / "STATUS.json").write_text(json.dumps(self.data, indent=1))

    def phase(self, name: str) -> None:
        self.data["phase"] = name
        self.data["phases"][name] = {"start_s": round(self.elapsed())}
        self.save()
        print(f"\n===== [{self.elapsed():7.0f} s] {name} =====", flush=True)


def run(cmd: list[str], log: Path, env: dict | None = None, cwd: Path | None = None) -> None:
    """Run a command with its output in `log`; raise with the log's tail if it fails."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=cwd, check=False).returncode
    if code != 0:
        tail = "".join(log.read_text().splitlines(keepends=True)[-40:])
        raise RuntimeError(f"command failed (exit {code}): {' '.join(map(str, cmd))}\n--- {log} (tail) ---\n{tail}")


def parallel(workers: dict[str, callable]) -> dict[str, str]:
    """Run one function per GPU in threads; return {gpu: error} for the ones that raised (empty = all fine)."""
    errors = {}

    def wrap(gpu: str, fn) -> None:
        try:
            fn(gpu)
        except Exception as e:  # noqa: BLE001  (returned to the caller, which records it)
            errors[gpu] = f"{type(e).__name__}: {e}"

    threads = [threading.Thread(target=wrap, args=(g, f)) for g, f in workers.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return errors


def inputs(status: Status, tmp: Path) -> tuple[Path, Path, dict]:
    """Materialize and verify the code bundle; locate and verify the data notebook output. Returns (B, D, files)."""
    B = bundle.materialize(bundle.find_bundle(Path("/kaggle/input")), tmp / "bundle")
    status.data["repo_commit"] = bundle.verify(B, materialized=True)["repo_commit"]
    manifest = data.find_data_manifest(Path("/kaggle/input"), bundle.find_bundle(Path("/kaggle/input")))
    D, dm = manifest.parent, json.loads(manifest.read_text())
    files = {"visa": D / "visa" / "VisA_20220922.tar", "visa_split": D / "visa" / "split_csv" / "1cls.csv",
             "mvtec": D / "mvtec" / "mvtec_anomaly_detection.tar.xz", "clip": D / "clip" / "ViT-L-14-336px.pt",
             "visa_meta": D / "visa" / "meta.json", "mvtec_meta": D / "mvtec" / "meta.json"}
    for key, path in files.items():
        if data.sha256_of(path) != dm["files"][key]["sha256"]:
            raise RuntimeError(f"{path} does not match DATA_MANIFEST.json")
    return B, D, files


def environment(status: Status, B: Path, tmp: Path, out: Path) -> tuple[str, dict, Path, Path]:
    """Locked venv, patched upstream copy and a copy without patch 0001; returns (python, env, up, up_no0001)."""
    if shutil.which("git") is None:
        raise RuntimeError("git is missing (patches are applied with git apply)")
    run([sys.executable, "-m", "pip", "install", "-q", f"uv=={UV_VERSION}"], out / "logs" / "uv_install.log")
    venv = tmp / "venv"
    py = str(venv / "bin" / "python")
    run(["uv", "venv", "--python", "3.12", str(venv)], out / "logs" / "venv.log")
    run(["uv", "pip", "sync", "--python", py, "--require-hashes", str(B / "repo" / "env" / "requirements.lock.txt")],
        out / "logs" / "pip_sync.log")
    env = dict(os.environ, PYTHONPATH=str(B / "repo" / "src"))
    up, up_no0001 = tmp / "upstream_patched", tmp / "upstream_without_0001"
    run([py, "-m", "adaptclip_repro.upstream", "prepare", "--src", str(B / "upstream"), "--dst", str(up)],
        out / "logs" / "prepare_patched.log", env)
    run([py, "-m", "adaptclip_repro.upstream", "prepare", "--src", str(B / "upstream"), "--dst", str(up_no0001),
         "--exclude", "0001"], out / "logs" / "prepare_without_0001.log", env)
    run([py, "-c", "import json, sys, torch, adaptcliplib, dataset, tools, metrics; print(json.dumps({'python': "
         "sys.version, 'torch': torch.__version__, 'gpus': [torch.cuda.get_device_name(i) for i in "
         "range(torch.cuda.device_count())]}))"], out / "logs" / "G1_env.log",
        dict(env, PYTHONPATH=f"{env['PYTHONPATH']}:{up}"))
    status.data["G1"] = json.loads((out / "logs" / "G1_env.log").read_text().strip().splitlines()[-1])
    if len(status.data["G1"]["gpus"]) != 2:
        raise RuntimeError(f"expected 2 GPUs, got {status.data['G1']['gpus']}")
    return py, env, up, up_no0001


def datasets(py: str, env: dict, files: dict, tmp: Path, out: Path) -> tuple[Path, Path]:
    """Extract both datasets with the saved meta.json, check them, build the gate subsets; (data_root, gate_root)."""
    roots = {ds: data.prepare_root(ds, files[ds], tmp / "extract", meta_json=files[f"{ds}_meta"],
                                   split_csv=files["visa_split"]) for ds in ("visa", "mvtec")}
    data_root = data.link_roots(roots, tmp / "data")
    run([py, "-c", "import json; from pathlib import Path; from adaptclip_repro import meta; "
         f"[meta.check_meta(d, json.loads((Path('{data_root}') / d / 'meta.json').read_text()), "
         f"Path('{data_root}') / d) for d in ('visa', 'mvtec')]; print('meta OK')"], out / "logs" / "meta_check.log", env)
    gate_root = tmp / "gate_data"
    gate_root.mkdir()
    for ds in ("visa", "mvtec"):
        run([py, "-c", "from pathlib import Path; from adaptclip_repro.subset import make_subset_root; "
             f"print(make_subset_root(Path('{data_root / ds}'), Path('{gate_root / ds}'), ['{GATE_CLASS[ds]}'], "
             f"{GATE_IMAGES[0]}, {GATE_IMAGES[1]}))"], out / "logs" / f"subset_{ds}.log", env)
    return data_root, gate_root


def extra_datasets(py: str, env: dict, tmp: Path, out: Path) -> tuple[Path, Path, dict]:
    """Phase 5: verify the data2 notebook's files, extract the four datasets with their saved meta.json, check them
    and build gate subsets. Returns (data_root, gate_root, counts)."""
    manifest = data.find_data_manifest(Path("/kaggle/input"), bundle.find_bundle(Path("/kaggle/input")),
                                       "DATA2_MANIFEST.json", "adaptclip-repro-data2")
    D2, dm = manifest.parent, json.loads(manifest.read_text())
    archives = {"btad": D2 / "btad" / "btad.zip", "mpdd": D2 / "mpdd" / "mpdd.tar",
                "dtd": D2 / "dtd" / "DTD-Synthetic.zip", "ksdd": D2 / "ksdd" / "ksdd_prepared.tar"}
    for ds, archive in archives.items():
        for key, path in ((ds, archive), (f"{ds}_meta", D2 / ds / "meta.json")):
            if data.sha256_of(path) != dm["files"][key]["sha256"]:
                raise RuntimeError(f"{path} does not match DATA2_MANIFEST.json")
    roots = {ds: data.prepare_root(ds, archive, tmp / "extract2", meta_json=D2 / ds / "meta.json")
             for ds, archive in archives.items()}
    data_root = data.link_roots(roots, tmp / "data2")
    run([py, "-c", "import json; from pathlib import Path; from adaptclip_repro import meta; "
         f"print(json.dumps({{d: meta.check_meta(d, json.loads((Path('{data_root}') / d / 'meta.json').read_text()), "
         f"Path('{data_root}') / d) for d in {sorted(archives)}}}))"], out / "logs" / "meta_check2.log", env)
    counts = json.loads((out / "logs" / "meta_check2.log").read_text().strip().splitlines()[-1])
    gate_root = tmp / "gate_data2"
    gate_root.mkdir()
    for ds in archives:
        run([py, "-c", "from pathlib import Path; from adaptclip_repro.subset import make_subset_root; "
             f"print(make_subset_root(Path('{data_root / ds}'), Path('{gate_root / ds}'), ['{GATE_CLASS[ds]}'], "
             f"{GATE_IMAGES[0]}, {GATE_IMAGES[1]}))"], out / "logs" / f"subset_{ds}.log", env)
    return data_root, gate_root, counts


def medical_datasets(upstream: Path, tmp: Path, out: Path, datasets: tuple[str, ...] = protocol.MEDICAL_TEST_DATASETS,
                     normal_references: tuple[str, ...] = (), search_root: Path = Path("/kaggle/input")
                     ) -> tuple[Path, Path, dict]:
    """Medical sets from AnomalyVFM-Repro's verified Kaggle copies (data.find_medical_inputs checks every file):
    link Br35H's, BrainMRI's and HeadCT's parts, extract EndoTect, ISIC, TN3K and the polyp file (Kvasir, ClinicDB,
    ColonDB) (only the sets in `datasets`), write and check
    meta.json (meta.write_medical_meta, counts = Table 7; sets in `normal_references` get a pool of normal
    references), keep a copy of each meta.json in the output, build gate subsets.
    Returns (data_root, gate_root, counts). Runs in the notebook's own Python: meta and subset need only the stdlib."""
    M, manifest, raw = data.find_medical_inputs(search_root, datasets)
    roots = {}
    links = {"br35h": ("no", "yes"), "brainmri": ("no", "yes"), "headct": ("head_ct", "labels.csv")}
    for ds in (d for d in datasets if d in links):  # read-only copies: a writable folder of links for meta.json
        roots[ds] = tmp / f"med_{ds}"
        roots[ds].mkdir()
        for part in links[ds]:
            (roots[ds] / part).symlink_to(M / ds / part, target_is_directory=(M / ds / part).is_dir())
    if "endo" in datasets:
        endo = data.extract(M / manifest["archives"]["endotect_test"]["file"], tmp / "med_endo", data.MARKERS["endo"])
        roots["endo"] = endo / "EndoTect_2020_Segmentation_Test_Dataset"
    if "isic" in datasets:  # two zips (images, masks): one root holding both top folders
        roots["isic"] = tmp / "med_isic"
        roots["isic"].mkdir()
        for key, folder in (("isic_test_data", "ISBI2016_ISIC_Part1_Test_Data"),
                            ("isic_test_gt", "ISBI2016_ISIC_Part1_Test_GroundTruth")):
            got = data.extract(M / manifest["archives"][key]["file"], tmp / f"med_{key}", folder)
            (roots["isic"] / folder).symlink_to(got / folder, target_is_directory=True)
    if "tn3k" in datasets:
        roots["tn3k"] = data.extract(M / manifest["archives"]["tn3k"]["file"], tmp / "med_tn3k",
                                     "tn3k/test-image") / "tn3k"
    if any(d in data.POLYP_SETS for d in datasets):
        polyp = data.extract(raw, tmp / "med_polyp", data.MARKERS["polyp"])
        roots.update({d: polyp / data.POLYP_FOLDERS[d] for d in datasets if d in data.POLYP_SETS})
    data_root = data.link_roots(roots, tmp / "med")
    counts, kept = {}, out / "medical_meta"
    kept.mkdir(parents=True)
    gate_root = tmp / "gate_med"
    gate_root.mkdir()
    for ds in datasets:
        normal = ds in normal_references
        info = meta.write_medical_meta(ds, data_root / ds, normal_references=normal)
        counts[ds] = dict(meta.check_meta(ds, info, data_root / ds, normal_references=normal),
                          image_modes=image_modes(data_root / ds, info))
        shutil.copyfile(data_root / ds / "meta.json", kept / f"{ds}_meta.json")
        subset.make_subset_root(data_root / ds, gate_root / ds, [GATE_CLASS[ds]], *GATE_IMAGES_FOR.get(ds, GATE_IMAGES))
    return data_root, gate_root, counts


def data3_datasets(tmp: Path, search_root: Path = Path("/kaggle/input")) -> tuple[Path, Path, dict]:
    """Phase 7 KSDD2 and DAGM from the data3 notebook output (registry P7-data): KSDD2's zip and both meta.json
    checked against DATA3_MANIFEST.json, KSDD2 extracted, DAGM's read-only class folders linked (as data3 did) and
    its file list checked against the manifest's list hash; then counts, pairing and gate subsets.
    Returns (data_root, gate_root, counts)."""
    manifest = data.find_data_manifest(search_root, bundle.find_bundle(search_root), "DATA3_MANIFEST.json",
                                       "adaptclip-repro-data3")
    D3, dm = manifest.parent, json.loads(manifest.read_text())
    for key, path in (("ksdd2", D3 / "ksdd2" / data.KSDD2_SOURCE["file"]), ("ksdd2_meta", D3 / "ksdd2" / "meta.json"),
                      ("dagm_meta", D3 / "dagm" / "meta.json")):
        if data.sha256_of(path) != dm["files"][key]["sha256"]:
            raise RuntimeError(f"{path} does not match DATA3_MANIFEST.json")
    extracted = tmp / "ksdd2_zip"
    data.extract(D3 / "ksdd2" / data.KSDD2_SOURCE["file"], extracted, "train")
    roots = {"ksdd2": extracted / dm["files"]["ksdd2_meta"]["root_inside_archive"]}
    droot, copies = data.dagm_root(search_root)
    if copies[str(droot)]["list_sha256"] != dm["files"]["dagm"]["list_sha256"]:
        raise RuntimeError(f"{droot}: DAGM files differ from DATA3_MANIFEST.json")
    roots["dagm"] = data.link_dagm(droot, tmp / "dagm")
    for ds, root in roots.items():
        shutil.copyfile(D3 / ds / "meta.json", root / "meta.json")
    data_root = data.link_roots(roots, tmp / "data3")
    counts, gate_root = {}, tmp / "gate_data3"
    gate_root.mkdir()
    for ds in roots:
        counts[ds] = meta.check_meta(ds, json.loads((data_root / ds / "meta.json").read_text()), data_root / ds)
        subset.make_subset_root(data_root / ds, gate_root / ds, [GATE_CLASS[ds]], *GATE_IMAGES)
    return data_root, gate_root, counts


def merge_roots(parts: list[Path], dest: Path) -> Path:
    """One data root holding every dataset of several roots (dest/<dataset> -> part/<dataset>); a dataset name seen
    twice stops (no silent choice)."""
    roots = {}
    for part in parts:
        for child in sorted(part.iterdir()):
            if child.name in roots:
                raise ValueError(f"dataset {child.name} in two roots: {roots[child.name]}, {child}")
            roots[child.name] = child.resolve()
    return data.link_roots(roots, dest)


# PIL modes whose convert("RGB") keeps the stored 8-bit colours (alpha dropped); CMYK, I, F etc. stop the run.
EIGHT_BIT_MODES = {"RGB", "L", "RGBA", "RGBX", "P", "PA", "LA"}


def image_modes(root: Path, info: dict) -> dict[str, int]:
    """How many test images have each PIL mode; raises on a mode whose conversion to RGB would change pixel values.

    test.py's transform (tools/utils.get_transform -> adaptcliplib/transform.image_transform) ends with
    image.convert('RGB'), so 8-bit modes (L, RGBA, P, ...) reach CLIP as RGB; Br35H holds 3 RGBA and 1 P image
    (gpu7-v1). 16-bit or float images (I, I;16, F) would be clipped silently, so they stop the run here, before any
    GPU time; this reads only the file headers.
    """
    from PIL import Image  # noqa: PLC0415  (Kaggle's Python has Pillow; the stdlib-only modules do not need it)

    modes: dict[str, int] = {}
    for items in info["test"].values():
        for item in items:
            with Image.open(root / item["img_path"]) as im:
                modes[im.mode] = modes.get(im.mode, 0) + 1
    if set(modes) - EIGHT_BIT_MODES:
        raise ValueError(f"{root}: image modes {modes}; convert('RGB') is lossless only for {sorted(EIGHT_BIT_MODES)}")
    return modes


def official_checkpoint(B: Path, direction: str) -> Path:
    """The authors' epoch-15 checkpoint for a direction, from the code bundle."""
    return B / "checkpoints" / protocol.checkpoint_dirname(protocol.DIRECTIONS[direction].train) / "epoch_15.pth"


def gate(status: Status, py: str, env: dict, B: Path, up: Path, up_no0001: Path, gate_root: Path, clip: Path,
         out: Path, jobs: dict[str, list[tuple[str, Path]]] | None = None) -> str:
    """G2 gate (default: both directions with the authors' checkpoints, one per GPU); returns the engine for full
    runs; raises if patch 0001 moved a number. jobs: {gpu: [(direction, checkpoint), ...]} to gate others."""
    G = out / "G2"
    base = [py, "-m", "adaptclip_repro.runner", "eval"]
    jobs = jobs or {"0": [("mvtec2visa", official_checkpoint(B, "mvtec2visa"))],
                    "1": [("visa2mvtec", official_checkpoint(B, "visa2mvtec"))]}

    def worker(pairs: list[tuple[str, Path]]):
        def job(gpu: str) -> None:
            genv = dict(env, CUDA_VISIBLE_DEVICES=gpu)
            for direction, checkpoint in pairs:
                test = protocol.DIRECTIONS[direction].test
                # medical and Phase 7 sets: only their defined metrics (image-only sets have no masks, pixel-only
                # sets no normal image);
                # the other datasets keep the gate's earlier setting (test.py's default list)
                metrics = (["--metrics", *protocol.metrics_for(test)]
                           if test in protocol.MEDICAL_TEST_DATASETS + protocol.PHASE7_TEST_DATASETS else [])
                common = ["--direction", direction, "--data-root", str(gate_root), "--checkpoint", str(checkpoint),
                          "--clip-weights", str(clip), *metrics]
                run(base + common + ["--upstream", str(up), "--out", str(G / "official"), "--engine", "official"],
                    G / "logs" / f"{direction}_official.log", genv)
                run(base + common + ["--upstream", str(up), "--out", str(G / "single"), "--engine", "single-pass"],
                    G / "logs" / f"{direction}_single.log", genv)
                run(base + common + ["--upstream", str(up_no0001), "--out", str(G / "without_0001"), "--engine",
                                     "official", "--shots", "0", "1", "--seeds", "10"],
                    G / "logs" / f"{direction}_without_0001.log", genv)
        return job

    errors = parallel({gpu: worker(pairs) for gpu, pairs in jobs.items()})
    if errors:
        raise RuntimeError("gate runs failed: " + json.dumps(errors))
    verdicts = {}
    for d in [direction for pairs in jobs.values() for direction, _ in pairs]:
        run([py, "-m", "adaptclip_repro.session", "gate", "--official", str(G / "official"), "--single",
             str(G / "single"), "--no0001", str(G / "without_0001"), "--out", str(G / f"gate_{d}.json"),
             "--direction", d, "--pairs", *ALL_PAIRS, "--no0001-pairs", "0:10", "1:10"], G / "logs" / f"gate_{d}.log", env)
        verdicts[d] = json.loads((G / f"gate_{d}.json").read_text())
    status.data["G2"] = {d: {k: v[k] for k in ("single_pass_identical", "patch_0001_identical")}
                         for d, v in verdicts.items()}
    if not all(v["patch_0001_identical"] for v in verdicts.values()):
        raise RuntimeError("patch 0001 changed a number: see G2/gate_*.json")
    if all(v["single_pass_identical"] for v in verdicts.values()):
        return "single-pass"
    status.data["notes"].append("single-pass engine differed from test.py on the gate: full runs use the official engine")
    return "official"


def evaluate(py: str, env: dict, gpu: str, direction: str, checkpoint: Path, data_root: Path, clip: Path, up: Path,
             engine: str, out_root: Path, log_dir: Path, shot_groups: list[list[int]] | None = None,
             official: bool = True, map_runs: list[str] = ()) -> None:
    """Full evaluation of one checkpoint on one direction (the paper's metrics defined for its test set), then the
    per-shot summaries. shot_groups splits the 10 settings into separate passes (Kvasir: the pixel maps of all 10
    settings would take 11 GB of host memory); each pass's run record and console log get a _shots<k-k> suffix.
    Phase 7: official=False (new datasets) skips the official Evaluator and its per-shot summaries; map_runs
    ('0:10', ...) are the settings whose 256x256 maps are saved (only those whose shots this pass runs)."""
    genv = dict(env, CUDA_VISIBLE_DEVICES=gpu)
    metrics = protocol.metrics_for(protocol.DIRECTIONS[direction].test)
    groups = shot_groups or [sorted(protocol.SHOT_SEEDS)]
    for group in groups:
        tag = "" if len(groups) == 1 else "_shots" + "-".join(map(str, group))
        run([py, "-m", "adaptclip_repro.runner", "eval", "--direction", direction, "--data-root", str(data_root),
             "--checkpoint", str(checkpoint), "--clip-weights", str(clip), "--upstream", str(up), "--out",
             str(out_root), "--engine", engine, "--metrics", *metrics, "--shots", *map(str, group),
             *([] if official else ["--no-official"]),
             *(["--map-runs", *mine] if (mine := [r for r in map_runs if int(r.split(":")[0]) in group]) else [])],
            log_dir / f"{direction}{tag}.log", genv)
        for name in ("single_pass_run.json", "single_pass_console.log") if tag else ():
            src = out_root / direction / name
            if src.exists():
                src.rename(src.with_name(f"{src.stem}{tag}{src.suffix}"))
    if not official:
        return
    run([py, "-m", "adaptclip_repro.session", "aggregate", "--root", str(out_root), "--direction", direction,
         "--upstream", str(up), "--out", str(out_root / direction / "summary"),
         "--shots", *map(str, sorted({k for g in groups for k in g}))], log_dir / f"aggregate_{direction}.log", env)


# ---- training schedule (Mac-tested) ------------------------------------------------------------------------
def latest_complete_epoch(save_dir: Path) -> int:
    """Highest n with both epoch_n.pth and state_n.pth in save_dir (0 if none): the epoch a resume continues from."""
    epochs = [int(p.stem.split("_")[1]) for p in save_dir.glob("epoch_*.pth")]
    return max([n for n in epochs if (save_dir / f"state_{n}.pth").is_file()], default=0)


def find_previous_training(search_root: Path, dirname: str, exclude: list[Path]) -> Path | None:
    """A training folder (B2/<dirname>) left by an earlier session among the inputs, with the most epochs."""
    excluded = [e.resolve() for e in exclude]
    found = [p for p in search_root.rglob(dirname) if p.is_dir() and p.parent.name == "B2"
             and not any(e in p.resolve().parents for e in excluded)]
    found = [p for p in found if latest_complete_epoch(p) > 0]
    return max(found, key=latest_complete_epoch, default=None)


def epoch_fits(elapsed_s: float, deadline_s: float, epoch_s: float, margin: float = 1.15) -> bool:
    """Start another epoch only if it ends before the deadline with `margin` (epochs vary with shared CPUs)."""
    return elapsed_s + epoch_s * margin <= deadline_s


def train(status: Status, py: str, env: dict, gpu: str, dataset: str, data_root: Path, clip: Path, up: Path,
          out_root: Path, deadline_s: float, first_epoch_estimate_s: float, extra: list[str] = (),
          record: tuple[str, str] | None = None, epochs: int = protocol.EPOCHS) -> bool:
    """Train one epoch per call until `epochs` or the deadline; returns True when that epoch exists.

    extra: more runner train arguments (Phase 6: --feature-cache, --seed); record: where STATUS.json keeps the
    progress, (section, name), default ("B2", dataset).
    """
    save_dir = out_root / protocol.checkpoint_dirname(dataset)
    section, name = record or ("B2", dataset)
    record = status.data.setdefault(section, {}).setdefault(name, {"epoch_seconds": []})
    epoch_s = first_epoch_estimate_s
    while (done := latest_complete_epoch(save_dir)) < epochs:
        if not epoch_fits(status.elapsed(), deadline_s, epoch_s):
            record.update(stopped_for_deadline=True, epochs_done=done)
            status.save()
            return False
        t0 = time.time()
        cmd = [py, "-m", "adaptclip_repro.runner", "train", "--dataset", dataset, "--upstream", str(up),
               "--data-root", str(data_root), "--clip-weights", str(clip), "--out", str(out_root),
               "--epochs", str(done + 1), "--gpu", gpu, *extra] + (["--resume-epoch", str(done)] if done else [])
        run(cmd, out_root / "logs" / f"{dataset}_epoch{done + 1}.log", env)
        epoch_s = time.time() - t0
        record["epoch_seconds"].append(round(epoch_s))
        record["epochs_done"] = done + 1
        status.save()
    record["complete"] = True
    status.save()
    return True


def train_losses(save_dir: Path) -> dict[int, dict]:
    """Per-epoch unrounded losses, seconds and peak memory from patch 0004's log lines (last line per epoch wins,
    since a resumed run appends to the same log)."""
    pattern = re.compile(r"repro epoch=(\d+) global_loss=(\S+) local_loss=(\S+) seconds=(\S+) peak_mem_bytes=(\d+)")
    out = {}
    for log in sorted(save_dir.glob("*_train_log.txt")):
        for m in pattern.finditer(log.read_text()):
            out[int(m[1])] = {"global": float(m[2]), "local": float(m[3]), "seconds": float(m[4]),
                              "peak_mem_bytes": int(m[5])}
    return out


A1_FLOOR = 1e-4  # relative loss difference always accepted (float noise of features computed in other batches)


def a1_rehearsal_verdict(live_a: dict, live_b: dict, cached: dict) -> dict:
    """Registry A1-proof (b): per epoch and loss, |cached - live_a| <= 3 x |live_b - live_a| + A1_FLOOR x |live_a|.

    live_a / live_b: two uncached runs (their difference measures the GPU's own run-to-run noise); cached: the run
    reading the feature cache. All three on the same subset, same seed.
    """
    if not live_a or set(live_a) != set(live_b) or set(live_a) != set(cached):
        raise ValueError(f"epochs differ: {sorted(live_a)}, {sorted(live_b)}, {sorted(cached)}")
    rows = []
    for epoch in sorted(live_a):
        for loss in ("global", "local"):
            a, b, c = live_a[epoch][loss], live_b[epoch][loss], cached[epoch][loss]
            allowed = 3 * abs(b - a) + A1_FLOOR * abs(a)
            rows.append({"epoch": epoch, "loss": loss, "live": a, "live_again": b, "cached": c,
                         "diff": abs(c - a), "noise": abs(b - a), "allowed": allowed, "pass": abs(c - a) <= allowed})
    return {"pass": all(r["pass"] for r in rows), "rows": rows}


# ---- follow-up sessions (Mac-tested) -----------------------------------------------------------------------
def find_previous_status(search_root: Path, session: str) -> tuple[dict, Path]:
    """STATUS.json of the named earlier session (its output folder is /kaggle/input/notebooks/<owner>/<session>/)."""
    found = [p for p in search_root.rglob("STATUS.json") if p.parent.name == session]
    if len(found) != 1:
        raise RuntimeError(f"expected one STATUS.json from session {session!r} under {search_root}, found {found}")
    return json.loads(found[0].read_text()), found[0].parent


def plan_session(previous: dict | None, previous_root: Path | None, current_commit: str) -> dict:
    """What a follow-up GPU session still has to do, from the previous session's STATUS.json and outputs."""
    prev = previous or {}
    gate_ok = all(v.get("single_pass_identical") and v.get("patch_0001_identical")
                  for v in prev.get("G2", {}).values()) and len(prev.get("G2", {})) == 2
    same_code = prev.get("repo_commit") == current_commit
    a2_done = ("visa2mvtec" in prev.get("A2_done", []) and previous_root is not None
               and (previous_root / "A2" / "visa2mvtec" / "summary").is_dir())
    return {"run_gate": not (gate_ok and same_code), "engine": prev.get("engine", "single-pass") if same_code else None,
            "run_a2": not a2_done, "b3_done": list(prev.get("B3_done", []))}
