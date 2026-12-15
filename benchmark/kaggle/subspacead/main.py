"""SubspaceAD under the benchmark protocol (Kaggle, 2 x T4, internet on for the locked venv and the DINOv2 weights).

What it runs: SubspaceAD's own functions (feature extraction with DINOv2-giant + registers, PCA from sufficient
statistics, residual scoring, official post-processing) taken unchanged from its notebook
(methods/subspacead/notebooks/industrial_6datasets.stripped.ipynb, shipped in the eval-code bundle), on
  - few-shot "R-standard-draws": the 7 sets with a training pool, k = 1, 2, 4, seeds 10 / 20 / 30, the reference
    images of benchmark/draws.csv (+ 30 random rotations each, none for transistor, as SubspaceAD);
  - batch zero-shot "T-batch-zero-shot-rerun": all 17 sets of our copies (PCA fitted on the class's test images).
Test images: every class's canonical test set, in the order of AnomalyVFM's official loaders on our verified copies
(the shared setup, benchmark/kaggle/common.py, shipped in the bundle as kaggle_common; runs v1-v3 carried an inline
copy whose statements the tests showed identical); labels from benchmark/testsets. ONLY limits the datasets (the
gap-filling runs: Liver CT).
Scoring: the shared evaluator against the canonical masks (score.score_file with MaskStore), per class and setting.
Outputs (/kaggle/working/subspacead/): per_class.csv, summary.csv, RUN.json, maps/ (compact files of seed 10 and of
batch zero-shot; the other seeds are scored and then dropped, so the output stays below Kaggle's 20 GB).
Checks before any GPU minute: every input against the manifests recorded in the repo; every reference image exists,
is a normal training image (KSDD2: empty _GT mask; DAGM: no label image) and is not a test image; every test id is in
the canonical test set and every canonical id is listed.
"""

import ast
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

T0 = time.time()
WORK = Path("/kaggle/working")
LOGS = WORK / "logs"
OUT = WORK / "subspacead"
TMP = Path("/tmp/vfm")
COMPACT = Path("/tmp/compact")
SUBSPACEAD_FUNCS = {"load_view", "ViewDataset", "make_loader", "rotation_angles", "_raw_features", "prepare_backbone",
                    "load_backbone", "get_model", "extract", "fit_pca", "score_batch", "_gauss_kernel", "postprocess"}
KEEP_SEED = "10"
ONLY: set[str] | None = None  # canonical datasets to run (None = all); the gap-filling runs set it
BATCH = True  # also score batch zero-shot (PCA on the class's test images): a second feature pass over them
REFS = "standard"  # "own": SubspaceAD's own recorded references and rotation key (benchmark_data/
#                     subspacead_own_draws.json; parity mode, variant R-own-draws-rerun)
KEY = "path"  # rotation key of the standard draws: "path" = the runner's first key (absolute path; variant
#               R-standard-draws), "own" = SubspaceAD's _stat_key on the path inside the dataset (machine-independent,
#               as its code keys it; variant R-standard-draws-ownkey)
SUB_DS = {"dtd_synthetic": "dtd"}  # SubspaceAD's own dataset ids where they differ from the canonical ones
KEEP_ALL_SCORES = False  # also keep per-image scores (ids, scores, labels; no maps) of settings whose maps are dropped,
#                          listed in INDEX.csv by the scored file's SHA-256 (= the row's file_sha256) for the bootstrap

def bundle_dir(kind_test) -> Path:
    hits = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json") if kind_test(p)]
    if len(hits) != 1:
        raise RuntimeError(f"expected one matching bundle, found {hits}")
    return hits[0]


def single(hits: list, what: str):
    if len(hits) != 1:
        raise RuntimeError(f"expected one {what}, found {hits}")
    return hits[0]


# ================================================================ jobs: test lists, references, checks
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
            key = job.get("ref_keys", {}).get(p) or f"{job['ds']}/{job['c']}/{os.path.relpath(p, '/')}"
            views = [(Path(p), a) for a in S["rotation_angles"](key, n_aug)]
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
        raw = np.zeros((n_test, len(models) + int(BATCH), G, G), dtype=np.float32)
        T1 = torch.zeros(D, dtype=torch.float64, device=dev)
        T2 = torch.zeros(D, D, dtype=torch.float64, device=dev)
        tn = 0
        for b, f in feats(items):
            if models:
                res = S["score_batch"](f, [m[0] for m in models], [m[1] for m in models])
                raw[b, :len(models)] = res.reshape(len(b), len(models), G, G).float().cpu().numpy()
            if BATCH:
                X = f.reshape(-1, D).double()
                T1 += X.sum(0)
                T2 += X.T @ X
                tn += X.shape[0]
        if BATCH:
            muT, CT, rT = S["fit_pca"](T1, T2, tn, CFG["TAU"], dev)
            for b, f in feats(items):
                res = S["score_batch"](f, [muT.to(dev)], [CT.to(dev)])
                raw[b, -1] = res.reshape(len(b), G, G).float().cpu().numpy()
        rows = []
        settings = [(c, *c.split("_")) for c in cfgs] + ([("T", "0", "0")] if BATCH else [])
        for j, (name, k, seed) in enumerate(settings):
            scores, maps = S["postprocess"](raw[:, j], dev, 256)
            variant = "T-batch-zero-shot-rerun" if name == "T" else r_variant()
            path = COMPACT / variant / job["ds"] / f"{k}shot_seed{seed}" / f"{job['c'].replace(' ', '_')}.npz"
            maps16, scale_log2 = compact.to_float16(maps)  # power-of-two factor: metric-neutral, avoids underflow
            entry = compact.save(path, job["ids"], scores, job["labels"], maps16)
            note = ("SubspaceAD functions from its notebook; DINOv2-g/reg 672 px; "
                    + ("PCA on the class's test images" if name == "T" else f"references benchmark/draws.csv k={k}"))
            row = score_file(path, source="subspacead", variant=variant, dataset=job["loader"], cls=job["cls"],
                             shots=int(k), seed=seed, note=note, testsets=testsets, masks=store)
            row["pca_rank"] = int(rT if name == "T" else models[j][2])
            if "own_ranks" in job and name != "T":  # parity mode: the rank SubspaceAD's own run recorded
                row["own_rank"] = int(job["own_ranks"][name])
            row["map_scale_log2"] = scale_log2
            row["map_kept"] = name == "T" or seed == KEEP_SEED
            if row["map_kept"]:
                dest = OUT / "maps" / path.relative_to(COMPACT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(path, dest)  # /tmp and /kaggle/working are different disks (os.replace fails)
                row["file"] = str(dest.relative_to(OUT))
                row["file_sha256"] = entry["sha256"]
            else:
                if KEEP_ALL_SCORES:  # the scored file's own ids / scores / labels, before it is deleted
                    z = compact.load(path)
                    sc = OUT / "scores" / path.relative_to(COMPACT)
                    sc.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(sc, ids=z["ids"], scores=z["scores"], labels=z["labels"])
                    row["scores_file"] = str(sc.relative_to(OUT))
                path.unlink()
            rows.append(row)
        with open(out_rows, "a") as fh:
            for r in rows:
                fh.write(json.dumps({**r, "_job": key}, default=float) + "\n")
        print(f"[gpu{gpu}] {key}: {n_test} images, {len(settings)} settings, {time.time() - t0:.0f} s", flush=True)


def r_variant() -> str:
    """The few-shot variant these settings write."""
    if REFS == "own":
        return "R-own-draws-rerun"
    return "R-standard-draws-ownkey" if KEY == "own" else "R-standard-draws"


def own_keys(jobs: list[dict], draws_csv: Path, roots: dict) -> list[dict]:
    """The standard-draw jobs with SubspaceAD's own rotation key per reference ("{its dataset id}/{class}/{path
    inside the dataset}", its _stat_key; the path is draws.csv's, relative to the dataset folder)."""
    import csv

    keys: dict[tuple[str, str], dict[str, str]] = {}
    with open(draws_csv, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["dataset"] in roots:
                p = str((Path(roots[r["dataset"]]) / r["path"]).resolve())  # as build_jobs resolves it
                keys.setdefault((r["dataset"], r["class"]), {})[p] = (
                    f"{SUB_DS.get(r['dataset'], r['dataset'])}/{r['class']}/{r['path']}")
    out = []
    for j in jobs:
        refs = {p for ps in j["refs"].values() for p in ps}
        table = keys.get((j["ds"], j["c"]), {})
        missing = refs - set(table)
        if missing:
            raise RuntimeError(f"{j['ds']}/{j['c']}: no draws.csv path for {sorted(missing)[:1]}")
        out.append({**j, "ref_keys": {p: table[p] for p in refs}} if refs else j)
    return out


def flags() -> dict:
    """The constants a gap run may change that the GPU workers (fresh processes) must see."""
    return {"BATCH": BATCH, "KEEP_ALL_SCORES": KEEP_ALL_SCORES, "KEEP_SEED": KEEP_SEED, "REFS": REFS, "KEY": KEY}


def own_refs(jobs: list[dict], own: dict, roots: dict) -> list[dict]:
    """The jobs of the classes in SubspaceAD's recorded run, with its own references per setting ("<k>_<seed>") as
    absolute paths, its rotation key per reference ("{its dataset id}/{category}/{path inside the dataset}", its
    _stat_key) and the PCA rank it recorded per setting. Classes it did not run are dropped."""
    out = []
    for j in jobs:
        entry = own.get(j["ds"], {}).get(j["c"])
        if entry is None:
            continue
        root = Path(roots[j["ds"]])
        refs, keys = {}, {}
        for name, st in sorted(entry["settings"].items()):
            paths = [str((root / rel).resolve()) for rel in st["shots"]]
            missing = [p for p in paths if not Path(p).is_file()]
            if missing:
                raise FileNotFoundError(f"{j['ds']}/{j['c']} {name}: SubspaceAD's reference {missing[0]} is missing")
            refs[name] = paths
            keys.update({p: f"{entry['sub_ds']}/{j['c']}/{rel}" for p, rel in zip(paths, st["shots"], strict=True)})
        out.append({**j, "refs": refs, "ref_keys": keys,
                    "own_ranks": {n: st["rank"] for n, st in entry["settings"].items()}})
    return out


def write_index(rows: list[dict], path: Path, write_csv) -> int:
    """INDEX.csv of the scores kept by KEEP_ALL_SCORES, in the score extraction's format (source, input_path, sha256
    = the scored file's SHA-256 = the row's file_sha256, n, scores_file) plus the setting; read by
    benchmark/bootstrap_run.py. Returns the number of entries (no file when 0)."""
    setting = ["variant", "dataset", "class", "shots", "seed"]
    kept = [{"source": "subspacead", "input_path": r["file"], "sha256": r["file_sha256"], "n": r["n_test"],
             "scores_file": r["scores_file"], **{k: r[k] for k in setting}} for r in rows if r.get("scores_file")]
    if kept:
        write_csv(path, kept, ["source", "input_path", "sha256", "n", "scores_file", *setting])
    return len(kept)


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
    sys.path.insert(0, str(data))
    import kaggle_common  # the shared setup (benchmark/kaggle/common.py in the bundle)

    prep = kaggle_common.setup(status, extract_d1=ONLY is None or bool(ONLY & {"mvtec", "visa"}))
    if ONLY and "liver_ct" in ONLY:
        kaggle_common.add_liver(prep, data)
    prep = kaggle_common.only(prep, ONLY)
    jobs = kaggle_common.build_jobs(prep, data)
    if REFS == "standard" and KEY == "own":  # the standard draws with SubspaceAD's own rotation key
        jobs = own_keys(jobs, data / "draws.csv", prep["roots"])
    if REFS == "own":  # parity mode: SubspaceAD's recorded references and rotation key instead of the standard draws
        jobs = own_refs(jobs, json.loads((data / "subspacead_own_draws.json").read_text()), prep["roots"])
    status.data["flags"] = flags()
    status.record("jobs", {"classes": len(jobs), "images": sum(len(j["files"]) for j in jobs),
                           "few_shot_classes": sum(bool(j["refs"]) for j in jobs)})
    # two GPUs: largest classes first, each to the less loaded GPU (cost ~ test images x passes + references)
    load, split = [0, 0], [[], []]
    for j in sorted(jobs, key=lambda j: -len(j["files"])):
        g = load.index(min(load))
        split[g].append(j)
        load[g] += (1 + int(BATCH)) * len(j["files"]) + 31 * len({p for ps in j["refs"].values() for p in ps})
    status.phase("gpu")
    from huggingface_hub import snapshot_download  # once, before the two workers (no concurrent downloads)

    status.data["backbone_path"] = snapshot_download("facebook/dinov2-with-registers-giant")
    status.save()
    procs = []
    gpus = [g for g in (0, 1) if split[g]]  # one job (the gap runs) needs one GPU; no idle worker
    for g in gpus:
        jp = TMP / f"jobs_gpu{g}.json"
        jp.write_text(json.dumps(split[g]))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONPATH=str(code),  # workers are fresh processes:
                   SUBSPACEAD_FLAGS=json.dumps(flags()))  # pass the flags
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

    rows = [json.loads(x) for g in gpus for x in (OUT / f"rows_gpu{g}.jsonl").read_text().splitlines()]
    missing = {j["ds"] for j in jobs} - {r["dataset"] for r in rows}
    if missing:
        raise RuntimeError(f"no result rows for {sorted(missing)}")
    # the workers got the flags through SUBSPACEAD_FLAGS: their rows must show them (else the hand-off broke)
    if KEEP_ALL_SCORES and any(not r["map_kept"] and not r.get("scores_file") for r in rows):
        raise RuntimeError("KEEP_ALL_SCORES is set but a worker kept no scores")
    if not BATCH and any(r["variant"].startswith("T-") for r in rows):
        raise RuntimeError("BATCH is off but a worker scored batch zero-shot")
    if any(r["map_kept"] != (r["variant"].startswith("T-") or str(r["seed"]) == KEEP_SEED) for r in rows):
        raise RuntimeError(f"maps kept for other seeds than KEEP_SEED = {KEEP_SEED}")
    if any(not r["variant"].startswith("T-") and r["variant"] != r_variant() for r in rows):
        raise RuntimeError(f"REFS = {REFS} but a worker wrote another few-shot variant")
    own = [r for r in rows if "own_rank" in r]
    rank_match = [sum(r["pca_rank"] == r["own_rank"] for r in own), len(own)] if own else None
    write_csv(OUT / "per_class.csv", rows,
              [*ROW_FIELDS, "pca_rank", "own_rank", "map_scale_log2", "map_kept", "scores_file"])
    write_index(rows, OUT / "INDEX.csv", write_csv)
    write_csv(OUT / "summary.csv", aggregate(rows), SUMMARY_FIELDS)
    (OUT / "RUN.json").write_text(json.dumps({
        "eval_code_commit": man["commit"], "anomalyvfm_repo_commit": status.data.get("repo_commit"),
        "rows": len(rows), "classes": len(jobs), "non_canonical_rows": sum(r["testset"] != "canonical" for r in rows),
        "mask_sources": sorted({r["mask_source"] for r in rows}), "own_rank_match": rank_match,
        "wall_min": round((time.time() - T0) / 60, 1)},
        indent=1))
    status.data["ok"] = True  # Status starts False; set only when every step finished
    status.phase("done")
    status.save()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        given = json.loads(os.environ["SUBSPACEAD_FLAGS"])  # main's values (a gap run may have changed them)
        BATCH, KEEP_ALL_SCORES = bool(given["BATCH"]), bool(given["KEEP_ALL_SCORES"])
        KEEP_SEED, REFS, KEY = str(given["KEEP_SEED"]), str(given["REFS"]), str(given["KEY"])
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
