"""Cost of every method at test time: seconds per image, GPU memory, parameters (Kaggle, one T4 of the two).

What is measured, the same way for each method, with the code that gives its benchmark scores:
  photos      the 83 test photos of MVTec AD "bottle" in the loader's order, one at a time (batch size 1), REPEATS
              passes after WARMUP photos; references: the standard draw of seed 10 at k = 1 and 4
  total_ms    from the photo's file to its image score and anomaly map in host memory (median over photos and passes)
  load_ms     reading and preprocessing the photo alone (median); model_ms = total_ms - load_ms
  refs_s      building one class's reference memory once (few-shot only)
  peak_gb     torch's highest allocated GPU memory while scoring (weights and reference memory included)
  params_m    parameters loaded at test time; trained_m: those the method trains; memory_mb: reference / memory bank
Methods: AnomalyVFM-Ref (k = 0 is AnomalyVFM's own path: the compare block adds nothing without references) with the
  residual add-on at k = 1, 4; SubspaceAD k = 1, 4; MRAD-FT and MRAD-CLIP (zero-shot); AdaptCLIP k = 0, 1, 4 (its own
  notebook: another environment and data layout).
Why wrappers for MRAD and AdaptCLIP: their scoring lives inside long evaluation loops; the timers wrap the loop's own
  per-image functions, so no loop is rewritten.
Outputs (/kaggle/working/speed/): <method>.json with the numbers, every single time and the image scores (compared on
the Mac with the benchmark's saved scores: proof that the timed path is the benchmark's path); STATUS.json, logs/.
"""

import importlib.util
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path("/kaggle/working")
LOGS, OUT, TMP = WORK / "logs", WORK / "speed", Path("/tmp/speed")
METHOD = ""  # "methods4" (AnomalyVFM-Ref, SubspaceAD, MRAD) or "adaptclip", set by the launcher
N_IMAGES, WARMUP, REPEATS, SHOTS, SEED = 83, 5, 3, (1, 4), 10
DATASET, CLASS = "mvtec", "bottle"
status = None  # the notebook's Status, set by gap_run before main()


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ================================================================ measuring
def sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def seconds(fn, *args):
    """(result, wall seconds) of fn(*args) with the GPU finished before and after."""
    sync()
    t0 = time.perf_counter()
    out = fn(*args)
    sync()
    return out, time.perf_counter() - t0


def reset_peak() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_gb() -> float:
    import torch

    return torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0


def n_params(modules, trained=None) -> dict:
    """Parameters (millions) of the modules, each tensor counted once; trained: the modules or tensors it trains."""
    def count(items):
        seen = {}
        for m in items:
            for p in (m.parameters() if hasattr(m, "parameters") else [m]):
                seen[id(p)] = p.numel()
        return sum(seen.values()) / 1e6

    return {"params_m": count(modules), "trained_m": count(trained or [])}


def summary(name: str, total: list, loading: list, scores: list, **more) -> dict:
    """One row; total, loading: seconds per photo and pass."""
    t, ld = 1000 * statistics.median(total), 1000 * statistics.median(loading)
    return {"method": name, "total_ms": t, "load_ms": ld, "model_ms": t - ld, "n_images": len(scores),
            "n_times": len(total), "peak_gb": peak_gb(), **more,
            "total_s_all": total, "load_s_all": loading, "scores": scores}


def bench(name: str, files: list, one, load_one, **more) -> dict:
    """Time one(path) -> image score (its map moved to host memory inside) and load_one(path) over the photos."""
    for p in files[:WARMUP]:
        one(p), load_one(p)
    reset_peak()
    total, loading, scores = [], [], []
    for r in range(REPEATS):
        for p in files:
            s, dt = seconds(one, p)
            total.append(dt)
            loading.append(seconds(load_one, p)[1])
            if r == 0:
                scores.append(float(s))
    return summary(name, total, loading, scores, **more)


def write(name: str, rows: list) -> None:
    import torch

    OUT.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    (OUT / f"{name}.json").write_text(json.dumps({"gpu": gpu, "torch": torch.__version__, "cpus": os.cpu_count(),
                                                  "class": f"{DATASET}/{CLASS}", "rows": rows}, indent=1))


# ================================================================ methods
def ref_rows(abl, job: dict, weights: Path, tree: Path, device, builder=None, spec=None) -> list:
    """AnomalyVFM-Ref: k = 0, then k references with the block-18 residual add-on (EXP-S1's settings)."""
    import torch
    from PIL import Image

    enh, w1, v1, spec, parts = abl.build("ref-rot1", weights, tree, device, builder, spec)
    w1.RIGHT = enh.V1_VIEWS
    model, decoder, predictor, compare, _, tf = parts
    d, g = spec["feat"], spec["grid"]
    trained = [p for p in model.parameters() if p.requires_grad]
    params = n_params([model, decoder, predictor, compare], [*trained, decoder, predictor, compare])
    rec = w1.TapRecorder(model, w1.TAP_BLOCKS[-1:])  # block 18 (enh.SIGNAL)

    def load_one(p):
        return tf(Image.open(p).convert("RGB")).to(device)

    def scorer(bank, bank18):
        def one(p):
            summ, toks, taps = w1.encode_taps(v1, model, tf, rec, [Path(p)], device)
            tokens = toks[0].to(device)
            _, lp, _ = w1.score_and_map(v1, compare, decoder, predictor, summ[:1].to(device),
                                        tokens.T.reshape(1, d, g, g), bank, spec, device)
            logit = float(lp[0]) + float(lp[1])
            if bank is None:
                return logit
            with torch.no_grad():
                r = 1.0 - (taps[0][0].to(device).float() @ bank18.T).max(dim=1).values
                return logit + enh.LAM * float(v1.topk_mean_t(r, w1.TOP_FRAC))
        return one

    def references(refs):
        views = [w1.view_taps(v1, model, tf, rec, Path(p), a, device) for p in refs for a in w1.RIGHT]
        return torch.cat([v[0] for v in views]).to(device), torch.cat([v[2][0] for v in views]).to(device).float()

    rows = []
    try:
        rows.append(bench("AnomalyVFM / AnomalyVFM-Ref, k = 0", job["files"], scorer(None, None), load_one, k=0,
                          **params))
        for k in SHOTS:
            refs = job["refs"][f"{k}_{SEED}"]
            references(refs)  # warm-up
            (bank, bank18), dt = seconds(references, refs)
            rows.append(bench(f"AnomalyVFM-Ref + add-on, k = {k}", job["files"], scorer(bank, bank18), load_one, k=k,
                              refs_s=dt, memory_mb=(bank.numel() + bank18.numel()) * 4 / 1e6, **params))
            del bank, bank18
    finally:
        for h in rec.handles:
            h.remove()
    return rows


def subspacead_rows(sub, job: dict, notebook: Path, device, functions: dict | None = None) -> list:
    """SubspaceAD: its own functions (sub = the SubspaceAD runner), 31 views per reference (30 random rotations)."""
    import numpy as np
    import torch

    S = functions or sub.load_subspacead(notebook)
    CFG = S["CFG"]
    model = S["get_model"](device)
    G, D = S["grid"](), model.config.hidden_size

    def load_one(p, angle=None):
        return torch.from_numpy(np.ascontiguousarray(S["load_view"](Path(p), CFG["IMG_SIZE"], angle)))[None].to(device)

    def references(refs):
        S1 = torch.zeros(D, dtype=torch.float64, device=device)
        S2 = torch.zeros(D, D, dtype=torch.float64, device=device)
        n = 0
        for p in refs:
            angles = S["rotation_angles"](job["ref_keys"][p], int(CFG["N_AUG"]))
            for i in range(0, len(angles), int(CFG["BATCH"])):
                X = S["extract"](model, torch.cat([load_one(p, a) for a in angles[i:i + int(CFG["BATCH"])]]), device)
                X = X.reshape(-1, D).double()
                S1, S2, n = S1 + X.sum(0), S2 + X.T @ X, n + X.shape[0]
        mu, C, _ = S["fit_pca"](S1, S2, n, CFG["TAU"], device)
        return mu.to(device), C.to(device)

    rows = []
    references(job["refs"][f"{SHOTS[0]}_{SEED}"])  # warm-up
    for k in SHOTS:
        (mu, C), dt = seconds(references, job["refs"][f"{k}_{SEED}"])

        def one(p, mu=mu, C=C):
            res = S["score_batch"](S["extract"](model, load_one(p), device), [mu], [C])
            scores, _ = S["postprocess"](res.reshape(1, G, G).float().cpu().numpy(), device, 256)
            return scores[0]

        rows.append(bench(f"SubspaceAD, k = {k}", job["files"], one, load_one, k=k, refs_s=dt,
                          memory_mb=(mu.numel() + C.numel()) * 4 / 1e6, **n_params([model])))
    return rows


def timed_calls(fn, times: list):
    """fn with the wall time of every call appended to times."""
    def wrapped(*args, **kw):
        out, dt = seconds(lambda: fn(*args, **kw))
        times.append(dt)
        return out
    return wrapped


class Enough(Exception):
    """All photos of the timing run are scored."""


def mrad_rows(mrad, jobs_path: Path, code: Path, data: Path, masks: Path) -> list:
    """MRAD-FT and MRAD-CLIP inside MRAD's own loop (the MRAD runner's worker on the timed photos, REPEATS times).

    One image = loading + CLIP forward (shared by the heads) + the head; the float64 diagnostic map of MRAD's
    evaluation is switched off (it plays no part in the scores)."""
    sys.path[:0] = [str(code), str(mrad.MRAD_ROOT), str(mrad.MRAD_ROOT / "MRAD")]
    import AnomalyCLIP_lib
    from src_v2 import async_pro
    from src_v2 import eval_all_heads as ev
    from src_v2.datasets.base import NormalizedAnomalyDatasetV2 as Photos

    load, clip, heads, scores, params, bank_mb, peaks = [], [], {}, {}, {}, [0.0], []
    model: list = []  # the CLIP model of the current pass
    encode, head_fn, get, load_clip = (ev.encode_shared_backbone_features, ev.forward_head_from_shared,
                                       Photos.__getitem__, AnomalyCLIP_lib.load)
    submit = async_pro.BoundedAsyncCategoryEvaluator.submit_category

    def head(**kw):
        out, dt = seconds(lambda: head_fn(**{**kw, "compute_f64_diagnostic": False}))
        h = kw["head"]
        heads.setdefault(h, []).append(dt)
        scores.setdefault(h, []).append(out["fused_score"])
        if h not in params:
            mods = list((kw["head_modules"] or {}).values())
            params[h] = n_params([*model, *mods], mods)
            bank = [kw[b] for b in ("cache_keys", "cache_values", "cache_keys_patch", "cache_values_patch")]
            bank_mb[0] = sum(t.numel() * t.element_size() for t in bank) / 1e6
        return out

    def load_model(*args, **kw):
        out = load_clip(*args, **kw)
        model[:] = [out[0]]
        return out

    ev.encode_shared_backbone_features = timed_calls(encode, clip)
    ev.forward_head_from_shared = head
    Photos.__getitem__ = timed_calls(get, load)
    AnomalyCLIP_lib.load = load_model
    for _ in range(REPEATS + 1):  # the first pass is the warm-up
        model.clear()
        async_pro.BoundedAsyncCategoryEvaluator.submit_category = submit  # the runner's worker wraps it each time
        reset_peak()
        mrad.worker(0, jobs_path, code, data, masks)
        peaks.append(peak_gb())
    n = N_IMAGES
    if len(load) != n * (REPEATS + 1) or len(clip) != len(load):
        raise RuntimeError(f"{len(load)} loads and {len(clip)} forwards for {REPEATS + 1} passes of {n} photos")
    rows = []
    for h, label in (("mrad-ft", "MRAD-FT"), ("mrad-clip", "MRAD-CLIP")):
        total = [a + b + c for a, b, c in zip(load[n:], clip[n:], heads[h][n:], strict=True)]
        row = summary(f"{label}, zero-shot", total, load[n:], scores[h][:n], k=0, memory_mb=bank_mb[0], **params[h])
        row["peak_gb"] = max(peaks[1:])  # MRAD's loop holds all its heads at once; the memory bank dominates
        rows.append(row)
    return rows


def adaptclip_rows(me, protocol, upstream: Path, data_path: Path, checkpoint: Path, tmp: Path) -> list:
    """AdaptCLIP inside its single-pass engine (me = adaptclip_repro.multi_eval) at batch size 1, one setting at a
    time; the loop ends after the timed photos. Its reference memory is built for all 15 classes at once: refs_s is
    that time divided by 15."""
    import torch

    protocol.BATCH_SIZE = 1
    score, load_upstream = me.score_batch, me.load_upstream
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for k in (0, *SHOTS):
        times, values, refs, memory, params, peaks, total, scores = [], [], [], [0.0], {}, [], [], []

        def timed(items, model, va, ta, pq, *args, times=times, values=values, params=params, **kw):
            if not times:
                reset_peak()  # from here on: weights, one class's reference memory, scoring
            if set(items["cls_name"]) != {CLASS}:
                raise RuntimeError(f"the test order does not start with {N_IMAGES} photos of {CLASS}")

            def run():
                out = score(items, model, va, ta, pq, *args, **kw)
                return out, [(m.cpu(), s.cpu()) for m, s in out[2]]
            (out, host), dt = seconds(run)
            times.append(dt)
            values.append(float(host[0][1][0]))
            params.update(params or n_params([model, va, ta, pq], [va, ta, pq]))
            if len(times) == N_IMAGES:
                raise Enough
            return out

        def upstream_with_timer(path, refs=refs, memory=memory):
            mod = load_upstream(path)
            build = mod.build_prompt_memory

            def timed_build(*args, **kw):
                (image, patch), dt = seconds(lambda: build(*args, **kw))
                refs.append(dt / len(args[3]))
                size = sum(t.numel() * t.element_size() for c in image for t in (image[c], *patch[c]))
                memory[0] = size / len(image) / 1e6
                return image, patch
            mod.build_prompt_memory = timed_build
            return mod

        me.score_batch, me.load_upstream = timed, upstream_with_timer
        try:
            for r in range(REPEATS):
                times.clear(), values.clear()
                try:
                    me.run(upstream, DATASET, data_path, checkpoint, [(k, SEED)], tmp / f"{k}shot_{r}", official=False,
                           full=False)
                    raise RuntimeError("AdaptCLIP's loop ended before the timed photos")
                except Enough:
                    peaks.append(peak_gb())
                total += times[WARMUP:]
                scores = scores or list(values)
        finally:
            me.score_batch, me.load_upstream = score, load_upstream
        from dataset import Dataset  # importable once run() has put the upstream copy on sys.path

        from tools import get_transform

        pre, target = get_transform(image_size=protocol.IMAGE_SIZE)
        photos = Dataset(root=str(data_path), transform=pre, target_transform=target, dataset_name=DATASET, k_shots=0,
                         save_dir=str(tmp), mode="test", seed=SEED)
        load = [seconds(lambda i=i, photos=photos: photos[i]["img"][None].to(device))[1] for i in range(N_IMAGES)]
        load = load[WARMUP:] * REPEATS
        few = {"refs_s": statistics.median(refs), "memory_mb": memory[0]} if k else {}
        row = summary(f"AdaptCLIP, k = {k}", [a + b for a, b in zip(total, load, strict=True)], load, scores, k=k,
                      **params, **few)
        row["peak_gb"] = max(peaks)
        rows.append(row)
    return rows


# ================================================================ orchestration
def bench_job(jobs: list) -> dict:
    """The timed class's job."""
    job = next(j for j in jobs if (j["ds"], j["c"]) == (DATASET, CLASS))
    if len(job["files"]) != N_IMAGES:
        raise RuntimeError(f"{DATASET}/{CLASS} has {len(job['files'])} test photos, {N_IMAGES} expected")
    return job


def runners() -> dict:
    return {n: HERE / f"{n}_main.py" for n in ("enhance", "ablation", "subspacead", "mrad")}


def main() -> None:
    for d in (LOGS, OUT, TMP):
        d.mkdir(parents=True, exist_ok=True)
    if METHOD == "adaptclip":
        main_adaptclip()
    elif METHOD == "methods4":
        main_methods4()
    else:
        raise RuntimeError(f"METHOD = {METHOD!r}")
    status.data["ok"] = True
    status.phase("done")
    status.save()


def eval_code(sha256) -> tuple[Path, Path]:
    """(code, benchmark_data) of the eval-code bundle, every file checked against its manifest."""
    code = HERE.parents[1]
    man = json.loads((code / "MANIFEST.json").read_text())
    bad = [f for f, h in man["files"].items() if sha256(code / f) != h]
    if bad:
        raise RuntimeError(f"eval-code bundle differs from its manifest: {bad}")
    status.data["eval_code_commit"] = man["commit"]
    data = code / "benchmark_data"
    sys.path[:0] = [str(code), str(data)]
    return code, data


def main_methods4() -> None:
    abl = load(runners()["ablation"], "speed_abl")
    enh = load(runners()["enhance"], "abl_enh")
    sub, mrad = load(runners()["subspacead"], "speed_sub"), load(runners()["mrad"], "speed_mrad")
    code, data = eval_code(enh.sha256)
    import kaggle_common as kc

    masks = enh.single([p.parent for p in Path("/kaggle/input").rglob("MASKS_MANIFEST.json")], "canonical-mask store")
    prep = kc.only(kc.setup(status, extract_d1=True), {DATASET})
    jobs = kc.build_jobs(prep, data)
    job = bench_job(sub.own_keys(jobs, data / "draws.csv", prep["roots"]))
    jp = TMP / "job.json"
    jp.write_text(json.dumps(job))
    (OUT / "photos.json").write_text(json.dumps({k: job[k] for k in ("ids", "labels", "refs")}, indent=1))
    one_gpu = {"CUDA_VISIBLE_DEVICES": "0"}

    status.phase("AnomalyVFM-Ref")
    vfm_code = kc.bundle_dir(lambda p: "anomalyvfm-repro-code-bundle" in p.read_text())
    W = kc.notebook.find_output("anomalyvfm-repro-weights", "WEIGHTS_MANIFEST.json", exclude=(vfm_code,))
    env = dict(prep["env"], ANOMALYVFM_RADIO_DIR=str(Path(prep["bundle"]) / "upstream" / "RADIO"),
               TORCH_HOME=str(W / "torch_home"),
               PYTHONPATH=os.pathsep.join([prep["tree"], prep["env"].get("PYTHONPATH", "")]), **one_gpu)
    weights = abl.find_weights("v1", enh, kc, prep, vfm_code)
    kc.notebook.run([prep["py"], __file__, "--ref", jp, weights, prep["tree"]], LOGS / "ref.log", env,
                    cwd=prep["tree"], timeout=3600)

    status.phase("SubspaceAD")
    from huggingface_hub import snapshot_download

    snapshot_download("facebook/dinov2-with-registers-giant")
    kc.notebook.run([sys.executable, __file__, "--subspacead", jp, data / "subspacead.ipynb"], LOGS / "subspacead.log",
                    dict(os.environ, **one_gpu), timeout=3600)

    status.phase("MRAD")
    mrad.status, mrad.STAGE1, mrad.FT_SEEDS = status, True, ("s111",)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "thop", "ftfy", "regex", "prettytable"], check=True)
    mrad.unpack_mrad(data / "mrad_v2_bundles.json", Path(prep["clip"]))
    arts = mrad.find_artifacts()
    metas = [dict(j, stage3=False) for j in mrad.write_metas(prep, data) if j["ds"] == DATASET]
    meta_file = Path(metas[0]["root"]) / "meta.json"
    meta = json.loads(meta_file.read_text())["test"]
    meta_file.write_text(json.dumps({"test": {job["cls"]: meta[job["cls"]]}}))
    mp = TMP / "mrad_jobs.json"
    mp.write_text(json.dumps({"jobs": [dict(metas[0], n=N_IMAGES)], "arts": arts, "stage1": True, "ft_seeds": []}))
    kc.notebook.run([sys.executable, __file__, "--mrad", mp, code, data, masks], LOGS / "mrad.log",
                    dict(os.environ, PYTHONPATH=f"{code}:{mrad.MRAD_ROOT}:{mrad.MRAD_ROOT / 'MRAD'}", **one_gpu),
                    timeout=3600)


def main_adaptclip() -> None:
    found = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json")
             if "adaptclip-repro-code-bundle" in p.read_text()]
    if len(found) != 1:
        raise RuntimeError(f"expected one AdaptCLIP code bundle, found {found}")
    sys.path.insert(0, str(found[0] / "repo" / "src"))
    from adaptclip_repro import data as ad
    from adaptclip_repro import notebook as nb
    from adaptclip_repro import protocol

    eval_code(ad.sha256_of)
    status.phase("inputs")
    B, _, files = nb.inputs(status, TMP)
    gap = load(HERE.parent / "gap" / "adaptclip_gap_main.py", "speed_adaptclip_gap")
    folder = nb.find_previous_training(Path("/kaggle/input"), protocol.checkpoint_dirname("visa"), exclude=[found[0]])
    ckpt = folder / f"epoch_{protocol.EPOCHS}.pth" if folder else None  # MVTec AD is scored by the VisA-trained model
    if ckpt is None or not ckpt.is_file() or ad.sha256_of(ckpt) != gap.OURS_SHA256["visa"]:
        raise RuntimeError(f"our VisA-trained AdaptCLIP checkpoint was not found: {ckpt}")
    status.phase("environment")
    py, env, up, _ = nb.environment(status, B, TMP, WORK)
    status.phase("data")
    data_root, _ = nb.datasets(py, env, files, TMP, WORK)
    nb.run([py, "-c", f"from pathlib import Path; from adaptclip_repro.runner import install_clip_weights; "
            f"print(install_clip_weights(Path('{files['clip']}')))"], LOGS / "clip_install.log", env)
    status.phase("AdaptCLIP")
    nb.run([py, __file__, "--adaptclip", up, data_root / DATASET, ckpt], LOGS / "adaptclip.log",
           dict(env, CUDA_VISIBLE_DEVICES="0"), cwd=up)


if __name__ == "__main__":
    import torch

    a = sys.argv[1:]
    dev = torch.device("cuda:0")
    if a[0] == "--ref":
        write("anomalyvfm_ref", ref_rows(load(runners()["ablation"], "speed_abl"), json.loads(Path(a[1]).read_text()),
                                         Path(a[2]), Path(a[3]), dev))
    elif a[0] == "--subspacead":
        write("subspacead", subspacead_rows(load(runners()["subspacead"], "speed_sub"),
                                            json.loads(Path(a[1]).read_text()), Path(a[2]), dev))
    elif a[0] == "--mrad":
        write("mrad", mrad_rows(load(runners()["mrad"], "speed_mrad"), *(Path(x) for x in a[1:5])))
    elif a[0] == "--adaptclip":
        from adaptclip_repro import multi_eval as _me
        from adaptclip_repro import protocol as _protocol

        write("adaptclip", adaptclip_rows(_me, _protocol, Path(a[1]), Path(a[2]), Path(a[3]), TMP / "adaptclip_runs"))
    else:
        raise SystemExit(f"unknown role {a[0]}")
