"""Our enhancements under the benchmark protocol: V1 and V1 + add-on (Kaggle, 2 x T4, internet on for the locked venv).

What it runs, with no training and no choice made here (code: enhancements/experiments/enhance/v1_goodphoto; V1's
module train_eval/main.py, SHA-256 pinned by w1.load_v1, and w1.py, both copied byte for byte into the eval-code
bundle; V1 run v3's weights, SHA-256 pinned; the add-on settings were frozen by the registered decisions before this
run):
  - few-shot on the 7 few-shot sets with the standard draws (benchmark/draws.csv: k = 1, 2, 4, seeds 10, 20, 30; the
    1- and 2-shot lists are the first photos of the 4-shot list, so V1's "first k photos of one draw" reads them
    unchanged): V1's score and map (w1.class_eval with its head silent), and V1 + add-on = V1's logit + lam x the
    block-12 nearest-match residual (top-1 % mean): plain at k = 1 (lam 0.5), divided by the mean of the same residual
    between the good photos themselves (leave-one-out) at k = 2, 4 (lam 0.25); EXP-V1f-cal,
    enhancements/outputs/enhance/v1f/full/decision.json (lam chosen on MPDD + VisA);
  - k = 0: V1 without a good photo (its zero-shot path);
  - transductive (no real good photo; the pack run's zt): the 8 test photos of the class that V1 scores most normal at
    k = 0 serve as its good photos (the photo itself excluded): V1's score and map, and V1 + add-on = V1's logit + 0.5 x
    the block-12 nearest-match residual against those photos; EXP-V1j-zt-addon, enhancements/outputs/enhance/v1j/
    decision.json.
Scoring: the shared evaluator against the canonical masks, class by class while the GPUs work (V1's 96 px maps resized
to 256 px in float32, then the metric-neutral float16 scaling). The add-on changes only the image score, so the pixel
metrics of its rows are those of V1's row of the same setting (the same maps), copied.
Outputs (/kaggle/working/enhance/): per_class.csv, summary.csv, RUN.json, raw/<dataset>__<class>.npz (per test photo:
scores, logit parts, add-on features, the k = 0 order, calibration means; V1's 96 px maps of k = 0, seed 10 and the
transductive setting), logs/.
"""

import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

T0 = time.time()
WORK = Path("/kaggle/working")
LOGS = WORK / "logs"
OUT = WORK / "enhance"
TMP = Path("/tmp/enh")
FULL = TMP / "full"  # worker output with every map, deleted once scored
COMPACT = TMP / "compact"
SEEDS, KS, ZT_K, KEEP_SEED = (10, 20, 30), (1, 2, 4), 8, 10
CHUNK = 96  # test photos per pass (v1_class)
V1_VIEWS = (0, 90, 180, 270)  # = w1.RIGHT: V1's test views of each good photo
FLAG = "rawhead"  # w1's 6 residual features: top-1 % mean and max of the final layer, block 12 and block 18
V1_WEIGHTS_SHA256 = "e2a1817622a695fc95d747f6da0153e7d3ffcd593a5a53f5db450685c8244fea"  # = w1.V1_WEIGHTS_SHA256
SIGNAL, LAM_U, LAM_LOO = "block12_top1", 0.5, 0.25  # v1f decision.json: signals.block12_top1.{U, C_loo}.lam_dev
ZT_SIGNAL, LAM_ZT = "b12_top1", 0.5  # v1j decision.json: primary, signals.b12_top1.lam_dev
MU_MIN = 1e-6  # = cal_analyse.MU_MIN: a mean at or below this cannot divide
SELF_MAX = 1e-2  # reading check: a good photo against its own bank (recorded run: 0.0003)
SOURCE = "enhancements"
ONLY: set[str] | None = None  # canonical datasets to run (None = all); the gap-filling runs set it
VARIANTS = {"k0": "V1-k0", "v1": "V1-standard-draws", "addon": "V1+addon-standard-draws",
            "zt": "V1-transductive-k8", "zt_addon": "V1+addon-transductive-k8"}


class AnyDraw:
    """Equal to every draw (not to None): w1.class_eval's pixel test `draw in (None, PIXEL_DRAW)` then keeps the maps
    of every draw, not only V1's draw 42."""

    def __eq__(self, other) -> bool:
        return other is not None

    def __hash__(self) -> int:
        return 0


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def single(hits: list, what: str):
    if len(hits) != 1:
        raise RuntimeError(f"expected one {what}, found {hits}")
    return hits[0]


# ================================================================ GPU worker (runs in the locked venv)
def v1_class(w1, v1, parts, paths: list, refs4: dict, spec: dict, device, seeds=SEEDS, ks=KS, zt_k=ZT_K,
             chunk: int = CHUNK, zt: bool = True, pixel_ks: tuple | None = None) -> dict:
    """Everything this run measures on one class, with V1's and W1's own functions.

    parts: (model, decoder, predictor, compare, head (zero: silent), transform); paths: the test photos (canonical
    order); refs4: {seed: [reference paths]} = the largest-k draw of each seed (smaller k = its first photos).
    Test photos go through in chunks of `chunk` (a multiple of V1's encoding batch of 8, so every forward and every
    number equals the whole-class run; why: V1 keeps ~19 MB of tokens per test photo, 19 GB for KSDD2's 1,004).
    Returns numpy arrays: keys ['0|', 'k|seed', ...]; prob (N, S); parts (N, S, 3) logits [predictor, compare, head];
    feats (N, S, 6) residual features (w1.feature_names(FLAG)); maps (S, N, m, m) float32; mu_keys / mu: 'seed|k' ->
    leave-one-out mean of SIGNAL (k >= 2); self_max; order (N,) k = 0 most normal first; zt_parts (N, 2); zt_maps
    (N, m, m); zt_feats (N, 8) (w1.zt_names()); feat_names, zt_names, zt_k; mu_all (len(mu_keys), 6) =
    the leave-one-out mean of every feature.
    For the ablation runner (benchmark/kaggle/ablation) only: zt=False leaves out the transductive setting (no zt_*
    keys); pixel_ks limits the k whose maps are computed (None: all; map_keys names the settings that maps holds)."""
    import numpy as np
    import torch

    model, decoder, predictor, compare, head, tf = parts
    if chunk % 8:
        raise ValueError(f"chunk {chunk} is not a multiple of V1's encoding batch of 8")
    paths = [Path(p) for p in paths]
    n, d, g = len(paths), spec["feat"], spec["grid"]
    plan = {"draws": [int(s) for s in seeds], "k": [int(k) for k in ks]}
    for s in plan["draws"]:
        if len(refs4[s]) < max(plan["k"]):
            raise RuntimeError(f"seed {s}: {len(refs4[s])} references, {max(plan['k'])} needed")
    if zt and n < zt_k + 1:
        raise RuntimeError(f"{n} test photos, {zt_k + 1} needed for the transductive setting")
    saved = (v1.pick_references, w1.PIXEL_K, w1.PIXEL_DRAW)

    def pick(_train_dir, draw, k=1):  # the standard draw in place of V1's own shuffle of the training folder
        return [Path(p) for p in refs4[int(draw)]][:k]

    def recorder(taps):
        rec = w1.TapRecorder(model, taps)
        return rec, lambda: [h.remove() for h in rec.handles]

    v1.pick_references = pick
    w1.PIXEL_K, w1.PIXEL_DRAW = (0, *plan["k"]) if pixel_ks is None else tuple(pixel_ks), AnyDraw()
    rec, release = recorder(w1.TAP_BLOCKS)
    out: dict = {}
    try:
        for start in range(0, n, chunk):
            keys, prob, lparts, feats, maps = w1.class_eval(v1, parts, rec, paths[start:start + chunk], Path("unused"),
                                                            spec, device, plan, FLAG)
            with_map = [key for key in keys if key in maps]
            m = np.stack([torch.cat(maps[key]).numpy() for key in with_map]).astype(np.float32)
            for name, arr in (("prob", prob), ("parts", lparts), ("feats", feats), ("maps", m)):
                out.setdefault(name, []).append(arr)
            out["keys"], out["map_keys"] = keys, with_map
        cal = w1.calib_class(v1, model, tf, rec, Path("unused"), plan, device, FLAG, "benchmark")
    finally:
        v1.pick_references, w1.PIXEL_K, w1.PIXEL_DRAW = saved
        release()
    keys = out["keys"]
    prob, lparts, feats = (np.concatenate(out[f]) for f in ("prob", "parts", "feats"))
    maps = np.concatenate(out["maps"], axis=1)
    if np.abs(lparts[:, :, 2]).max() != 0:
        raise RuntimeError("the head is not silent")
    names = w1.feature_names(FLAG)
    self_max = max((abs(r[f]) for r in cal if r["kind"] == "self" for f in names), default=0.0)  # 0: no good photo
    if self_max > SELF_MAX:
        raise RuntimeError(f"a good photo against its own bank gives {self_max} (> {SELF_MAX})")
    mu, mu_all = {}, []
    for s in plan["draws"]:
        for k in plan["k"]:
            if k >= 2:
                loo = [r for r in cal if r["kind"] == "loo" and int(r["draw"]) == s and int(r["k"]) == k]
                vals = [r[SIGNAL] for r in loo]
                mu_all.append([float(np.mean([r[f] for r in loo])) for f in names])
                mu[f"{s}|{k}"] = float(np.mean(vals))
                if len(vals) != k or not mu[f"{s}|{k}"] > MU_MIN:
                    raise RuntimeError(f"seed {s}, k {k}: leave-one-out mean {mu[f'{s}|{k}']} from {len(vals)} rows")

    order = [int(j) for j in np.argsort(prob[:, keys.index("0|")], kind="stable")]
    few_shot = {"keys": np.asarray(keys), "map_keys": np.asarray(out["map_keys"]), "prob": prob, "parts": lparts,
                "feats": feats, "maps": maps, "mu_keys": np.asarray(list(mu)), "mu": np.asarray(list(mu.values())),
                "mu_all": np.asarray(mu_all, dtype=np.float64).reshape(len(mu), len(names)),
                "self_max": np.float64(self_max), "order": np.asarray(order), "feat_names": np.asarray(names)}
    if not zt:
        return few_shot

    # transductive: the pack run's zt (V1 with the most normal-looking test photos as good photos), then W1's zt_class
    top = order[:zt_k + 1]
    rec, release = recorder(w1.TAP_BLOCKS)
    try:
        slot = {j: torch.cat([w1.view_taps(v1, model, tf, rec, paths[j], a, device)[0] for a in w1.RIGHT])
                .to(device) for j in top}
        first = torch.cat([slot[j] for j in top[:zt_k]])  # V1's bank order: photo, then view
        zt_parts = np.full((n, 2), np.nan, dtype=np.float64)
        zt_maps = []
        for start in range(0, n, chunk):
            summ, toks, _ = w1.encode_taps(v1, model, tf, rec, paths[start:start + chunk], device)
            for t in range(summ.shape[0]):
                i = start + t
                chosen = [j for j in order if j != i][:zt_k]
                bank = first if chosen == top[:zt_k] else torch.cat([slot[j] for j in chosen])
                summary, fq = summ[t:t + 1].to(device), toks[t].to(device).T.reshape(1, d, g, g)
                _, lp, mp = w1.score_and_map(v1, compare, decoder, predictor, summary, fq, bank, spec, device)
                zt_parts[i] = lp[:2]
                zt_maps.append(mp[0].numpy())
            del summ, toks
        del slot, first
    finally:
        release()
    rec, release = recorder(w1.sc_taps())
    try:
        zkeys, zfeats = w1.zt_class(v1, model, tf, rec, paths, order, device, ks=(zt_k,))
    finally:
        release()
    if zkeys != [f"zt|{zt_k}|"] or not np.isfinite(zfeats).all():
        raise RuntimeError(f"zt_class returned {zkeys} or a non-finite feature")
    return {**few_shot, "zt_parts": zt_parts, "zt_maps": np.stack(zt_maps).astype(np.float32),
            "zt_feats": zfeats[:, 0, :], "zt_names": np.asarray(w1.zt_names()), "zt_k": np.int64(zt_k)}


def build_v1(w1_path: Path, v1_path: Path, v1_weights: Path, tree: Path, device):
    """W1's module, V1's module (refused unless it is V1's file at fd8212d), and V1 run v3 on `device` in eval mode
    with W1's zero-start head: (w1, v1, spec, parts) for v1_class."""
    import importlib.util

    import torch

    spec_ = importlib.util.spec_from_file_location("w1_bench", w1_path)
    w1 = importlib.util.module_from_spec(spec_)
    sys.modules["w1_bench"] = w1
    spec_.loader.exec_module(w1)
    if w1.V1_WEIGHTS_SHA256 != V1_WEIGHTS_SHA256 or sha256(v1_weights) != V1_WEIGHTS_SHA256:
        raise RuntimeError("V1 weights differ from V1 run v3's")
    v1 = w1.load_v1(v1_path, "v1_bench")
    spec = dict(v1.SPEC)
    model, decoder, predictor, compare, tf = v1.build_anomalyvfm(tree, spec)
    v1.load_trainable(torch.load(v1_weights, map_location="cpu"), model, decoder, predictor, compare)
    head = w1.make_head(w1.n_features(FLAG))
    for m in (model, decoder, predictor, compare, head):
        m.to(device).eval()
    return w1, v1, spec, (model, decoder, predictor, compare, head, tf)


def worker(gpu: int, jobs_path: Path, w1_path: Path, v1_path: Path, v1_weights: Path, tree: Path,
           out: Path = FULL, device_name: str = "cuda:0", seeds=SEEDS) -> None:
    """One GPU's share: v1_class for each job, written to out/<dataset>__<class>.npz (atomically). The preflight
    (benchmark/kaggle/preflight) calls it on the CPU with one seed."""
    import numpy as np
    import torch

    w1, v1, spec, parts = build_v1(w1_path, v1_path, v1_weights, tree, torch.device(device_name))
    out.mkdir(parents=True, exist_ok=True)
    for job in json.loads(jobs_path.read_text()):
        t0 = time.time()
        raw = v1_class(w1, v1, parts, job["files"], {int(s): p for s, p in job["refs4"].items()}, spec,
                       torch.device(device_name), seeds=seeds if job["refs4"] else ())  # no draws: k = 0 + transductive
        name = f"{job['ds']}__{job['c']}"
        tmp = out / f"{name}.tmp.npz"
        np.savez(tmp, **raw)
        os.replace(tmp, out / f"{name}.npz")  # same folder: atomic; the scorer only sees complete files
        if device_name.startswith("cuda"):
            torch.cuda.empty_cache()
        print(json.dumps({"gpu": gpu, "done": name, "n": len(job["files"]), "seconds": round(time.time() - t0)}),
              flush=True)


# ================================================================ scoring (Kaggle's python)
def class_rows(raw, job: dict, store, testsets, compact_root: Path, keep_seed=KEEP_SEED) -> tuple[list[dict], dict]:
    """The rows of one class (shared evaluator, canonical masks) and the slim arrays kept in the output.

    raw: v1_class's arrays (np.load result or dict); job: the class's job (loader, cls, ds, c, ids, labels). Without
    zt_* arrays there are no transductive rows. A setting without its own map (map_keys; only the ablation runner's
    models whose compare block is silent, so every map equals the k = 0 map) gives the add-on row alone, with the
    k = 0 row's pixel metrics."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    from defectlens_bench.eval import compact
    from defectlens_bench.eval.metrics import PIXEL_METRICS
    from defectlens_bench.eval.score import score_file

    keys = [str(k) for k in raw["keys"]]
    names, has_zt = [str(x) for x in raw["feat_names"]], "zt_parts" in raw
    map_keys = [str(k) for k in raw["map_keys"]] if "map_keys" in raw else keys
    mu = dict(zip([str(x) for x in raw["mu_keys"]], [float(x) for x in raw["mu"]], strict=True))
    rows = []

    def maps16(maps):  # (N, m, m) float32 -> (N, 256, 256) float16, scale exponent
        x = torch.as_tensor(np.asarray(maps, dtype=np.float32))[:, None]
        x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False, antialias=x.shape[-1] > 256)
        return compact.to_float16(x[:, 0].numpy())

    def emit(kind: str, shots: int, seed: str, scores, maps, note: str, pixel_from: dict | None = None) -> dict:
        m16, e = maps16(maps) if maps is not None else (None, None)
        path = compact_root / VARIANTS[kind] / job["ds"] / f"{shots}shot_seed{seed}" / f"{job['c']}.npz"
        compact.save(path, job["ids"], np.asarray(scores, dtype=np.float64), job["labels"], m16)
        row = score_file(path, source=SOURCE, variant=VARIANTS[kind], dataset=job["loader"], cls=job["cls"],
                         shots=shots, seed=seed, note=note, testsets=testsets, masks=store)
        if pixel_from is not None:  # the add-on changes only the image score: V1's maps, V1's pixel metrics
            for m in PIXEL_METRICS:
                row[m] = pixel_from[m]
            row["mask_source"] = pixel_from["mask_source"]
            row["reason"] = pixel_from["reason"]  # same images, labels and masks: same metrics defined (the add-on's
            # own map-less file would say "maps not saved" next to V1's pixel values; runs before 2026-12-15 do)
        row["map_scale_log2"] = e
        row["file"] = f"raw/{job['ds']}__{job['c']}.npz"  # file_sha256: the compact file class_rows writes from it
        rows.append(row)
        return row

    for col, key in enumerate(keys):
        k, seed = int(key.split("|")[0]), key.split("|")[1]
        logit = raw["parts"][:, col, 0].astype(np.float64) + raw["parts"][:, col, 1].astype(np.float64)
        if k == 0:
            k0 = emit("k0", 0, "0", logit, raw["maps"][map_keys.index(key)],
                      "V1 run v3, no good photo (its zero-shot path)")
            continue
        base = emit("v1", k, seed, logit, raw["maps"][map_keys.index(key)],
                    "V1 run v3, the standard draw's good photos") if key in map_keys else k0
        s = raw["feats"][:, col, names.index(SIGNAL)].astype(np.float64)
        if k == 1:
            fused, how = logit + LAM_U * s, f"+ {LAM_U} x {SIGNAL} (plain)"
        else:
            fused, how = logit + LAM_LOO * s / mu[f"{seed}|{k}"], f"+ {LAM_LOO} x {SIGNAL} / its leave-one-out mean"
        emit("addon", k, seed, fused, None, f"V1's logit {how}; pixel metrics = V1's (same maps)", pixel_from=base)
    if has_zt:
        zt_k, znames = int(raw["zt_k"]), [str(x) for x in raw["zt_names"]]
        zt_logit = raw["zt_parts"][:, 0] + raw["zt_parts"][:, 1]
        base = emit("zt", 0, "0", zt_logit, raw["zt_maps"],
                    f"V1 run v3, the class's {zt_k} most normal-looking test photos at k = 0 as good photos "
                    "(photo excluded)")
        emit("zt_addon", 0, "0", zt_logit + LAM_ZT * raw["zt_feats"][:, znames.index(ZT_SIGNAL)].astype(np.float64),
             None, f"V1 transductive logit + {LAM_ZT} x {ZT_SIGNAL}; pixel metrics = V1's (same maps)",
             pixel_from=base)
    keep = [j for j, key in enumerate(map_keys) if key == "0|" or key.endswith(f"|{keep_seed}")]
    fields = ("keys", "prob", "parts", "feats", "mu_keys", "mu", "self_max", "order", "feat_names",
              *(f for f in ("mu_all", "zt_parts", "zt_feats", "zt_names", "zt_k", "zt_maps") if f in raw))
    slim = {f: raw[f] for f in fields}
    slim.update(ids=np.asarray(job["ids"]), labels=np.asarray(job["labels"], dtype=np.uint8),
                maps_keys=np.asarray([map_keys[j] for j in keep]), maps=raw["maps"][keep])
    return rows, slim


def main() -> None:
    import numpy as np

    for d in (LOGS, OUT / "raw"):
        d.mkdir(parents=True, exist_ok=True)
    code = single([p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json")
                   if (p.parent / "defectlens_bench").is_dir()], "eval-code bundle")
    man = json.loads((code / "MANIFEST.json").read_text())
    bad = [f for f, h in man["files"].items() if sha256(code / f) != h]
    if bad:
        raise RuntimeError(f"eval-code bundle differs from its manifest: {bad}")
    sys.path.insert(0, str(code))
    data = code / "benchmark_data"
    sys.path.insert(0, str(data))
    import kaggle_common

    from defectlens_bench.eval.protocol import FEW_SHOT_DATASETS
    from defectlens_bench.eval.score import SUMMARY_FIELDS, MaskStore, aggregate, load_testsets, write_csv

    masks = single([p.parent for p in Path("/kaggle/input").rglob("MASKS_MANIFEST.json")], "canonical-mask store")
    status.data["eval_code_commit"] = man["commit"]
    prep = kaggle_common.setup(status, extract_d1=ONLY is None or bool(ONLY & {"mvtec", "visa"}))
    if ONLY and "liver_ct" in ONLY:
        kaggle_common.add_liver(prep, data)
    prep = kaggle_common.only(prep, ONLY)
    status.phase("v1_inputs")
    nb, assets = kaggle_common.notebook, kaggle_common.assets
    vfm_code = kaggle_common.bundle_dir(lambda p: "anomalyvfm-repro-code-bundle" in p.read_text())
    W = nb.find_output("anomalyvfm-repro-weights", "WEIGHTS_MANIFEST.json", exclude=(vfm_code,))  # not its copies
    radio = W / assets.BY_KEY["radio_base"].dest
    if assets.sha256_file(radio) != assets.BY_KEY["radio_base"].sha256:
        raise RuntimeError(f"{radio}: RADIO base weights differ from the published SHA-256")
    v1w = single(list(Path("/kaggle/input").rglob("v1_trainable.pt")), "V1 run v3 weights (v1_trainable.pt)")
    if sha256(v1w) != V1_WEIGHTS_SHA256:
        raise RuntimeError(f"{v1w}: SHA-256 differs from V1 run v3's")
    status.data["v1_weights"] = {"path": str(v1w), "sha256": V1_WEIGHTS_SHA256}
    jobs = []
    for job in kaggle_common.build_jobs(prep, data):
        refs4 = {}  # sets without a training pool: k = 0 and transductive only (no standard draws exist)
        for s in SEEDS if job["ds"] in FEW_SHOT_DATASETS else ():
            r4 = job["refs"][f"{max(KS)}_{s}"]
            for k in KS:  # V1 reads k photos as the first k of one list: the standard draws must be nested
                if job["refs"][f"{k}_{s}"] != r4[:k]:
                    raise RuntimeError(f"{job['ds']}/{job['c']} seed {s}: the {k}-shot draw is not a prefix")
            refs4[str(s)] = r4
        jobs.append({**{f: job[f] for f in ("loader", "cls", "ds", "c", "ids", "files", "labels")}, "refs4": refs4})
    load, split = [0, 0], [[], []]
    for j in sorted(jobs, key=lambda j: -len(j["files"])):
        g = load.index(min(load))
        split[g].append(j)
        load[g] += len(j["files"])
    status.record("jobs", {"classes": len(jobs), "images": sum(len(j["files"]) for j in jobs), "per_gpu": load})
    status.phase("gpu")
    TMP.mkdir(parents=True, exist_ok=True)
    env = dict(prep["env"], ANOMALYVFM_RADIO_DIR=str(Path(prep["bundle"]) / "upstream" / "RADIO"),
               TORCH_HOME=str(W / "torch_home"), PYTHONPATH=os.pathsep.join([prep["tree"],
                                                                            prep["env"].get("PYTHONPATH", "")]))
    procs = []
    gpus = [g for g in (0, 1) if split[g]]  # one job (the gap runs) needs one GPU; no idle worker
    for g in gpus:
        jp = TMP / f"jobs_gpu{g}.json"
        jp.write_text(json.dumps(split[g]))
        log = open(LOGS / f"gpu{g}.log", "w")  # noqa: SIM115  (closed after the worker ends)
        procs.append((subprocess.Popen([prep["py"], __file__, "--worker", str(g), str(jp), str(data / "v1" / "w1.py"),
                                        str(data / "v1" / "v1_main.py"), str(v1w), prep["tree"]],
                                       env=dict(env, CUDA_VISIBLE_DEVICES=str(g)), cwd=prep["tree"],
                                       stdout=log, stderr=subprocess.STDOUT), log))
    by_name = {f"{j['ds']}__{j['c']}": j for j in jobs}
    store, testsets = MaskStore(masks), load_testsets(data / "testsets")
    rows: list = []
    done: set = set()
    while True:  # score each class as soon as its worker has written it, while the GPUs go on
        alive = any(p.poll() is None for p, _ in procs)
        ready = sorted(f for f in FULL.glob("*.npz") if not f.name.endswith(".tmp.npz") and f.stem not in done)
        for f in ready:
            t0 = time.time()
            with np.load(f) as z:
                raw = {key: z[key] for key in z.files}  # each array read once
            new, slim = class_rows(raw, by_name[f.stem], store, testsets, COMPACT)
            np.savez_compressed(OUT / "raw" / f.name, **slim)
            rows.extend(new)
            done.add(f.stem)
            f.unlink()
            status.record("scored", {"classes": len(done), "last": f.stem, "seconds": round(time.time() - t0)})
        if not alive and not ready:
            break
        if not ready:
            time.sleep(15)
    codes = [p.wait() for p, _ in procs]
    for _, log in procs:
        log.close()
    if any(codes) or len(done) != len(jobs):
        raise RuntimeError(f"GPU workers exited with {codes}; {len(done)} of {len(jobs)} classes scored "
                           "(see logs/gpu*.log)")
    status.phase("summary")
    from defectlens_bench.eval.score import ROW_FIELDS

    write_csv(OUT / "per_class.csv", rows, [*ROW_FIELDS, "map_scale_log2"])
    write_csv(OUT / "summary.csv", aggregate(rows), SUMMARY_FIELDS)
    (OUT / "RUN.json").write_text(json.dumps({
        "eval_code_commit": man["commit"], "rows": len(rows), "classes": len(jobs),
        "non_canonical_rows": sum(r["testset"] != "canonical" for r in rows),
        "mask_sources": sorted({r["mask_source"] for r in rows}), "v1_weights_sha256": V1_WEIGHTS_SHA256,
        "frozen": {"signal": SIGNAL, "lam_u": LAM_U, "lam_loo": LAM_LOO, "zt_signal": ZT_SIGNAL, "lam_zt": LAM_ZT,
                   "zt_k": ZT_K, "seeds": SEEDS, "k": KS},
        "wall_min": round((time.time() - T0) / 60, 1)}, indent=1))
    status.data["ok"] = True  # Status starts False; set only when every step finished
    status.phase("done")
    status.save()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6]),
               Path(sys.argv[7]))
    elif len(sys.argv) > 1 and sys.argv[1] == "--preflight":  # CPU, one seed (benchmark/kaggle/preflight)
        worker(0, Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6]),
               out=Path(sys.argv[7]), device_name="cpu", seeds=(KEEP_SEED,))
    else:
        src = single([p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json")
                      if "anomalyvfm-repro-code-bundle" in p.read_text()], "AnomalyVFM code bundle")
        sys.path.insert(0, str(src / "repo" / "src"))
        from anomalyvfm_repro import notebook as _nb

        status = _nb.Status(WORK)
        try:
            main()
        except Exception:
            status.data["error"] = traceback.format_exc()
            status.save()
            raise
