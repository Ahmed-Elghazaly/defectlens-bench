"""Ablations and extra training seeds of V1 under the benchmark protocol (Kaggle, 2 x T4).

What it runs (registry EXP-A1, EXP-A2, EXP-A3): the arms named in RUN, one after the other, on the six core
industrial sets with the standard draws (k = 1, 2, 4; seeds 10, 20, 30) and at k = 0. An arm is a set of weights,
trained here first if the arm says so, plus at most one change:
  vfm         the authors' released AnomalyVFM with the residual add-on. V1's code with the compare block at its zero
              start is AnomalyVFM, so its maps do not depend on the references and are computed at k = 0 only
  vfm-code    the same for our retrain of AnomalyVFM (released code's settings, seed 12 = V1 without a compare block)
  ref-rot1    V1's weights, each reference in one view instead of four right-angle views at test time
  ref-nomad   V1 retrained with the raw distance in place of its robust z-score (no median / MAD)
  ref-nodrop  V1 retrained with a reference for every training photo (V1: 30% have none)
  ref-s13/14  V1 retrained with another training seed: initial values, order of the 6,400 photos, which photos have a
              reference and how it is augmented; also scored in the transductive setting
How: V1's own training and scoring functions (benchmark_data/v1/v1_main.py, SHA-256 pinned by w1.load_v1; w1.py) and
the enhancement runner's class functions (runners/enhance_main.py: v1_class, class_rows). A change is a value replaced
in V1's module after loading (patch_v1), in every process that uses it; V1's file is never edited.
TRACE (with ref-rot1's notebook): for some classes, V1's distance map, z-score map, best-matching reference token and
block-12 residual at k = 1, seed 10, for the figure that explains the compare block.
Outputs (/kaggle/working/ablation/<arm>/): per_class.csv, raw/<dataset>__<class>.npz (scores, logit parts, features,
maps of k = 0 and seed 10), for trained arms train_log.csv and v1_trainable.pt; /kaggle/working/ablation/trace/;
RUN.json, STATUS.json, logs/.
"""

import importlib.util
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
HERE = Path(__file__).resolve().parent
WORK = Path("/kaggle/working")
LOGS = WORK / "logs"
OUT = WORK / "ablation"
TMP = Path("/tmp/abl")
CORE = ("mvtec", "visa", "mpdd", "btad", "dtd_synthetic", "ksdd2")
STEPS, SMOKE_STEPS = 200, 2
V1_FIRST_LOSS = 2.256040334701538  # V1 run v3's train_log.csv, step 0 (the compare block starts at zero)
RUN: tuple = ()  # arms of this notebook, set by its launcher (gap_run)
SMOKE = False  # two classes, two training steps
SMOKE_CLASSES = {("mpdd", "metal_plate"), ("btad", "01")}
TRACE: dict = {}  # {canonical dataset: [classes]}
ARMS = {
    "vfm": {"weights": "released", "label": "AnomalyVFM", "silent": True},
    "vfm-code": {"weights": "code", "label": "AnomalyVFMcode", "silent": True},
    "ref-rot1": {"weights": "v1", "label": "V1rot1", "views": (0,)},
    "ref-nomad": {"train": {}, "label": "V1nomad", "raw_distance": True},
    "ref-nodrop": {"train": {"ref_drop": 0.0}, "label": "V1nodrop"},
    "ref-s13": {"train": {"seed": 13}, "label": "V1s13", "zt": True},
    "ref-s14": {"train": {"seed": 14}, "label": "V1s14", "zt": True},
}
TRACE_SEED, TRACE_K = 10, 1
status = None  # the notebook's Status, set by gap_run before main()


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def files() -> tuple[Path, Path, Path]:
    """(enhance runner, w1.py, V1's file): in the bundle (benchmark_data/runners/) or in the repository."""
    if (HERE / "enhance_main.py").is_file():
        return HERE / "enhance_main.py", HERE.parent / "v1" / "w1.py", HERE.parent / "v1" / "v1_main.py"
    root = HERE.parents[2]
    v1 = root / "enhancements" / "experiments" / "enhance" / "v1_goodphoto"
    return HERE.parent / "enhance" / "main.py", v1 / "w1" / "w1.py", v1 / "train_eval" / "main.py"


def variants(label: str) -> dict:
    """The arm's row names: V1's (as the enhancement runner's file has them) with V1 replaced by the arm's label."""
    return {k: label + v[2:] for k, v in load(files()[0], "abl_enh_names").VARIANTS.items()}


# ================================================================ the arms' changes to V1
def raw_distance(s):
    """In place of V1's robust_z: the distance itself (no median, no MAD)."""
    return s


def patch_v1(v1, arm: dict) -> None:
    """The arm's change, as values replaced in V1's loaded module (its functions look them up when called)."""
    train = arm.get("train") or {}
    if arm.get("raw_distance"):
        v1.robust_z = raw_distance
    if "ref_drop" in train:
        v1.REF_DROP = train["ref_drop"]
    if "seed" in train:
        seed = v1.SEED = train["seed"]

        def ref_plan(name: str):  # V1's rule with the seed in the name's key
            rng = random.Random(v1.stable_seed("v1-ref", seed, name))
            return rng.random() >= v1.REF_DROP, rng

        v1.ref_plan = ref_plan


def sample_order(names: list[str], arm: dict) -> list[str]:
    """The 6,400 training photos in V1's order, or shuffled by the arm's training seed."""
    names = list(names)
    if "seed" in (arm.get("train") or {}):
        random.Random(arm["train"]["seed"]).shuffle(names)
    return names


def train_worker(name: str, argv: list[str]) -> None:
    """One rank of an arm's training: V1's train_worker with the arm's change."""
    import argparse

    p = argparse.ArgumentParser()
    for flag in ("tree", "spec", "out", "synth", "twins", "samples"):
        p.add_argument(f"--{flag}", required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args(argv)
    _, w1_path, v1_path = files()
    v1 = load(w1_path, "abl_w1").load_v1(v1_path, "abl_v1")
    patch_v1(v1, ARMS[name])
    print(json.dumps({"result": v1.train_worker(args)}, default=str), flush=True)


# ================================================================ scoring workers
def build(name: str, weights: Path, tree: Path, device, builder=None, spec: dict | None = None):
    """(enhance module, w1, V1 module, spec, parts) of an arm on `device`; parts as v1_class takes them.

    weights: V1's v1_trainable.pt layout, or AnomalyVFM's own .pkl (model / decoder / predictor state dicts), which
    leaves the compare block at its zero start. builder and spec: the tests' tiny stand-in."""
    import torch

    arm = ARMS[name]
    enh_path, w1_path, v1_path = files()
    enh, w1 = load(enh_path, "abl_enh"), load(w1_path, "abl_w1")
    v1 = w1.load_v1(v1_path, "abl_v1")
    patch_v1(v1, arm)
    w1.CAL_AUGS = 0  # the calibration's augmented copies are not read by v1_class
    if "views" in arm:
        w1.RIGHT = tuple(arm["views"])
    spec = dict(spec or v1.SPEC)
    model, decoder, predictor, compare, tf = (builder or (lambda s: v1.build_anomalyvfm(tree, s)))(spec)
    state = torch.load(weights, map_location="cpu")
    if arm.get("silent"):
        model.load_state_dict(state["model_state_dict"])
        decoder.load_state_dict(state["decoder_state_dict"])
        predictor.load_state_dict(state["predictor_state_dict"])
        if any(bool(p.any()) for p in (compare.w2.weight, compare.w2.bias, compare.img.weight)):
            raise RuntimeError("the compare block is not at its zero start")
    else:
        v1.load_trainable(state, model, decoder, predictor, compare)
    head = w1.make_head(w1.n_features(enh.FLAG))
    for m in (model, decoder, predictor, compare, head):
        m.to(device).eval()
    return enh, w1, v1, spec, (model, decoder, predictor, compare, head, tf)


def eval_worker(gpu: str, jobs_path: Path, name: str, weights: Path, tree: Path, out: Path) -> None:
    """One GPU's share of an arm: v1_class for each job, written to out/<dataset>__<class>.npz (atomically)."""
    import numpy as np
    import torch

    device = torch.device("cuda:0")
    enh, w1, v1, spec, parts = build(name, weights, tree, device)
    arm = ARMS[name]
    out.mkdir(parents=True, exist_ok=True)
    for job in json.loads(jobs_path.read_text()):
        t0 = time.time()
        raw = enh.v1_class(w1, v1, parts, job["files"], {int(s): p for s, p in job["refs4"].items()}, spec, device,
                           zt=bool(arm.get("zt")), pixel_ks=(0,) if arm.get("silent") else None)
        if arm.get("silent") and np.abs(raw["parts"][:, :, 1]).max() != 0:
            raise RuntimeError("the silent compare block changed the image score")
        key = f"{job['ds']}__{job['c']}"
        tmp = out / f"{key}.tmp.npz"
        np.savez(tmp, **raw)
        os.replace(tmp, out / f"{key}.npz")  # same folder: atomic; the scorer only sees complete files
        torch.cuda.empty_cache()
        print(json.dumps({"gpu": gpu, "done": key, "n": len(job["files"]), "seconds": round(time.time() - t0)}),
              flush=True)


def trace_class(w1, v1, parts, paths: list, refs: list, spec: dict, device) -> dict:
    """What the compare block sees for each test photo with the references refs (their 4 right-angle views):
    s, z (N, G, G) distance to the best-matching reference token and its robust z-score, best (N, G, G) that token's
    index in the bank (reference x view x token, V1's order), r12 (N, G, G) the add-on's block-12 residual."""
    import numpy as np
    import torch

    model, _, _, _, _, tf = parts
    g = spec["grid"]
    rec = w1.TapRecorder(model, w1.TAP_BLOCKS)
    try:
        views = [w1.view_taps(v1, model, tf, rec, Path(p), a, device) for p in refs for a in w1.RIGHT]
        bank = torch.cat([v[0] for v in views]).to(device)
        bank12 = torch.cat([v[2][0] for v in views]).to(device)
        out: dict = {"s": [], "z": [], "best": [], "r12": []}
        for start in range(0, len(paths), 8):
            _, toks, taps = w1.encode_taps(v1, model, tf, rec, [Path(p) for p in paths[start:start + 8]], device)
            for i in range(toks.shape[0]):
                q = torch.nn.functional.normalize(toks[i].to(device), dim=-1)
                s, j = v1.nn_match(q, bank)
                r12 = w1.residual_maps(q, [taps[0][i].to(device)], bank, [bank12])[1]
                for k, t in (("s", s), ("z", v1.robust_z(s[None])[0]), ("best", j), ("r12", r12)):
                    out[k].append(t.reshape(g, g).cpu().numpy())
    finally:
        for h in rec.handles:
            h.remove()
    return {k: np.stack(v).astype(np.int32 if k == "best" else np.float32) for k, v in out.items()}


def trace_worker(jobs_path: Path, weights: Path, tree: Path, out: Path) -> None:
    """V1 (4 views, its own weights) on TRACE's classes; out/<dataset>__<class>.npz."""
    import numpy as np
    import torch

    device = torch.device("cuda:0")
    enh, w1, v1, spec, parts = build("ref-rot1", weights, tree, device)
    w1.RIGHT = enh.V1_VIEWS
    out.mkdir(parents=True, exist_ok=True)
    for job in json.loads(jobs_path.read_text()):
        refs = job["refs4"][str(TRACE_SEED)][:TRACE_K]
        np.savez_compressed(out / f"{job['ds']}__{job['c']}.npz", ids=np.asarray(job["ids"]),
                            labels=np.asarray(job["labels"], dtype=np.uint8), refs=np.asarray(refs),
                            **trace_class(w1, v1, parts, job["files"], refs, spec, device))
        print(json.dumps({"trace": f"{job['ds']}__{job['c']}", "n": len(job["files"])}), flush=True)


# ================================================================ orchestration (Kaggle's python)
def few_shot_jobs(jobs: list, seeds, ks) -> list[dict]:
    """common.build_jobs' jobs with refs4 = {seed: its largest-k draw}, after checking that the draws are nested."""
    out = []
    for job in jobs:
        refs4 = {}
        for s in seeds:
            r4 = job["refs"][f"{max(ks)}_{s}"]
            for k in ks:
                if job["refs"][f"{k}_{s}"] != r4[:k]:
                    raise RuntimeError(f"{job['ds']}/{job['c']} seed {s}: the {k}-shot draw is not a prefix")
            refs4[str(s)] = r4
        out.append({**{f: job[f] for f in ("loader", "cls", "ds", "c", "ids", "files", "labels")}, "refs4": refs4})
    return out


def split_jobs(jobs: list) -> list[list]:
    """Two lists with about the same number of test photos (largest class first)."""
    load_, split = [0, 0], [[], []]
    for j in sorted(jobs, key=lambda j: -len(j["files"])):
        g = load_.index(min(load_))
        split[g].append(j)
        load_[g] += len(j["files"])
    return split


def checked(path: Path, want: str, enh) -> Path:
    got = enh.sha256(path)
    if got != want:
        raise RuntimeError(f"{path}: SHA-256 {got}, expected {want}")
    return path


def find_weights(kind: str, enh, kc, prep, vfm_code: Path) -> Path:
    """The arm's given weights, each checked against its recorded SHA-256."""
    nb, assets = kc.notebook, kc.assets
    rec = Path(prep["bundle"]) / "repo" / "outputs"
    if kind == "v1":
        return checked(enh.single(list(Path("/kaggle/input").rglob("v1_trainable.pt")), "V1 run v3 weights"),
                       enh.V1_WEIGHTS_SHA256, enh)
    if kind == "released":
        W = nb.find_output("anomalyvfm-repro-weights", "WEIGHTS_MANIFEST.json", exclude=(vfm_code,))
        want = json.loads((rec / "D1-weights" / "v2" / "weights" / "WEIGHTS_MANIFEST.json").read_text())["files"]
        return checked(W / assets.BY_KEY["drive_radio"].dest, want["drive_radio"]["sha256"], enh)
    if kind == "code":  # GPU session 2's output: the one input STATUS.json equal to the recorded copy
        want = (rec / "B-gpu2" / "v1" / "STATUS.json").read_bytes()
        G = enh.single([p.parent for p in Path("/kaggle/input").rglob("STATUS.json")
                        if not p.is_relative_to(vfm_code) and p.read_bytes() == want], "GPU session 2 output")
        models = json.loads((rec / "B-gpu3" / "v1" / "STATUS.json").read_text())["inputs"]["models"]
        return checked(G / "B2" / "code" / "model.pkl", models["code"]["sha256"], enh)
    raise ValueError(kind)


def train_arm(name: str, prep, env: dict, vfm_code: Path, kc) -> Path:
    """Train one arm on both GPUs with V1's recipe; returns its v1_trainable.pt."""
    nb = kc.notebook
    S = nb.find_output("anomalyvfm-repro-sample", "SAMPLE_MANIFEST.json", exclude=(vfm_code,))
    Tw = nb.find_output("defectlens-v1-twins", "TWINS_MANIFEST.json", exclude=(vfm_code,))
    if json.loads((Tw / "TWINS_MANIFEST.json").read_text())["count"] != 2846:
        raise RuntimeError("the twins output does not hold the 2,846 twins")
    recorded = Path(prep["bundle"]) / "repo" / "outputs" / "S5-replay-mac" / "code_config_samples.txt"
    names = sample_order(recorded.read_text().split(), ARMS[name])
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    samples = TMP / f"{name}_samples.txt"
    samples.write_text("\n".join(names) + "\n")
    _, w1_path, v1_path = files()
    v1 = load(w1_path, "abl_w1").load_v1(v1_path, "abl_v1")
    spec = dict(v1.SPEC, steps=SMOKE_STEPS if SMOKE else STEPS)
    nb.run([prep["py"], "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2", __file__, "--train",
            name, "--tree", prep["tree"], "--out", out, "--synth", S / "synth", "--twins", Tw / "twins",
            "--samples", samples, "--spec", json.dumps(spec)], LOGS / f"train_{name}.log", env, cwd=prep["tree"],
           timeout=9.0 * 3600)
    first = float((out / "train_log.csv").read_text().splitlines()[1].split(",")[1])
    status.record(f"first_loss_{name}", first)
    if "seed" not in ARMS[name]["train"] and abs(first - V1_FIRST_LOSS) > 0.01:
        raise RuntimeError(f"{name}: first loss {first}, V1's {V1_FIRST_LOSS} (registry stop rule)")
    return out / "v1_trainable.pt"


def score_arm(name: str, weights: Path, split: list, prep, env: dict, enh, store, testsets) -> list[dict]:
    """Both GPUs score the arm; each class goes through the shared evaluator as soon as it is written."""
    import numpy as np

    arm = ARMS[name]
    full, out = TMP / "full" / name, OUT / name
    (out / "raw").mkdir(parents=True, exist_ok=True)
    enh.VARIANTS = variants(arm["label"])
    procs, by_name = [], {}
    for g in [g for g in (0, 1) if split[g]]:
        jp = TMP / f"jobs_{name}_gpu{g}.json"
        jp.write_text(json.dumps(split[g]))
        by_name.update({f"{j['ds']}__{j['c']}": j for j in split[g]})
        log = open(LOGS / f"{name}_gpu{g}.log", "w")  # noqa: SIM115  (closed after the worker ends)
        procs.append((subprocess.Popen([prep["py"], __file__, "--worker", str(g), str(jp), name, str(weights),
                                        prep["tree"], str(full)], env=dict(env, CUDA_VISIBLE_DEVICES=str(g)),
                                       cwd=prep["tree"], stdout=log, stderr=subprocess.STDOUT), log))
    rows: list = []
    done: set = set()
    while True:
        alive = any(p.poll() is None for p, _ in procs)
        ready = sorted(f for f in full.glob("*.npz") if not f.name.endswith(".tmp.npz") and f.stem not in done)
        for f in ready:
            with np.load(f) as z:
                raw = {key: z[key] for key in z.files}
            new, slim = enh.class_rows(raw, by_name[f.stem], store, testsets, TMP / "compact" / name)
            for r in new:
                r["note"] = f"arm {name}; " + r["note"].replace("V1 run v3", "this arm's weights")
            np.savez_compressed(out / "raw" / f.name, **slim)
            rows.extend(new)
            done.add(f.stem)
            f.unlink()
            status.record(f"scored_{name}", {"classes": len(done), "last": f.stem})
        if not alive and not ready:
            break
        if not ready:
            time.sleep(10)
    codes = [p.wait() for p, _ in procs]
    for _, log in procs:
        log.close()
    if any(codes) or len(done) != len(by_name):
        raise RuntimeError(f"{name}: workers exited with {codes}; {len(done)} of {len(by_name)} classes scored")
    return rows


def main() -> None:
    enh = load(files()[0], "abl_enh")
    for d in (LOGS, OUT, TMP):
        d.mkdir(parents=True, exist_ok=True)
    if not RUN or set(RUN) - set(ARMS):
        raise RuntimeError(f"RUN = {RUN}: name arms of {sorted(ARMS)}")
    code = enh.single([p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json")
                       if (p.parent / "defectlens_bench").is_dir()], "eval-code bundle")
    man = json.loads((code / "MANIFEST.json").read_text())
    bad = [f for f, h in man["files"].items() if enh.sha256(code / f) != h]
    if bad:
        raise RuntimeError(f"eval-code bundle differs from its manifest: {bad}")
    data = code / "benchmark_data"
    for p in (code, data):
        sys.path.insert(0, str(p))
    import kaggle_common as kc

    from defectlens_bench.eval.score import ROW_FIELDS, SUMMARY_FIELDS, MaskStore, aggregate, load_testsets, write_csv

    masks = enh.single([p.parent for p in Path("/kaggle/input").rglob("MASKS_MANIFEST.json")], "canonical-mask store")
    status.data["eval_code_commit"] = man["commit"]
    prep = kc.only(kc.setup(status, extract_d1=True), set(CORE))
    vfm_code = kc.bundle_dir(lambda p: "anomalyvfm-repro-code-bundle" in p.read_text())
    W = kc.notebook.find_output("anomalyvfm-repro-weights", "WEIGHTS_MANIFEST.json", exclude=(vfm_code,))
    checked(W / kc.assets.BY_KEY["radio_base"].dest, kc.assets.BY_KEY["radio_base"].sha256, enh)
    env = dict(prep["env"], ANOMALYVFM_RADIO_DIR=str(Path(prep["bundle"]) / "upstream" / "RADIO"),
               TORCH_HOME=str(W / "torch_home"),
               PYTHONPATH=os.pathsep.join([prep["tree"], prep["env"].get("PYTHONPATH", "")]))
    jobs = few_shot_jobs(kc.build_jobs(prep, data), enh.SEEDS, enh.KS)
    if SMOKE:
        jobs = [j for j in jobs if (j["ds"], j["c"]) in SMOKE_CLASSES]
    split = split_jobs(jobs)
    status.record("jobs", {"classes": len(jobs), "images": sum(len(j["files"]) for j in jobs)})
    given = {k: find_weights(k, enh, kc, prep, vfm_code) for k in sorted(
        {ARMS[a]["weights"] for a in RUN if "weights" in ARMS[a]} | ({"v1"} if TRACE else set()))}
    store, testsets = MaskStore(masks), load_testsets(data / "testsets")
    if TRACE:
        status.phase("trace")
        picked = [j for j in jobs if j["c"] in TRACE.get(j["ds"], ())]
        jp = TMP / "jobs_trace.json"
        jp.write_text(json.dumps(picked))
        kc.notebook.run([prep["py"], __file__, "--trace", jp, given["v1"], prep["tree"], OUT / "trace"],
                        LOGS / "trace.log", dict(env, CUDA_VISIBLE_DEVICES="0"), cwd=prep["tree"], timeout=2 * 3600)
    summary: dict = {}
    for name in RUN:
        t0 = time.time()
        if "train" in ARMS[name]:
            status.phase(f"train {name}")
            weights = train_arm(name, prep, env, vfm_code, kc)
        else:
            weights = given[ARMS[name]["weights"]]
        t1 = time.time()
        status.phase(f"score {name}")
        rows = score_arm(name, weights, split, prep, env, enh, store, testsets)
        write_csv(OUT / name / "per_class.csv", rows, [*ROW_FIELDS, "map_scale_log2"])
        write_csv(OUT / name / "summary.csv", aggregate(rows), SUMMARY_FIELDS)
        summary[name] = {"rows": len(rows), "weights_sha256": enh.sha256(weights),
                         "train_min": round((t1 - t0) / 60, 1),
                         "score_min": round((time.time() - t1) / 60, 1)}
        (OUT / "RUN.json").write_text(json.dumps({
            "eval_code_commit": man["commit"], "smoke": SMOKE, "arms": {a: ARMS[a] for a in summary},
            "results": summary,
            "addon": {"signal": enh.SIGNAL, "lam_u": enh.LAM_U, "lam_loo": enh.LAM_LOO, "lam_zt": enh.LAM_ZT},
            "wall_min": round((time.time() - T0) / 60, 1)}, indent=1))
    status.data["ok"] = True
    status.phase("done")
    status.save()


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--train"]:
        train_worker(a[1], a[2:])
    elif a[:1] == ["--worker"]:
        eval_worker(a[1], Path(a[2]), a[3], Path(a[4]), Path(a[5]), Path(a[6]))
    elif a[:1] == ["--trace"]:
        trace_worker(Path(a[1]), Path(a[2]), Path(a[3]), Path(a[4]))
    else:
        raise SystemExit("run through a launcher (benchmark/kaggle/ablation/<notebook>/main.py)")
