"""Preflight of the benchmark's GPU runs on a free CPU session (no GPU quota): every step before the GPU work on the
real inputs, then each GPU worker's own code end to end on a few real test photos.

What, in order (fails on the first fault; /kaggle/working/preflight/REPORT.json says how far it got):
  1. the eval-code bundle's manifest;
  2. kaggle_common.setup(extract_d1=True): the data preparation the SubspaceAD and enhancement runs share, AdaptCLIP's
     D1 training archives (VisA .tar, MVTec AD .tar.xz) included;
  3. build_jobs: every canonical test list and every standard-draw reference checked (exists, not a test image, a
     normal training image);
  4. the enhancement run's checks: nested draws, RADIO and V1 run v3 weights (SHA-256);
  5. the enhancement worker (benchmark/kaggle/enhance/main.py --preflight: its own code, CPU, seed 10, k = 1, 2, 4,
     transductive k = 8) on 16 real test photos (8 normal, 8 defective) of the smallest few-shot class, then its
     class_rows against the canonical masks;
  6. the SubspaceAD worker (benchmark/kaggle/subspacead/main.py: its own code; the real DINOv2-g/reg on CPU, batch 2)
     on 4 real test photos of the same class with the seed-10 1-shot reference, scored against the canonical masks.
The subset rows are not benchmark rows (their test set "differs"); only that every path runs is checked.
Why: the first SubspaceAD run failed after 39 GPU minutes on an archive format that no rehearsal had touched.
"""

import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

T0 = time.time()
WORK = Path("/kaggle/working")
LOGS = WORK / "logs"
OUT = WORK / "preflight"
TMP = Path("/tmp/preflight")
report: dict = {"ok": False, "steps": []}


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


def step(name: str, **info) -> None:
    report["steps"].append({"step": name, "minutes": round((time.time() - T0) / 60, 1), **info})
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"===== {name} {json.dumps(info, default=str)[:400]}", flush=True)


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def subset(job: dict, n_each: int) -> dict:
    """The first n_each normal and n_each defective test images of a job, in canonical order."""
    pick = [i for i, y in enumerate(job["labels"]) if y == 0][:n_each] + \
           [i for i, y in enumerate(job["labels"]) if y == 1][:n_each]
    return {**job, **{f: [job[f][i] for i in sorted(pick)] for f in ("ids", "files", "labels")}}


def main() -> None:
    import numpy as np

    for d in (LOGS, OUT, TMP):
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
    from defectlens_bench.eval.score import MaskStore, load_testsets

    step("1 bundle", commit=man["commit"], files=len(man["files"]))
    enh = load(data / "runners" / "enhance_main.py", "enh_preflight")
    sub = load(data / "runners" / "subspacead_main.py", "sub_preflight")
    masks = single([p.parent for p in Path("/kaggle/input").rglob("MASKS_MANIFEST.json")], "canonical-mask store")

    prep = kaggle_common.setup(status, extract_d1=True)
    step("2 setup", roots=sorted(prep["roots"]),
         tests={name: sum(len(v) for v in cls.values()) for name, cls in prep["tests"].items()})

    jobs = kaggle_common.build_jobs(prep, data)
    per: dict = {}
    for j in jobs:
        e = per.setdefault(j["ds"], {"classes": 0, "images": 0, "reference_lists": 0})
        e["classes"] += 1
        e["images"] += len(j["files"])
        e["reference_lists"] += len(j["refs"])
    step("3 build_jobs", datasets=per)

    few = []
    for job in jobs:
        if job["ds"] not in FEW_SHOT_DATASETS:
            continue
        for s in enh.SEEDS:
            r4 = job["refs"][f"{max(enh.KS)}_{s}"]
            for k in enh.KS:
                if job["refs"][f"{k}_{s}"] != r4[:k]:
                    raise RuntimeError(f"{job['ds']}/{job['c']} seed {s}: the {k}-shot draw is not a prefix")
        few.append({**job, "refs4": {str(s): job["refs"][f"{max(enh.KS)}_{s}"] for s in enh.SEEDS}})
    nb, assets = kaggle_common.notebook, kaggle_common.assets
    vfm_code = kaggle_common.bundle_dir(lambda p: "anomalyvfm-repro-code-bundle" in p.read_text())
    W = nb.find_output("anomalyvfm-repro-weights", "WEIGHTS_MANIFEST.json", exclude=(vfm_code,))
    radio = W / assets.BY_KEY["radio_base"].dest
    if assets.sha256_file(radio) != assets.BY_KEY["radio_base"].sha256:
        raise RuntimeError(f"{radio}: RADIO base weights differ from the published SHA-256")
    v1w = single(list(Path("/kaggle/input").rglob("v1_trainable.pt")), "V1 run v3 weights (v1_trainable.pt)")
    if sha256(v1w) != enh.V1_WEIGHTS_SHA256:
        raise RuntimeError(f"{v1w}: SHA-256 differs from V1 run v3's")
    step("4 enhancement inputs", few_shot_classes=len(few), radio=str(radio), v1_weights=str(v1w))

    smallest = min((j for j in few if min(j["labels"].count(0), j["labels"].count(1)) >= 8),
                   key=lambda j: len(j["files"]))  # 8 + 8 photos: enough for the transductive k = 8
    job = subset(smallest, 8)
    jp = TMP / "enh_job.json"
    jp.write_text(json.dumps([job]))
    env = dict(prep["env"], ANOMALYVFM_RADIO_DIR=str(Path(prep["bundle"]) / "upstream" / "RADIO"),
               TORCH_HOME=str(W / "torch_home"), PYTHONPATH=os.pathsep.join([prep["tree"],
                                                                            prep["env"].get("PYTHONPATH", "")]))
    nb.run([prep["py"], data / "runners" / "enhance_main.py", "--preflight", jp, data / "v1" / "w1.py",
            data / "v1" / "v1_main.py", v1w, prep["tree"], TMP / "full"], LOGS / "enhance_cpu.log", env,
           cwd=prep["tree"])
    with np.load(TMP / "full" / f"{job['ds']}__{job['c']}.npz") as z:
        raw = {k: z[k] for k in z.files}
    store, testsets = MaskStore(masks), load_testsets(data / "testsets")
    rows, _ = enh.class_rows(raw, job, store, testsets, TMP / "compact")
    if not all("canonical" in r["mask_source"] for r in rows) or not all(np.isfinite(r["I-AUROC"]) for r in rows):
        raise RuntimeError(f"enhancement rows: {[(r['variant'], r['mask_source'], r['I-AUROC']) for r in rows]}")
    step("5 enhancement worker", job=f"{job['ds']}/{job['c']}", photos=len(job["files"]), rows=[
        {f: r[f] for f in ("variant", "shots", "seed", "mask_source", "I-AUROC", "P-AUROC")} for r in rows])

    original = sub.load_subspacead

    def cpu_subspacead(nb_path):  # the notebook refuses CPU unless ALLOW_CPU; batch 2 keeps CPU memory low
        ns = original(nb_path)
        ns["CFG"].update(ALLOW_CPU=True, BATCH=2)
        return ns

    sub.load_subspacead = cpu_subspacead
    # output on /kaggle/working, class files on /tmp: the real run's two disks, so moves between them are exercised
    sub.OUT, sub.COMPACT = OUT / "subspacead", TMP / "subspacead_compact"
    sub.OUT.mkdir(parents=True, exist_ok=True)
    sjob = subset(smallest, 2)
    sjob["refs"] = {"1_10": smallest["refs"]["1_10"]}
    sp = TMP / "sub_job.json"
    sp.write_text(json.dumps([sjob]))
    from huggingface_hub import snapshot_download

    snapshot_download("facebook/dinov2-with-registers-giant")
    sub.worker(0, sp, code, data, masks)
    srows = [json.loads(x) for x in (sub.OUT / "rows_gpu0.jsonl").read_text().splitlines()]
    if len(srows) != 2 or not all("canonical" in r["mask_source"] for r in srows):
        raise RuntimeError(f"SubspaceAD rows: {srows}")
    step("6 SubspaceAD worker", rows=[{f: r[f] for f in ("variant", "shots", "seed", "mask_source", "I-AUROC",
                                                          "P-AUROC", "pca_rank")} for r in srows])
    report["ok"] = True
    step("done")


if __name__ == "__main__":
    src = single([p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json")
                  if "anomalyvfm-repro-code-bundle" in p.read_text()], "AnomalyVFM code bundle")
    sys.path.insert(0, str(src / "repo" / "src"))
    from anomalyvfm_repro import notebook as _nb

    status = _nb.Status(WORK)
    try:
        main()
    except Exception:
        report["error"] = traceback.format_exc()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "REPORT.json").write_text(json.dumps(report, indent=1, default=str))
        raise
