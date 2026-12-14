"""CPU preflight of the gap-filling runs (Kaggle CPU, free): every new piece on the real inputs before a GPU minute.

Checks (each recorded in REPORT.json; the first failure stops the run):
  1. the eval-code bundle against its manifest;
  2. the shared setup (kaggle_common.setup) and Liver CT (add_liver: every file against liver_manifest.json), then
     only({"liver_ct"}) and build_jobs: one job, the canonical 1,493 images and labels, the 9 reference lists of
     draws.csv (each a normal training image, not a test image);
  3. the mask store (nanonanite/defectlens-bench-masks: 67 entries, every file by SHA-256) returns Liver CT masks for
     every test image, with the defect pixels its manifest records;
  4. gap_run's loading of each runner from the bundle (mrad, subspacead, enhance): ONLY and main exist; MRAD's
     write_metas on the Liver prep writes its meta.json (has masks, VisA-trained models);
  5. AnomalyVFM: the Liver CT loader registered in the patched official tree; its file list = the canonical set;
  6. AdaptCLIP: liver_ct and ksdd_whole meta.json files (adaptclip_gap's own functions), then AdaptCLIP's own
     PromptDataset (official dataset.py) on liver_ct's meta.json for k = 1, 2, 4 and seeds 10, 20, 30: its picks must
     equal draws.csv (adaptclip_gap.check_draws).
Outputs (/kaggle/working/gap_preflight/): REPORT.json, logs/.
"""

import hashlib
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

T0 = time.time()
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/gap_preflight")
report: dict = {"ok": False, "steps": []}


def step(name: str, **info) -> None:
    report["steps"].append({"step": name, "minutes": round((time.time() - T0) / 60, 1), **info})
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=1))
    print(name, json.dumps(info)[:500], flush=True)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    code = [p.parent for p in INPUT.rglob("MANIFEST.json") if (p.parent / "defectlens_bench").is_dir()]
    if len(code) != 1:
        raise RuntimeError(f"expected one eval-code bundle, found {code}")
    code = code[0]
    man = json.loads((code / "MANIFEST.json").read_text())
    bad = [f for f, h in man["files"].items() if sha256(code / f) != h]
    if bad:
        raise RuntimeError(f"eval-code bundle differs from its manifest: {bad}")
    sys.path.insert(0, str(code))
    data = code / "benchmark_data"
    sys.path.insert(0, str(data))
    import kaggle_common as kc

    from defectlens_bench.eval.protocol import norm_id
    from defectlens_bench.eval.score import MaskStore, load_testsets

    step("1 bundle", commit=man["commit"], files=len(man["files"]))

    vfm = [p.parent for p in INPUT.rglob("MANIFEST.json") if "anomalyvfm-repro-code-bundle" in p.read_text()]
    sys.path.insert(0, str(vfm[0] / "repo" / "src"))
    from anomalyvfm_repro import notebook as _nb

    status = _nb.Status(OUT)
    prep = kc.setup(status, extract_d1=False)
    kc.add_liver(prep, data)
    jobs = kc.build_jobs(kc.only(prep, {"liver_ct"}), data)
    canon = load_testsets(data / "testsets")[("liver_ct", "liver_ct")]
    if len(jobs) != 1 or len(jobs[0]["files"]) != len(canon) or sorted(jobs[0]["refs"]) != sorted(
            f"{k}_{s}" for k in (1, 2, 4) for s in (10, 20, 30)):
        raise RuntimeError(f"Liver CT jobs: {[(j['ds'], len(j['files']), sorted(j['refs'])) for j in jobs]}")
    step("2 setup + Liver CT jobs", images=len(jobs[0]["files"]), anomalous=sum(jobs[0]["labels"]),
         reference_lists=len(jobs[0]["refs"]), refs_4_10=[Path(p).name for p in jobs[0]["refs"]["4_10"]])

    stores = [p.parent for p in INPUT.rglob("MASKS_MANIFEST.json")]
    if len(stores) != 1:
        raise RuntimeError(f"expected one canonical-mask store, found {stores}")
    store = MaskStore(stores[0])
    m = store.masks_for("liver_ct", "liver_ct", jobs[0]["ids"])
    want = json.loads((stores[0] / "MASKS_MANIFEST.json").read_text())["liver_ct/liver_ct"]["defect_px_256"]
    if m is None or int(m.sum()) != want:
        raise RuntimeError(f"Liver CT masks: {None if m is None else int(m.sum())} defect pixels, manifest {want}")
    step("3 mask store", entries=len(json.loads((stores[0] / "MASKS_MANIFEST.json").read_text())),
         liver_defect_px=int(m.sum()))

    runners = {}
    for name in ("mrad", "subspacead", "enhance"):
        r = load(data / "runners" / f"{name}_main.py", f"runner_{name}")
        if not (hasattr(r, "ONLY") and callable(r.main)):
            raise RuntimeError(f"{name} runner has no ONLY / main")
        runners[name] = r
    load(data / "gap_run.py", "gap_run")
    mrad = runners["mrad"]
    mrad.MRAD_ROOT = Path("/tmp/gap_preflight_mrad")
    metas = mrad.write_metas(kc.only(prep, {"liver_ct"}), data)
    meta = json.loads((Path(metas[0]["root"]) / "meta.json").read_text())
    if len(metas) != 1 or not metas[0]["has_masks"] or mrad.aux_of("liver_ct") != "visa" or \
            sum(len(v) for v in meta["test"].values()) != len(canon):
        raise RuntimeError(f"MRAD Liver CT job: {metas}")
    step("4 runners + MRAD meta.json", runners=sorted(runners),
         mrad_job={k: metas[0][k] for k in ("ds", "n", "has_masks")})

    tree = Path(prep["tree"])
    av = load(data / "gap" / "anomalyvfm_liver_main.py", "gap_avfm")
    av.register_liver(tree)
    kc.link(kc.RUN, "Liver_AD", Path(prep["roots"]["liver_ct"]).parent)
    child = Path("/tmp/gap_preflight_list.py")
    child.write_text(kc.LIST_CHILD)
    kc.notebook.run([prep["py"], "-W", "ignore", child, tree, OUT / "liver_list.json", "liver_ct"],
                    OUT / "liver_list.log", prep["env"], cwd=kc.RUN)
    listed = json.loads((OUT / "liver_list.json").read_text())["liver_ct"]["liver_ct"]
    if sorted(norm_id(i, "liver_ct") for i, _ in listed) != sorted(canon):
        raise RuntimeError("AnomalyVFM's Liver CT loader does not list the canonical test set")
    step("5 AnomalyVFM Liver CT loader", images=len(listed))

    ac = load(data / "gap" / "adaptclip_gap_main.py", "gap_adaptclip")
    ac.TMP = Path("/tmp/gap_preflight_adaptclip")
    ac.TMP.mkdir(parents=True, exist_ok=True)
    root = ac.TMP / "gap"
    train = ac.liver_meta(root / "liver_ct", prep)
    n_ksdd = ac.ksdd_meta(root / "ksdd_whole", data)
    acode = [p.parent for p in INPUT.rglob("MANIFEST.json") if "adaptclip-repro-code-bundle" in p.read_text()]
    sys.path.insert(0, str(acode[0] / "repo" / "src"))
    from adaptclip_repro import bundle  # the pinned upstream, extracted and verified as AdaptCLIP's runs do

    B = bundle.materialize(bundle.find_bundle(INPUT), ac.TMP / "bundle")
    bundle.verify(B, materialized=True)
    sys.path.insert(0, str(B / "upstream"))
    from dataset.dataset import PromptDataset

    save = OUT / "adaptclip_prompts" / "mvtec2liver_ct"
    save.mkdir(parents=True, exist_ok=True)
    for k in (1, 2, 4):
        for seed in (10, 20, 30):
            PromptDataset(str(root / "liver_ct"), None, None, "liver_ct", k, str(save), mode="test", seed=seed)
    n_draws = ac.check_draws(OUT / "adaptclip_prompts", data)
    step("6 AdaptCLIP meta.json + sampler", liver_train=len(train), ksdd_whole=n_ksdd, draws_equal=n_draws)
    report["ok"] = True
    step("done")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        report["error"] = traceback.format_exc()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "REPORT.json").write_text(json.dumps(report, indent=1))
        raise
