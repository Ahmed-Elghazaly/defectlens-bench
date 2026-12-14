"""AdaptCLIP-Repro on the benchmark's gaps (Kaggle, T4 x2): Liver CT (0, 1, 2, 4 shots; standard draws) and KSDD's 399
whole images (zero-shot), with our MVTec-trained B2 checkpoint, through the gpu9 flow (benchmark/kaggle/adaptclip_maps).

Why: AdaptCLIP's KSDD rows use its paper's 340 strips, not the canonical 399 whole images, and Liver CT (masks and a
training pool from evaluator 1.3.0, DECISIONS 2026-12-14) was never run.
Steps:
 1. inputs and environment exactly as gpu9 (code bundle, D1 data, our checkpoints from gpu3-v1 by SHA-256, locked
    venv, patched upstream copies), then VisA + MVTec AD (D1) for the G2 gate (single-pass engine = test.py);
 2. two test sets written in AdaptCLIP's meta.json format: liver_ct (the BMAD copy, every file checked by
    kaggle_common.add_liver; "train" = the normal training images sorted by name, so AdaptCLIP's own sampler picks
    the images of benchmark/draws.csv; checked below) and ksdd_whole (data2's KolektorSDD.zip by SHA-256, the 399
    images of the canonical test set with its labels and the dataset's own label images);
 3. two directions added to adaptclip_repro.protocol in the extracted bundle (mvtec2liver_ct, mvtec2ksdd_whole;
    scored by the shared evaluator only, as gpu9's new sets), the G2 gate, then the evaluation with maps of every
    setting (GPU 0: Liver CT 0 and 1 shots; GPU 1: KSDD zero-shot, Liver CT 2 and 4 shots);
 4. the few-shot reference images AdaptCLIP picked (its *_prompts.txt) against benchmark/draws.csv;
 5. the maps scored by the shared evaluator against the canonical masks and test sets.
Outputs (/kaggle/working/): adaptclip_gap/ (per_class.csv, summary.csv, RUN.json, per-direction outputs, maps), G2/,
logs/, STATUS.json.
"""

import csv
import hashlib
import json
import shutil
import sys
import traceback
import zipfile
from pathlib import Path

OUT, TMP, INPUT = Path("/kaggle/working"), Path("/tmp/r"), Path("/kaggle/input")
RUN_DIR = OUT / "adaptclip_gap"
OURS_SHA256 = {"mvtec": "2ba2f60eda87a36ddf5ad674fd62f150b1f9a5f5f92bfa7f14b5cd6e8b7db9bc",  # = adaptclip_maps
               "visa": "6d370961c84eb0da21ce5554ac27fa8e762b47c0699283b0cb52581290f88224"}
GATE = {"0": ["visa2mvtec"], "1": ["mvtec2visa"]}
GAP_SETS = ("liver_ct", "ksdd_whole")
FEW_SHOT_RUNS = [f"{k}:{s}" for k in (1, 2, 4) for s in (10, 20, 30)]
# GPU -> [(direction, shot groups, map runs)]; separate groups give separate run records (no file is shared)
PLAN = {"0": [("mvtec2liver_ct", [[0], [1]], ["0:10", *[r for r in FEW_SHOT_RUNS if r.startswith("1:")]])],
        "1": [("mvtec2ksdd_whole", [[0]], ["0:10"]),
              ("mvtec2liver_ct", [[2], [4]], [r for r in FEW_SHOT_RUNS if r[0] in "24"])]}
PROTOCOL_ADDITION = '''

# benchmark gap run (defectlens-bench benchmark/kaggle/gap/adaptclip_gap): MVTec-trained, shared evaluator only
GAP_TEST_DATASETS = ("liver_ct", "ksdd_whole")
NEW_DATASETS = tuple(NEW_DATASETS) + GAP_TEST_DATASETS
DIRECTIONS.update({f"mvtec2{d}": Direction(f"mvtec2{d}", train="mvtec", test=d) for d in GAP_TEST_DATASETS})
'''

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def liver_meta(root: Path, prep: dict) -> list[str]:
    """data_root/liver_ct: links to the BMAD copy and its meta.json; returns the training names in meta order."""
    src = Path(prep["roots"]["liver_ct"])
    root.mkdir(parents=True)
    for sub in ("train", "test"):
        (root / sub).symlink_to(src / sub)
    train = sorted(p.name for p in (src / "train" / "good").iterdir() if p.is_file())
    test = []
    for rel, _ in prep["tests"]["liver_ct"]["liver_ct"]:  # test/<good|ungood>/img/<name>, canonical order
        folder = rel.split("/")[1]
        test.append({"img_path": rel, "mask_path": rel.replace("/img/", "/label/"), "cls_name": "liver_ct",
                     "specie_name": folder, "anomaly": int(folder == "ungood")})
    meta = {"train": {"liver_ct": [{"img_path": f"train/good/{n}", "mask_path": "", "cls_name": "liver_ct",
                                    "specie_name": "good", "anomaly": 0} for n in train]},
            "test": {"liver_ct": test}}
    (root / "meta.json").write_text(json.dumps(meta, indent=1))
    return train


def ksdd_meta(root: Path, data_dir: Path) -> int:
    """data_root/ksdd_whole: KolektorSDD from data2 (SHA-256 checked), the canonical 399 images and labels."""
    from defectlens_bench.eval.protocol import norm_id
    from defectlens_bench.eval.score import load_testsets

    # the data2 output itself (code bundles carry recorded copies of its manifest without the archives)
    man = [p for p in INPUT.rglob("DATA2_MANIFEST.json") if (p.parent / "ksdd" / "KolektorSDD.zip").is_file()]
    if len(man) != 1:
        raise RuntimeError(f"expected one DATA2_MANIFEST.json, found {man}")
    entry = json.loads(man[0].read_text())["files"]["ksdd_download"]
    zip_path = man[0].parent / "ksdd" / "KolektorSDD.zip"
    if sha256(zip_path) != entry["sha256"]:
        raise RuntimeError("KolektorSDD.zip differs from DATA2_MANIFEST.json")
    extract = TMP / "ksdd_src"
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(extract)
    hits = [p.parent for p in extract.rglob("kos01") if p.is_dir()]
    if len(hits) != 1:
        raise RuntimeError(f"KolektorSDD: expected one folder holding kos01, found {hits}")
    root.mkdir(parents=True)
    canon = load_testsets(data_dir / "testsets")[("ksdd", "ksdd")]
    items = []
    for kos in sorted(p for p in hits[0].iterdir() if p.is_dir()):
        (root / kos.name).symlink_to(kos)
        for img in sorted(kos.glob("Part*.jpg")):
            rel = f"{kos.name}/{img.name}"
            key = norm_id(rel, "ksdd")
            if key not in canon:
                raise RuntimeError(f"{rel} ({key}) is not in the canonical KSDD test set")
            items.append({"img_path": rel, "mask_path": f"{kos.name}/{img.stem}_label.bmp", "cls_name": "ksdd",
                          "specie_name": "defect" if canon[key] else "good", "anomaly": canon[key]})
    if sorted(norm_id(i["img_path"], "ksdd") for i in items) != sorted(canon):
        raise RuntimeError("KolektorSDD images differ from the canonical KSDD test set")
    (root / "meta.json").write_text(json.dumps({"train": {}, "test": {"ksdd": items}}, indent=1))
    return len(items)


def check_draws(direction_dir: Path, data_dir: Path) -> int:
    """AdaptCLIP's own picks (<dataset>_<seed>seed_<k>shot_test_prompts.txt) must equal benchmark/draws.csv."""
    want: dict = {}
    with open(data_dir / "draws.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["dataset"] == "liver_ct":
                want.setdefault((int(r["shots"]), int(r["seed"])), []).append((int(r["rank"]), r["path"]))
    n = 0
    for (k, seed), ranked in sorted(want.items()):
        from adaptclip_repro import protocol

        hits = list(direction_dir.rglob(protocol.log_stem("liver_ct", seed, k) + "_prompts.txt"))
        if len(hits) != 1:
            raise RuntimeError(f"Liver CT {k}-shot seed {seed}: expected one prompts file, found {hits}")
        picked = [x.strip() for x in hits[0].read_text().splitlines() if x.strip()]  # meta.json img_path, verbatim
        if picked != [p for _, p in sorted(ranked)]:
            raise RuntimeError(f"Liver CT {k}-shot seed {seed}: AdaptCLIP picked {picked}, draws.csv {ranked}")
        n += 1
    return n


def main() -> None:
    global status
    OUT.mkdir(exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=False)
    found = [p.parent for p in INPUT.rglob("MANIFEST.json")
             if "adaptclip-repro-code-bundle" in p.read_text()]
    sys.path.insert(0, str(found[0] / "repo" / "src"))
    from adaptclip_repro import data, protocol
    from adaptclip_repro import notebook as nb

    status = nb.Status(OUT)
    try:
        status.phase("inputs")
        B, D, files = nb.inputs(status, TMP)
        ckpt = {}
        for train, sha in OURS_SHA256.items():
            folder = nb.find_previous_training(INPUT, protocol.checkpoint_dirname(train),
                                               exclude=[found[0]])
            path = folder / f"epoch_{protocol.EPOCHS}.pth" if folder else None
            if path is None or not path.is_file() or data.sha256_of(path) != sha:
                raise RuntimeError(f"our {train}-trained checkpoint (SHA-256 {sha}) not found: {path}")
            ckpt[train] = path
        status.data["checkpoints"] = {k: {"path": str(v), "sha256": OURS_SHA256[k]} for k, v in ckpt.items()}
        code = [p.parent for p in INPUT.rglob("MANIFEST.json")
                if (p.parent / "defectlens_bench").is_dir()]
        if len(code) != 1:
            raise RuntimeError(f"expected one eval-code bundle, found {code}")
        man = json.loads((code[0] / "MANIFEST.json").read_text())
        bad = [f for f, h in man["files"].items() if sha256(code[0] / f) != h]
        if bad:
            raise RuntimeError(f"eval-code bundle differs from its manifest: {bad}")
        sys.path.insert(0, str(code[0]))
        data_dir = code[0] / "benchmark_data"
        sys.path.insert(0, str(data_dir))
        import kaggle_common  # add_liver only (no AnomalyVFM setup here)

        status.data["eval_code_commit"] = man["commit"]

        status.phase("protocol")
        proto = B / "repo" / "src" / "adaptclip_repro" / "protocol.py"
        proto.write_text(proto.read_text() + PROTOCOL_ADDITION)  # the subprocesses import this file (PYTHONPATH)
        exec(compile(PROTOCOL_ADDITION, str(proto), "exec"), protocol.__dict__)  # and this process's copy
        if not {"mvtec2liver_ct", "mvtec2ksdd_whole"} <= set(protocol.DIRECTIONS):
            raise RuntimeError("gap directions were not registered")

        status.phase("environment")
        py, env, up, up_no0001 = nb.environment(status, B, TMP, OUT)
        status.phase("data")
        _, gate_root = nb.datasets(py, env, files, TMP, OUT)  # VisA + MVTec AD: the gate's subsets
        gap_root = TMP / "gap"
        prep = {"roots": {}, "tests": {}}
        kaggle_common.add_liver(prep, data_dir)
        train = liver_meta(gap_root / "liver_ct", prep)
        n_ksdd = ksdd_meta(gap_root / "ksdd_whole", data_dir)
        n_liver = len(prep["tests"]["liver_ct"]["liver_ct"])
        status.data["gap_sets"] = {"liver_ct": {"train": len(train), "test": n_liver}, "ksdd_whole": {"test": n_ksdd}}
        status.save()
        nb.run([py, "-c", f"from pathlib import Path; from adaptclip_repro.runner import install_clip_weights; "
                f"print(install_clip_weights(Path('{files['clip']}')))"], OUT / "logs" / "clip_install.log", env)

        status.phase("G2_gate")
        jobs = {gpu: [(d, ckpt[protocol.DIRECTIONS[d].train]) for d in dirs] for gpu, dirs in GATE.items()}
        engine = nb.gate(status, py, env, B, up, up_no0001, gate_root, files["clip"], OUT, jobs=jobs)
        status.data["engine"] = engine
        if engine != "single-pass":
            raise RuntimeError("single-pass differed from test.py on the gate; maps are written by single-pass only")
        status.save()

        status.phase("evaluation")

        def worker(gpu: str) -> None:
            for direction, groups, map_runs in PLAN[gpu]:
                nb.evaluate(py, env, gpu, direction, ckpt["mvtec"], gap_root, files["clip"], up, engine, RUN_DIR,
                            RUN_DIR / "logs", shot_groups=groups, official=False, map_runs=map_runs)

        errors = nb.parallel({gpu: worker for gpu in PLAN})
        if errors:
            raise RuntimeError("evaluation failed: " + json.dumps(errors, indent=1))
        status.data["draws_checked"] = check_draws(RUN_DIR / "mvtec2liver_ct", data_dir)
        status.save()

        status.phase("score")
        from defectlens_bench.eval.score import (
            ROW_FIELDS,
            SUMMARY_FIELDS,
            MaskStore,
            aggregate,
            load_testsets,
            score_file,
            write_csv,
        )

        masks = [p.parent for p in INPUT.rglob("MASKS_MANIFEST.json")]
        if len(masks) != 1:
            raise RuntimeError(f"expected one canonical-mask store, found {masks}")
        store, testsets = MaskStore(masks[0]), load_testsets(data_dir / "testsets")
        rows = []
        for manifest in sorted(RUN_DIR.rglob("MAPS_MANIFEST.json")):
            mm = json.loads(manifest.read_text())
            shots, seed = int(mm["info"]["shots"]), str(mm["info"]["seed"])
            ds = {"liver_ct": "liver_ct", "ksdd_whole": "ksdd"}[mm["info"]["dataset"]]
            for cls, entry in sorted(mm["classes"].items()):
                f = manifest.parent / entry["file"]
                if sha256(f) != entry["sha256"]:
                    raise RuntimeError(f"{f} differs from its MAPS_MANIFEST.json")
                note = "our B2 checkpoint (seed 10, epoch 15) trained on mvtec"
                note += "; KSDD as the 399 whole images (canonical)" if ds == "ksdd" else "; standard draws"
                row = score_file(f, source="adaptclip", variant="retrain-b2-seed10-aux-mvtec", dataset=ds, cls=cls,
                                 shots=shots, seed=seed, note=note, testsets=testsets, masks=store)
                row["file"] = str(f.relative_to(OUT))
                rows.append(row)
        write_csv(RUN_DIR / "per_class.csv", rows, ROW_FIELDS)
        write_csv(RUN_DIR / "summary.csv", aggregate(rows), SUMMARY_FIELDS)
        (RUN_DIR / "RUN.json").write_text(json.dumps({
            "eval_code_commit": man["commit"], "rows": len(rows), "draws_checked": status.data["draws_checked"],
            "non_canonical_rows": sum(r["testset"] != "canonical" for r in rows),
            "mask_sources": sorted({r["mask_source"] for r in rows})}, indent=1))
        shutil.rmtree(TMP / "ksdd_src", ignore_errors=True)
        status.phase("done")
        status.data["ok"] = True
    except Exception as error:  # noqa: BLE001  (recorded in STATUS.json; Kaggle keeps the output)
        status.data["error"] = f"{type(error).__name__}: {error}"
        status.data["traceback"] = traceback.format_exc()
        print(status.data["traceback"], flush=True)
        raise
    finally:
        status.save()


if __name__ == "__main__":
    main()
