"""Benchmark run of AdaptCLIP-Repro (Kaggle, T4 x2): gpu9 (methods/adaptclip/kaggle/gpu9/main.py) restricted to the 7
few-shot sets with maps for seeds 20 and 30 (benchmark protocol: pixel metrics for every seed of the standard draws).
Changes to gpu9, nothing else: PLAN (7 directions), GATE, MAP_RUNS (1/2/4-shot x seeds 20 and 30), settings() (few-
shot only: shots 1, 2, 4 x seeds 10, 20, 30; seed 10 is re-run and its parity with the recorded run is checked by the
same parity gate), the plan check (a subset of the prepared sets), OUTPUT. Original docstring follows.

AdaptCLIP-Repro GPU notebook gpu9 (Kaggle, T4 x2): Phase 7, our checkpoints on 17 datasets, shared 10 metrics.

Registry entries P7-adaptclip and P7-parity (owner 2026-12-07, DECISIONS 2026-12-07). Our B2 checkpoints (seed 10,
epoch 15): VisA-trained for MVTec AD, MVTec-trained for the other 16 sets. Every setting is scored by the shared
evaluator (fullmetrics.py, <stem>_fullmetrics.csv); the official Evaluator also runs on the 9 sets measured before,
and the parity gate (adaptclip_repro.parity, tolerance 0.2 points on every class and mean row, fixed in the registry
before this run) compares the new numbers with ledgers/RESULTS.csv right after each of those sets. A parity failure
stops every worker before its next dataset (the dataset running on the other GPU finishes) and is reported.
256x256 float16 maps + scores + ids are saved for 0-shot and seed 10 at 1/2/4 shots (private Kaggle output).
Steps:
 1. inputs: code bundle, D1 data (VisA, MVTec, CLIP), our two checkpoints from gpu3-v1 (SHA-256 = DATA.csv);
 2. environment: locked venv, patched upstream copies;
 3. data: VisA + MVTec (D1), BTAD/MPDD/KSDD/DTD (data2), nine medical sets (AnomalyVFM-Repro's verified copies;
    image-only sets get normal-only references as gpu8-v1), KSDD2 + DAGM (data3); every count checked;
 4. G2 gate on VisA and MVTec subsets with our checkpoints (single-pass identical to test.py);
 5. smoke: every direction on its gate subset with the exact flags of the full run (loaders, metrics, maps);
 6. full evaluation, parity sets first on each GPU; 7. index of every map manifest.
"""

import json
import shutil
import sys
import threading
import traceback
from pathlib import Path

OUT, TMP = Path("/kaggle/working"), Path("/tmp/r")
OURS_SHA256 = {"mvtec": "2ba2f60eda87a36ddf5ad674fd62f150b1f9a5f5f92bfa7f14b5cd6e8b7db9bc",  # ledgers/DATA.csv
               "visa": "6d370961c84eb0da21ce5554ac27fa8e762b47c0699283b0cb52581290f88224"}
# GPU -> directions, the 9 parity sets first on each GPU; ~10.8k vs ~9.3k image-settings [estimate]
PLAN = {"0": ["mvtec2dagm", "mvtec2mpdd"],  # benchmark: the 7 few-shot sets, ~balanced image-settings per GPU
        "1": ["mvtec2visa", "visa2mvtec", "mvtec2dtd", "mvtec2btad", "mvtec2ksdd2"]}
GATE = {"0": ["visa2mvtec"], "1": ["mvtec2visa"]}
MEDICAL = ("br35h", "headct", "brainmri", "kvasir", "endo", "isic", "clinicdb", "colondb", "tn3k")
NORMAL_REFERENCES = ("br35h", "headct", "brainmri")  # no train split: references = normal test scans (gpu8-v1)
MAP_RUNS = [f"{k}:{s}" for s in (20, 30) for k in (1, 2, 4)]  # benchmark: the maps gpu9 did not save
OUTPUT = "P7maps"

OUT.mkdir(exist_ok=True)
TMP.mkdir(parents=True, exist_ok=False)
found = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json") if "adaptclip-repro-code-bundle" in p.read_text()]
sys.path.insert(0, str(found[0] / "repo" / "src"))
from adaptclip_repro import data, notebook as nb, parity, protocol  # noqa: E402

status = nb.Status(OUT)
stop = threading.Event()  # set by a parity failure: no worker starts another dataset


def settings(direction: str) -> dict:
    """The evaluate() flags of one direction: zero-shot only on the pixel-only sets, official only where measured."""
    test = protocol.DIRECTIONS[direction].test
    return {"shot_groups": [[1, 2, 4]], "official": test not in protocol.NEW_DATASETS, "map_runs": MAP_RUNS}


try:
    status.phase("inputs")
    B, D, files = nb.inputs(status, TMP)
    ckpt = {}
    for train, sha in OURS_SHA256.items():
        folder = nb.find_previous_training(Path("/kaggle/input"), protocol.checkpoint_dirname(train), exclude=[found[0]])
        path = folder / f"epoch_{protocol.EPOCHS}.pth" if folder else None
        if path is None or not path.is_file() or data.sha256_of(path) != sha:
            raise RuntimeError(f"our {train}-trained checkpoint (SHA-256 {sha}) not found: {path}")
        ckpt[train] = path
    status.data["checkpoints"] = {k: {"path": str(v), "sha256": OURS_SHA256[k]} for k, v in ckpt.items()}

    status.phase("environment")
    py, env, up, up_no0001 = nb.environment(status, B, TMP, OUT)
    status.phase("data")
    roots, gates, counts = [], [], {}
    r, g = nb.datasets(py, env, files, TMP, OUT)
    roots.append(r), gates.append(g)
    r, g, c = nb.extra_datasets(py, env, TMP, OUT)
    roots.append(r), gates.append(g), counts.update(c)
    r, g, c = nb.medical_datasets(up, TMP, OUT, datasets=MEDICAL, normal_references=NORMAL_REFERENCES)
    roots.append(r), gates.append(g), counts.update(c)
    r, g, c = nb.data3_datasets(TMP)
    roots.append(r), gates.append(g), counts.update(c)
    data_root, gate_root = nb.merge_roots(roots, TMP / "all"), nb.merge_roots(gates, TMP / "all_gate")
    status.data["counts"] = counts
    status.data["disk_free_gb"] = round(shutil.disk_usage(TMP).free / 1e9, 1)
    status.save()
    planned = sorted(protocol.DIRECTIONS[d].test for dirs in PLAN.values() for d in dirs)
    if not set(planned) <= {p.name for p in data_root.iterdir()}:
        raise RuntimeError(f"plan {planned} != datasets prepared {sorted(p.name for p in data_root.iterdir())}")
    nb.run([py, "-c", f"from pathlib import Path; from adaptclip_repro.runner import install_clip_weights; "
            f"print(install_clip_weights(Path('{files['clip']}')))"], OUT / "logs" / "clip_install.log", env)

    def checkpoint(direction: str) -> Path:
        return ckpt[protocol.DIRECTIONS[direction].train]

    status.phase("G2_gate")
    engine = nb.gate(status, py, env, B, up, up_no0001, gate_root, files["clip"], OUT,
                     jobs={gpu: [(d, checkpoint(d)) for d in dirs] for gpu, dirs in GATE.items()})
    status.data["engine"] = engine
    if engine != "single-pass":
        raise RuntimeError("single-pass differed from test.py on the gate; Phase 7 needs the single-pass engine "
                           "(shared metrics and maps are written there only)")
    status.save()

    status.phase("smoke")
    def smoke(gpu: str) -> None:
        for direction in PLAN[gpu]:
            nb.evaluate(py, env, gpu, direction, checkpoint(direction), gate_root, files["clip"], up, engine,
                        OUT / "smoke", OUT / "smoke" / "logs", **settings(direction))
    errors = nb.parallel({gpu: smoke for gpu in PLAN})
    if errors:
        raise RuntimeError("smoke runs failed: " + json.dumps(errors, indent=1))
    status.save()

    status.phase("evaluation")
    results = B / "repo" / "ledgers" / "RESULTS.csv"
    def worker(gpu: str) -> None:
        for direction in PLAN[gpu]:
            if stop.is_set():
                status.data.setdefault("skipped", []).append(direction)
                continue
            nb.evaluate(py, env, gpu, direction, checkpoint(direction), data_root, files["clip"], up, engine,
                        OUT / OUTPUT, OUT / OUTPUT / "logs", **settings(direction))
            status.data.setdefault("done", []).append(direction)
            test = protocol.DIRECTIONS[direction].test
            if test in parity.REFERENCE_RUNS:
                verdict = OUT / OUTPUT / "parity" / f"{test}.json"
                verdict.parent.mkdir(parents=True, exist_ok=True)
                passed = False
                try:  # parity.py exits non-zero on a failure, so nb.run raises and this worker stops too
                    nb.run([py, "-m", "adaptclip_repro.parity", "--direction-dir", str(OUT / OUTPUT / direction),
                            "--dataset", test, "--results", str(results), "--out", str(verdict)],
                           OUT / OUTPUT / "logs" / f"parity_{test}.log", env)
                    passed = True
                finally:
                    if verdict.is_file():
                        v = json.loads(verdict.read_text())
                        status.data.setdefault("parity", {})[test] = {k: v[k] for k in
                                                                      ("pass", "n_compared", "n_fail", "max_abs_delta")}
                    if not passed:
                        stop.set()
                        status.save()
            status.save()

    errors = nb.parallel({gpu: worker for gpu in PLAN})
    if errors:
        stop.set()
        raise RuntimeError("evaluation jobs failed: " + json.dumps(errors, indent=1))
    if stop.is_set():
        raise RuntimeError("PARITY FAIL: " + json.dumps(status.data.get("parity"), indent=1))

    status.phase("maps_index")
    index = {}
    for manifest in sorted((OUT / OUTPUT).rglob("MAPS_MANIFEST.json")):
        rel = manifest.relative_to(OUT)
        index[str(rel)] = {"sha256": data.sha256_of(manifest),
                           "bytes": sum(p.stat().st_size for p in manifest.parent.glob("*.npz"))}
    (OUT / OUTPUT / "MAPS_INDEX.json").write_text(json.dumps(index, indent=1) + "\n")
    status.data["maps"] = {"manifests": len(index), "gb": round(sum(v["bytes"] for v in index.values()) / 1e9, 2)}
    status.phase("done")
    status.data["ok"] = True
except Exception as error:  # noqa: BLE001  (recorded in STATUS.json; Kaggle keeps the output)
    status.data["error"] = f"{type(error).__name__}: {error}"
    status.data["traceback"] = traceback.format_exc()
    print(status.data["traceback"], flush=True)
finally:
    status.save()
    print(json.dumps({k: status.data[k] for k in ("ok", "phase")}), flush=True)
