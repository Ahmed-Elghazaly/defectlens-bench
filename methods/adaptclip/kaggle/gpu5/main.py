"""AdaptCLIP-Repro GPU notebook gpu5 (Kaggle, T4 x2): Phase 5, our MVTec-trained weights on BTAD, MPDD, KSDD, DTD.

Registry entry P5-industrial-ours. The paper tests every dataset other than MVTec AD with the MVTec-trained
checkpoint; this run uses OURS (Step B, seed 10, run gpu2-v1; SHA-256 checked), as the owner asked (2026-11-30:
"just ours for now, then later we do authors"). Steps:
 1. inputs: code bundle, D1 data (only the CLIP weights are used), data2 output (archives + meta.json, hashes checked);
 2. environment: locked venv, patched upstream copies;
 3. G2 gate on 4 normal + 4 defective test images of one class per dataset: our single-pass engine vs the official
    test.py, all 10 settings, must be byte-identical (otherwise the full runs use test.py), and patch 0001 must not
    move a number;
 4. full evaluation, paper's six metrics, 0/1/2/4-shot with the official seeds (version 1: GPU 0 DTD then KSDD, GPU 1
    BTAD then MPDD; version 2: GPU 0 BTAD, GPU 1 MPDD, see PLAN), then the per-shot summaries.
"""

import json
import sys
import traceback
from pathlib import Path

OUT, TMP = Path("/kaggle/working"), Path("/tmp/r")
OURS_MVTEC_SHA256 = "2ba2f60eda87a36ddf5ad674fd62f150b1f9a5f5f92bfa7f14b5cd6e8b7db9bc"  # ledgers/DATA.csv
# v1 finished DTD and KSDD, then ran out of GPU memory on BTAD class 03 (fixed in multi_eval: pixel maps wait in
# host memory); v2 runs only the two unfinished datasets, one per GPU
PLAN = {"0": ["mvtec2btad"], "1": ["mvtec2mpdd"]}

OUT.mkdir(exist_ok=True)
TMP.mkdir(parents=True, exist_ok=False)
found = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json") if "adaptclip-repro-code-bundle" in p.read_text()]
sys.path.insert(0, str(found[0] / "repo" / "src"))
from adaptclip_repro import data, notebook as nb, protocol  # noqa: E402

status = nb.Status(OUT)
try:
    status.phase("inputs")
    B, D, files = nb.inputs(status, TMP)
    ours_dir = nb.find_previous_training(Path("/kaggle/input"), protocol.checkpoint_dirname("mvtec"), exclude=[found[0]])
    ours = ours_dir / f"epoch_{protocol.EPOCHS}.pth" if ours_dir else None
    if ours is None or not ours.is_file() or data.sha256_of(ours) != OURS_MVTEC_SHA256:
        raise RuntimeError(f"our MVTec-trained epoch-15 checkpoint (SHA-256 {OURS_MVTEC_SHA256}) not found: {ours}")
    status.data["checkpoint"] = {"path": str(ours), "sha256": OURS_MVTEC_SHA256}

    status.phase("environment")
    py, env, up, up_no0001 = nb.environment(status, B, TMP, OUT)
    status.phase("data")
    data_root, gate_root, counts = nb.extra_datasets(py, env, TMP, OUT)
    status.data["counts"] = counts
    nb.run([py, "-c", f"from pathlib import Path; from adaptclip_repro.runner import install_clip_weights; "
            f"print(install_clip_weights(Path('{files['clip']}')))"], OUT / "logs" / "clip_install.log", env)

    status.phase("G2_gate")
    engine = nb.gate(status, py, env, B, up, up_no0001, gate_root, files["clip"], OUT,
                     jobs={gpu: [(d, ours) for d in dirs] for gpu, dirs in PLAN.items()})
    status.data["engine"] = engine
    status.save()

    status.phase("evaluation")

    def worker(directions: list[str]):
        def job(gpu: str) -> None:
            for direction in directions:
                nb.evaluate(py, env, gpu, direction, ours, data_root, files["clip"], up, engine, OUT / "P5",
                            OUT / "P5" / "logs")
                status.data.setdefault("done", []).append(direction)
                status.save()
        return job

    errors = nb.parallel({gpu: worker(dirs) for gpu, dirs in PLAN.items()})
    if errors:
        raise RuntimeError("evaluation jobs failed: " + json.dumps(errors, indent=1))
    status.phase("done")
    status.data["ok"] = True
except Exception as error:  # noqa: BLE001  (recorded in STATUS.json; Kaggle keeps the output)
    status.data["error"] = f"{type(error).__name__}: {error}"
    status.data["traceback"] = traceback.format_exc()
    print(status.data["traceback"], flush=True)
finally:
    status.save()
    print(json.dumps({k: status.data[k] for k in ("ok", "phase")}), flush=True)
