"""AdaptCLIP-Repro GPU notebook 2 (Kaggle, T4 x2): gate again, A2 VisA->MVTec, B2 retraining, B3 when possible.

Steps (verdict always in /kaggle/working/STATUS.json; the script exits normally so Kaggle keeps the logs):
 1. inputs, locked environment, datasets, G2 gate (the single-pass engine changed after run gpu1-v2: reference
    memory now on the CPU, so equality with official test.py is proven again before any full run);
 2. in parallel, one job per T4:
    GPU 0: B2 train on MVTec (official recipe, 15 epochs, one epoch per call), then B3 = evaluate epoch 15 on VisA;
    GPU 1: A2 = authors' VisA checkpoint on MVTec (all 10 settings), then B2 train on VisA, then B3 on MVTec.
    An epoch starts only if it should end before DEADLINE_S (measured epoch time x 1.15); every epoch saves
    epoch_<n>.pth + state_<n>.pth in /kaggle/working/B2, so a later session (this script with this notebook's
    output added as input) continues where this one stopped.
"""

import json
import shutil
import sys
import traceback
from pathlib import Path

OUT, TMP = Path("/kaggle/working"), Path("/tmp/r")
DEADLINE_S = 11.5 * 3600  # Kaggle stops a session at 12 h; leave 30 min for saving
FIRST_EPOCH_ESTIMATE_S = {"mvtec": 1725 * 1.3 + 120, "visa": 2162 * 1.3 + 120}  # G3: ~1.3 s/image + start-up [E]
RUN_GATE, RUN_A2 = True, True  # a resume-only session may set both to False

OUT.mkdir(exist_ok=True)
TMP.mkdir(parents=True, exist_ok=False)
found = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json") if "adaptclip-repro-code-bundle" in p.read_text()]
sys.path.insert(0, str(found[0] / "repo" / "src"))
from adaptclip_repro import notebook as nb, protocol  # noqa: E402

status = nb.Status(OUT)
try:
    status.phase("inputs")
    B, D, files = nb.inputs(status, TMP)
    status.phase("environment")
    py, env, up, up_no0001 = nb.environment(status, B, TMP, OUT)
    status.phase("data")
    data_root, gate_root = nb.datasets(py, env, files, TMP, OUT)
    run_py = [py, "-c", f"from pathlib import Path; from adaptclip_repro.runner import install_clip_weights; "
              f"print(install_clip_weights(Path('{files['clip']}')))"]
    nb.run(run_py, OUT / "logs" / "clip_install.log", env)
    engine = "single-pass"
    if RUN_GATE:
        status.phase("G2_gate")
        engine = nb.gate(status, py, env, B, up, up_no0001, gate_root, files["clip"], OUT)
    status.data["engine"] = engine

    status.phase("B2_resume_discovery")
    B2 = OUT / "B2"
    B2.mkdir(exist_ok=True)
    for ds in ("mvtec", "visa"):
        dirname = protocol.checkpoint_dirname(ds)
        previous = nb.find_previous_training(Path("/kaggle/input"), dirname, exclude=[found[0]])
        if previous is not None:
            shutil.copytree(previous, B2 / dirname)  # continue in this session's output
            status.data.setdefault("resumed_from", {})[ds] = {"path": str(previous),
                                                              "epoch": nb.latest_complete_epoch(B2 / dirname)}

    status.phase("A2_B2_B3_parallel")

    def retrained(ds: str) -> Path:
        return B2 / protocol.checkpoint_dirname(ds) / f"epoch_{protocol.EPOCHS}.pth"

    def b3(gpu: str, ds: str) -> None:
        direction = "mvtec2visa" if ds == "mvtec" else "visa2mvtec"
        # B3 also needs time: about one A2 run (37.5 min measured for VisA) + 15 min margin
        if status.elapsed() + 52 * 60 > DEADLINE_S:
            status.data["notes"].append(f"B3 {direction} skipped: not enough time left")
            return
        nb.evaluate(py, env, gpu, direction, retrained(ds), data_root, files["clip"], up, engine, OUT / "B3",
                    OUT / "B3" / "logs")
        status.data.setdefault("B3_done", []).append(direction)

    def gpu0(gpu: str) -> None:
        if nb.train(status, py, env, gpu, "mvtec", data_root, files["clip"], up, B2, DEADLINE_S,
                    FIRST_EPOCH_ESTIMATE_S["mvtec"]):
            b3(gpu, "mvtec")

    def gpu1(gpu: str) -> None:
        if RUN_A2:
            nb.evaluate(py, env, gpu, "visa2mvtec", nb.official_checkpoint(B, "visa2mvtec"), data_root, files["clip"],
                        up, engine, OUT / "A2", OUT / "A2" / "logs")
            status.data["A2_done"] = ["visa2mvtec"]
            status.save()
        if nb.train(status, py, env, gpu, "visa", data_root, files["clip"], up, B2, DEADLINE_S,
                    FIRST_EPOCH_ESTIMATE_S["visa"]):
            b3(gpu, "visa")

    errors = nb.parallel({"0": gpu0, "1": gpu1})
    if errors:
        raise RuntimeError("parallel jobs failed: " + json.dumps(errors, indent=1))
    status.phase("done")
    status.data["ok"] = True
except Exception as error:  # noqa: BLE001  (recorded in STATUS.json; Kaggle keeps the output)
    status.data["error"] = f"{type(error).__name__}: {error}"
    status.data["traceback"] = traceback.format_exc()
    print(status.data["traceback"], flush=True)
finally:
    status.save()
    print(json.dumps({k: status.data[k] for k in ("ok", "phase")}), flush=True)
