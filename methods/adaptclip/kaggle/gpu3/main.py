"""AdaptCLIP-Repro GPU notebook 3 (Kaggle, T4 x2): finish what session 2 (adaptclip-repro-gpu2) left.

What is left is read from session 2's STATUS.json and outputs (notebook.plan_session), never assumed:
 - G2 gate only if the code bundle's commit differs from the one whose gate passed;
 - A2 VisA->MVTec only if session 2 did not finish it;
 - B2 training continues from the latest complete epoch found in session 2's output (copied into this output);
 - B3 for every retrained checkpoint at epoch 15 that has not been evaluated yet;
 - a GPU with nothing left runs the determinism check (rules: once per phase): zero-shot MVTec->VisA again, which
   must be byte-identical to run gpu1-v2's (adaptclip-repro-gpu1 output; same code path for zero-shot).
Verdict always in /kaggle/working/STATUS.json; the script exits normally so Kaggle keeps the logs.
"""

import json
import shutil
import sys
import traceback
from pathlib import Path

OUT, TMP = Path("/kaggle/working"), Path("/tmp/r")
PREVIOUS_SESSION = "adaptclip-repro-gpu2"
DETERMINISM_REFERENCE = "adaptclip-repro-gpu1"  # run gpu1-v2: A2/mvtec2visa/0shot_seed10
DEADLINE_S = 11.5 * 3600
FIRST_EPOCH_ESTIMATE_S = {"mvtec": 1725 * 1.3 + 120, "visa": 2162 * 1.3 + 120}  # replaced by measured times below

OUT.mkdir(exist_ok=True)
TMP.mkdir(parents=True, exist_ok=False)
found = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json") if "adaptclip-repro-code-bundle" in p.read_text()]
sys.path.insert(0, str(found[0] / "repo" / "src"))
from adaptclip_repro import notebook as nb, protocol, results  # noqa: E402

status = nb.Status(OUT)
try:
    status.phase("inputs")
    B, D, files = nb.inputs(status, TMP)
    previous, previous_root = nb.find_previous_status(Path("/kaggle/input"), PREVIOUS_SESSION)
    plan = nb.plan_session(previous, previous_root, status.data["repo_commit"])
    status.data["plan"] = plan
    for ds, record in previous.get("B2", {}).items():  # measured epoch times are better than the G3 estimate
        if record.get("epoch_seconds"):
            FIRST_EPOCH_ESTIMATE_S[ds] = max(record["epoch_seconds"])
    status.phase("environment")
    py, env, up, up_no0001 = nb.environment(status, B, TMP, OUT)
    status.phase("data")
    data_root, gate_root = nb.datasets(py, env, files, TMP, OUT)
    nb.run([py, "-c", f"from pathlib import Path; from adaptclip_repro.runner import install_clip_weights; "
            f"print(install_clip_weights(Path('{files['clip']}')))"], OUT / "logs" / "clip_install.log", env)
    engine = plan["engine"] or "single-pass"
    if plan["run_gate"]:
        status.phase("G2_gate")
        engine = nb.gate(status, py, env, B, up, up_no0001, gate_root, files["clip"], OUT)
    status.data["engine"] = engine

    status.phase("B2_resume_discovery")
    B2 = OUT / "B2"
    B2.mkdir(exist_ok=True)
    for ds in ("mvtec", "visa"):
        dirname = protocol.checkpoint_dirname(ds)
        prev = nb.find_previous_training(Path("/kaggle/input"), dirname, exclude=[found[0]])
        if prev is not None:
            shutil.copytree(prev, B2 / dirname)
            status.data.setdefault("resumed_from", {})[ds] = {"path": str(prev),
                                                              "epoch": nb.latest_complete_epoch(B2 / dirname)}

    status.phase("parallel")
    direction_of = {"mvtec": "mvtec2visa", "visa": "visa2mvtec"}

    def b3(gpu: str, ds: str) -> None:
        direction = direction_of[ds]
        if direction in plan["b3_done"]:
            return
        if status.elapsed() + 52 * 60 > DEADLINE_S:  # one evaluation (~37.5 min measured) + margin
            status.data["notes"].append(f"B3 {direction} skipped: not enough time left")
            return
        nb.evaluate(py, env, gpu, direction, B2 / protocol.checkpoint_dirname(ds) / "epoch_15.pth", data_root,
                    files["clip"], up, engine, OUT / "B3", OUT / "B3" / "logs")
        status.data.setdefault("B3_done", []).append(direction)
        status.save()

    def determinism(gpu: str) -> None:
        if status.elapsed() + 45 * 60 > DEADLINE_S or "determinism" in status.data:
            return
        status.data["determinism"] = "running"
        ref = [p for p in Path("/kaggle/input").rglob("0shot_seed10")
               if p.parent.name == "mvtec2visa" and p.parent.parent.name == "A2"
               and p.parent.parent.parent.name == DETERMINISM_REFERENCE]
        if len(ref) != 1:
            status.data["determinism"] = f"skipped: reference not found ({ref})"
            return
        nb.run([py, "-m", "adaptclip_repro.runner", "eval", "--direction", "mvtec2visa", "--data-root", str(data_root),
                "--checkpoint", str(nb.official_checkpoint(B, "mvtec2visa")), "--clip-weights", str(files["clip"]),
                "--upstream", str(up), "--out", str(OUT / "determinism"), "--engine", "single-pass", "--shots", "0",
                "--metrics", *nb.PAPER_METRICS], OUT / "determinism" / "logs" / "run.log", dict(env, CUDA_VISIBLE_DEVICES=gpu))
        problems = results.compare_runs(ref[0], OUT / "determinism" / "mvtec2visa" / "0shot_seed10", "visa", 0, 10)
        status.data["determinism"] = {"identical": not problems, "problems": problems}
        status.save()

    def gpu0(gpu: str) -> None:
        if nb.train(status, py, env, gpu, "mvtec", data_root, files["clip"], up, B2, DEADLINE_S,
                    FIRST_EPOCH_ESTIMATE_S["mvtec"]):
            b3(gpu, "mvtec")
        determinism(gpu)

    def gpu1(gpu: str) -> None:
        if plan["run_a2"]:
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
