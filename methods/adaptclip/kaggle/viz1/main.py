"""AdaptCLIP-Repro GPU notebook viz1 (Kaggle, T4 x2): example anomaly-map pictures for the guide and the slides.

Registry entry viz1-examples. Pictures only (no number is reported: the subsets are tiny). For each direction, on a
few test images per class (first 1 normal + first 2 defective, in meta.json order: not hand-picked), the authors'
checkpoint and our retrained checkpoint (Step B, seed 10) are evaluated with the same single-pass engine as the
measured runs, 0-shot and 1-shot (seed 10), and drawn side by side (visualize.compose).
GPU 0: MVTec-trained checkpoints on VisA images; GPU 1: VisA-trained checkpoints on MVTec AD images.
"""

import json
import sys
import traceback
from pathlib import Path

OUT, TMP = Path("/kaggle/working"), Path("/tmp/r")
CLASSES = {"visa": ["candle", "capsules", "pcb1", "fryum"], "mvtec": ["bottle", "hazelnut", "metal_nut", "screw"]}
DIRECTION_OF = {"visa": "mvtec2visa", "mvtec": "visa2mvtec"}  # test dataset -> direction
GPU_OF = {"visa": "0", "mvtec": "1"}

OUT.mkdir(exist_ok=True)
TMP.mkdir(parents=True, exist_ok=False)
found = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json") if "adaptclip-repro-code-bundle" in p.read_text()]
sys.path.insert(0, str(found[0] / "repo" / "src"))
from adaptclip_repro import notebook as nb, protocol  # noqa: E402
from adaptclip_repro.subset import make_subset_root  # noqa: E402

status = nb.Status(OUT)
try:
    status.phase("inputs")
    B, D, files = nb.inputs(status, TMP)
    status.phase("environment")
    py, env, up, _ = nb.environment(status, B, TMP, OUT)
    status.phase("data")
    data_root, _ = nb.datasets(py, env, files, TMP, OUT)
    nb.run([py, "-c", f"from pathlib import Path; from adaptclip_repro.runner import install_clip_weights; "
            f"print(install_clip_weights(Path('{files['clip']}')))"], OUT / "logs" / "clip_install.log", env)

    status.phase("checkpoints")
    checkpoints = {}
    for test in ("visa", "mvtec"):
        train = protocol.DIRECTIONS[DIRECTION_OF[test]].train
        ours = nb.find_previous_training(Path("/kaggle/input"), protocol.checkpoint_dirname(train), exclude=[found[0]])
        if ours is None or nb.latest_complete_epoch(ours) != protocol.EPOCHS:
            raise RuntimeError(f"our retrained {train} checkpoint (epoch 15) not found among the inputs: {ours}")
        checkpoints[test] = {"authors": nb.official_checkpoint(B, DIRECTION_OF[test]),
                             "ours": ours / f"epoch_{protocol.EPOCHS}.pth"}
    status.data["checkpoints"] = {t: {k: str(v) for k, v in c.items()} for t, c in checkpoints.items()}

    status.phase("pictures")

    def pictures(gpu: str, test: str) -> None:
        sub = TMP / "viz_subset" / test
        make_subset_root(data_root / test, sub, CLASSES[test], 1, 2)
        genv = dict(env, CUDA_VISIBLE_DEVICES=gpu)
        captures = []
        for name, ckpt in checkpoints[test].items():
            npz = OUT / "viz" / f"{DIRECTION_OF[test]}_{name}.npz"
            nb.run([py, "-m", "adaptclip_repro.visualize", "capture", "--upstream", str(up), "--dataset", test,
                    "--data-path", str(sub), "--checkpoint", str(ckpt), "--out", str(npz)],
                   OUT / "viz" / "logs" / f"{DIRECTION_OF[test]}_{name}.log", genv, cwd=up)
            captures += ["--capture", f"{name}={npz}"]
        nb.run([py, "-m", "adaptclip_repro.visualize", "compose", "--data-path", str(sub), *captures, "--out",
                str(OUT / "viz" / f"{DIRECTION_OF[test]}_grid.png")],
               OUT / "viz" / "logs" / f"{DIRECTION_OF[test]}_compose.log", env)
        status.data.setdefault("pictures", []).append(f"viz/{DIRECTION_OF[test]}_grid.png")
        status.save()

    errors = nb.parallel({GPU_OF[t]: (lambda gpu, t=t: pictures(gpu, t)) for t in GPU_OF})
    if errors:
        raise RuntimeError("picture jobs failed: " + json.dumps(errors, indent=1))
    status.phase("done")
    status.data["ok"] = True
except Exception as error:  # noqa: BLE001  (recorded in STATUS.json; Kaggle keeps the output)
    status.data["error"] = f"{type(error).__name__}: {error}"
    status.data["traceback"] = traceback.format_exc()
    print(status.data["traceback"], flush=True)
finally:
    status.save()
    print(json.dumps({k: status.data[k] for k in ("ok", "phase")}), flush=True)
