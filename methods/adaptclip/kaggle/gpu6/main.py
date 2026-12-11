"""AdaptCLIP-Repro GPU notebook gpu6 (Kaggle, T4 x2): Phase 5, the AUTHORS' MVTec-trained weights on BTAD, MPDD, KSDD, DTD.

Registry entry P5-industrial-authors. Same as gpu5 (which ran our weights) except the checkpoint: the authors'
epoch-15 file from the code bundle (Hugging Face csgaobb/AdaptCLIP rev e9f5c06; SHA-256 checked), as the paper tests
every dataset other than MVTec AD with the MVTec-trained checkpoint. Owner 2026-11-30: "yes go ahead pls". Steps:
 1. inputs: code bundle (holds the checkpoint), D1 data (only the CLIP weights are used), data2 output (hashes checked);
 2. environment: locked venv, patched upstream copies;
 3. G2 gate on 4 normal + 4 defective test images of one class per dataset: our single-pass engine vs the official
    test.py, all 10 settings, must be byte-identical (otherwise the full runs use test.py), and patch 0001 must not
    move a number;
 4. full evaluation, paper's six metrics, 0/1/2/4-shot with the official seeds (GPU 0: DTD then KSDD; GPU 1: BTAD
    then MPDD, about the same number of pixels each), then the per-shot summaries.
"""

import json
import sys
import traceback
from pathlib import Path

OUT, TMP = Path("/kaggle/working"), Path("/tmp/r")
AUTHORS_MVTEC_SHA256 = "90b95703879af490b6ce841e141625516db63d23fdaef4cf86731b3d7bb3b1bb"  # ledgers/DATA.csv
PLAN = {"0": ["mvtec2dtd", "mvtec2ksdd"], "1": ["mvtec2btad", "mvtec2mpdd"]}

OUT.mkdir(exist_ok=True)
TMP.mkdir(parents=True, exist_ok=False)
found = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json") if "adaptclip-repro-code-bundle" in p.read_text()]
sys.path.insert(0, str(found[0] / "repo" / "src"))
from adaptclip_repro import data, notebook as nb  # noqa: E402

status = nb.Status(OUT)
try:
    status.phase("inputs")
    B, D, files = nb.inputs(status, TMP)
    ckpt = nb.official_checkpoint(B, "mvtec2btad")  # the MVTec-trained file serves every mvtec2<dataset> direction
    if not ckpt.is_file() or data.sha256_of(ckpt) != AUTHORS_MVTEC_SHA256:
        raise RuntimeError(f"the authors' MVTec-trained checkpoint (SHA-256 {AUTHORS_MVTEC_SHA256}) not found: {ckpt}")
    status.data["checkpoint"] = {"path": str(ckpt), "sha256": AUTHORS_MVTEC_SHA256}

    status.phase("environment")
    py, env, up, up_no0001 = nb.environment(status, B, TMP, OUT)
    status.phase("data")
    data_root, gate_root, counts = nb.extra_datasets(py, env, TMP, OUT)
    status.data["counts"] = counts
    nb.run([py, "-c", f"from pathlib import Path; from adaptclip_repro.runner import install_clip_weights; "
            f"print(install_clip_weights(Path('{files['clip']}')))"], OUT / "logs" / "clip_install.log", env)

    status.phase("G2_gate")
    engine = nb.gate(status, py, env, B, up, up_no0001, gate_root, files["clip"], OUT,
                     jobs={gpu: [(d, ckpt) for d in dirs] for gpu, dirs in PLAN.items()})
    status.data["engine"] = engine
    status.save()

    status.phase("evaluation")

    def worker(directions: list[str]):
        def job(gpu: str) -> None:
            for direction in directions:
                nb.evaluate(py, env, gpu, direction, ckpt, data_root, files["clip"], up, engine, OUT / "P5",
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
