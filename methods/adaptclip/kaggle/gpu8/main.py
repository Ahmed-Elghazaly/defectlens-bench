"""AdaptCLIP-Repro GPU notebook gpu8 (Kaggle, T4 x2): Br35H again, few-shot references from normal scans only.

Registry entry P5-medical-br35h-normal-refs. gpu7-v2 matched the paper at zero-shot but missed it by 8-13 points
I-AUROC at 1/2/4-shot: Br35H has no train split, so dataset.py drew references from the whole test split, tumour
scans included. Owner 2026-12-01: "Yes, rerun Br35H". meta.json now lists Br35H's 1,500 normal test scans as its
"train" split (meta.write_medical_meta normal_references), which is the filter the authors recommend for mixed pools
(issue #14); the official code is unchanged. Both checkpoints, as gpu7: AUTHORS' on GPU 0, OURS on GPU 1.
Steps:
 1. inputs: code bundle (authors' checkpoint), D1 data (CLIP weights only), our checkpoint (SHA-256 checked);
 2. environment: locked venv, patched upstream copies;
 3. data: AnomalyVFM-Repro's medical output checked file by file, Br35H meta.json written and checked (counts =
    Table 7, reference pool = the normal test scans, image modes), gate subset;
 4. G2 gate (single-pass identical to test.py, patch 0001 changes nothing);
 5. full evaluation, image metrics, 0/1/2/4-shot, official seeds. Zero-shot uses no references, so it must equal
    gpu7-v2 exactly (this phase's determinism check).
"""

import json
import sys
import traceback
from pathlib import Path

OUT, TMP = Path("/kaggle/working"), Path("/tmp/r")
AUTHORS_MVTEC_SHA256 = "90b95703879af490b6ce841e141625516db63d23fdaef4cf86731b3d7bb3b1bb"  # ledgers/DATA.csv
OURS_MVTEC_SHA256 = "2ba2f60eda87a36ddf5ad674fd62f150b1f9a5f5f92bfa7f14b5cd6e8b7db9bc"  # ledgers/DATA.csv
PLAN = {"0": ("authors", ["mvtec2br35h"]), "1": ("ours", ["mvtec2br35h"])}  # GPU -> (checkpoint, directions)
GATE = {"0": ("authors", ["mvtec2br35h"])}  # a gate output folder per direction can exist only once
NORMAL_REFERENCES = ("br35h",)
OUTPUT = "P5_normal_refs"  # apart from gpu7's P5/ folders: same direction names, different reference pool

OUT.mkdir(exist_ok=True)
TMP.mkdir(parents=True, exist_ok=False)
found = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json") if "adaptclip-repro-code-bundle" in p.read_text()]
sys.path.insert(0, str(found[0] / "repo" / "src"))
from adaptclip_repro import data, notebook as nb, protocol  # noqa: E402

status = nb.Status(OUT)
try:
    status.phase("inputs")
    B, D, files = nb.inputs(status, TMP)
    authors = nb.official_checkpoint(B, "mvtec2br35h")
    ours_dir = nb.find_previous_training(Path("/kaggle/input"), protocol.checkpoint_dirname("mvtec"), exclude=[found[0]])
    ours = ours_dir / f"epoch_{protocol.EPOCHS}.pth" if ours_dir else None
    for name, path, sha in (("authors", authors, AUTHORS_MVTEC_SHA256), ("ours", ours, OURS_MVTEC_SHA256)):
        if path is None or not path.is_file() or data.sha256_of(path) != sha:
            raise RuntimeError(f"{name} MVTec-trained checkpoint (SHA-256 {sha}) not found: {path}")
    ckpt = {"authors": authors, "ours": ours}
    status.data["checkpoints"] = {k: {"path": str(v), "sha256": s} for (k, v), s in
                                  zip(ckpt.items(), (AUTHORS_MVTEC_SHA256, OURS_MVTEC_SHA256))}

    status.phase("environment")
    py, env, up, up_no0001 = nb.environment(status, B, TMP, OUT)
    status.phase("data")
    data_root, gate_root, counts = nb.medical_datasets(up, TMP, OUT, datasets=NORMAL_REFERENCES,
                                                       normal_references=NORMAL_REFERENCES)
    status.data["counts"] = counts
    status.save()
    nb.run([py, "-c", f"from pathlib import Path; from adaptclip_repro.runner import install_clip_weights; "
            f"print(install_clip_weights(Path('{files['clip']}')))"], OUT / "logs" / "clip_install.log", env)

    status.phase("G2_gate")
    engine = nb.gate(status, py, env, B, up, up_no0001, gate_root, files["clip"], OUT,
                     jobs={gpu: [(d, ckpt[who]) for d in dirs] for gpu, (who, dirs) in GATE.items()})
    status.data["engine"] = engine
    status.save()

    status.phase("evaluation")
    def worker(who: str, directions: list[str]):
        def job(gpu: str) -> None:
            for direction in directions:
                nb.evaluate(py, env, gpu, direction, ckpt[who], data_root, files["clip"], up, engine,
                            OUT / OUTPUT / who, OUT / OUTPUT / who / "logs")
                status.data.setdefault("done", []).append(f"{who}/{direction}")
                status.save()
        return job

    errors = nb.parallel({gpu: worker(who, dirs) for gpu, (who, dirs) in PLAN.items()})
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
