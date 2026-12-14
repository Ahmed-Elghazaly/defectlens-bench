"""AnomalyVFM on Liver CT: the authors' released RADIO checkpoint and our code-config retrain (seed 12), run with the
official test.py exactly as the phase-7 run calls it (methods/anomalyvfm/kaggle/p7_eval/main.py; Kaggle, 2 x T4).

Why: Liver CT has masks and a training pool in the protocol from evaluator 1.3.0 (DECISIONS 2026-12-14), and every
method is scored on it. AnomalyVFM's official code has no Liver CT loader, so one is added in its own loaders' style.
Steps:
 1. the shared setup (kaggle_common.setup: AnomalyVFM-Repro's code bundle, locked venv, patched official tree, every
    input checked, the data check) and Liver CT (kaggle_common.add_liver: every file against the recorded manifest);
 2. the two models, checked as the phase-7 run checks them (released RADIO: WEIGHTS_MANIFEST.json; our retrain: the
    hash GPU session 3 recorded);
 3. LIVER_LOADER written into the patched tree (datasets/liver_ct.py; registered in datasets/dataset.py as
    "liver_ct" at ./data/Liver_AD/hist_DIY, after the TN3K entry); its file list must equal the canonical test set;
 4. test.py per model on its own T4 with the phase-7 flags (configs.eval_flags("code"); --maps-dir: 256 px float16
    maps written by the repo's MapWriter);
 5. the maps scored by the shared evaluator (score.score_file) against the canonical masks and test set.
Outputs (/kaggle/working/anomalyvfm_liver/): per_class.csv, summary.csv, RUN.json, maps/, logs/.
"""

import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

T0 = time.time()
WORK = Path("/kaggle/working")
OUT = WORK / "anomalyvfm_liver"
LOGS = OUT / "logs"
EVAL_TIMEOUT = 2.0 * 3600
MODELS_RUN = {"0": "released", "1": "code"}
VARIANTS = {"released": ("released-radio", "authors' released RADIO checkpoint"),  # = rescore_p7's names
            "code": ("retrain-code-seed12", "our RADIO retrain with the released code's defaults, seed 12")}
LIVER_LOADER = '''import glob

import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset


class LiverCTTestDataset(Dataset):
    """BMAD Liver CT (Liver_AD/hist_DIY): test/good/img (normal) and test/ungood/img (tumour); masks in label/ with
    the same file name. Written in the style of the official loaders (tn3k.py): mask -> ToTensor -> mask_transform
    -> > 0.5; the label comes from the folder."""

    def __init__(self, path, category, transform=T.Compose([T.ToTensor()]), mask_transform=T.Compose([T.ToTensor()])):
        super().__init__()
        self.files = (sorted(glob.glob(f"{path}/test/good/img/*.png"))
                      + sorted(glob.glob(f"{path}/test/ungood/img/*.png")))
        self.transform = transform
        self.mask_transform = mask_transform
        self.path = path

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        file = self.files[index]
        img = self.transform(Image.open(file).convert("RGB"))
        mask = T.ToTensor()(Image.open(file.replace("/img/", "/label/")).convert("L"))
        mask = torch.where(self.mask_transform(mask) > 0.5, 1, 0)
        return {"image": img, "mask": mask, "is_anom": int("/ungood/" in file), "path": file.replace(self.path, "")}
'''
IMPORT_ANCHOR = "from datasets.cvc_colondb import CVC_ColonDBTestDataset\n"
ENTRY_ANCHOR = 'DatasetProperties( "thyro", f"{DATASET_ROOT}/thyro", ThyroTestDataset, ["tn3k"], ),\n'
ENTRY = '    DatasetProperties( "liver_ct", f"{DATASET_ROOT}/Liver_AD/hist_DIY", LiverCTTestDataset, ["liver_ct"], ),\n'


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def register_liver(tree: Path) -> None:
    """Write the Liver CT loader into the patched tree and register it (each anchor must occur exactly once)."""
    (tree / "datasets" / "liver_ct.py").write_text(LIVER_LOADER)
    reg = tree / "datasets" / "dataset.py"
    text = reg.read_text()
    for anchor in (IMPORT_ANCHOR, ENTRY_ANCHOR):
        if text.count(anchor) != 1:
            raise RuntimeError(f"datasets/dataset.py: anchor found {text.count(anchor)} times: {anchor!r}")
    text = text.replace(IMPORT_ANCHOR, IMPORT_ANCHOR + "from datasets.liver_ct import LiverCTTestDataset\n")
    text = text.replace(ENTRY_ANCHOR, ENTRY_ANCHOR + ENTRY)
    reg.write_text(text)


def session2_output(committed: Path, exclude: Path) -> Path:
    """GPU session 2's output folder: the one input STATUS.json byte-identical to the committed copy (as phase 7)."""
    want = committed.read_bytes()
    hits = [p.parent for p in Path("/kaggle/input").rglob("STATUS.json")
            if not p.is_relative_to(exclude) and p.read_bytes() == want]
    if len(hits) != 1:
        raise RuntimeError(f"expected one input STATUS.json equal to {committed}, found {hits}")
    return hits[0]


def main() -> None:
    for d in (OUT, LOGS):
        d.mkdir(parents=True, exist_ok=True)
    code = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json") if (p.parent / "defectlens_bench").is_dir()]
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
    from defectlens_bench.eval.score import ROW_FIELDS, SUMMARY_FIELDS, MaskStore, aggregate, load_testsets, write_csv

    masks = kc.single([p.parent for p in Path("/kaggle/input").rglob("MASKS_MANIFEST.json")], "canonical-mask store")
    status.data["eval_code_commit"] = man["commit"]
    prep = kc.setup(status, extract_d1=False)
    kc.add_liver(prep, data)
    nb, assets = kc.notebook, kc.assets
    from anomalyvfm_repro import configs

    # 2. models, checked as phase 7 checks them
    status.phase("models")
    B, tree, py = Path(prep["bundle"]), Path(prep["tree"]), prep["py"]
    vfm_code = kc.bundle_dir(lambda p: "anomalyvfm-repro-code-bundle" in p.read_text())
    rec = B / "repo" / "outputs"
    W = nb.find_output("anomalyvfm-repro-weights", "WEIGHTS_MANIFEST.json", exclude=(vfm_code,))
    kc.same_manifest(W / "WEIGHTS_MANIFEST.json", rec / "D1-weights" / "v2" / "weights" / "WEIGHTS_MANIFEST.json")
    wm = json.loads((W / "WEIGHTS_MANIFEST.json").read_text())["files"]
    for key in ("drive_radio", "radio_base"):
        if assets.sha256_file(W / assets.BY_KEY[key].dest) != wm[key]["sha256"]:
            raise RuntimeError(f"{key} does not match WEIGHTS_MANIFEST.json")
    G = session2_output(rec / "B-gpu2" / "v1" / "STATUS.json", vfm_code)
    hashed = json.loads((rec / "B-gpu3" / "v1" / "STATUS.json").read_text())["inputs"]["models"]
    models = {"released": W / assets.BY_KEY["drive_radio"].dest, "code": G / "B2" / "code" / "model.pkl"}
    if assets.sha256_file(models["code"]) != hashed["code"]["sha256"]:
        raise RuntimeError("code model.pkl differs from the hash GPU session 3 recorded")
    status.data["models"] = {k: str(v) for k, v in models.items()}
    th = Path("/tmp/vfm_liver/torch_home/hub/checkpoints")
    th.mkdir(parents=True, exist_ok=True)
    (th / "radio-v2.5-l_half.pth.tar").symlink_to(W / assets.BY_KEY["radio_base"].dest)
    renv = dict(prep["env"], TORCH_HOME=str(th.parents[1]), ANOMALYVFM_RADIO_DIR=str(B / "upstream" / "RADIO"))

    # 3. the Liver CT loader, and its list against the canonical test set
    status.phase("loader")
    register_liver(tree)
    kc.link(kc.RUN, "Liver_AD", Path(prep["roots"]["liver_ct"]).parent)
    child = Path("/tmp/vfm_liver/list.py")
    child.write_text(kc.LIST_CHILD)
    nb.run([py, "-W", "ignore", child, tree, OUT / "liver_list.json", "liver_ct"], LOGS / "liver_list.log", renv,
           cwd=kc.RUN)
    listed = json.loads((OUT / "liver_list.json").read_text())["liver_ct"]["liver_ct"]
    canon = load_testsets(data / "testsets")[("liver_ct", "liver_ct")]
    if sorted(norm_id(i, "liver_ct") for i, _ in listed) != sorted(canon):
        raise RuntimeError("the Liver CT loader's images are not the canonical test set")
    status.record("liver_loader", {"images": len(listed)})

    # 4. test.py, one model per T4
    status.phase("evaluate")
    flags = configs.eval_flags("code")

    def job(gpu: str) -> None:
        name = MODELS_RUN[gpu]
        out = OUT / name
        out.mkdir(parents=True, exist_ok=True)
        nb.run([py, "-W", "ignore", tree / "test.py", *flags, "-p", models[name], "-d", "liver_ct", "--image-scores",
                out / "image_scores.csv", "--timing-json", out / "timing.json", "-o", out, "--full-metrics",
                out / "fullmetrics.csv", "--maps-dir", OUT / "maps" / name], LOGS / f"{name}.log",
               dict(renv, CUDA_VISIBLE_DEVICES=gpu), cwd=kc.RUN, timeout=EVAL_TIMEOUT)

    errors = nb.parallel({gpu: job for gpu in MODELS_RUN})
    if errors:
        raise RuntimeError(f"evaluation failed: {errors}")

    # 5. shared evaluator
    status.phase("score")
    store, testsets = MaskStore(masks), load_testsets(data / "testsets")
    rows = []
    for name in MODELS_RUN.values():
        mans = sorted((OUT / "maps" / name).rglob("MAPS_MANIFEST.json"))
        if len(mans) != 1:
            raise RuntimeError(f"{name}: expected one MAPS_MANIFEST.json, found {mans}")
        mm = json.loads(mans[0].read_text())
        for cls, entry in sorted(mm["classes"].items()):
            f = mans[0].parent / entry["file"]
            if sha256(f) != entry["sha256"]:
                raise RuntimeError(f"{f} differs from its MAPS_MANIFEST.json")
            variant, note = VARIANTS[name]
            row = kc_score(f, variant, note, cls, testsets, store)
            row["file"] = str(f.relative_to(OUT))
            rows.append(row)
    write_csv(OUT / "per_class.csv", rows, ROW_FIELDS)
    write_csv(OUT / "summary.csv", aggregate(rows), SUMMARY_FIELDS)
    (OUT / "RUN.json").write_text(json.dumps({
        "eval_code_commit": man["commit"], "rows": len(rows),
        "non_canonical_rows": sum(r["testset"] != "canonical" for r in rows),
        "mask_sources": sorted({r["mask_source"] for r in rows}), "models": status.data["models"],
        "wall_min": round((time.time() - T0) / 60, 1)}, indent=1))
    status.data["ok"] = True  # Status starts False; set only when every step finished
    status.phase("done")
    status.save()


def kc_score(f: Path, variant: str, note: str, cls: str, testsets: dict, store) -> dict:
    from defectlens_bench.eval.score import score_file

    note += "; Liver CT loader added in the official style (benchmark/kaggle/gap/anomalyvfm_liver)"
    return score_file(f, source="anomalyvfm", variant=variant, dataset="liver_ct", cls=cls, shots=0, seed="0",
                      note=note, testsets=testsets, masks=store)


if __name__ == "__main__":
    src = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json")
           if "anomalyvfm-repro-code-bundle" in p.read_text()]
    if len(src) != 1:
        raise RuntimeError(f"expected one AnomalyVFM code bundle, found {src}")
    sys.path.insert(0, str(src[0] / "repo" / "src"))
    from anomalyvfm_repro import notebook as _nb

    status = _nb.Status(OUT)
    try:
        main()
    except Exception:
        status.data["error"] = traceback.format_exc()
        status.save()
        raise
