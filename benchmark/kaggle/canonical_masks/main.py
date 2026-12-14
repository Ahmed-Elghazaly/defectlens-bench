"""Canonical 256 x 256 ground-truth masks for the 14 benchmark datasets with pixel masks, made once from the original
masks (Kaggle CPU, internet on for the locked environment).

Why: every method's compact files carry masks resized its own way (AnomalyVFM from 96 x 96, AdaptCLIP from 518 x 518;
on BTAD 01 21,990 of 150,137 defect pixels differ), so pixel metrics were computed against different ground truth.
The benchmark scores every method against these masks instead (benchmark/README.md).
How: the data are prepared exactly as AnomalyVFM-Repro's phase-7 run (methods/anomalyvfm/kaggle/p7_eval/main.py
steps 1-3: code bundle, locked venv, patched official tree; every input checked against the manifests recorded in
the repo; archives extracted and linked where the official loaders look). Then the official loaders
(datasets/dataset.py) are called with the identity mask transform, so each sample's mask is the original-resolution
mask (> 0.5), and its label is the loader's own. Each mask is resized ONCE with the same operation the maps get
(bilinear, align_corners=False, antialiased when shrinking; float32) and kept where > 0.5.
Outputs (/kaggle/working/canonical_masks/): <dataset>/<class>.npz (ids = the loader's paths, labels, masks packed
along the last axis), MASKS_MANIFEST.json (SHA-256 per file; per class: images, anomalous, native sizes, defect
pixels before and after resizing, anomalous images whose defect vanishes at 256 px), STATUS.json.
"""

import json
import sys
import time
import traceback
from pathlib import Path

T0 = time.time()
WORK = Path("/kaggle/working")
LOGS = WORK / "logs"
TMP = Path("/tmp/vfm")
SETS = TMP / "sets7"
RUN = TMP / "run"
OUT = WORK / "canonical_masks"
PIXEL_SETS = ["mvtec_ad", "visa", "btad", "mpdd", "ksdd", "dtd", "isic", "cvc_clinicdb", "cvc_colondb", "kvasir",
              "endo", "thyro", "ksdd2", "dagm"]  # the loaders' names; HeadCT, BrainMRI, Br35H have no masks
CHECKED = [d for d in PIXEL_SETS if d not in ("mvtec_ad", "visa")]
ARCHIVES = {"btad": ("btad", "btad/btad.zip", "BTech_Dataset_transformed", "BTech_Dataset_transformed"),
            "mpdd": ("mpdd", "mpdd/mpdd.tar", "MPDD", "MPDD"),
            "ksdd": ("ksdd_download", "ksdd/KolektorSDD.zip", None, "KSDD"),
            "dtd": ("dtd", "dtd/DTD-Synthetic.zip", "DTD-Synthetic", "DTD-Synthetic")}
UNPACK = {"isic_test_data": "isbi/skin/test", "isic_test_gt": "isbi/skin", "polyp_testdataset": "pranet",
          "endotect_test": "endo", "tn3k": "tn3k"}
LINKS = {"isbi": ("sets", "isbi"), "polyp": ("sets", "polyp"),
         "EndoTect_2020_Segmentation_Test_Dataset": ("sets", "endo/EndoTect_2020_Segmentation_Test_Dataset"),
         "thyro": ("sets", "tn3k/Thyroid Dataset"), "KSDD2": ("sets", "ksdd2"),
         "DAGM_split/DAGM_KaggleUpload": ("dagm", "")}

manifests = list(Path("/kaggle/input").rglob("MANIFEST.json"))
SRC = next(p.parent for p in manifests if "anomalyvfm-repro-code-bundle" in p.read_text())
sys.path.insert(0, str(SRC / "repo" / "src"))
from anomalyvfm_repro import assets, medsets, notebook, visa  # noqa: E402

status = notebook.Status(WORK)

CHILD = r'''
"""Runs in the locked venv with cwd = RUN (the loaders read ./data/...)."""
import hashlib, json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, torchvision.transforms as T
tree, out, names = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(",")
sys.path.insert(0, str(tree))
from datasets.dataset import DATASET_RESOURCES
props = {p.name: p for p in DATASET_RESOURCES}
S = 256
manifest = {}
for name in names:
    p = props[name]
    for cls in p.class_names:
        ds = p.init_class(p.path, cls, transform=T.Compose([T.ToTensor()]), mask_transform=T.Compose([]))
        ids, labels, masks = [], [], []
        native = {}
        px_native = px_256 = vanished = 0
        for i in range(len(ds)):
            s = ds[i]
            h, w = (int(v) for v in s["image"].shape[-2:])
            m = torch.as_tensor(s["mask"]).float()
            m = m[0] if m.ndim == 3 else m
            if tuple(m.shape) != (h, w):
                if m.any():
                    raise RuntimeError(f"{name}/{cls}/{s['path']}: mask {tuple(m.shape)} vs image {(h, w)}")
                m = torch.zeros((h, w))
            r = F.interpolate((m > 0.5).float()[None, None], size=(S, S), mode="bilinear", align_corners=False,
                              antialias=(h > S or w > S))[0, 0] > 0.5
            lab = int(s["is_anom"])
            ids.append(str(s["path"]))
            labels.append(lab)
            masks.append(r.numpy())
            native[f"{h}x{w}"] = native.get(f"{h}x{w}", 0) + 1
            px_native += int((m > 0.5).sum())
            px_256 += int(r.sum())
            vanished += int(lab == 1 and bool((m > 0.5).any()) and not bool(r.any()))
        if len(set(ids)) != len(ids):
            raise RuntimeError(f"{name}/{cls}: duplicate paths")
        f = out / name / f"{cls.replace('/', '_').replace(' ', '_')}.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, ids=np.array(ids, dtype=str), labels=np.array(labels, dtype=np.uint8),
                 masks=np.packbits(np.stack(masks), axis=-1))
        manifest[f"{name}/{cls}"] = {"file": str(f.relative_to(out)),
                                     "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                                     "images": len(ids), "anomalous": int(sum(labels)), "native_sizes": native,
                                     "defect_px_native": px_native, "defect_px_256": px_256,
                                     "anomalous_with_no_defect_px_at_256": vanished}
        print(name, cls, len(ids), sum(labels), vanished, flush=True)
(out / "MASKS_MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
'''


def same_manifest(found: Path, committed: Path) -> None:
    if found.read_bytes() != committed.read_bytes():
        raise RuntimeError(f"{found} differs from the recorded {committed}: not the expected notebook version")


def dagm_root(want_sha256: str) -> Path:
    found = sorted({p.parent for p in Path("/kaggle/input").rglob("Class1") if p.is_dir()
                    and (p.parent / "Class10").is_dir() and not p.is_relative_to(SRC)},
                   key=lambda p: (len(p.parts), str(p)))
    bad = {str(p): r for p in found if (r := medsets.dagm_list_record(p))["list_sha256"] != want_sha256}
    if not found or bad:
        raise RuntimeError(f"DAGM copies {found}; differing from DATA3_MANIFEST.json: {bad}")
    return found[0]


def link(run: Path, folder: str, target: Path) -> None:
    seen = f"./data//{folder}"
    words = [w for w in (*visa.UNSAFE_WORDS, "ok", "yes", "image") if w in seen]
    if words:
        raise RuntimeError(f"{seen} contains {words}: the loader would mislabel samples or miss masks")
    if not target.is_dir():
        raise RuntimeError(f"{target} not found")
    (run / "data" / folder).parent.mkdir(parents=True, exist_ok=True)
    (run / "data" / folder).symlink_to(target)


try:
    status.phase("environment")  # 1. code bundle, locked venv, patched official tree (as p7_eval step 1)
    TMP.mkdir(parents=True, exist_ok=False)
    B, code_manifest = notebook.materialize_bundle(TMP)
    status.data["repo_commit"], status.data["upstream"] = code_manifest["repo_commit"], code_manifest["upstream"]
    py, env = notebook.venv(B, TMP, LOGS)
    tree = notebook.patched_tree(py, env, B, TMP, LOGS)
    status.save()

    status.phase("inputs")  # 2. inputs re-verified against the copies recorded in the repo (as p7_eval step 2)
    rec = B / "repo" / "outputs"
    E = notebook.find_output("anomalyvfm-repro-evalsets", "EVALSETS_MANIFEST.json", exclude=(SRC,))
    same_manifest(E / "EVALSETS_MANIFEST.json", rec / "D3-evalsets" / "v1" / "EVALSETS_MANIFEST.json")
    for rel, sha in json.loads((E / "EVALSETS_MANIFEST.json").read_text())["files"].items():
        if assets.sha256_file(E / "sets" / rel) != sha:
            raise RuntimeError(f"evalsets file {rel} differs from EVALSETS_MANIFEST.json")
    D2 = notebook.find_output("adaptclip-repro-data2", "DATA2_MANIFEST.json", exclude=(SRC,))
    same_manifest(D2 / "DATA2_MANIFEST.json", rec / "P4-data" / "DATA2_MANIFEST.json")
    d2 = json.loads((D2 / "DATA2_MANIFEST.json").read_text())["files"]
    for ds, (entry, rel, _, _) in ARCHIVES.items():
        if assets.sha256_file(D2 / rel) != d2[entry]["sha256"]:
            raise RuntimeError(f"{ds}: {rel} differs from DATA2_MANIFEST.json")
    M = notebook.find_output("anomalyvfm-repro-medical", "MEDICAL_MANIFEST.json", exclude=(SRC,))
    same_manifest(M / "MEDICAL_MANIFEST.json", rec / "M-data" / "v1" / "medical" / "MEDICAL_MANIFEST.json")
    mm = json.loads((M / "MEDICAL_MANIFEST.json").read_text())
    bad = medsets.verify(M, mm)
    if bad:
        raise RuntimeError(f"M-data output differs from its manifest: {bad}")
    raw = [p for p in Path("/kaggle/input").rglob("DataSet.zip.raw") if not p.is_relative_to(SRC)]
    if len(raw) != 1:
        raise RuntimeError(f"expected one DataSet.zip.raw in the inputs, found {raw}")
    POLYP = raw[0]
    medsets.check_polyp_file(POLYP)
    D3 = notebook.find_output("adaptclip-repro-data3", "DATA3_MANIFEST.json", exclude=(SRC,))
    same_manifest(D3 / "DATA3_MANIFEST.json", rec / "P7-data" / "DATA3_MANIFEST.json")
    d3 = json.loads((D3 / "DATA3_MANIFEST.json").read_text())["files"]
    if assets.sha256_file(D3 / "ksdd2" / "KolektorSDD2.zip") != d3["ksdd2"]["sha256"]:
        raise RuntimeError("KolektorSDD2.zip differs from DATA3_MANIFEST.json")
    DAGM = dagm_root(d3["dagm"]["list_sha256"])
    status.data["inputs"] = {"evalsets": str(E), "data2": str(D2), "medical": str(M), "polyp": str(POLYP),
                             "data3": str(D3), "dagm": str(DAGM), "all_verified": True}
    status.save()

    status.phase("prepare")  # 3. extract, arrange, link, data check (as p7_eval step 3)
    (RUN / "data").mkdir(parents=True)
    for ds in ("mvtec", "visa"):
        (RUN / "data" / ds).symlink_to(E / "sets" / ds)
    for ds, (_, rel, inner, folder) in ARCHIVES.items():
        notebook.extract_archive(D2 / rel, SETS / ds)
        if inner is None:
            hits = [p.parent for p in (SETS / ds).rglob("kos01") if p.is_dir()]
            if len(hits) != 1:
                raise RuntimeError(f"{ds}: expected one folder holding kos01, found {hits}")
            root = hits[0]
        else:
            root = SETS / ds / inner
        link(RUN, folder, root)
    for key, folder in UNPACK.items():
        notebook.extract_archive(M / mm["archives"][key]["file"], SETS / folder)
    notebook.extract_archive(POLYP, SETS / "polyp")
    notebook.extract_archive(D3 / "ksdd2" / "KolektorSDD2.zip", SETS / "ksdd2_zip")
    hits = [p.parent for p in (SETS / "ksdd2_zip").rglob("test") if p.is_dir() and (p.parent / "train").is_dir()]
    if len(hits) != 1:
        raise RuntimeError(f"KSDD2: expected one folder holding train/ and test/, found {hits}")
    (SETS / "ksdd2").symlink_to(hits[0])
    for folder, (kind, rel) in LINKS.items():
        link(RUN, folder, {"sets": SETS, "copy": M, "dagm": DAGM}[kind] / rel)
    notebook.run([py, "-W", "ignore", "-m", "anomalyvfm_repro.setcheck", tree, WORK / "data_check.json", *CHECKED],
                 LOGS / "data_check.log", env, cwd=RUN)
    check = json.loads((WORK / "data_check.json").read_text())
    status.record("data_check", {ds: {k: check[ds][k] for k in ("ok", "normal", "anomalous", "problems")}
                                 for ds in CHECKED})
    failed = [ds for ds in CHECKED if not check[ds]["ok"]]
    if failed:
        raise RuntimeError(f"data check failed for {failed} (see data_check.json)")

    status.phase("masks")  # 4. the official loaders with the identity mask transform; one resize to 256 px
    child = TMP / "make_masks.py"
    child.write_text(CHILD)
    OUT.mkdir(parents=True, exist_ok=True)
    notebook.run([py, "-W", "ignore", child, tree, OUT, ",".join(PIXEL_SETS)], LOGS / "masks.log", env, cwd=RUN,
                 timeout=4 * 3600)
    man = json.loads((OUT / "MASKS_MANIFEST.json").read_text())
    status.record("masks", {"classes": len(man), "images": sum(v["images"] for v in man.values()),
                            "vanished": sum(v["anomalous_with_no_defect_px_at_256"] for v in man.values())})
    status.data["wall_min"] = round((time.time() - T0) / 60, 1)
    status.data["ok"] = True  # Status starts False; set only when every step finished
    status.phase("done")
    status.save()
except Exception:
    status.data["error"] = traceback.format_exc()
    status.save()
    raise
