"""Liver CT (BMAD) for the benchmark: data check, canonical masks and the training list (Kaggle CPU, no internet).

Why: Liver CT was scored image-only by MRAD alone, but the copy MRAD used (Kaggle duongkaiba/bmad-aaclip, folder
Liver_AD/hist_DIY; BMAD, CC BY-NC-SA) has a mask for every test image and 1,542 normal training images
(ledgers/DATASETS.csv). This run checks that copy and makes what the benchmark needs to score Liver CT like the other
pixel-level sets (DECISIONS 2026-12-14).
Steps (each recorded in REPORT.json; any surprise stops the run):
  1 the eval-code bundle against its MANIFEST.json (protocol, compact format, canonical test sets);
  2 every file under Liver_AD/hist_DIY listed with its size and SHA-256 (LIVER_MANIFEST.json: the copy's identity);
  3 the test images (test/{good,ungood}/img) against the canonical test set (benchmark/testsets/liver_ct.csv, from
    MRAD's files): same file names, good = 0 and ungood = 1, names unique across the two folders;
  4 masks: every test image has test/<folder>/label/<same name>; normal images' masks are empty and defective images'
    are not (exceptions are counted, not hidden); mask values, modes and sizes are reported;
  5 canonical masks exactly as benchmark/kaggle/canonical_masks/main.py makes them: mask / 255 > 0.5 (the official
    loaders' ToTensor + threshold), resized once to 256 x 256 (bilinear, align_corners=False, antialiased when
    shrinking, float32) and kept where > 0.5 -> canonical_masks/liver_ct/liver_ct.npz (ids = paths below
    hist_DIY, labels, masks packed along the last axis) and its MASKS_MANIFEST.json entry (same fields);
  6 the training list: the file names of train/good, sorted (train_good.txt), from which the standard draws are made
    with AdaptCLIP's own sampler (benchmark/make_draws.py).
Outputs (/kaggle/working/liver_prep/): REPORT.json, LIVER_MANIFEST.json, canonical_masks/, train_good.txt.
"""

import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

T0 = time.time()
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/liver_prep")
S = 256
report: dict = {"ok": False, "steps": []}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def step(name: str, **info) -> None:
    report["steps"].append({"step": name, "minutes": round((time.time() - T0) / 60, 1), **info})
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=1))
    print(name, json.dumps(info)[:400], flush=True)


def single(hits: list, what: str):
    if len(hits) != 1:
        raise RuntimeError(f"expected one {what}, found {hits}")
    return hits[0]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image

    code = single([p.parent for p in INPUT.rglob("MANIFEST.json") if (p.parent / "defectlens_bench").is_dir()],
                  "eval-code bundle")
    man = json.loads((code / "MANIFEST.json").read_text())
    bad = [f for f, h in man["files"].items() if sha256(code / f) != h]
    if bad:
        raise RuntimeError(f"eval-code bundle differs from its manifest: {bad}")
    sys.path.insert(0, str(code))
    from defectlens_bench.eval.protocol import norm_id
    from defectlens_bench.eval.score import load_testsets

    step("1 bundle", commit=man["commit"])

    root = single([p for p in INPUT.rglob("hist_DIY") if p.parent.name == "Liver_AD" and p.is_dir()],
                  "Liver_AD/hist_DIY")
    files = sorted(p for p in root.rglob("*") if p.is_file())
    listing = {p.relative_to(root).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files}
    (OUT / "LIVER_MANIFEST.json").write_text(json.dumps({"root": str(root), "files": listing}, indent=1))
    folders: dict[str, int] = {}
    for rel in listing:
        folders[rel.rsplit("/", 1)[0]] = folders.get(rel.rsplit("/", 1)[0], 0) + 1
    step("2 listing", root=str(root), files=len(listing), folders=folders)

    canon = load_testsets(code / "benchmark_data" / "testsets")[("liver_ct", "liver_ct")]
    test = {lab: sorted(p for p in (root / "test" / folder / "img").iterdir() if p.is_file())
            for folder, lab in (("good", 0), ("ungood", 1))}
    mine = {}
    for lab, paths in test.items():
        for p in paths:
            key = norm_id(p.relative_to(root).as_posix(), "liver_ct")
            if key in mine:
                raise RuntimeError(f"test file name {key} appears twice")
            mine[key] = lab
    if mine != canon:
        common = set(mine) & set(canon)
        raise RuntimeError(f"test set differs from the canonical one: {len(common)} of {len(canon)} present, "
                           f"{len(mine) - len(common)} extra, {sum(mine[i] != canon[i] for i in common)} labels differ")
    step("3 test set", images=len(mine), normal=sum(v == 0 for v in mine.values()),
         anomalous=sum(v == 1 for v in mine.values()))

    ids, labels, masks = [], [], []
    native: dict[str, int] = {}
    modes: dict[str, int] = {}
    values: set[int] = set()
    px_native = px_256 = vanished = normal_nonempty = anomalous_empty = 0
    for lab, paths in test.items():
        for p in paths:
            mp = p.parent.parent / "label" / p.name
            if not mp.is_file():
                raise RuntimeError(f"no mask for {p.relative_to(root)}")
            with Image.open(p) as im:
                w, h = im.size
            with Image.open(mp) as mk:
                modes[mk.mode] = modes.get(mk.mode, 0) + 1
                if mk.size != (w, h):
                    raise RuntimeError(f"{mp.relative_to(root)}: mask {mk.size} vs image {(w, h)}")
                arr = np.asarray(mk.convert("L"))
            values.update(np.unique(arr).tolist())
            m = torch.as_tensor(arr.astype(np.float32) / 255.0) > 0.5
            r = F.interpolate(m.float()[None, None], size=(S, S), mode="bilinear", align_corners=False,
                              antialias=(h > S or w > S))[0, 0] > 0.5
            ids.append(p.relative_to(root).as_posix())
            labels.append(lab)
            masks.append(r.numpy())
            native[f"{h}x{w}"] = native.get(f"{h}x{w}", 0) + 1
            px_native += int(m.sum())
            px_256 += int(r.sum())
            vanished += int(lab == 1 and bool(m.any()) and not bool(r.any()))
            normal_nonempty += int(lab == 0 and bool(m.any()))
            anomalous_empty += int(lab == 1 and not bool(m.any()))
    step("4 masks", modes=modes, values=sorted(values)[:20], n_values=len(values), native_sizes=native,
         normal_with_mask_pixels=normal_nonempty, anomalous_without_mask_pixels=anomalous_empty)

    f = OUT / "canonical_masks" / "liver_ct" / "liver_ct.npz"
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, ids=np.array(ids, dtype=str), labels=np.array(labels, dtype=np.uint8),
             masks=np.packbits(np.stack(masks), axis=-1))
    entry = {"file": str(f.relative_to(OUT / "canonical_masks")), "sha256": sha256(f), "images": len(ids),
             "anomalous": int(sum(labels)), "native_sizes": native, "defect_px_native": px_native,
             "defect_px_256": px_256, "anomalous_with_no_defect_px_at_256": vanished}
    (OUT / "canonical_masks" / "MASKS_MANIFEST.json").write_text(json.dumps({"liver_ct/liver_ct": entry}, indent=1,
                                                                            sort_keys=True))
    step("5 canonical masks", **{k: v for k, v in entry.items() if k != "native_sizes"})

    train = sorted(p.name for p in (root / "train" / "good").iterdir() if p.is_file())
    (OUT / "train_good.txt").write_text("\n".join(train) + "\n")
    step("6 training list", images=len(train), first=train[:3])
    report["ok"] = True
    step("done")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        report["error"] = traceback.format_exc()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "REPORT.json").write_text(json.dumps(report, indent=1))
        raise
