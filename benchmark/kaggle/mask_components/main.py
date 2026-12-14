"""Why AUPRO moves with resolution on some sets: connected components of the ground-truth masks at native resolution
and at the benchmark's 256 px (Kaggle CPU, internet on for the locked environment).

Why: AdaptCLIP's own 518 px AUPRO@30 on Kvasir / TN3K is about 17 points below its 256 px value on the canonical
masks (P-AUROC unchanged), and MRAD's own recorded values differ the same way. AUPRO averages the overlap over every
connected defect region, so masks with many tiny regions at native resolution (e.g. compression specks in JPEG
masks) score lower there; the 256 px masks (benchmark/kaggle/canonical_masks: bilinear, antialiased, > 0.5) may lose
them. This run measures it instead of assuming it.
What: the shared setup (kaggle_common.setup), then, with the official loaders exactly as the mask store was made
(identity mask transform, mask > 0.5), for every anomalous test image of the listed sets: the number of 8-connected
regions and their sizes at native resolution and after the store's 256 px resize; per dataset the mean regions per
image, the share of images with more than one region, and the share of native regions smaller than 0.01 % of the image.
Outputs (/kaggle/working/mask_components/): components.csv (one row per anomalous image), summary.json, logs/.
"""

import json
import sys
import time
import traceback
from pathlib import Path

T0 = time.time()
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/mask_components")
SETS = ["kvasir", "thyro", "isic", "cvc_clinicdb", "cvc_colondb", "endo", "mvtec_ad", "visa", "btad"]
CHILD = r'''
"""venv, cwd = RUN: per anomalous image, 8-connected regions at native size and at 256 px (the store's resize)."""
import csv, json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, torchvision.transforms as T
from scipy import ndimage
tree, out, names = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(",")
sys.path.insert(0, str(tree))
from datasets.dataset import DATASET_RESOURCES
props = {p.name: p for p in DATASET_RESOURCES}
S, STRUCT = 256, np.ones((3, 3), dtype=int)
rows = []
for name in names:
    p = props[name]
    for cls in p.class_names:
        ds = p.init_class(p.path, cls, transform=T.Compose([T.ToTensor()]), mask_transform=T.Compose([]))
        for i in range(len(ds)):
            s = ds[i]
            if not int(s["is_anom"]):
                continue
            m = torch.as_tensor(s["mask"]).float()
            m = m[0] if m.ndim == 3 else m
            h, w = m.shape
            native = (m > 0.5).numpy()
            r = F.interpolate((m > 0.5).float()[None, None], size=(S, S), mode="bilinear", align_corners=False,
                              antialias=(h > S or w > S))[0, 0] > 0.5
            lab_n, n_n = ndimage.label(native, structure=STRUCT)
            lab_r, n_r = ndimage.label(r.numpy(), structure=STRUCT)
            sizes = np.bincount(lab_n.ravel())[1:] if n_n else np.array([], int)
            rows.append({"dataset": name, "class": cls, "path": str(s["path"]), "h": h, "w": w,
                         "regions_native": n_n, "regions_256": n_r,
                         "tiny_native": int((sizes < 1e-4 * h * w).sum()), "largest_share_native":
                         round(float(sizes.max() / sizes.sum()), 6) if n_n else 0.0})
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
'''


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    code = [p.parent for p in INPUT.rglob("MANIFEST.json") if (p.parent / "defectlens_bench").is_dir()]
    if len(code) != 1:
        raise RuntimeError(f"expected one eval-code bundle, found {code}")
    sys.path.insert(0, str(code[0] / "benchmark_data"))
    import kaggle_common as kc

    vfm = [p.parent for p in INPUT.rglob("MANIFEST.json") if "anomalyvfm-repro-code-bundle" in p.read_text()]
    sys.path.insert(0, str(vfm[0] / "repo" / "src"))
    from anomalyvfm_repro import notebook as _nb

    status = _nb.Status(OUT)
    prep = kc.setup(status, extract_d1=False)
    child = Path("/tmp/mask_components.py")
    child.write_text(CHILD)
    kc.notebook.run([prep["py"], "-W", "ignore", child, prep["tree"], OUT / "components.csv", ",".join(SETS)],
                    OUT / "logs_components.log", prep["env"], cwd=kc.RUN)
    import csv

    with open(OUT / "components.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    summary = {}
    for name in SETS:
        rs = [r for r in rows if r["dataset"] == name]
        n = len(rs)
        nat = sum(int(r["regions_native"]) for r in rs)
        r256 = sum(int(r["regions_256"]) for r in rs)
        summary[name] = {"anomalous_images": n,
                         "mean_regions_native": round(nat / n, 3), "mean_regions_256": round(r256 / n, 3),
                         "images_with_several_regions_native":
                             round(sum(int(r["regions_native"]) > 1 for r in rs) / n, 4),
                         "images_with_several_regions_256": round(sum(int(r["regions_256"]) > 1 for r in rs) / n, 4),
                         "share_native_regions_tiny": round(sum(int(r["tiny_native"]) for r in rs) / max(nat, 1), 4)}
    (OUT / "summary.json").write_text(json.dumps({"summary": summary, "minutes": round((time.time() - T0) / 60, 1)},
                                                 indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "ERROR.txt").write_text(traceback.format_exc())
        raise
