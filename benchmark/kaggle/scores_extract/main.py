"""Extract the per-image scores (ids, scores, labels; no maps) of every scored class file that lives only in Kaggle
outputs, so the paired bootstrap (benchmark/bootstrap.py) can run on the Mac (Kaggle CPU, no internet).

Inputs: the outputs that hold class files with maps: anomalyvfm-repro-gpu8 (AnomalyVFM P7), adaptclip-repro-gpu9
(AdaptCLIP P7), defectlens-bench-adaptclip-maps (AdaptCLIP seeds 20 / 30), defectlens-bench-mrad (v2),
defectlens-bench-subspacead (v3).
What: every .npz below them that holds "scores", "ids" and "labels" is read for those three arrays only (np.load reads
members lazily: the maps are never loaded) and written to scores/<input-relative path>.npz; INDEX.csv lists each with
the SHA-256 of the ORIGINAL file, which equals the file_sha256 of its benchmark row, so rows and scores match exactly.
Outputs (/kaggle/working/scores_extract/): scores/, INDEX.csv.
"""

import csv
import hashlib
from pathlib import Path

import numpy as np

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/scores_extract")
SOURCES = ("anomalyvfm-repro-gpu8", "adaptclip-repro-gpu9", "defectlens-bench-adaptclip-maps", "defectlens-bench-mrad",
           "defectlens-bench-subspacead")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for src in SOURCES:
        roots = [p for p in INPUT.rglob(src) if p.is_dir()]
        if len(roots) != 1:
            raise RuntimeError(f"expected one input folder {src}, found {roots}")
        for f in sorted(roots[0].rglob("*.npz")):
            with np.load(f, allow_pickle=False) as z:
                if not {"scores", "ids", "labels"} <= set(z.files):
                    continue
                arrays = {k: z[k] for k in ("ids", "scores", "labels")}
            rel = f.relative_to(INPUT)
            dest = OUT / "scores" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            np.savez(dest, **arrays)
            rows.append({"source": src, "input_path": str(f), "sha256": sha256(f), "n": len(arrays["ids"]),
                         "scores_file": str(dest.relative_to(OUT))})
        print(src, sum(r["source"] == src for r in rows), "class files", flush=True)
    with open(OUT / "INDEX.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
