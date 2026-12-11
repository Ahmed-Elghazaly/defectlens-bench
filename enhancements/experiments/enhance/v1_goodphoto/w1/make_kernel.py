"""Write the Kaggle copies of W1's notebook (EXP-V1d-rawhead): kaggle/<flag>/ for each flag, and kaggle/smoke/.

Why: a Kaggle script notebook is one file, but W1 must run V1's own notebook file unchanged. This script copies w1.py,
fills in V1_SOURCE_B64 with V1's file (experiments/enhance/v1_goodphoto/train_eval/main.py) in base64, and sets FLAG and
MODE; nothing else changes. The notebook checks the decoded file's SHA-256 before using it, and a test checks that the
committed Kaggle copies are what this script writes, so each copy that ran on Kaggle is reproducible from the repo.
The smoke notebook runs the rawrel flag (it computes every feature rawhead does, and more).
Usage: python experiments/enhance/v1_goodphoto/w1/make_kernel.py [owner]
  With an owner other than nanonanite (owner decision 2026-12-09: a project member's account while nanonanite's GPU
  quota is used up), the copies go to kaggle/<owner>/<name> with that owner's notebook ids; the data sources stay
  nanonanite's, shared with that account.
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "w1.py"
V1_FILE = HERE.parent / "train_eval" / "main.py"
OUT = HERE / "kaggle"
OWNER = "nanonanite"  # the account that holds the data sources
SOURCE_LINE = "V1_SOURCE_B64 = None  # make_kernel.py writes V1's file here; None in the repository copy, which the tests import"
MODE_LINE = 'MODE = "full"  # "smoke": 2 training steps, the first class of each dataset, draw 42; "full": the run'
FLAG_LINE = 'FLAG = "rawhead"  # one of FLAGS; the Kaggle copies change only this line and MODE'
TRAIN_LINE = ('TRAIN = "joint"  # "joint": W1 (EXP-V1d-rawhead), V1 + head trained; "frozen_v1": W1b (EXP-V1e-w1b); '
              '"calib": EXP-V1f-cal')
NOTEBOOKS = {"rawhead": ("rawhead", "full", "joint"), "rawrel": ("rawrel", "full", "joint"),
             "smoke": ("rawrel", "smoke", "joint"), "w1b": ("rawhead", "full", "frozen_v1"),
             "w1b-smoke": ("rawhead", "smoke", "frozen_v1"), "cal": ("rawhead", "full", "calib"),
             "cal-smoke": ("rawhead", "smoke", "calib"), "sc": ("rawhead", "full", "scorers"),
             "sc-smoke": ("rawhead", "smoke", "scorers"), "zt": ("rawhead", "full", "zt"),
             "zt-smoke": ("rawhead", "smoke", "zt")}  # name: (flag, mode, train)
READS_V1 = ("frozen_v1", "calib", "scorers", "zt")  # modes that load V1 run v3's weights (W1b, EXP-V1f/g/j)
SOURCES = {
    "dataset_sources": ["nanonanite/anomalyvfm-repro-code"],
    "kernel_sources": [
        "nanonanite/anomalyvfm-repro-weights",
        "nanonanite/anomalyvfm-repro-sample",
        "nanonanite/defectlens-v1-twins",
        "nanonanite/anomalyvfm-repro-gpu8",
        "nanonanite/adaptclip-repro-data",
        "nanonanite/adaptclip-repro-data2",
    ],
}


def metadata(name: str, owner: str = OWNER) -> dict:
    """Kaggle metadata of one notebook: GPU T4 x2, internet on (the locked venv comes from PyPI), private; the notebook
    belongs to owner, its data sources stay nanonanite's."""
    slug = f"defectlens-v1d-{name}"
    kernels, datasets = list(SOURCES["kernel_sources"]), list(SOURCES["dataset_sources"])
    if NOTEBOOKS[name][2] in READS_V1:  # W1b and EXP-V1f-cal read V1 run v3's weights: V1's notebook or a private copy
        if owner == OWNER:
            kernels.append("nanonanite/defectlens-v1-goodphoto")
        else:
            datasets.append(f"{owner}/defectlens-v1-weights")
    if NOTEBOOKS[name][2] == "zt":  # EXP-V1j-zt-addon reads the pack run's zt_refs.csv
        kernels.append("nanonanite/defectlens-v1c-pack")
    return {"id": f"{owner}/{slug}", "title": slug, "code_file": "main.py", "language": "python",
            "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_internet": "true",
            "machine_shape": "NvidiaTeslaT4", "dataset_sources": datasets,
            "competition_sources": [], "kernel_sources": kernels, "model_sources": []}


def render(flag: str, mode: str, train: str = "joint") -> str:
    """One Kaggle copy's text: the template with V1's file embedded, FLAG and MODE set; everything else unchanged."""
    if mode not in ("smoke", "full"):
        raise ValueError(f"mode must be smoke or full, not {mode!r}")
    if flag not in ("rawhead", "rawrel"):
        raise ValueError(f"flag must be rawhead or rawrel, not {flag!r}")
    if train not in ("joint",) + READS_V1:
        raise ValueError(f"train must be joint or one of {READS_V1}, not {train!r}")
    text = TEMPLATE.read_text()
    for line in (SOURCE_LINE, MODE_LINE, FLAG_LINE, TRAIN_LINE):
        if text.count(line) != 1:
            raise RuntimeError(f"w1.py must contain exactly one line {line[:40]!r}...")
    b64 = base64.b64encode(V1_FILE.read_bytes()).decode("ascii")
    text = text.replace(SOURCE_LINE, f'V1_SOURCE_B64 = "{b64}"  # V1\'s file, written by make_kernel.py')
    text = text.replace(MODE_LINE, MODE_LINE.replace('"full"', f'"{mode}"', 1))
    text = text.replace(TRAIN_LINE, TRAIN_LINE.replace('"joint"', f'"{train}"', 1))
    return text.replace(FLAG_LINE, FLAG_LINE.replace('"rawhead"', f'"{flag}"', 1))


def main(argv: list[str] | None = None) -> None:
    owner = (argv or [OWNER])[0]
    base = OUT if owner == OWNER else OUT / owner
    for name, (flag, mode, train) in NOTEBOOKS.items():
        folder = base / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "main.py").write_text(render(flag, mode, train))
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata(name, owner), indent=2) + "\n")
        print(f"wrote {folder} (FLAG {flag}, MODE {mode}, id {owner}/defectlens-v1d-{name})")


if __name__ == "__main__":
    main(sys.argv[1:])
