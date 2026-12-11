"""Write the Kaggle copy of V1's held-out confirmation notebook (kaggle/main.py + kernel-metadata.json).

Why: a Kaggle script notebook is one file, but the confirmation must run V1's own notebook file unchanged. This script
copies confirm.py and fills in V1_SOURCE_B64 with V1's file (experiments/enhance/v1_goodphoto/train_eval/main.py)
in base64, and sets MODE. The notebook checks the decoded file's SHA-256 before using it, and a test checks that
the committed Kaggle copy is what this script writes, so the copy that ran on Kaggle is reproducible from the repo.
Usage: python experiments/enhance/v1_goodphoto/confirm/make_kernel.py [smoke|full]   (default: full)
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "confirm.py"
V1_FILE = HERE.parent / "train_eval" / "main.py"
OUT = HERE / "kaggle"
SOURCE_LINE = "V1_SOURCE_B64 = None  # make_kernel.py writes V1's file here; None in the repository copy, which the tests import"
MODE_LINE = 'MODE = "full"  # "smoke": every gate, then the first class of each dataset; "full": every class'
METADATA = {
    "id": "nanonanite/defectlens-v1b-confirm",
    "title": "defectlens-v1b-confirm",
    "code_file": "main.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": "true",
    "enable_gpu": "true",
    "enable_internet": "true",
    "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": ["nanonanite/anomalyvfm-repro-code"],
    "competition_sources": [],
    "kernel_sources": [
        "nanonanite/anomalyvfm-repro-weights",
        "nanonanite/anomalyvfm-repro-gpu8",
        "nanonanite/adaptclip-repro-data",
        "nanonanite/adaptclip-repro-data2",
        "nanonanite/defectlens-v1-goodphoto",
        "nanonanite/defectlens-t0b-gated",
    ],
    "model_sources": [],
}


def render(mode: str) -> str:
    """The Kaggle copy's text: the template with V1's file embedded and MODE set; everything else unchanged."""
    if mode not in ("smoke", "full"):
        raise ValueError(f"mode must be smoke or full, not {mode!r}")
    text = TEMPLATE.read_text()
    for line in (SOURCE_LINE, MODE_LINE):
        if text.count(line) != 1:
            raise RuntimeError(f"confirm.py must contain exactly one line {line[:40]!r}...")
    b64 = base64.b64encode(V1_FILE.read_bytes()).decode("ascii")
    text = text.replace(SOURCE_LINE, f'V1_SOURCE_B64 = "{b64}"  # V1\'s file, written by make_kernel.py')
    return text.replace(MODE_LINE, MODE_LINE.replace('"full"', f'"{mode}"', 1))


def main(argv: list[str]) -> None:
    mode = argv[0] if argv else "full"
    OUT.mkdir(exist_ok=True)
    (OUT / "main.py").write_text(render(mode))
    (OUT / "kernel-metadata.json").write_text(json.dumps(METADATA, indent=2) + "\n")
    print(f"wrote {OUT / 'main.py'} (MODE {mode}) and kernel-metadata.json")


if __name__ == "__main__":
    main(sys.argv[1:])
