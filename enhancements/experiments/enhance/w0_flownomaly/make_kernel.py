"""Write the Kaggle copy of the W0 notebook (Flownomaly re-run), EXP-W0-flownomaly (kaggle/main.py + kernel-metadata.json).

Why: a Kaggle script notebook is one file, but W0 must run V1's own notebook file unchanged. This script
copies w0.py and fills in V1_SOURCE_B64 with V1's file (experiments/enhance/v1_goodphoto/train_eval/main.py)
in base64, and sets MODE. The notebook checks the decoded file's SHA-256 before using it, and a test checks that
the committed Kaggle copy is what this script writes, so the copy that ran on Kaggle is reproducible from the repo.
Usage: python experiments/enhance/w0_flownomaly/make_kernel.py smoke            -> kaggle/ (the smoke notebook)
       python experiments/enhance/w0_flownomaly/make_kernel.py full [owner]     -> kaggle/s42, s43, s44: one full
         notebook per seed (all three seeds in one run take ~10.5 h on 2 x T4, near Kaggle's 12-h cutoff, and
         results are saved per dataset only at the end). With an owner other than nanonanite, the copies go to
         kaggle/<owner>/s42 ... with that owner's notebook id, for a project member to push from their own account
         (Kaggle's terms: one person per account); the data sources stay nanonanite's, shared with that account first.
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "w0.py"
V1_FILE = HERE.parent / "v1_goodphoto" / "train_eval" / "main.py"
OUT = HERE / "kaggle"
SOURCE_LINE = "V1_SOURCE_B64 = None  # make_kernel.py writes V1's file here; None in the repository copy, which the tests import"
MODE_LINE = 'MODE = "full"  # "smoke": the first class of each dataset, seed 42; "full": every class, seeds 42-44'
SEEDS_LINE = ("RUN_SEEDS = SEEDS  # this notebook's seeds; make_kernel.py writes one seed per full notebook (all three "
              "take ~10.5 h on 2 x T4, near Kaggle's 12-h cutoff, and results are saved per dataset only at the end)")
OWNER, SLUG = "nanonanite", "defectlens-w0-flownomaly"
METADATA = {
    "id": "nanonanite/defectlens-w0-flownomaly",
    "title": "defectlens-w0-flownomaly",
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
        "nanonanite/adaptclip-repro-data",
        "nanonanite/adaptclip-repro-data2",
    ],
    "model_sources": [],
}


def render(mode: str, seed: int | None = None) -> str:
    """The Kaggle copy's text: the template with V1's file embedded, MODE set and, for a full notebook of one seed,
    RUN_SEEDS = (seed,); everything else unchanged."""
    if mode not in ("smoke", "full"):
        raise ValueError(f"mode must be smoke or full, not {mode!r}")
    if seed is not None and (mode != "full" or seed not in (42, 43, 44)):
        raise ValueError(f"a seed is set only for a full notebook and must be 42, 43 or 44, not {seed!r} ({mode})")
    text = TEMPLATE.read_text()
    for line in (SOURCE_LINE, MODE_LINE, SEEDS_LINE):
        if text.count(line) != 1:
            raise RuntimeError(f"w0.py must contain exactly one line {line[:40]!r}...")
    b64 = base64.b64encode(V1_FILE.read_bytes()).decode("ascii")
    text = text.replace(SOURCE_LINE, f'V1_SOURCE_B64 = "{b64}"  # V1\'s file, written by make_kernel.py')
    if seed is not None:
        text = text.replace(SEEDS_LINE, f"RUN_SEEDS = ({seed},)  # one seed per full notebook, written by make_kernel.py")
    return text.replace(MODE_LINE, MODE_LINE.replace('"full"', f'"{mode}"', 1))


def metadata(owner: str = OWNER, slug: str = SLUG) -> dict:
    """kernel-metadata.json of one notebook: METADATA with its own id and title (data sources unchanged)."""
    return {**METADATA, "id": f"{owner}/{slug}", "title": slug}


def write(folder: Path, text: str, meta: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "main.py").write_text(text)
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {folder / 'main.py'} and kernel-metadata.json ({meta['id']})")


def main(argv: list[str]) -> None:
    mode = argv[0] if argv else "full"
    owner = argv[1] if len(argv) > 1 else OWNER
    if mode == "smoke":
        write(OUT, render("smoke"), metadata())
        return
    base = OUT if owner == OWNER else OUT / owner
    for seed in (42, 43, 44):
        write(base / f"s{seed}", render("full", seed), metadata(owner, f"{SLUG}-s{seed}"))


if __name__ == "__main__":
    main(sys.argv[1:])
