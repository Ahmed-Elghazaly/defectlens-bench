"""Write the Kaggle copies of V2's notebook: one per flag (FLAG line changed) and one smoke copy (MODE line changed).

Why: a Kaggle script notebook is one file, and `kaggle kernels output` only fetches a notebook's latest version, so
each flag gets its own notebook slug (nanonanite/defectlens-v2-<flag>). The copies differ from main.py in exactly
one line (tests/enhance/test_v2_maps.py checks it). Run from the repository root:
    python experiments/enhance/v2_maps/make_flags.py
"""

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = {"dataset_sources": ["nanonanite/anomalyvfm-repro-code"], "competition_sources": [],
           "kernel_sources": ["nanonanite/anomalyvfm-repro-weights", "nanonanite/anomalyvfm-repro-sample",
                              "nanonanite/defectlens-v1-twins", "nanonanite/anomalyvfm-repro-gpu8",
                              "nanonanite/adaptclip-repro-data", "nanonanite/adaptclip-repro-data2"],
           "model_sources": []}
FLAG_LINE = re.compile(r'^FLAG = "[a-z]+"', re.MULTILINE)
MODE_LINE = re.compile(r'^MODE = "[a-z]+"', re.MULTILINE)


def copies(source: str, flags: tuple) -> dict[str, str]:
    """{name: file text}: one copy per flag with FLAG = "<flag>" and MODE = "full", plus 'smoke' with MODE = "smoke"."""
    if len(FLAG_LINE.findall(source)) != 1 or len(MODE_LINE.findall(source)) != 1:
        raise ValueError("main.py must have exactly one FLAG line and one MODE line")
    full = MODE_LINE.sub('MODE = "full"', source)
    out = {f: FLAG_LINE.sub(f'FLAG = "{f}"', full) for f in flags}
    out["smoke"] = MODE_LINE.sub('MODE = "smoke"', FLAG_LINE.sub('FLAG = "base"', source))
    return out


def metadata(name: str) -> dict:
    slug = f"defectlens-v2-{name}"
    return {"id": f"nanonanite/{slug}", "title": slug, "code_file": "main.py", "language": "python",
            "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_internet": "true",
            "machine_shape": "NvidiaTeslaT4", **SOURCES}


def main() -> None:
    source = (HERE / "main.py").read_text()
    flags = tuple(re.search(r"^FLAGS = (\(.*\))", source, re.MULTILINE).group(1).strip("()").replace('"', "").split(", "))
    for name, text in copies(source, flags).items():
        folder = HERE / "kaggle" / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "main.py").write_text(text)
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata(name), indent=2) + "\n")
        print(folder)


if __name__ == "__main__":
    main()
