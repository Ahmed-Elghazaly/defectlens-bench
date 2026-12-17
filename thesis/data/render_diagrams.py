"""Render each thesis diagram (thesis/diagrams/*.tex) on its own as a PNG for the slides.

Why: the slides show the same diagrams as the thesis, drawn from the same TikZ files with the same shared styles
(diagrams/styles.tex), so a diagram fixed in one place is fixed in both. Each diagram is compiled with the standalone
class (pdfLaTeX, sans-serif text for screen reading) and rasterised at 300 dpi.
Outputs: OUT/<name>.png (default OUT: the folder given as the first argument).
Usage: python3 thesis/data/render_diagrams.py OUT_DIR   (needs pdflatex with standalone, and uv for pypdfium2)
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

THESIS = Path(__file__).resolve().parents[1]
NAMES = ("settings", "adaptclip", "anomalyvfm", "mrad", "subspacead", "ref", "pipeline")
TEMPLATE = r"""\documentclass[border=6pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{amsmath}
\usepackage{newtxtext,newtxmath}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{xcolor}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,fit,backgrounds,calc,shapes.geometric,shapes.misc,decorations.pathreplacing}
\input{%(styles)s}
\begin{document}
\input{%(diagram)s}
\end{document}
"""


def main() -> None:
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for name in NAMES:
            tex = Path(tmp) / f"{name}.tex"
            tex.write_text(TEMPLATE % {"styles": THESIS / "diagrams" / "styles", "diagram": THESIS / "diagrams" / name})
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=tmp, check=True,
                           stdout=subprocess.DEVNULL)
            subprocess.run(["uv", "run", "--no-project", "--python", "3.12", "--with", "pypdfium2", "--with", "pillow",
                            "python", "-I", "-c",
                            "import sys, pypdfium2 as p; d = p.PdfDocument(sys.argv[1]);"
                            " d[0].render(scale=300 / 72).to_pil().save(sys.argv[2])",
                            str(Path(tmp) / f"{name}.pdf"), str(out / f"{name}.png")], check=True)
            print(f"{name}.png")


if __name__ == "__main__":
    main()
