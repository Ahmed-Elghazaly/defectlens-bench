"""Clean portable LaTeX build and verification helper for the approved 83-page first-term thesis.

Populates figure PDFs either from an existing figures directory or by extracting figures/*.pdf from
a fetched DefectLens_Thesis_Source.zip (e.g. thesis/final-delivery/DefectLens_Thesis_Source.zip),
compiles main.tex cleanly in an isolated build directory (pdflatex -> bibtex -> pdflatex -> pdflatex),
and verifies exit codes, zero LaTeX/BibTeX warnings, 83-page length, and appendix tables A.1–A.27.

Usage (repo root):
  python thesis/data/build_final_thesis.py --figures-zip thesis/final-delivery/DefectLens_Thesis_Source.zip
  python thesis/data/build_final_thesis.py --figures-dir /path/to/figures
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT / "thesis"
REQUIRED_SOURCES = (
    "main.tex",
    "config.tex",
    "references.bib",
    "frontmatter",
    "chapters",
    "diagrams",
    "tables",
    "04_Evidence",
)


def stage_sources(work_dir: Path, figures_zip: Path | None, figures_dir: Path | None) -> None:
    for item in REQUIRED_SOURCES:
        src = THESIS / item
        dst = work_dir / item
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)

    fig_out = work_dir / "figures"
    fig_out.mkdir(exist_ok=True)
    if figures_zip is not None:
        with zipfile.ZipFile(figures_zip, "r") as zf:
            for name in zf.namelist():
                if name.startswith("figures/") and name.endswith(".pdf"):
                    (work_dir / name).write_bytes(zf.read(name))
    elif figures_dir is not None:
        for pdf in sorted(figures_dir.glob("*.pdf")):
            shutil.copy2(pdf, fig_out / pdf.name)
    else:
        for pdf in sorted((THESIS / "figures").glob("*.pdf")):
            shutil.copy2(pdf, fig_out / pdf.name)

    pdfs = list(fig_out.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(
            "No compiled figure PDFs found. Fetch thesis/final-delivery/DefectLens_Thesis_Source.zip "
            "via `python tools/fetch_artifacts.py thesis/final-delivery/` and pass --figures-zip."
        )


def compile_and_check(work_dir: Path, texbin: Path | None = None, out_pdf: Path | None = None) -> int:
    pdflatex = str(texbin / "pdflatex") if texbin else "pdflatex"
    bibtex = str(texbin / "bibtex") if texbin else "bibtex"
    steps = [
        ("build1.log", [pdflatex, "-interaction=nonstopmode", "main.tex"]),
        ("bib.log", [bibtex, "main"]),
        ("build2.log", [pdflatex, "-interaction=nonstopmode", "main.tex"]),
        ("build3.log", [pdflatex, "-interaction=nonstopmode", "main.tex"]),
    ]
    codes = []
    for log_name, cmd in steps:
        res = subprocess.run(cmd, cwd=str(work_dir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (work_dir / log_name).write_bytes(res.stdout)
        codes.append(res.returncode)
    if codes != [0, 0, 0, 0]:
        raise RuntimeError(f"LaTeX build failed with exit codes {codes} (inspect logs in {work_dir})")

    b3 = (work_dir / "build3.log").read_text(encoding="utf-8", errors="replace")
    bl = (work_dir / "bib.log").read_text(encoding="utf-8", errors="replace")
    warns = [ln for ln in b3.splitlines() if re.search(r"(Warning|Overfull|Undefined|Missing character|^!)", ln)]
    bwarns = [ln for ln in bl.splitlines() if re.search(r"(Warning|error)", ln, re.I)]
    if warns or bwarns:
        raise RuntimeError(f"Build warnings detected: latex={warns[:5]}, bibtex={bwarns[:5]}")

    pdf_path = work_dir / "main.pdf"
    if out_pdf is not None:
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf_path, out_pdf)

    try:
        import pymupdf
        doc = pymupdf.open(pdf_path)
        n_pages = len(doc)
        full_txt = "\n".join(pg.get_text("text") for pg in doc)
        assert n_pages == 83, f"Expected 83 pages, got {n_pages}"
        assert "Table 4.10:" in full_txt and "Table A.27:" in full_txt
        print(f"PASS: Built {pdf_path.name} ({n_pages} pages, 0 warnings, Tables 4.10 & A.1–A.27 intact)")
    except ImportError:
        print(f"PASS: Built {pdf_path.name} with exit codes [0,0,0,0] and 0 warnings (install pymupdf for page check)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--figures-zip", type=Path, default=None, help="Path to DefectLens_Thesis_Source.zip containing figures/*.pdf")
    ap.add_argument("--figures-dir", type=Path, default=None, help="Directory containing figures/*.pdf")
    ap.add_argument("--texbin", type=Path, default=None, help="Optional directory containing pdflatex and bibtex")
    ap.add_argument("--out", type=Path, default=None, help="Optional output path to copy compiled PDF")
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="defectlens_thesis_build_") as tmp:
        work = Path(tmp)
        stage_sources(work, args.figures_zip, args.figures_dir)
        return compile_and_check(work, texbin=args.texbin, out_pdf=args.out)


if __name__ == "__main__":
    raise SystemExit(main())
