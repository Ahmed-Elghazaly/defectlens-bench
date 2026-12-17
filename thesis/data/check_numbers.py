"""List every number typed in the thesis prose and where it occurs in the repository's source files.

Why: numbers from the benchmark reach the prose through \\val (tables/values.tex), so they cannot drift; every other
number (reproduction gaps, development results, paper settings, dataset counts) is typed and must be checked by hand.
This script does the finding: for each typed number in chapters/ and frontmatter/ it searches the source files below
and prints the numbers found nowhere (to be read and justified one by one) and, with --all, every number and its
first source. It decides nothing by itself.
Usage (repo root): python3 thesis/data/check_numbers.py [--all]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEXT = sorted((ROOT / "thesis" / "chapters").glob("*.tex")) + sorted((ROOT / "thesis" / "frontmatter").glob("*.tex"))
LIT = Path.home() / "Downloads" / "Defect Detection" / "research" / "literature" / "text"
SOURCES = [
    *(ROOT / "methods").glob("*/README.md"),
    ROOT / "benchmark" / "README.md", ROOT / "benchmark" / "RESULTS.md", ROOT / "DECISIONS.md",
    ROOT / "enhancements" / "README.md", ROOT / "enhancements" / "docs" / "enhancements_guide.md",
    ROOT / "enhancements" / "docs" / "ENHANCE.md", ROOT / "ledgers" / "DATASETS.csv",
    ROOT / "methods" / "anomalyvfm" / "docs" / "KNOWLEDGE.md",
    ROOT / "methods" / "adaptclip" / "reference" / "paper" / "latex" / "sec" / "3_method.tex",
    ROOT / "methods" / "adaptclip" / "reference" / "paper" / "latex" / "sec" / "4_exps.tex",
    ROOT / "methods" / "anomalyvfm" / "reference" / "paper" / "latex" / "sec" / "3_method.tex",
    ROOT / "methods" / "anomalyvfm" / "reference" / "paper" / "latex" / "sec" / "4_experiments.tex",
    LIT / "2602.00522.tex.txt", LIT / "2602.23013.tex.txt",
    *(ROOT / "thesis" / "tables").glob("*.tex"),
]
# numbers that are structure, not facts: list items, years in citations handled by the bib, equation constants
IGNORE = {"0", "1", "2", "3", "4", "5", "6", "8", "10", "12", "18", "20", "24", "30", "50", "100"}


def strip(tex: str) -> str:
    """Drop comments, \\val{...} lookups, labels, refs, cites and inline maths of single symbols."""
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    for cmd in ("val", "valsd", "boot", "ci", "label", "ref", "secref", "tabref", "figref", "chapref", "eqnref",
                "cite", "input", "includegraphics"):
        tex = re.sub(r"\\" + cmd + r"(\[[^\]]*\])?\{[^{}]*\}", " ", tex)
    return tex


def numbers(tex: str) -> list[str]:
    return re.findall(r"(?<![\w.])(\d{1,3}(?:\{,\}\d{3})+|\d+(?:\.\d+)?)(?![\w])", tex)


def main() -> None:
    show_all = "--all" in sys.argv
    corpus = {p: p.read_text(errors="ignore") for p in SOURCES if p.exists()}
    missing = 0
    for f in TEXT:
        seen = set()
        for n in numbers(strip(f.read_text())):
            plain = n.replace("{,}", ",")
            if plain in IGNORE or plain in seen:
                continue
            seen.add(plain)
            variants = {plain, plain.replace(",", "")}
            where = next((p for p, t in corpus.items() if any(v in t for v in variants)), None)
            if where is None:
                missing += 1
                print(f"NOT FOUND  {f.name:24s} {plain}")
            elif show_all:
                shown = where.relative_to(ROOT) if ROOT in where.parents else where
                print(f"found      {f.name:24s} {plain:>10s}  {shown}")
    print(f"{missing} typed numbers not found in the sources")


if __name__ == "__main__":
    main()
