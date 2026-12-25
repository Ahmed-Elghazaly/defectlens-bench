"""The rows the thesis's ablation table asks for are rows that ablation_table.py writes (labels compared as text)."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "benchmark"), str(ROOT / "thesis/data")]


def test_every_row_of_the_thesis_table_can_be_written():
    import make_tables as mt

    source = (ROOT / "benchmark/ablation_table.py").read_text()
    literal = set(re.findall(r'"([^"\n]+)"', source))
    built = {f"{label}, {how}{used}" for label in ("final layer", "block 12", "block 18")
             for how in ("top 1% mean", "maximum") for used in ("", " (used)")}
    built |= {f"weight {lam}{used}" for lam in (1, 2, 4, 8, 16) for used in ("", " (used)")}
    for _, rows in mt.ABLATION_ROWS:
        for _, name, _ in rows:
            assert name in literal | built, name
