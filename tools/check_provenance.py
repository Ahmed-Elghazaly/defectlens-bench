"""Check that every imported file is unchanged (or its change is logged) and every imported-folder file is known.

What: reads ledgers/PROVENANCE.csv (one row per imported file) and ledgers/ADAPTATIONS.csv (files changed or created
after import, with the reason) and reports
  - missing:    a provenance row whose file is gone,
  - changed:    a file whose SHA-256 differs from its provenance row but has no ADAPTATIONS row,
  - unaccounted: a git-tracked file under the imported folders with neither a provenance nor an ADAPTATIONS row,
  - stale:      an ADAPTATIONS row whose file no longer exists.
Exit code 1 if anything is reported.

Why: imported code and recorded numbers must stay byte-identical unless a change is written down (AGENTS.md section 2).
Usage: python tools/check_provenance.py
"""

from __future__ import annotations

import csv
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMPORTED_FOLDERS = ("methods/", "enhancements/")


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def tracked_files(root: Path) -> list[str]:
    out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], check=True, capture_output=True).stdout.decode()
    return [p for p in out.split("\0") if p]


def check(root: Path = ROOT, tracked: list[str] | None = None) -> dict[str, list[str]]:
    prov = read_csv(root / "ledgers" / "PROVENANCE.csv")
    adapted = {r["dest_path"] for r in read_csv(root / "ledgers" / "ADAPTATIONS.csv")}
    report: dict[str, list[str]] = {"missing": [], "changed": [], "unaccounted": [], "stale": []}
    known = set()
    for r in prov:
        path = root / r["dest_path"]
        known.add(r["dest_path"])
        if not path.is_file():
            report["missing"].append(r["dest_path"])
        elif hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"] and r["dest_path"] not in adapted:
            report["changed"].append(r["dest_path"])
    files = tracked if tracked is not None else tracked_files(root)
    gitlinks = submodule_paths(root)
    for p in files:
        if p.startswith(IMPORTED_FOLDERS) and p not in known and p not in adapted and p not in gitlinks:
            report["unaccounted"].append(p)
    report["stale"] = sorted(p for p in adapted if not (root / p).is_file())
    return report


def submodule_paths(root: Path) -> set[str]:
    """Paths of submodules (gitlinks), which are pinned commits, not files."""
    gm = root / ".gitmodules"
    if not gm.exists():
        return set()
    return {line.split("=", 1)[1].strip() for line in gm.read_text().splitlines() if line.strip().startswith("path")}


def main() -> int:
    report = check()
    bad = {k: v for k, v in report.items() if v}
    for kind, paths in bad.items():
        print(f"{kind}: {len(paths)}")
        for p in paths[:20]:
            print(f"  {p}")
    if not bad:
        print("provenance OK")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
