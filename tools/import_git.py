"""Import the committed files of a source git repository into a folder of this repo, with a provenance row per file.

What: copies every file tracked at one commit of a source repository (its committed bytes, read with `git cat-file`,
never the working tree) into a destination folder here, applies prefix renames and exclusions, keeps the executable bit,
and appends one row per file to ledgers/PROVENANCE.csv (destination path, source id and URL, commit, source path,
SHA-256, bytes). Submodules (gitlinks) are not copied: they are returned so the caller adds them at the same pinned
commit. A destination file that already exists is an error (nothing is overwritten).

Why: one repo now holds four projects' code; each file must be traceable to the exact commit it came from, and the
originals stay untouched (they are only read).

Usage:
  python tools/import_git.py --src ~/Downloads/AnomalyVFM-Repro --source-id avfm_repro \
      --source-url https://github.com/Ahmed-Elghazaly/anomalyvfm-repro --dest methods/anomalyvfm \
      --exclude '.claude/**' --exclude 'tests/hooks/**' --rename AGENTS.md=docs/history/AGENTS.md
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROVENANCE = ROOT / "ledgers" / "PROVENANCE.csv"
FIELDS = ["dest_path", "source_id", "source_url", "commit", "source_path", "sha256", "bytes"]


@dataclass(frozen=True)
class Entry:
    """One tracked path at the commit: mode ('100644', '100755', '160000' = submodule), object id, path."""

    mode: str
    oid: str
    path: str


def git(src: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(src), *args], check=True, capture_output=True).stdout


def entries(src: Path, commit: str) -> list[Entry]:
    """Every path tracked at commit (recursive tree listing; -z so any file name survives)."""
    out = git(src, "ls-tree", "-r", "-z", "--full-tree", commit).decode()
    rows = []
    for item in filter(None, out.split("\0")):
        meta, path = item.split("\t", 1)
        mode, _kind, oid = meta.split()
        rows.append(Entry(mode, oid, path))
    return rows


def excluded(path: str, patterns: list[str]) -> bool:
    """fnmatch on the full path; a pattern ending in '/**' also matches the folder's files at any depth."""
    return any(fnmatch.fnmatchcase(path, p) or (p.endswith("/**") and path.startswith(p[:-2])) for p in patterns)


def renamed(path: str, renames: dict[str, str]) -> str:
    """Longest matching prefix rename (exact file or folder prefix ending in '/')."""
    for old in sorted(renames, key=len, reverse=True):
        new = renames[old]
        if path == old:
            return new
        if old.endswith("/") and path.startswith(old):
            return new + path[len(old):]
    return path


def import_repo(src: Path, dest: Path, source_id: str, source_url: str, commit: str = "HEAD",
                exclude: list[str] | None = None, renames: dict[str, str] | None = None,
                provenance: Path = PROVENANCE) -> tuple[list[dict], list[Entry]]:
    """Copy the files tracked at commit into dest. Returns (provenance rows written, submodule entries skipped)."""
    full = git(src, "rev-parse", commit).decode().strip()
    rows, subs = [], []
    for e in entries(src, full):
        if excluded(e.path, exclude or []):
            continue
        if e.mode == "160000":
            subs.append(e)
            continue
        target = dest / renamed(e.path, renames or {})
        if target.exists():
            raise FileExistsError(f"{target} exists; nothing is overwritten")
        data = git(src, "cat-file", "blob", e.oid)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        if e.mode == "100755":
            target.chmod(target.stat().st_mode | 0o111)
        rows.append({"dest_path": target.relative_to(ROOT).as_posix() if target.is_relative_to(ROOT) else str(target),
                     "source_id": source_id, "source_url": source_url, "commit": full, "source_path": e.path,
                     "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
    write_rows(provenance, rows)
    return rows, subs


def import_untracked(src: Path, paths: list[str], dest: Path, source_id: str, source_url: str,
                     provenance: Path = PROVENANCE) -> list[dict]:
    """Copy files that exist only in the source's working tree (never committed there, e.g. hidden by a too-broad
    .gitignore) into dest at the same relative paths; the provenance commit field reads 'working-tree <mtime UTC>'.
    Refuses tracked files (they must come from import_repo, i.e. from a commit) and never overwrites."""
    import datetime

    rows = []
    for rel in paths:
        if git(src, "ls-files", "--", rel).strip():
            raise ValueError(f"{rel} is tracked in {src}; import it from a commit with import_repo")
        source = src / rel
        data = source.read_bytes()
        target = dest / rel
        if target.exists():
            raise FileExistsError(f"{target} exists; nothing is overwritten")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        mtime = datetime.datetime.fromtimestamp(source.stat().st_mtime, datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        rows.append({"dest_path": target.relative_to(ROOT).as_posix() if target.is_relative_to(ROOT) else str(target),
                     "source_id": source_id, "source_url": source_url, "commit": f"working-tree {mtime}",
                     "source_path": rel, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
    write_rows(provenance, rows)
    return rows


def write_rows(path: Path, rows: list[dict]) -> None:
    """Append rows to the provenance CSV (header written once)."""
    if not rows:
        return
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--dest", required=True, help="folder relative to the repo root")
    ap.add_argument("--source-id", required=True)
    ap.add_argument("--source-url", required=True)
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--rename", action="append", default=[], help="OLD=NEW (file, or folder prefix ending in /)")
    a = ap.parse_args(argv)
    renames = dict(r.split("=", 1) for r in a.rename)
    rows, subs = import_repo(Path(os.path.expanduser(a.src)), ROOT / a.dest, a.source_id, a.source_url, a.commit,
                             a.exclude, renames)
    print(f"{len(rows)} files imported into {a.dest} ({sum(r['bytes'] for r in rows) / 1e6:.1f} MB)")
    for s in subs:
        print(f"submodule (add separately): {s.path} @ {s.oid}")


if __name__ == "__main__":
    main(sys.argv[1:])
