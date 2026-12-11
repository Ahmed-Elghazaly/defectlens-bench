"""Move or remove imported files and keep every ledger consistent (the consolidation step after import).

What: `apply(root, moves, removals)` takes
  - moves:    (old path, new path) pairs or folder prefixes, expanded to files with `expand`;
  - removals: (path or folder prefix, reason, superseded_by) for material a newer version fully contains;
checks the whole plan first (every source known to a ledger, no destination taken, no two files sent to one place) and
only then changes anything:
  - git files are moved with `git mv` / removed with `git rm`; big files are moved or deleted in the staging folder
    (the mirror of the Hugging Face store), and a local fetched copy inside the repo is moved along;
  - ledgers/PROVENANCE.csv, ARTIFACTS.csv and ADAPTATIONS.csv rows follow their files (the source columns are kept,
    so every file still traces to where it came from); a moved big file's `uploaded` mark is cleared until the
    Hugging Face store is synced and checked again;
  - every removed file gets a row in ledgers/REMOVED.csv (its full provenance, where it was stored, the reason and
    what supersedes it), so nothing disappears without a record (the bytes stay in git history and in the store's
    history, and in the teammates' own repositories).
Why: the owner asked for one clean, complete version per method (2026-12-11) instead of old and new versions side by
side; this keeps that clean-up auditable.
Usage: called from the plan scripts (tools/consolidate_*.py); afterwards run `python3 tools/fetch_artifacts.py
--gitignore` and `python3 tools/check_provenance.py`.
"""

from __future__ import annotations

import csv
import datetime
import shutil
import subprocess
from pathlib import Path

LEDGERS = ("PROVENANCE.csv", "ARTIFACTS.csv", "ADAPTATIONS.csv")
REMOVED_FIELDS = ["dest_path", "sha256", "bytes", "source_id", "source_url", "commit", "source_path", "stored",
                  "reason", "superseded_by", "date"]
STRIP_PREFIX = "strip-outputs of "


def read(path: Path) -> tuple[list[str], list[dict]]:
    if not path.exists():
        return [], []
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


def write(path: Path, fields: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def known_paths(root: Path) -> dict[str, str]:
    """dest_path -> 'git' or 'hf' for every file a ledger knows (ADAPTATIONS-only files are created git files)."""
    out: dict[str, str] = {}
    for name, kind in (("ADAPTATIONS.csv", "git"), ("PROVENANCE.csv", "git"), ("ARTIFACTS.csv", "hf")):
        for r in read(root / "ledgers" / name)[1]:
            out[r["dest_path"]] = kind
    return out


def expand(root: Path, old: str, new: str) -> list[tuple[str, str]]:
    """A file pair stays as it is; a folder prefix becomes one pair per known file under it (same relative paths)."""
    known = known_paths(root)
    if old in known:
        return [(old, new)]
    pre = old.rstrip("/") + "/"
    pairs = [(p, new.rstrip("/") + "/" + p[len(pre):]) for p in sorted(known) if p.startswith(pre)]
    if not pairs:
        raise ValueError(f"{old}: no ledger knows this file or any file under it")
    return pairs


def expand_removal(root: Path, path: str) -> list[str]:
    known = known_paths(root)
    if path in known:
        return [path]
    pre = path.rstrip("/") + "/"
    out = sorted(p for p in known if p.startswith(pre))
    if not out:
        raise ValueError(f"{path}: no ledger knows this file or any file under it")
    return out


def validate(root: Path, staging: Path, pairs: list[tuple[str, str]], removed: list[str]) -> None:
    """Raise before anything changes if the plan is not clean."""
    known = known_paths(root)
    sources = [o for o, _ in pairs] + removed
    dup = {s for s in sources if sources.count(s) > 1}
    if dup:
        raise ValueError(f"used twice in the plan: {sorted(dup)[:3]}")
    dests = [n for _, n in pairs]
    dup = {d for d in dests if dests.count(d) > 1}
    if dup:
        raise ValueError(f"two files sent to: {sorted(dup)[:3]}")
    leaving = set(sources)
    for old, new in pairs:
        if old not in known:
            raise ValueError(f"{old}: unknown to the ledgers")
        taken = new in known or (root / new).exists() or (staging / new).exists()
        if taken and new not in leaving:  # a path that is itself moved or removed in this plan is free
            raise ValueError(f"{new}: already taken")
        where = staging / old if known[old] == "hf" else root / old
        if not where.exists():
            raise ValueError(f"{old}: file not found at {where}")
    for p in removed:
        if p not in known:
            raise ValueError(f"{p}: unknown to the ledgers")


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def apply(root: Path, staging: Path, moves: list[tuple[str, str]],
          removals: list[tuple[str, str, str]], date: str | None = None) -> dict[str, int]:
    """Run a whole plan (see the module docstring). Returns counts of moved and removed files."""
    pairs = [p for old, new in moves for p in expand(root, old, new)]
    moving = {old for old, _ in pairs}  # a removed folder means what is left in it after the plan's moves
    rem: list[tuple[str, str, str]] = [(p, why, by) for path, why, by in removals for p in expand_removal(root, path)
                                       if p not in moving or path == p]
    validate(root, staging, pairs, [p for p, _, _ in rem])
    known = known_paths(root)
    date = date or datetime.date.today().isoformat()
    # Files on disk. Moves go through a temporary name first, so a plan may swap or chain paths.
    tmp = [(old, new, f"{new}.reorganize-tmp") for old, new in pairs]
    for old, _, mid in tmp:
        _move_file(root, staging, known[old], old, mid)
    for _, new, mid in tmp:
        _move_file(root, staging, known[_old_of(tmp, mid)], mid, new)
    for p, _, _ in rem:
        if known[p] == "hf":
            (staging / p).unlink()
            local = root / p
            if local.exists():  # a fetched, git-ignored copy
                local.unlink()
        else:
            git(root, "rm", "-q", "--", p)
            _prune(root / p, root)
    # Ledgers.
    mapping = dict(pairs)
    gone = {p for p, _, _ in rem}
    removed_rows = []
    reasons = {p: (why, by) for p, why, by in rem}
    for name in LEDGERS:
        path = root / "ledgers" / name
        fields, rows = read(path)
        if not fields:
            continue
        kept = []
        for r in rows:
            p = r["dest_path"]
            if p in gone:
                if name != "ADAPTATIONS.csv":
                    why, by = reasons[p]
                    removed_rows.append({**{k: r.get(k, "") for k in REMOVED_FIELDS},
                                         "stored": "hf" if name == "ARTIFACTS.csv" else "git",
                                         "reason": why, "superseded_by": by, "date": date})
                continue
            if p in mapping:
                r["dest_path"] = mapping[p]
                if name == "ARTIFACTS.csv":
                    r["uploaded"] = ""
            t = r.get("transform", "")
            if t.startswith(STRIP_PREFIX) and t[len(STRIP_PREFIX):] in mapping:
                r["transform"] = STRIP_PREFIX + mapping[t[len(STRIP_PREFIX):]]
            kept.append(r)
        write(path, fields, kept)
    if removed_rows:
        rpath = root / "ledgers" / "REMOVED.csv"
        fields, rows = read(rpath)
        if fields and fields != REMOVED_FIELDS:
            raise ValueError(f"{rpath} header {fields} differs from {REMOVED_FIELDS}")
        write(rpath, REMOVED_FIELDS, rows + removed_rows)
    return {"moved": len(pairs), "removed": len(rem)}


def _old_of(tmp: list[tuple[str, str, str]], mid: str) -> str:
    return next(o for o, _, m in tmp if m == mid)


def _move_file(root: Path, staging: Path, kind: str, old: str, new: str) -> None:
    if kind == "hf":
        (staging / new).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(staging / old, staging / new)
        _prune(staging / old, staging)
        if (root / old).exists():  # a fetched, git-ignored copy moves along
            (root / new).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(root / old, root / new)
            _prune(root / old, root)
    else:
        (root / new).parent.mkdir(parents=True, exist_ok=True)
        git(root, "mv", "--", old, new)
        _prune(root / old, root)


def _prune(gone: Path, stop: Path) -> None:
    """Remove folders left empty by a move (never `stop` itself)."""
    d = gone.parent
    while d != stop and d.is_dir() and not any(d.iterdir()):
        d.rmdir()
        d = d.parent
