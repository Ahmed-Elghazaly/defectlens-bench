"""Import files from a source (git commit, git working tree, or plain folder) into this repo, with a record per file.

What: copies each source file into a destination folder here (prefix renames and exclusions applied; executable bit
kept) and decides where it lives:
  - git (text-sized files): written into the repo; one row in ledgers/PROVENANCE.csv
    (destination path, source id and URL, commit, source path, SHA-256, bytes, transform);
  - artifact (weights, arrays, archives, office documents, PDFs, images over 1 MB, any file over 5 MB, notebooks
    over 2 MB): written into the staging folder (outside git, uploaded later to Hugging Face); one row in
    ledgers/ARTIFACTS.csv. A notebook that becomes an artifact also gets a copy with its outputs stripped in git
    (PROVENANCE row with transform 'strip-outputs'), so the code stays readable in the repo.
Sources: `import_repo` reads committed bytes at one commit (`git cat-file`, never the working tree) and returns
submodules (gitlinks) for the caller to add at the same pin; `import_untracked` takes files that exist only in a
repo's working tree; `import_dir` takes a plain folder (e.g. a teammate's Drive export). Nothing is ever overwritten.

Why: one repo now holds four projects; every file must be traceable to where it came from, big files must stay out of
git (AGENTS.md section 4), and the sources stay untouched (they are only read).

Usage (git source):
  python tools/import_git.py --src ~/Downloads/AnomalyVFM-Repro --source-id avfm_repo \
      --source-url https://github.com/Ahmed-Elghazaly/anomalyvfm-repro --dest methods/anomalyvfm \
      --exclude '.claude/**' --rename AGENTS.md=docs/history/AGENTS.md
"""

from __future__ import annotations

import argparse
import csv
import datetime
import fnmatch
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROVENANCE = ROOT / "ledgers" / "PROVENANCE.csv"
ARTIFACTS = ROOT / "ledgers" / "ARTIFACTS.csv"
STAGING = ROOT.parent / "defectlens-bench-artifacts"  # outside git; mirrors repo paths; uploaded to Hugging Face
FIELDS = ["dest_path", "source_id", "source_url", "commit", "source_path", "sha256", "bytes", "transform"]
ARTIFACT_FIELDS = ["dest_path", "sha256", "bytes", "source_id", "source_url", "commit", "source_path", "hf_repo",
                   "uploaded"]
HF_REPO = "NanoPhotonic/defectlens-bench-artifacts"

ALWAYS_ARTIFACT = {".pth", ".pt", ".ckpt", ".safetensors", ".bin", ".npz", ".npy", ".parquet", ".pkl", ".h5",
                   ".zip", ".tar", ".gz", ".tgz", ".xz", ".7z", ".pptx", ".ppt", ".docx", ".doc", ".xlsx", ".xls",
                   ".pdf", ".mp4"}
IMAGES = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp"}
IMAGE_LIMIT = 1_000_000  # bytes: small figures stay in git so READMEs can show them
NOTEBOOK_LIMIT = 2_000_000  # bytes: bigger executed notebooks go whole to HF, a stripped copy to git
SIZE_LIMIT = 5_000_000  # bytes: anything bigger is an artifact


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
    """Longest matching prefix rename (exact file, or folder prefix ending in '/'; '' as NEW drops the prefix)."""
    for old in sorted(renames, key=len, reverse=True):
        new = renames[old]
        if path == old:
            return new
        if old.endswith("/") and path.startswith(old):
            return new + path[len(old):]
    return path


def is_artifact(name: str, size: int) -> bool:
    ext = Path(name).suffix.lower()
    if ext in ALWAYS_ARTIFACT or size > SIZE_LIMIT:
        return True
    if ext in IMAGES:
        return size > IMAGE_LIMIT
    if ext == ".ipynb":
        return size > NOTEBOOK_LIMIT
    return False


def strip_notebook(data: bytes) -> bytes:
    """The notebook without outputs, execution counts or widget state (cells, sources and other metadata kept)."""
    nb = json.loads(data.decode("utf-8-sig"))
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    nb.get("metadata", {}).pop("widgets", None)
    return (json.dumps(nb, indent=1, ensure_ascii=False) + "\n").encode()


def rel_to_root(path: Path) -> str:
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def has_outputs(data: bytes) -> bool:
    """True if a notebook has any code-cell output (an executed record); unreadable notebooks count as executed."""
    try:
        nb = json.loads(data.decode("utf-8-sig"))
    except (ValueError, UnicodeDecodeError):
        return True
    return any(c.get("outputs") for c in nb.get("cells", []) if c.get("cell_type") == "code")


def notebook_stays_whole(data: bytes) -> bool:
    """A notebook stays whole in git when its outputs are not what makes it big: no outputs at all (a code template,
    e.g. one embedding a code bundle, that code and tests read), or stripping would not even halve it."""
    if not has_outputs(data):
        return True
    try:
        return len(strip_notebook(data)) * 2 > len(data)
    except (ValueError, UnicodeDecodeError):
        return False


def place(data: bytes, dest_rel: str, executable: bool, meta: dict, dest: Path, staging: Path) -> tuple[list, list]:
    """Write one file where it belongs; returns (provenance rows, artifact rows)."""
    target = dest / dest_rel
    prov, arts = [], []
    if dest_rel.lower().endswith(".ipynb") and len(data) <= SIZE_LIMIT and notebook_stays_whole(data):
        return write_file(data, target, executable, meta, ""), arts
    if is_artifact(dest_rel, len(data)):
        staged = staging / rel_to_root(target) if target.is_relative_to(ROOT) else staging / dest_rel
        if staged.exists() or target.exists():
            raise FileExistsError(f"{staged if staged.exists() else target} exists; nothing is overwritten")
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.write_bytes(data)
        arts.append({"dest_path": rel_to_root(target), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                     **meta, "hf_repo": HF_REPO, "uploaded": ""})
        if dest_rel.lower().endswith(".ipynb"):
            try:
                stripped = strip_notebook(data)
            except (ValueError, UnicodeDecodeError):
                return prov, arts  # not a readable notebook: the artifact alone keeps it
            stripped_target = target.with_name(target.stem + ".stripped.ipynb")
            prov += write_file(stripped, stripped_target, False, meta, f"strip-outputs of {rel_to_root(target)}")
        return prov, arts
    return write_file(data, target, executable, meta, ""), arts


def write_file(data: bytes, target: Path, executable: bool, meta: dict, transform: str) -> list[dict]:
    if target.exists():
        raise FileExistsError(f"{target} exists; nothing is overwritten")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    if executable:
        target.chmod(target.stat().st_mode | 0o111)
    return [{"dest_path": rel_to_root(target), **meta, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
             "transform": transform}]


def import_repo(src: Path, dest: Path, source_id: str, source_url: str, commit: str = "HEAD",
                exclude: list[str] | None = None, renames: dict[str, str] | None = None,
                provenance: Path = PROVENANCE, artifacts: Path = ARTIFACTS, staging: Path = STAGING,
                include: list[str] | None = None) -> tuple[list[dict], list[Entry]]:
    """Copy the files tracked at commit into dest. include: if given, only paths matching one of these patterns
    (same syntax as exclude). Returns (provenance + artifact rows written, submodules skipped)."""
    full = git(src, "rev-parse", commit).decode().strip()
    prov, arts, subs = [], [], []
    for e in entries(src, full):
        if excluded(e.path, exclude or []) or (include is not None and not excluded(e.path, include)):
            continue
        if e.mode == "160000":
            subs.append(e)
            continue
        meta = {"source_id": source_id, "source_url": source_url, "commit": full, "source_path": e.path}
        p, a = place(git(src, "cat-file", "blob", e.oid), renamed(e.path, renames or {}), e.mode == "100755", meta,
                     dest, staging)
        prov += p
        arts += a
    write_rows(provenance, prov, FIELDS)
    write_rows(artifacts, arts, ARTIFACT_FIELDS)
    return prov + arts, subs


def mtime_utc(path: Path) -> str:
    return datetime.datetime.fromtimestamp(path.stat().st_mtime, datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def import_untracked(src: Path, paths: list[str], dest: Path, source_id: str, source_url: str,
                     provenance: Path = PROVENANCE, artifacts: Path = ARTIFACTS, staging: Path = STAGING) -> list[dict]:
    """Copy files that exist only in the source's working tree (never committed there, e.g. hidden by a too-broad
    .gitignore) into dest at the same relative paths; commit field 'working-tree <mtime UTC>'. Refuses tracked files
    (they must come from import_repo, i.e. from a commit)."""
    tracked = [rel for rel in paths if git(src, "ls-files", "--", rel).strip()]
    if tracked:  # checked before anything is written
        raise ValueError(f"{tracked[0]} is tracked in {src}; import it from a commit with import_repo")
    prov, arts = [], []
    for rel in paths:
        source = src / rel
        meta = {"source_id": source_id, "source_url": source_url, "commit": f"working-tree {mtime_utc(source)}",
                "source_path": rel}
        p, a = place(source.read_bytes(), rel, os.access(source, os.X_OK), meta, dest, staging)
        prov += p
        arts += a
    write_rows(provenance, prov, FIELDS)
    write_rows(artifacts, arts, ARTIFACT_FIELDS)
    return prov + arts


def import_dir(src: Path, dest: Path, source_id: str, source_url: str, exclude: list[str] | None = None,
               renames: dict[str, str] | None = None, only: set[str] | None = None,
               provenance: Path = PROVENANCE, artifacts: Path = ARTIFACTS, staging: Path = STAGING) -> list[dict]:
    """Copy a plain folder (no git; '.DS_Store' skipped); commit field 'folder-copy <mtime UTC>'. only: if given, the
    source-relative paths to take (everything else skipped)."""
    prov, arts = [], []
    for path in sorted(p for p in src.rglob("*") if p.is_file() and p.name != ".DS_Store"):
        rel = path.relative_to(src).as_posix()
        if excluded(rel, exclude or []) or (only is not None and rel not in only):
            continue
        meta = {"source_id": source_id, "source_url": source_url, "commit": f"folder-copy {mtime_utc(path)}",
                "source_path": rel}
        p, a = place(path.read_bytes(), renamed(rel, renames or {}), os.access(path, os.X_OK), meta, dest, staging)
        prov += p
        arts += a
    write_rows(provenance, prov, FIELDS)
    write_rows(artifacts, arts, ARTIFACT_FIELDS)
    return prov + arts


def write_rows(path: Path, rows: list[dict], fields: list[str]) -> None:
    """Append rows to a ledger CSV (header written once; an existing header must match)."""
    if not rows:
        return
    if path.exists():
        with open(path, newline="") as f:
            header = next(csv.reader(f), None)
        if header != fields:
            raise ValueError(f"{path} header {header} differs from {fields}")
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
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
    print(f"{len(rows)} files imported into {a.dest} ({sum(int(r['bytes']) for r in rows) / 1e6:.1f} MB)")
    for s in subs:
        print(f"submodule (add separately): {s.path} @ {s.oid}")


if __name__ == "__main__":
    main(sys.argv[1:])
