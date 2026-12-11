"""Build (on the Mac) and verify (on Kaggle) the private code bundle: our repo and the two pinned upstream trees.

Why: Kaggle notebooks get our code without a GitHub token. The bundle is made from a clean commit; MANIFEST.json
lists the SHA-256 of every file, so a notebook proves it runs exactly that commit and the pinned AnomalyVFM and
RADIO trees before using a minute of compute. Weights are not in here (D1 puts them in their own dataset).
Adapted from AdaptCLIP-Repro's bundle.py (K§6).

Layout (uploaded with `kaggle datasets create -r tar -t`: folders kept, tabular files left untouched):
  repo/ (git archive of HEAD + REPO_COMMIT)   upstream/AnomalyVFM/   upstream/RADIO/ (git archives of the pins)
  MANIFEST.json   dataset-metadata.json
Kaggle decompresses uploaded archives (AdaptCLIP-Repro, 2026-11-22: a .txt.gz arrived as .txt). Files with archive
endings are therefore stored as <name>.raw, and notebooks run `materialize` (copy to local disk, original names
back, every hash re-checked) before use. No such file exists today; the guard is for future ones.
Licences: AnomalyVFM has none (all rights reserved: private use only), RADIO's licence is non-commercial research
use (its LICENSE file is kept in upstream/RADIO, K§3.1). The dataset stays private.
"""

import argparse
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

from .upstream import REPO_ROOT, TREES, sha256_file, verify_tree

KAGGLE_USER = "nanonanite"  # the owner's Kaggle account (K§4)
DATASET_SLUG = "anomalyvfm-repro-code"
MANIFEST_KIND = "anomalyvfm-repro-code-bundle"
RAW_SUFFIX = ".raw"
ARCHIVE_SUFFIXES = (".gz", ".tgz", ".zip", ".tar", ".xz", ".bz2", ".7z")  # endings Kaggle may unpack on upload


def _git(*args: str, cwd: Path = REPO_ROOT) -> bytes:
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True).stdout


def _extract_git_archive(cwd: Path, ref: str, dest: Path) -> None:
    """Extract `git archive <ref>` into dest (tracked files only, exactly as committed; submodules not included)."""
    with tarfile.open(fileobj=io.BytesIO(_git("archive", "--format=tar", ref, cwd=cwd))) as tar:
        tar.extractall(dest, filter="data")


def hide_archives(root: Path, names: list[str]) -> dict[str, str]:
    """Rename files with archive endings to <name>.raw; return {original: stored}."""
    stored_as = {}
    for name in names:
        if name.endswith(ARCHIVE_SUFFIXES):
            (root / name).rename(root / (name + RAW_SUFFIX))
            stored_as[name] = name + RAW_SUFFIX
    return stored_as


def build(out: Path) -> dict:
    """Write the bundle folder `out` from the clean HEAD commit and the two pinned trees."""
    if out.exists():
        raise FileExistsError(f"{out} exists; build the bundle in a fresh folder")
    if _git("status", "--porcelain").strip():
        raise RuntimeError("our repo has uncommitted changes; commit first (the bundle must be one exact commit)")
    commit = _git("rev-parse", "HEAD").decode().strip()
    _extract_git_archive(REPO_ROOT, commit, out / "repo")
    (out / "repo" / "REPO_COMMIT").write_text(commit + "\n")  # runs record this as their repo commit
    for tree in TREES.values():
        dest = out / "upstream" / tree.name
        _extract_git_archive(tree.checkout, tree.sha, dest)
        verify_tree(dest, tree.manifest)  # exactly the pinned commit's files
    files = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()}
    stored_as = hide_archives(out, list(files))
    manifest = {"kind": MANIFEST_KIND, "repo_commit": commit,
                "upstream": {t.name: t.sha for t in TREES.values()}, "files": files, "stored_as": stored_as}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (out / "dataset-metadata.json").write_text(json.dumps({
        "title": DATASET_SLUG, "id": f"{KAGGLE_USER}/{DATASET_SLUG}", "licenses": [{"name": "other"}],
        "subtitle": "Private: AnomalyVFM-Repro code with pinned AnomalyVFM and RADIO trees",
        "description": "Private reproduction bundle. AnomalyVFM code: no licence (all rights reserved, private use "
                       "only). RADIO code: NVIDIA Source Code License for RADIO (non-commercial research use), "
                       "see upstream/RADIO/LICENSE.",
    }, indent=1) + "\n")
    return manifest


def find_bundle(search_root: Path) -> Path:
    """The single folder under `search_root` holding our MANIFEST.json (Kaggle input paths are not fixed)."""
    hits = [p.parent for p in search_root.rglob("MANIFEST.json")
            if json.loads(p.read_text()).get("kind") == MANIFEST_KIND]
    if len(hits) != 1:
        raise RuntimeError(f"expected one code bundle under {search_root}, found {hits}")
    return hits[0]


def verify(root: Path, materialized: bool = False) -> dict:
    """Raise unless every file exists with its SHA-256 and nothing was added; return the manifest.

    materialized=False checks the stored layout (as uploaded / as Kaggle serves it); True checks a copy made by
    `materialize`, where the original names are back."""
    manifest = json.loads((root / "MANIFEST.json").read_text())
    where = {f: f if materialized else manifest["stored_as"].get(f, f) for f in manifest["files"]}
    present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    expected = set(where.values()) | {"MANIFEST.json", "dataset-metadata.json"}
    problems = [f"missing {w}" for w in sorted(set(where.values()) - present)]
    problems += [f"unexpected {f}" for f in sorted(present - expected)]
    problems += [f"changed {w}" for f, w in where.items()
                 if w in present and sha256_file(root / w) != manifest["files"][f]]
    if problems:
        raise RuntimeError(f"code bundle {root} does not match its manifest: {problems[:10]}")
    return manifest


def materialize(root: Path, dst: Path) -> Path:
    """Copy a verified bundle to a writable folder with original file names, and verify the copy."""
    manifest = verify(root)
    if dst.exists():
        raise FileExistsError(f"{dst} exists; materialize into a fresh folder")
    shutil.copytree(root, dst)
    for original, stored in manifest["stored_as"].items():
        (dst / stored).rename(dst / original)
    verify(dst, materialized=True)
    return dst


def parse_listing(text: str) -> tuple[dict[str, int], str | None]:
    """One page of `kaggle datasets files` output: {name: size} and the next page token (None on the last page)."""
    rows, token = {}, None
    for line in text.splitlines():
        if line.startswith("Next Page Token = "):
            token = line.split(" = ", 1)[1].strip()
            continue
        parts = line.split()
        if len(parts) >= 3 and parts[1].isdigit():  # skips the header, the dashes and any message lines
            rows[parts[0]] = int(parts[1])
    return rows, token


def check_remote(local: Path, remote: dict[str, int]) -> list[str]:
    """Compare the uploaded dataset's {name: size} (all pages) with the local bundle."""
    local_files = {p.relative_to(local).as_posix(): p.stat().st_size for p in local.rglob("*") if p.is_file()}
    local_files.pop("dataset-metadata.json", None)  # metadata, not stored as a file by Kaggle
    problems = [f"missing on Kaggle: {f}" for f in sorted(set(local_files) - set(remote))]
    problems += [f"extra on Kaggle: {f}" for f in sorted(set(remote) - set(local_files))]
    problems += [f"size differs: {f}" for f in sorted(local_files) if f in remote and remote[f] != local_files[f]]
    return problems


def remote_listing() -> dict[str, int]:
    """All pages of the uploaded dataset's file list (the CLI returns at most 200 files per page)."""
    remote, token = {}, None
    while True:
        cmd = [str(REPO_ROOT / "scripts" / "kaggle.sh"), "datasets", "files", f"{KAGGLE_USER}/{DATASET_SLUG}",
               "--page-size", "200"] + (["--page-token", token] if token else [])
        rows, token = parse_listing(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
        remote.update(rows)
        if not token:
            return remote


def main() -> None:
    """CLI: `build --out DIR` on the Mac; `verify --root DIR` anywhere; `remote --root DIR` after an upload."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").add_argument("--out", type=Path, required=True)
    sub.add_parser("verify").add_argument("--root", type=Path, required=True)
    remote = sub.add_parser("remote", help="compare the uploaded dataset's file list with the local bundle")
    remote.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "build":
        manifest = build(args.out)
        print(f"bundle for commit {manifest['repo_commit']}: {len(manifest['files'])} files in {args.out}")
        print(f"upload: scripts/kaggle.sh datasets create -p {args.out} -r tar -t   (version: datasets version)")
    elif args.cmd == "verify":
        print("bundle OK:", verify(args.root)["repo_commit"])
    else:
        problems = check_remote(args.root, remote_listing())
        if problems:
            raise SystemExit("uploaded bundle differs from the local one:\n  " + "\n  ".join(problems))
        print("uploaded bundle matches the local one (names and sizes)")


if __name__ == "__main__":
    main()
