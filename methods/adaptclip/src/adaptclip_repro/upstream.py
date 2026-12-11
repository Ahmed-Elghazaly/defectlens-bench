"""Prepare a runnable copy of the official code: verify it is exactly the pinned commit, then apply our patches.

Why: on Kaggle the code arrives as files in a dataset (no git history), so "is this really 354d9e3?" is answered
by a manifest of SHA-256 hashes of every tracked file at the pinned commit (patches/upstream_manifest.sha256),
made once on the Mac from the submodule. The patched copy is built in a fresh folder; the original is never edited.
"""

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PATCH_DIR = REPO_ROOT / "patches"
MANIFEST = PATCH_DIR / "upstream_manifest.sha256"
PATCH_RECORD = "REPRO_PATCHES.txt"  # written into every prepared copy: '<patch name>:<sha256>' per line


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file, read in 1 MiB chunks (weights are ~1 GB; never load them whole)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(git_checkout: Path, sha: str, out: Path = MANIFEST) -> int:
    """Write '<sha256>  <path>' for every file tracked at commit `sha` (read from git, not the working tree)."""
    names = subprocess.run(
        ["git", "-C", str(git_checkout), "ls-tree", "-r", "--name-only", sha],
        check=True, capture_output=True, text=True,
    ).stdout.split("\n")
    lines = []
    for name in sorted(n for n in names if n):
        blob = subprocess.run(["git", "-C", str(git_checkout), "show", f"{sha}:{name}"], check=True,
                              capture_output=True).stdout
        lines.append(f"{hashlib.sha256(blob).hexdigest()}  {name}")
    out.write_text(f"# upstream commit {sha}\n" + "\n".join(lines) + "\n")
    return len(lines)


def read_manifest(manifest: Path = MANIFEST) -> dict[str, str]:
    """Map relative path -> expected SHA-256 from a manifest file (comment lines start with '#')."""
    entries = {}
    for line in manifest.read_text().splitlines():
        if line and not line.startswith("#"):
            digest, name = line.split("  ", 1)
            entries[name] = digest
    return entries


def verify_tree(root: Path, manifest: Path = MANIFEST) -> None:
    """Raise if any manifest file is missing or differs under `root`. Extra files (caches, .git) are allowed."""
    problems = []
    for name, digest in read_manifest(manifest).items():
        path = root / name
        if not path.is_file():
            problems.append(f"missing: {name}")
        elif sha256_file(path) != digest:
            problems.append(f"changed: {name}")
    if problems:
        raise RuntimeError(f"{root} is not the pinned upstream commit:\n  " + "\n  ".join(problems))


def patch_files(patch_dir: Path = PATCH_DIR) -> list[Path]:
    """Our patches in the order they must be applied (file names start with a 4-digit number)."""
    return sorted(patch_dir.glob("[0-9][0-9][0-9][0-9]-*.patch"))


def prepare(src: Path, dst: Path, patches: list[Path] | None = None, manifest: Path = MANIFEST) -> list[str]:
    """Copy the verified pinned tree `src` to a new folder `dst` and apply `patches`; return the patch records."""
    if dst.exists():
        raise FileExistsError(f"{dst} already exists; use a fresh folder so no old patched code is reused")
    verify_tree(src, manifest)
    names = read_manifest(manifest)
    for name in names:  # copy only the pinned files: no .git link, caches or stray outputs
        (dst / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / name, dst / name)
    records = []
    for patch in patch_files() if patches is None else patches:
        # --check first so a failing patch leaves the tree untouched; plain git apply needs no repository
        for cmd in (["git", "apply", "--check", str(patch)], ["git", "apply", str(patch)]):
            result = subprocess.run(cmd, cwd=dst, capture_output=True, text=True, check=False)
            if result.returncode != 0:
                raise RuntimeError(f"{' '.join(cmd)} failed in {dst}:\n{result.stderr}")
        records.append(f"{patch.name}:{sha256_file(patch)}")
    # the runner reads this file to record which patches the code it ran carried (empty file = unpatched)
    (dst / PATCH_RECORD).write_text("".join(f"{r}\n" for r in records))
    return records


def main() -> None:
    """CLI: `manifest` (Mac, from the submodule) or `prepare` (Kaggle, from the shipped copy)."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest", help="write patches/upstream_manifest.sha256 from a git checkout")
    m.add_argument("--checkout", type=Path, default=REPO_ROOT / "third_party" / "AdaptCLIP")
    m.add_argument("--sha", required=True)
    p = sub.add_parser("prepare", help="verify the pinned tree and build a patched copy")
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--dst", type=Path, required=True)
    p.add_argument("--exclude", nargs="+", default=[], metavar="NNNN",
                   help="leave out these patch numbers, e.g. 0001 (for the G2 equality check)")
    args = parser.parse_args()
    if args.cmd == "manifest":
        print(f"{write_manifest(args.checkout, args.sha)} files written to {MANIFEST}")
    else:
        chosen = [p for p in patch_files() if p.name[:4] not in args.exclude]
        unknown = set(args.exclude) - {p.name[:4] for p in patch_files()}
        if unknown:
            raise SystemExit(f"no such patch number: {sorted(unknown)}")
        for record in prepare(args.src, args.dst, chosen):
            print("applied", record)
        print("ready:", args.dst)


if __name__ == "__main__":
    main()
