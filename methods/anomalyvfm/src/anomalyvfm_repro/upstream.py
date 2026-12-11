"""Prepare runnable copies of the two upstream trees: check each is exactly its pinned commit, then apply our patches.

Why: on Kaggle the code arrives as plain files in a dataset (no git history), so "is this really AnomalyVFM 4da96b4
and RADIO fbd19ec?" is answered by a manifest of SHA-256 hashes of every file tracked at the pinned commit
(patches/<tree>/upstream_manifest.sha256), written once on the Mac from the submodule. Patched copies are built in a
fresh folder; the originals are never edited (AGENTS.md §6). Adapted from AdaptCLIP-Repro's upstream.py (K§6) to
handle two trees.
"""

import argparse
import hashlib
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PATCH_ROOT = REPO_ROOT / "patches"
PATCH_RECORD = "REPRO_PATCHES.txt"  # written into every prepared copy: '<patch name>:<sha256>' per line


@dataclass(frozen=True)
class Tree:
    """One pinned upstream repository: where its submodule lives and which commit it must be."""

    name: str
    url: str
    sha: str

    @property
    def checkout(self) -> Path:
        return REPO_ROOT / "third_party" / self.name

    @property
    def patch_dir(self) -> Path:
        return PATCH_ROOT / self.name

    @property
    def manifest(self) -> Path:
        return self.patch_dir / "upstream_manifest.sha256"


# The pins (K§2, K§3.1; RADIO and dinov2 pins: DECISIONS 2026-11-29). Tests check the submodules agree.
TREES = {
    t.name: t
    for t in (
        Tree("AnomalyVFM", "https://github.com/MaticFuc/AnomalyVFM.git", "4da96b493a0b12e4e380fa5bf6573c126342855c"),
        Tree("RADIO", "https://github.com/NVlabs/RADIO.git", "fbd19ec1e68483482d7d96a59cb639880a8b33ed"),
        # DINOv2 base backbone for the Step A evaluation of the DINOv2 checkpoint (DECISIONS 2026-11-29)
        Tree("dinov2", "https://github.com/facebookresearch/dinov2.git", "7b187bd4df8efce2cbcbbb67bd01532c19bf4c9c"),
    )
}


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file, read in 1 MiB chunks (weights are >1 GB; never load them whole)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(git_checkout: Path, sha: str, out: Path) -> int:
    """Write '<sha256>  <path>' for every file tracked at commit `sha` (read from git objects, not the working tree)."""
    names = subprocess.run(
        ["git", "-C", str(git_checkout), "ls-tree", "-r", "--name-only", "-z", sha],
        check=True, capture_output=True, text=True,
    ).stdout.split("\0")  # -z: names with spaces or commas (RADIO has a font file with a comma) stay intact
    lines = []
    for name in sorted(n for n in names if n):
        blob = subprocess.run(["git", "-C", str(git_checkout), "show", f"{sha}:{name}"], check=True,
                              capture_output=True).stdout
        lines.append(f"{hashlib.sha256(blob).hexdigest()}  {name}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"# upstream commit {sha}\n" + "\n".join(lines) + "\n")
    return len(lines)


def manifest_commit(manifest: Path) -> str:
    """The commit a manifest was written from (its first line)."""
    first = manifest.read_text().splitlines()[0]
    prefix = "# upstream commit "
    if not first.startswith(prefix):
        raise ValueError(f"{manifest}: first line must start with {prefix!r}")
    return first[len(prefix):].strip()


def read_manifest(manifest: Path) -> dict[str, str]:
    """Map relative path -> expected SHA-256 from a manifest file (comment lines start with '#')."""
    entries = {}
    for line in manifest.read_text().splitlines():
        if line and not line.startswith("#"):
            digest, name = line.split("  ", 1)
            entries[name] = digest
    return entries


def verify_tree(root: Path, manifest: Path) -> None:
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


def patch_files(patch_dir: Path) -> list[Path]:
    """The tree's patches in the order they must be applied (file names start with a 4-digit number)."""
    return sorted(patch_dir.glob("[0-9][0-9][0-9][0-9]-*.patch"))


def prepare(src: Path, dst: Path, manifest: Path, patches: list[Path]) -> list[str]:
    """Copy the verified pinned tree `src` to a new folder `dst` and apply `patches`; return the patch records."""
    if dst.exists():
        raise FileExistsError(f"{dst} already exists; use a fresh folder so no old patched code is reused")
    verify_tree(src, manifest)
    for name in read_manifest(manifest):  # copy only the pinned files: no .git link, caches or stray outputs
        (dst / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / name, dst / name)
    records = []
    for patch in patches:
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
    """CLI: `manifest` (Mac, from the submodules) or `prepare` (Kaggle, from the shipped copies)."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest", help="write patches/<tree>/upstream_manifest.sha256 from the submodule")
    m.add_argument("tree", choices=sorted(TREES))
    p = sub.add_parser("prepare", help="verify a pinned tree and build a patched copy")
    p.add_argument("tree", choices=sorted(TREES))
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--dst", type=Path, required=True)
    p.add_argument("--exclude", nargs="+", default=[], metavar="NNNN",
                   help="leave out these patch numbers, e.g. 0001 (for the G2 equality check)")
    args = parser.parse_args()
    tree = TREES[args.tree]
    if args.cmd == "manifest":
        print(f"{write_manifest(tree.checkout, tree.sha, tree.manifest)} files written to {tree.manifest}")
        return
    available = patch_files(tree.patch_dir)
    unknown = set(args.exclude) - {p.name[:4] for p in available}
    if unknown:
        raise SystemExit(f"no such patch number in {tree.name}: {sorted(unknown)}")
    chosen = [p for p in available if p.name[:4] not in args.exclude]
    for record in prepare(args.src, args.dst, tree.manifest, chosen):
        print("applied", record)
    print("ready:", args.dst)


if __name__ == "__main__":
    main()
