"""Build (on the Mac) and verify (on Kaggle) the private code bundle: our repo, the pinned upstream, checkpoints.

Why: Kaggle notebooks get our code without any GitHub token, and the authors' checkpoints sit behind a Hugging
Face gate that only the owner's login can open. The bundle is made from a clean commit; MANIFEST.json lists the
SHA-256 of every file, so a notebook can prove it runs exactly that commit, the pinned upstream and the official
checkpoints before using a minute of GPU.

Layout (uploaded with `kaggle datasets create -r tar -t`: folders kept, tabular files left untouched):
  repo/ (git archive of HEAD + REPO_COMMIT)   upstream/ (git archive of the pinned commit)
  checkpoints/<official folder name>/epoch_15.pth   MANIFEST.json   dataset-metadata.json
Kaggle decompresses uploaded archives (seen 2026-11-22: upstream's bpe_simple_vocab_16e6.txt.gz arrived as .txt,
which the tokenizer cannot open). So compressed files are stored with an extra ".raw" suffix, and notebooks run
`materialize` (copy to local disk, original names back, every hash re-checked) before using the bundle.
"""

import argparse
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

from . import protocol
from .upstream import REPO_ROOT, sha256_file, verify_tree

KAGGLE_USER = "nanonanite"  # owner's Kaggle account (verified 2026-11-22, KNOWLEDGE §5)
DATASET_SLUG = "adaptclip-repro-code"
MANIFEST_KIND = "adaptclip-repro-code-bundle"
RAW_SUFFIX = ".raw"
# file endings Kaggle may unpack on upload; such files are stored as <name>.raw
ARCHIVE_SUFFIXES = (".gz", ".tgz", ".zip", ".tar", ".xz", ".bz2", ".7z")


def _git(*args: str, cwd: Path = REPO_ROOT) -> bytes:
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True).stdout


# Committed run records (outputs/) are never read on Kaggle (data manifests are found outside the bundle), but their
# ~5,000 small files made each session's bundle check slow: 58 s at gpu1, 591 s at gpu7-v2, 846 s at data3-v1
# (STATUS.json phase times). They stay in git and are left out of the bundle's repo/ copy.
REPO_EXCLUDE = ("outputs",)


def _extract_git_archive(cwd: Path, ref: str, dest: Path, exclude: tuple[str, ...] = ()) -> None:
    """Extract `git archive <ref>` into dest (tracked files only, exactly as committed), minus top-level folders
    named in `exclude`."""
    with tarfile.open(fileobj=io.BytesIO(_git("archive", "--format=tar", ref, cwd=cwd))) as tar:
        members = [m for m in tar.getmembers() if m.name.split("/")[0] not in exclude]
        tar.extractall(dest, members=members, filter="data")


def build(out: Path, checkpoint_files: dict[str, Path] | None = None) -> dict:
    """Write the bundle folder `out`; `checkpoint_files` overrides the HF download (tests)."""
    if out.exists():
        raise FileExistsError(f"{out} exists; build the bundle in a fresh folder")
    if _git("status", "--porcelain").strip():
        raise RuntimeError("our repo has uncommitted changes; commit first (the bundle must be one exact commit)")
    commit = _git("rev-parse", "HEAD").decode().strip()
    _extract_git_archive(REPO_ROOT, commit, out / "repo", exclude=REPO_EXCLUDE)
    (out / "repo" / "REPO_COMMIT").write_text(commit + "\n")  # read by runner.repo_commit() on Kaggle
    _extract_git_archive(REPO_ROOT / "third_party" / "AdaptCLIP", protocol.UPSTREAM_SHA, out / "upstream")
    verify_tree(out / "upstream")
    for train in protocol.DATASETS:
        src = (checkpoint_files or {}).get(train) or _download_checkpoint(train)
        digest = sha256_file(src)
        if digest != protocol.CHECKPOINT_SHA256[train]:
            raise ValueError(f"{train} checkpoint SHA-256 {digest} != Hub value {protocol.CHECKPOINT_SHA256[train]}")
        dst = out / "checkpoints" / protocol.checkpoint_dirname(train) / f"epoch_{protocol.EPOCHS}.pth"
        dst.parent.mkdir(parents=True)
        dst.write_bytes(src.read_bytes())
    files = {str(p.relative_to(out)): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()}
    stored_as = {}
    for name in files:  # hide archive endings from Kaggle's automatic unpacking
        if name.endswith(ARCHIVE_SUFFIXES):
            (out / name).rename(out / (name + RAW_SUFFIX))
            stored_as[name] = name + RAW_SUFFIX
    manifest = {"kind": MANIFEST_KIND, "repo_commit": commit, "upstream_commit": protocol.UPSTREAM_SHA,
                "hf_revision": protocol.HF_REVISION, "files": files, "stored_as": stored_as}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (out / "dataset-metadata.json").write_text(json.dumps({
        "title": DATASET_SLUG, "id": f"{KAGGLE_USER}/{DATASET_SLUG}", "licenses": [{"name": "GPL-2.0"}],
        "subtitle": "Private: AdaptCLIP-Repro code, pinned upstream and official checkpoints",
    }, indent=1) + "\n")
    return manifest


def _download_checkpoint(train: str) -> Path:
    """Official checkpoint via the owner's Hugging Face login (token read by huggingface_hub, never by us)."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415  (only needed on the Mac)

    return Path(hf_hub_download(protocol.HF_REPO, protocol.hf_checkpoint_path(train), revision=protocol.HF_REVISION))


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
    `materialize`, where the original names are back.
    """
    manifest = json.loads((root / "MANIFEST.json").read_text())
    where = {f: f if materialized else manifest["stored_as"].get(f, f) for f in manifest["files"]}
    present = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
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
    local_files = {str(p.relative_to(local)): p.stat().st_size for p in local.rglob("*") if p.is_file()}
    local_files.pop("dataset-metadata.json", None)  # metadata, not stored as a file by Kaggle
    problems = [f"missing on Kaggle: {f}" for f in sorted(set(local_files) - set(remote))]
    problems += [f"extra on Kaggle: {f}" for f in sorted(set(remote) - set(local_files))]
    problems += [f"size differs: {f}" for f in local_files if f in remote and remote[f] != local_files[f]]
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
    """CLI: `build --out DIR` on the Mac (then the owner approves the upload); `verify --root DIR` anywhere."""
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
        print(f"upload (needs the owner's OK): scripts/kaggle.sh datasets create -p {args.out} -r tar -t")
    elif args.cmd == "verify":
        print("bundle OK:", verify(args.root)["repo_commit"])
    else:
        problems = check_remote(args.root, remote_listing())
        if problems:
            raise SystemExit("uploaded bundle differs from the local one:\n  " + "\n  ".join(problems))
        print("uploaded bundle matches the local one (names and sizes)")


if __name__ == "__main__":
    main()
