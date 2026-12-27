"""Publish ONLY the allowlisted final delivery deliverables to the private Hugging Face dataset
in three meaningful additive commits, without touching any existing files on the Hub.

Allowlisted destination paths inside DefectDetectionMainOrg/defectlens-bench-artifacts:
  Commit 1:
    thesis/final-delivery/DefectLens_Thesis_Revised.pdf
    thesis/final-delivery/DefectLens_Thesis_Source.zip
  Commit 2:
    thesis/final-delivery/DefectLens_Black_White_Green.pptx
    thesis/final-delivery/DefectLens_Black_White_Green.pdf
  Commit 3:
    thesis/final-delivery/SHA256SUMS.txt   (generated over the 4 deliverables above only)

Safety guarantees:
  - Verifies repository identity and PRIVATE visibility before any write.
  - Inspects existing Hub paths: identical bytes are reused; any differing existing file aborts
    without overwriting; missing files are added via CommitOperationAdd only.
  - Verifies uploaded SHA-256 / git blob IDs on the Hub before updating `uploaded` in ledgers/ARTIFACTS.csv.
  - Requires WRITE or ADMIN permission on DefectDetectionMainOrg (READ-only accounts cannot commit directly to main).

Usage (repo root, after `hf auth login` with a write-enabled token):
  python tools/publish_final_delivery_hf.py --staging-dir /path/to/staging [--dry-run]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import upload_artifacts as ua  # noqa: E402

HF_REPO = "DefectDetectionMainOrg/defectlens-bench-artifacts"
PREFIX = "thesis/final-delivery/"
COMMIT_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Publish final first-term thesis PDF and Overleaf source ZIP",
        (
            "thesis/final-delivery/DefectLens_Thesis_Revised.pdf",
            "thesis/final-delivery/DefectLens_Thesis_Source.zip",
        ),
    ),
    (
        "Publish final Black White Green presentation PPTX and PDF",
        (
            "thesis/final-delivery/DefectLens_Black_White_Green.pptx",
            "thesis/final-delivery/DefectLens_Black_White_Green.pdf",
        ),
    ),
    (
        "Publish verified SHA-256 checksum manifest for final deliverables",
        (
            "thesis/final-delivery/SHA256SUMS.txt",
        ),
    ),
)
ALLOWLIST = tuple(p for _, grp in COMMIT_GROUPS for p in grp)


def verify_private_dataset(api, repo_id: str = HF_REPO) -> None:
    info = api.dataset_info(repo_id)
    if getattr(info, "id", repo_id) != repo_id:
        raise RuntimeError(f"Unexpected dataset repo id: {getattr(info, 'id', None)!r} != {repo_id!r}")
    if not getattr(info, "private", False):
        raise RuntimeError(f"Refusing upload: {repo_id} is NOT private!")


def check_existing_conflicts(api, rows_by_path: dict[str, dict], staging: Path, repo_id: str = HF_REPO) -> set[str]:
    """Return set of allowlisted paths already present on Hub with identical content; raise on conflict."""
    infos = {
        x.path: x
        for x in api.get_paths_info(repo_id, list(ALLOWLIST), repo_type="dataset")
    }
    identical: set[str] = set()
    for dest in ALLOWLIST:
        info = infos.get(dest)
        if info is None or getattr(info, "size", None) is None:
            continue
        r = rows_by_path[dest]
        staged = staging / dest
        if int(info.size) != int(r["bytes"]):
            raise RuntimeError(f"CONFLICT on Hub for {dest}: size {info.size} != local {r['bytes']} (aborted)")
        sha = ua.lfs_sha256(info)
        if sha is not None:
            if sha != r["sha256"]:
                raise RuntimeError(f"CONFLICT on Hub for {dest}: SHA-256 differs from ledger (aborted)")
        else:
            if getattr(info, "blob_id", None) != ua.git_blob_id(staged):
                raise RuntimeError(f"CONFLICT on Hub for {dest}: git blob id differs from staged file (aborted)")
        identical.add(dest)
    return identical


def publish(
    staging: Path,
    ledger: Path = ua.ARTIFACTS,
    api=None,
    dry_run: bool = False,
) -> list[tuple[str, list[str]]]:
    fields, rows = ua.read_rows(ledger)
    rows_by_path = {r["dest_path"]: r for r in rows if r["dest_path"] in ALLOWLIST}
    missing_rows = [p for p in ALLOWLIST if p not in rows_by_path]
    if missing_rows:
        raise RuntimeError(f"Missing allowlisted rows in {ledger}: {missing_rows}")
    for dest, r in rows_by_path.items():
        if r["hf_repo"] != HF_REPO:
            raise RuntimeError(f"Unexpected hf_repo for {dest}: {r['hf_repo']!r}")

    bad = ua.check_staged([rows_by_path[p] for p in ALLOWLIST], staging=staging)
    if bad:
        raise RuntimeError("Staged file validation failed:\n" + "\n".join(bad))

    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()

    verify_private_dataset(api, HF_REPO)
    already_identical = check_existing_conflicts(api, rows_by_path, staging, HF_REPO)

    from huggingface_hub import CommitOperationAdd

    executed: list[tuple[str, list[str]]] = []
    for msg, paths in COMMIT_GROUPS:
        to_add = [p for p in paths if p not in already_identical]
        if not to_add:
            print(f"SKIP (already identical on Hub): {msg}")
            continue
        if dry_run:
            print(f"DRY-RUN commit: {msg} -> {to_add}")
            executed.append((msg, to_add))
            continue
        ops = [
            CommitOperationAdd(path_in_repo=p, path_or_fileobj=str(staging / p))
            for p in to_add
        ]
        api.create_commit(repo_id=HF_REPO, repo_type="dataset", operations=ops, commit_message=msg)
        executed.append((msg, to_add))
        print(f"UPLOADED commit: {msg} -> {to_add}")

    if dry_run:
        return executed

    bad_hub = ua.verify(api, [rows_by_path[p] for p in ALLOWLIST], staging=staging)
    if bad_hub:
        raise RuntimeError("Post-upload Hub verification failed:\n" + "\n".join(bad_hub))

    today = datetime.datetime.now(datetime.UTC).date().isoformat()
    for p in ALLOWLIST:
        rows_by_path[p]["uploaded"] = today
    ua.write_rows(ledger, fields, rows)
    print(f"VERIFIED all {len(ALLOWLIST)} files on {HF_REPO} and marked uploaded={today} in {ledger.name}")
    return executed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--staging-dir", type=Path, required=True,
                    help="Staging root containing thesis/final-delivery/{4 deliverables + SHA256SUMS.txt}")
    ap.add_argument("--ledger", type=Path, default=ua.ARTIFACTS)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    publish(staging=args.staging_dir, ledger=args.ledger, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
