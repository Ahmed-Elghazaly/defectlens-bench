"""Upload staged artifacts to the Hugging Face store, verify them there by hash, and mark them uploaded in the ledger.

What: the rows of ledgers/ARTIFACTS.csv with an empty `uploaded` field (optionally only under given path prefixes)
are uploaded from the staging folder (../defectlens-bench-artifacts/<dest_path>, written by tools/import_git.py)
in one commit per Hugging Face repo (HfApi.create_commit; path in the repo = dest_path, as for every earlier row).
Before uploading, each staged copy must have the recorded SHA-256. After uploading, each file is checked on the Hub
without downloading it: HfApi.get_paths_info gives its size and, for LFS / Xet files, its SHA-256; a small file
kept in git is checked by its git blob id (SHA-1 of b"blob <size>\\0" + content, from the staged copy). Verified rows
get `uploaded` = today (UTC); nothing else in the ledger changes. `--verify-all` checks every row already marked
uploaded the same way (no upload).
Why: the big files exist only in staging until uploaded; a row is marked uploaded only after the Hub holds the
exact bytes, so tools/fetch_artifacts.py can always bring them back.
Usage: python tools/upload_artifacts.py [PREFIX ...] [--dry-run] [--verify-all]
Authentication: the local Hugging Face login or the HF_TOKEN environment variable (never a token on the command line).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "ledgers" / "ARTIFACTS.csv"
STAGING = ROOT.parent / "defectlens-bench-artifacts"
BATCH = 500  # paths per get_paths_info request


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_id(path: Path) -> str:
    """git's object id of a file's content (what the Hub reports as blob_id for files kept in git, not LFS)."""
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def read_rows(path: Path = ARTIFACTS) -> tuple[list[str], list[dict]]:
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def write_rows(path: Path, fields: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)  # csv default CRLF, as tools/import_git.py writes it
        w.writeheader()
        w.writerows(rows)


def check_staged(rows: list[dict], staging: Path = STAGING) -> list[str]:
    """Problems with the staged copies of rows about to be uploaded (missing, other size, other SHA-256)."""
    bad = []
    for r in rows:
        p = staging / r["dest_path"]
        if not p.is_file():
            bad.append(f"{r['dest_path']}: not in staging")
        elif p.stat().st_size != int(r["bytes"]) or sha256(p) != r["sha256"]:
            bad.append(f"{r['dest_path']}: staged copy differs from the ledger")
    return bad


def lfs_sha256(info) -> str | None:
    lfs = getattr(info, "lfs", None)
    if lfs is None:
        return None
    return lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)


def verify(api, rows: list[dict], staging: Path = STAGING) -> list[str]:
    """Problems of rows on the Hub (absent, other size, other hash). One request per BATCH paths and repo."""
    bad = []
    by_repo: dict[str, list[dict]] = {}
    for r in rows:
        by_repo.setdefault(r["hf_repo"], []).append(r)
    for repo, rs in by_repo.items():
        for i in range(0, len(rs), BATCH):
            part = rs[i:i + BATCH]
            infos = {x.path: x for x in api.get_paths_info(repo, [r["dest_path"] for r in part], repo_type="dataset")}
            for r in part:
                info = infos.get(r["dest_path"])
                if info is None or getattr(info, "size", None) is None:
                    bad.append(f"{r['dest_path']}: not on the Hub")
                    continue
                if int(info.size) != int(r["bytes"]):
                    bad.append(f"{r['dest_path']}: {info.size} bytes on the Hub, {r['bytes']} in the ledger")
                    continue
                sha = lfs_sha256(info)
                if sha is not None:
                    if sha != r["sha256"]:
                        bad.append(f"{r['dest_path']}: SHA-256 on the Hub differs from the ledger")
                elif (staging / r["dest_path"]).is_file():
                    if info.blob_id != git_blob_id(staging / r["dest_path"]):
                        bad.append(f"{r['dest_path']}: git blob id on the Hub differs from the staged copy")
                else:
                    bad.append(f"{r['dest_path']}: kept in git on the Hub and no staged copy to compare")
    return bad


def upload(api, rows: list[dict], staging: Path = STAGING) -> None:
    from huggingface_hub import CommitOperationAdd

    by_repo: dict[str, list[dict]] = {}
    for r in rows:
        by_repo.setdefault(r["hf_repo"], []).append(r)
    for repo, rs in by_repo.items():
        ops = [CommitOperationAdd(path_in_repo=r["dest_path"], path_or_fileobj=str(staging / r["dest_path"]))
               for r in rs]
        api.create_commit(repo_id=repo, repo_type="dataset", operations=ops,
                          commit_message=f"Add {len(ops)} artifacts (tools/upload_artifacts.py)")


def main(argv: list[str], api=None, ledger: Path = ARTIFACTS, staging: Path = STAGING) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("prefixes", nargs="*", help="only rows whose dest_path starts with one of these")
    ap.add_argument("--dry-run", action="store_true", help="check the staged copies and report; upload nothing")
    ap.add_argument("--verify-all", action="store_true", help="verify every uploaded row on the Hub; upload nothing")
    a = ap.parse_args(argv)
    fields, rows = read_rows(ledger)
    chosen = [r for r in rows if not a.prefixes or r["dest_path"].startswith(tuple(a.prefixes))]
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    if a.verify_all:
        done = [r for r in chosen if r["uploaded"]]
        bad = verify(api, done, staging)
        print(f"{len(done)} uploaded rows checked on the Hub: {len(bad)} problems")
        print("\n".join(bad[:50]))
        return 1 if bad else 0
    todo = [r for r in chosen if not r["uploaded"]]
    bad = check_staged(todo, staging)
    print(f"{len(todo)} rows to upload ({sum(int(r['bytes']) for r in todo) / 1e9:.2f} GB); staged copies: "
          f"{len(bad)} problems")
    if bad:
        print("\n".join(bad[:50]))
        return 1
    if a.dry_run or not todo:
        return 0
    upload(api, todo, staging)
    bad = verify(api, todo, staging)
    if bad:
        print("\n".join(bad[:50]))
        return 1
    today = datetime.datetime.now(datetime.UTC).date().isoformat()
    for r in todo:
        r["uploaded"] = today
    write_rows(ledger, fields, rows)
    print(f"{len(todo)} rows uploaded, verified on the Hub by hash and marked {today}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
