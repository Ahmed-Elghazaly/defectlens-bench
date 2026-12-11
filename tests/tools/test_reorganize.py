"""Tests for tools/reorganize.py on a throwaway repo with ledgers and a staging folder."""

from __future__ import annotations

import csv
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("reorganize", ROOT / "tools" / "reorganize.py")
ro = importlib.util.module_from_spec(spec)
sys.modules["reorganize"] = ro
spec.loader.exec_module(ro)

PROV = ["dest_path", "source_id", "source_url", "commit", "source_path", "sha256", "bytes", "transform"]
ART = ["dest_path", "sha256", "bytes", "source_id", "source_url", "commit", "source_path", "hf_repo", "uploaded"]
ADA = ["dest_path", "date", "reason"]


def run(cwd: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=env).stdout


def rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def put(path: Path, fields: list[str], data: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(data)


@pytest.fixture
def repo(tmp_path):
    root, stage = tmp_path / "repo", tmp_path / "stage"
    root.mkdir()
    run(root, "init", "-q", "-b", "main")
    files = {"m/old/a.txt": "a\n", "m/old/sub/b.txt": "b\n", "m/old/nb.stripped.ipynb": "{}\n", "m/keep.txt": "k\n",
             "m/new_file.py": "x = 1\n", "m/v0/r.csv": "1\n"}
    for p, t in files.items():
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        (root / p).write_text(t)
    for p in ("m/old/big.npz", "m/old/nb.ipynb", "m/v0/w.pth"):
        (stage / p).parent.mkdir(parents=True, exist_ok=True)
        (stage / p).write_bytes(b"big")
    meta = {"source_id": "s", "source_url": "u", "commit": "c", "sha256": "h", "bytes": "1"}
    put(root / "ledgers/PROVENANCE.csv", PROV,
        [{"dest_path": p, **meta, "source_path": "src/" + p, "transform": ""} for p in files if p != "m/new_file.py"]
        + [])
    prov = rows(root / "ledgers/PROVENANCE.csv")
    for r in prov:
        if r["dest_path"] == "m/old/nb.stripped.ipynb":
            r["transform"] = "strip-outputs of m/old/nb.ipynb"
    put(root / "ledgers/PROVENANCE.csv", PROV, prov)
    put(root / "ledgers/ARTIFACTS.csv", ART,
        [{"dest_path": p, **meta, "source_path": "src/" + p, "hf_repo": "r", "uploaded": "2026-12-11"}
         for p in ("m/old/big.npz", "m/old/nb.ipynb", "m/v0/w.pth")])
    put(root / "ledgers/ADAPTATIONS.csv", ADA,
        [{"dest_path": "m/old/a.txt", "date": "d", "reason": "fixed"}, {"dest_path": "m/new_file.py", "date": "d",
                                                                         "reason": "created"}])
    run(root, "add", "-A")
    run(root, "commit", "-q", "-m", "c")
    return root, stage


def test_moves_a_folder_with_git_files_big_files_and_ledger_rows(repo):
    root, stage = repo
    out = ro.apply(root, stage, [("m/old", "m/new")], [])
    assert out == {"moved": 5, "removed": 0}  # 3 git files + 2 big files
    assert (root / "m/new/sub/b.txt").read_text() == "b\n" and not (root / "m/old").exists()
    assert (stage / "m/new/big.npz").read_bytes() == b"big" and not (stage / "m/old").exists()
    assert "m/new/a.txt" in run(root, "ls-files")
    prov = {r["dest_path"]: r for r in rows(root / "ledgers/PROVENANCE.csv")}
    assert prov["m/new/sub/b.txt"]["source_path"] == "src/m/old/sub/b.txt"  # where it came from is kept
    assert prov["m/new/nb.stripped.ipynb"]["transform"] == "strip-outputs of m/new/nb.ipynb"
    arts = {r["dest_path"]: r for r in rows(root / "ledgers/ARTIFACTS.csv")}
    assert arts["m/new/big.npz"]["uploaded"] == ""  # must be synced and checked again
    assert arts["m/v0/w.pth"]["uploaded"] == "2026-12-11"  # untouched rows keep their mark
    assert {r["dest_path"] for r in rows(root / "ledgers/ADAPTATIONS.csv")} == {"m/new/a.txt", "m/new_file.py"}


def test_renames_one_file_and_moves_an_adaptations_only_file(repo):
    root, stage = repo
    ro.apply(root, stage, [("m/old/nb.ipynb", "m/nb/run.ipynb"), ("m/new_file.py", "m/code/new_file.py")], [])
    assert (stage / "m/nb/run.ipynb").exists()
    assert (root / "m/code/new_file.py").exists()
    assert "m/code/new_file.py" in {r["dest_path"] for r in rows(root / "ledgers/ADAPTATIONS.csv")}


def test_removal_writes_full_provenance_to_removed_csv(repo):
    root, stage = repo
    out = ro.apply(root, stage, [], [("m/v0", "older run", "m/old")], date="2026-12-11")
    assert out == {"moved": 0, "removed": 2}
    assert not (root / "m/v0/r.csv").exists() and not (stage / "m/v0/w.pth").exists()
    assert "m/v0/r.csv" not in run(root, "ls-files")
    rem = {r["dest_path"]: r for r in rows(root / "ledgers/REMOVED.csv")}
    assert rem["m/v0/r.csv"]["stored"] == "git" and rem["m/v0/w.pth"]["stored"] == "hf"
    assert rem["m/v0/w.pth"]["source_path"] == "src/m/v0/w.pth"
    assert rem["m/v0/r.csv"]["reason"] == "older run" and rem["m/v0/r.csv"]["superseded_by"] == "m/old"
    assert "m/v0/r.csv" not in {r["dest_path"] for r in rows(root / "ledgers/PROVENANCE.csv")}
    assert "m/v0/w.pth" not in {r["dest_path"] for r in rows(root / "ledgers/ARTIFACTS.csv")}


def test_removed_csv_is_appended_not_replaced(repo):
    root, stage = repo
    ro.apply(root, stage, [], [("m/v0/r.csv", "r1", "x")])
    ro.apply(root, stage, [], [("m/v0/w.pth", "r2", "y")])
    assert [r["reason"] for r in rows(root / "ledgers/REMOVED.csv")] == ["r1", "r2"]


def test_removing_an_adapted_file_drops_its_adaptation_row(repo):
    root, stage = repo
    ro.apply(root, stage, [], [("m/old/a.txt", "dup", "m/keep.txt")])
    assert "m/old/a.txt" not in {r["dest_path"] for r in rows(root / "ledgers/ADAPTATIONS.csv")}
    assert [r["dest_path"] for r in rows(root / "ledgers/REMOVED.csv")] == ["m/old/a.txt"]


def test_fetched_local_copy_of_a_big_file_moves_along(repo):
    root, stage = repo
    (root / "m/old/big.npz").write_bytes(b"big")  # what fetch_artifacts would have put there (git-ignored)
    ro.apply(root, stage, [("m/old/big.npz", "m/x/big.npz")], [])
    assert (root / "m/x/big.npz").exists() and not (root / "m/old/big.npz").exists()


def test_swapping_two_paths_works(repo):
    root, stage = repo
    ro.apply(root, stage, [("m/keep.txt", "m/v0/r.csv"), ("m/v0/r.csv", "m/keep.txt")], [])
    assert (root / "m/keep.txt").read_text() == "1\n" and (root / "m/v0/r.csv").read_text() == "k\n"


@pytest.mark.parametrize("moves, removals, msg", [
    ([("m/nothing", "m/x")], [], "no ledger knows"),
    ([("m/keep.txt", "m/old/a.txt")], [], "already taken"),
    ([("m/keep.txt", "m/z.txt"), ("m/v0/r.csv", "m/z.txt")], [], "two files sent to"),
    ([("m/keep.txt", "m/z.txt")], [("m/keep.txt", "r", "x")], "used twice"),
    ([], [("m/ghost.txt", "r", "x")], "no ledger knows"),
])
def test_a_bad_plan_changes_nothing(repo, moves, removals, msg):
    root, stage = repo
    before = {p: (root / p).read_bytes() for p in ("ledgers/PROVENANCE.csv", "ledgers/ARTIFACTS.csv")}
    tree = sorted(p.relative_to(root.parent).as_posix() for p in root.parent.rglob("*") if ".git/" not in p.as_posix())
    with pytest.raises(ValueError, match=msg):
        ro.apply(root, stage, moves, removals)
    assert {p: (root / p).read_bytes() for p in before} == before
    after = sorted(p.relative_to(root.parent).as_posix() for p in root.parent.rglob("*") if ".git/" not in p.as_posix())
    assert after == tree


def test_missing_staging_file_is_refused_before_anything_moves(repo):
    root, stage = repo
    (stage / "m/old/big.npz").unlink()
    with pytest.raises(ValueError, match="file not found"):
        ro.apply(root, stage, [("m/old", "m/new")], [])
    assert (root / "m/old/a.txt").exists()


def test_destination_taken_only_in_staging_is_refused(repo):
    root, stage = repo
    (stage / "m/elsewhere.npz").write_bytes(b"x")
    with pytest.raises(ValueError, match="already taken"):
        ro.apply(root, stage, [("m/old/big.npz", "m/elsewhere.npz")], [])


def test_removed_header_mismatch_is_refused(repo):
    root, stage = repo
    put(root / "ledgers/REMOVED.csv", ["dest_path", "other"], [])
    with pytest.raises(ValueError, match="header"):
        ro.apply(root, stage, [], [("m/v0/r.csv", "r", "x")])


def test_removing_a_folder_spares_files_the_plan_moves_out_of_it(repo):
    root, stage = repo
    out = ro.apply(root, stage, [("m/old/sub/b.txt", "m/b.txt")], [("m/old", "older", "m/keep.txt")])
    assert out == {"moved": 1, "removed": 4}
    assert (root / "m/b.txt").read_text() == "b\n" and not (root / "m/old").exists()
    assert "m/old/sub/b.txt" not in {r["dest_path"] for r in rows(root / "ledgers/REMOVED.csv")}


def test_naming_one_file_both_moved_and_removed_is_refused(repo):
    root, stage = repo
    with pytest.raises(ValueError, match="used twice"):
        ro.apply(root, stage, [("m/keep.txt", "m/k2.txt")], [("m/keep.txt", "r", "x")])
