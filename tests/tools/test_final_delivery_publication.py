"""Integration tests for final thesis/presentation publication, artifact ledger, and safeguards."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


fa = _load_module("fetch_artifacts_pub_test", ROOT / "tools" / "fetch_artifacts.py")
ua = _load_module("upload_artifacts_pub_test", ROOT / "tools" / "upload_artifacts.py")
pub = _load_module("publish_final_delivery_hf_test", ROOT / "tools" / "publish_final_delivery_hf.py")

EXPECTED_PATHS = (
    "thesis/final-delivery/DefectLens_Thesis_Revised.pdf",
    "thesis/final-delivery/DefectLens_Thesis_Source.zip",
    "thesis/final-delivery/DefectLens_Black_White_Green.pptx",
    "thesis/final-delivery/DefectLens_Black_White_Green.pdf",
    "thesis/final-delivery/SHA256SUMS.txt",
)

FORBIDDEN_SUBSTRINGS = (
    "Response_to_Supervisor",
    "04_Evidence.zip",
    "05_Verification.zip",
    "Presentation_Templates",
    "Black White and Green Minimalist",
)


class FakePrivateHub:
    """In-memory Hugging Face Hub mock supporting private dataset checks and commit operations."""

    def __init__(self, files: dict[str, bytes] | None = None, private: bool = True, lfs: bool = True):
        self.files: dict[str, bytes] = dict(files or {})
        self.private = private
        self.lfs = lfs
        self.commits: list[tuple[str, str, str, list[str]]] = []

    def dataset_info(self, repo_id: str):
        return SimpleNamespace(id=repo_id, private=self.private)

    def get_paths_info(self, repo_id: str, paths: list[str], repo_type: str | None = None):
        assert repo_type == "dataset"
        out = []
        for p in paths:
            if p in self.files:
                d = self.files[p]
                lfs = SimpleNamespace(sha256=hashlib.sha256(d).hexdigest(), size=len(d)) if self.lfs else None
                out.append(
                    SimpleNamespace(
                        path=p,
                        size=len(d),
                        lfs=lfs,
                        blob_id=hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest(),
                    )
                )
        return out

    def create_commit(self, repo_id: str, repo_type: str, operations, commit_message: str):
        assert repo_type == "dataset"
        self.commits.append((repo_id, repo_type, commit_message, [op.path_in_repo for op in operations]))
        for op in operations:
            self.files[op.path_in_repo] = Path(op.path_or_fileobj).read_bytes()


def _make_fake_delivery(tmp_path: Path):
    staging = tmp_path / "staging"
    ledger = tmp_path / "ARTIFACTS.csv"
    fields = [
        "dest_path", "sha256", "bytes", "source_id", "source_url",
        "commit", "source_path", "hf_repo", "uploaded",
    ]
    payloads = {
        "thesis/final-delivery/DefectLens_Thesis_Revised.pdf": b"%PDF-1.5 thesis-final\n",
        "thesis/final-delivery/DefectLens_Thesis_Source.zip": b"PK\x03\x04thesis-source-zip",
        "thesis/final-delivery/DefectLens_Black_White_Green.pptx": b"PK\x03\x04bwg-pptx",
        "thesis/final-delivery/DefectLens_Black_White_Green.pdf": b"%PDF-1.7 bwg-pdf\n",
    }
    lines = []
    for rel, data in payloads.items():
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {Path(rel).name}\n")
    payloads["thesis/final-delivery/SHA256SUMS.txt"] = "".join(lines).encode("utf-8")

    rows = []
    for rel in EXPECTED_PATHS:
        data = payloads[rel]
        dest = staging / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        rows.append(
            {
                "dest_path": rel,
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": str(len(data)),
                "source_id": "team_final_delivery",
                "source_url": "https://github.com/Ahmed-Elghazaly/defectlens-bench/tree/thesis/final-delivery",
                "commit": "thesis/final-delivery",
                "source_path": rel,
                "hf_repo": pub.HF_REPO,
                "uploaded": "",
            }
        )
    ua.write_rows(ledger, fields, rows)
    return staging, ledger, payloads


def test_ledger_registers_exact_five_final_delivery_files():
    rows = fa.read_rows(ROOT / "ledgers" / "ARTIFACTS.csv")
    dests = [r["dest_path"] for r in rows]
    assert len(dests) == len(set(dests)), "Duplicate dest_path entries in ledgers/ARTIFACTS.csv"

    final_rows = [r for r in rows if r["dest_path"].startswith("thesis/final-delivery/")]
    assert tuple(r["dest_path"] for r in final_rows) == EXPECTED_PATHS
    for r in final_rows:
        assert r["hf_repo"] == "DefectDetectionMainOrg/defectlens-bench-artifacts"
        assert len(r["sha256"]) == 64
        assert int(r["bytes"]) > 0
        for bad in FORBIDDEN_SUBSTRINGS:
            assert bad.lower() not in r["dest_path"].lower()


def test_gitignore_covers_all_final_delivery_artifacts():
    for rel in EXPECTED_PATHS:
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "check-ignore", "--no-index", rel],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"{rel} is NOT ignored by .gitignore"


def test_targeted_prefix_fetch_only_retrieves_final_delivery(tmp_path):
    staging, ledger, payloads = _make_fake_delivery(tmp_path)
    all_rows = fa.read_rows(ledger) + [
        {
            "dest_path": "benchmark/results/other/big.npz",
            "sha256": hashlib.sha256(b"other").hexdigest(),
            "bytes": "5",
            "hf_repo": pub.HF_REPO,
        }
    ]
    chosen = [r for r in all_rows if r["dest_path"].startswith("thesis/final-delivery/")]
    assert len(chosen) == 5

    checkout = tmp_path / "clean_checkout"
    checkout.mkdir()
    res = fa.fetch(chosen, root=checkout, staging=staging, download=None)
    assert sorted(res["copied"]) == sorted(EXPECTED_PATHS)
    assert res["missing"] == []
    assert not (checkout / "benchmark").exists()
    for rel, expected_bytes in payloads.items():
        assert (checkout / rel).read_bytes() == expected_bytes


def test_hf_publisher_executes_three_additive_commits_and_reuses_identical(tmp_path):
    staging, ledger, _ = _make_fake_delivery(tmp_path)
    hub = FakePrivateHub(private=True)
    executed = pub.publish(staging=staging, ledger=ledger, api=hub, dry_run=False)
    assert len(executed) == 3
    assert [paths for _, _, _, paths in hub.commits] == [
        [
            "thesis/final-delivery/DefectLens_Thesis_Revised.pdf",
            "thesis/final-delivery/DefectLens_Thesis_Source.zip",
        ],
        [
            "thesis/final-delivery/DefectLens_Black_White_Green.pptx",
            "thesis/final-delivery/DefectLens_Black_White_Green.pdf",
        ],
        [
            "thesis/final-delivery/SHA256SUMS.txt",
        ],
    ]
    with open(ledger, newline="") as f:
        rows = list(csv.DictReader(f))
    assert all(r["uploaded"] for r in rows)

    # Second run sees identical files on Hub and makes zero redundant commits
    executed_again = pub.publish(staging=staging, ledger=ledger, api=hub, dry_run=False)
    assert executed_again == []
    assert len(hub.commits) == 3


def test_hf_publisher_refuses_public_repo_and_conflicts(tmp_path):
    staging, ledger, payloads = _make_fake_delivery(tmp_path)
    public_hub = FakePrivateHub(private=False)
    with pytest.raises(RuntimeError, match="NOT private"):
        pub.publish(staging=staging, ledger=ledger, api=public_hub, dry_run=False)

    conflicting = dict(payloads)
    conflicting["thesis/final-delivery/SHA256SUMS.txt"] = b"corrupted-manifest\n"
    conflict_hub = FakePrivateHub(files=conflicting, private=True)
    with pytest.raises(RuntimeError, match="CONFLICT"):
        pub.publish(staging=staging, ledger=ledger, api=conflict_hub, dry_run=False)
    assert conflict_hub.commits == []


def test_bwg_deck_builder_check_only_passes():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "thesis" / "presentation" / "build_bwg_deck.py"), "--check-only"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "PASS check-only: 39 slides validated" in proc.stdout
    assert "0 tracking codes, 39/39 notes" in proc.stdout


@pytest.mark.parametrize("script", ["thesis/data/make_tables.py", "thesis/data/make_figures.py"])
def test_legacy_thesis_generators_require_explicit_overwrite_flag(script):
    proc = subprocess.run(
        [sys.executable, str(ROOT / script)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "--overwrite-approved" in (proc.stdout + proc.stderr)
