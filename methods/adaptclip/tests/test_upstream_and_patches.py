"""The pinned tree is verified by hash, patches apply cleanly, and patches 0002-0004 only add behaviour."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from adaptclip_repro import protocol
from adaptclip_repro.upstream import MANIFEST, PATCH_RECORD, patch_files, prepare, read_manifest, verify_tree

REPO = Path(__file__).resolve().parents[1]


def test_submodule_is_the_pinned_commit():
    # defectlens-bench: the submodule's git dir now sits under the combined repo's .git; ask git for the checked-out commit
    head = subprocess.run(["git", "-C", str(REPO / "third_party" / "AdaptCLIP"), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    assert head == protocol.UPSTREAM_SHA
    assert MANIFEST.read_text().splitlines()[0] == f"# upstream commit {protocol.UPSTREAM_SHA}"


def test_manifest_matches_submodule(upstream_dir):
    verify_tree(upstream_dir)  # raises on any difference
    assert len(read_manifest()) == 113


def test_all_patches_apply_and_are_recorded(patched_dir):
    names = [p.name for p in patch_files()]
    assert names == ["0001-evaluator-reset-metric-state.patch", "0002-test-write-full-csv-image-scores-run-info.patch",
                     "0003-compute-fs-mean-std-import-path.patch", "0004-train-resume-and-epoch-log.patch",
                     "0005-train-feature-cache.patch"]
    recorded = [line.split(":")[0] for line in (patched_dir / PATCH_RECORD).read_text().splitlines()]
    assert recorded == names
    assert "_value(self.auroc" in (patched_dir / "tools" / "effecient_metric.py").read_text()
    assert "--resume_epoch" in (patched_dir / "train.py").read_text()
    assert "--feature_cache" in (patched_dir / "train.py").read_text()


def test_patched_python_files_compile(patched_dir):
    for name in ("test.py", "train.py", "tools/effecient_metric.py", "tools/compute_fs_mean_std.py",
                 "dataset/dataset.py"):
        compile((patched_dir / name).read_text(), name, "exec")


def test_unpatched_copy_has_empty_record(tmp_path, upstream_dir):
    dst = tmp_path / "plain"
    assert prepare(upstream_dir, dst, patches=[]) == []
    assert (dst / PATCH_RECORD).read_text() == ""
    verify_tree(dst)


def test_prepare_refuses_existing_destination(tmp_path, upstream_dir):
    (tmp_path / "exists").mkdir()
    with pytest.raises(FileExistsError):
        prepare(upstream_dir, tmp_path / "exists")


def test_verify_detects_a_changed_and_a_missing_file(tmp_path, upstream_dir):
    dst = tmp_path / "copy"
    prepare(upstream_dir, dst, patches=[])
    (dst / "test.py").write_text("# edited\n")
    (dst / "train.py").unlink()
    with pytest.raises(RuntimeError, match=r"changed: test.py[\s\S]*missing: train.py"):
        verify_tree(dst)


def test_failing_patch_leaves_tree_untouched(tmp_path, upstream_dir):
    bad = tmp_path / "9999-bad.patch"
    bad.write_text("diff --git a/test.py b/test.py\n--- a/test.py\n+++ b/test.py\n@@ -1,1 +1,1 @@\n-nope\n+x\n")
    dst = tmp_path / "copy"
    with pytest.raises(RuntimeError, match="git apply --check"):
        prepare(upstream_dir, dst, patches=[bad])
    shutil.rmtree(dst / "__pycache__", ignore_errors=True)
    verify_tree(dst)  # nothing was modified


def removed_lines(patch: Path) -> list[str]:
    """Lines a patch deletes (starting with a single '-', excluding the '---' file header)."""
    return [line[1:] for line in patch.read_text().splitlines() if line.startswith("-") and not line.startswith("---")]


def test_output_patches_delete_nothing_but_the_loop_header():
    by_name = {p.name[:4]: p for p in patch_files()}
    assert removed_lines(by_name["0002"]) == []  # test.py: only additions -> cannot change a number
    assert removed_lines(by_name["0003"]) == []
    # train.py: the single changed line is the epoch loop, which now starts at start_epoch (0 unless resuming)
    assert [s.strip() for s in removed_lines(by_name["0004"])] == ["for epoch in tqdm(range(args.epoch)):"]


def test_patch_0005_keeps_the_live_encoder_calls_and_the_returned_fields():
    """0005 deletes only lines it re-adds unchanged (indented under `else:` or followed by a new field)."""
    patch = {p.name[:4]: p for p in patch_files()}["0005"].read_text()
    added = [line[1:].strip() for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++")]
    removed = [s.strip() for s in removed_lines({p.name[:4]: p for p in patch_files()}["0005"])]
    assert len(removed) == 3
    assert removed[1:] == [s for s in added if s.startswith(("query_feats, query_patch_feats = model",
                                                             "prompt_feats, prompt_patch_feats = model"))]
    assert removed[0].removesuffix("}") + "," in added  # the batch dict's last line, now followed by prompt_path


def test_patch_0001_changes_only_metric_calls():
    removed = removed_lines(patch_files()[0])
    assert len(removed) == 16
    assert all(re.fullmatch(r"\s+eval_results\[metric\] = self\.\w+\(.+\)\.item\(\)", line) for line in removed)


def test_prepare_cli_exclude(tmp_path, upstream_dir):
    import subprocess
    import sys

    dst = tmp_path / "no0001"
    subprocess.run([sys.executable, "-m", "adaptclip_repro.upstream", "prepare", "--src", str(upstream_dir),
                    "--dst", str(dst), "--exclude", "0001"], check=True, capture_output=True)
    assert [line[:4] for line in (dst / PATCH_RECORD).read_text().splitlines()] == ["0002", "0003", "0004", "0005"]
    assert "_value(self.auroc" not in (dst / "tools" / "effecient_metric.py").read_text()
    bad = subprocess.run([sys.executable, "-m", "adaptclip_repro.upstream", "prepare", "--src", str(upstream_dir),
                          "--dst", str(tmp_path / "x"), "--exclude", "0009"], capture_output=True, text=True)
    assert bad.returncode != 0 and "no such patch" in bad.stderr
