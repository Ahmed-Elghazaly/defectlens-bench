"""Python 3.11-3.13 AST/syntax compatibility, notebook validation, bundle sync, and workspace immutability tests."""

from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import os
import py_compile
import subprocess
import tokenize
import zlib
from typing import List

import nbformat
import pytest

_SCRATCH_PRE_HASHES = os.path.join(
    r"C:\Users\Ahmed Ayman\.gemini\antigravity\brain\90218e67-d0de-4cf0-a9d9-b465aa180051\scratch",
    "phase1_pre_hashes.json",
)


def _strip_notebook_magics(src: str) -> str:
    out_lines: List[str] = []
    for ln in src.splitlines():
        s = ln.lstrip()
        if s.startswith("%") or s.startswith("!"):
            out_lines.append("# MAGIC_STRIPPED: " + ln)
        else:
            out_lines.append(ln)
    return "\n".join(out_lines)


def _check_no_pep701_fstrings(src: str, filename: str) -> None:
    """Verify no Python 3.12+ PEP 701 backslashes or nested same-quote delimiters inside f-strings."""
    # Check AST f-strings AND tokenize FSTRING_START tokens when running on 3.12+
    tree = ast.parse(src, filename=filename, feature_version=(3, 11))
    # Inspect JoinedStrFormattedValues / source slices for backslashes inside {...}
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            seg = ast.get_source_segment(src, node)
            if seg and "\\" in seg:
                # Extract {...} spans crudely for JoinedStr FormattedValue source
                for val in node.values:
                    if isinstance(val, ast.FormattedValue):
                        v_seg = ast.get_source_segment(src, val.value)
                        if v_seg and "\\" in v_seg:
                            raise AssertionError(f"PEP 701 backslash inside f-string expr in {filename}: {v_seg!r}")
    # Tokenize check ensures no FSTRING_MIDDLE/inner quotes conflict on Python 3.11
    toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    fstring_start_tok = getattr(tokenize, "FSTRING_START", None)
    if fstring_start_tok is not None:
        depth = 0
        outer_quote = None
        for tok in toks:
            if tok.type == fstring_start_tok:
                if depth == 0:
                    outer_quote = tok.string.lstrip("fFrRuU")
                depth += 1
            elif tok.type == getattr(tokenize, "FSTRING_END", -999):
                depth = max(0, depth - 1)
                if depth == 0:
                    outer_quote = None
            elif depth > 0 and tok.type == tokenize.STRING and outer_quote:
                inner_q = tok.string.lstrip("fFrRuUbB")
                if inner_q.startswith(outer_quote[0]) and outer_quote in (inner_q[: len(outer_quote)],):
                    raise AssertionError(
                        f"PEP 701 nested same-quote string {tok.string!r} inside f-string in {filename}:{tok.start[0]}"
                    )


def _collect_py_files(root_dir: str) -> List[str]:
    res: List[str] = []
    for dp, _, fns in os.walk(root_dir):
        if "__pycache__" in dp:
            continue
        for fn in sorted(fns):
            if fn.endswith(".py"):
                res.append(os.path.join(dp, fn))
    return sorted(res)


def test_python_311_compatibility_src_v2_and_tests_v2(workspace_root, tmp_path):
    files = _collect_py_files(os.path.join(workspace_root, "src_v2")) + _collect_py_files(
        os.path.join(workspace_root, "tests_v2")
    )
    assert len(files) >= 12
    for idx, fp in enumerate(files):
        src = open(fp, "r", encoding="utf-8").read()
        ast.parse(src, filename=fp, feature_version=(3, 11))
        _check_no_pep701_fstrings(src, fp)
        py_compile.compile(fp, cfile=str(tmp_path / f"mod_{idx}.pyc"), doraise=True)


def test_notebooks_v2_valid_defaults_py311_and_zero_bundle_drift(workspace_root, tmp_path):
    nb_names = (
        "MRAD_v2_backfill_cpu.ipynb",
        "MRAD_v2_eval_all_heads_gpu.ipynb",
        "MRAD_v2_improved_gpu.ipynb",
        "MRAD_v2_master_export_cpu.ipynb",
    )
    for name in nb_names:
        nb_path = os.path.join(workspace_root, "KAGGLE_READY_V2", name)
        assert os.path.isfile(nb_path), f"Missing v2 notebook: {nb_path}"
        nb = nbformat.read(nb_path, as_version=4)
        nbformat.validate(nb)

        found_dry_run = False
        found_diag = False
        src_bundle = None

        for ci, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            cleaned = _strip_notebook_magics(cell.source)
            cell_id = f"{name}#cell_{ci}"
            tree = ast.parse(cleaned, filename=cell_id, feature_version=(3, 11))
            _check_no_pep701_fstrings(cleaned, cell_id)

            cf = tmp_path / f"{name}_cell_{ci}.py"
            cf.write_text(cleaned, encoding="utf-8")
            py_compile.compile(str(cf), cfile=str(tmp_path / f"{name}_cell_{ci}.pyc"), doraise=True)

            # Assert no un-interpolated doubled-brace set-dict bugs like `AUX_CONTEXTS = {{}}`
            for node in ast.walk(tree):
                if isinstance(node, ast.Set):
                    for elt in node.elts:
                        assert not isinstance(elt, (ast.Dict, ast.Set, ast.List)), (
                            f"Un-interpolated doubled-brace literal in {cell_id}:{node.lineno}"
                        )

            for node in tree.body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    var = node.targets[0].id
                    if var == "DRY_RUN":
                        val = ast.literal_eval(node.value)
                        assert val is False, f"{name} MUST ship with DRY_RUN = False, got {val!r}"
                        found_dry_run = True
                    elif var == "RUN_DIAGNOSTICS":
                        val = ast.literal_eval(node.value)
                        assert val is False, f"{name} MUST ship with RUN_DIAGNOSTICS = False, got {val!r}"
                        found_diag = True
                    elif var == "_EMBEDDED_SRC_V2_BUNDLE":
                        src_bundle = ast.literal_eval(node.value)

        assert found_dry_run, f"{name} missing literal DRY_RUN = False assignment"
        assert found_diag, f"{name} missing literal RUN_DIAGNOSTICS = False assignment"
        assert isinstance(src_bundle, dict) and len(src_bundle) >= 10

        for rel_path, entry in src_bundle.items():
            disk_p = os.path.join(workspace_root, *rel_path.split("/"))
            assert os.path.isfile(disk_p), f"Bundled file missing on disk: {rel_path}"
            disk_bytes = open(disk_p, "rb").read()
            emb_bytes = zlib.decompress(base64.b64decode(entry["zlib_b64"]))
            # defectlens-bench: the bundles were built on Windows (CRLF line endings) and the repo keeps the GitHub copy
            # (LF). The stored hash checks the embedded bytes; drift = any difference beyond line endings.
            assert hashlib.sha256(emb_bytes).hexdigest() == entry["sha256"]
            norm = lambda b: b.replace(b"\r\n", b"\n")  # noqa: E731
            assert norm(emb_bytes) == norm(disk_bytes), f"Bundle drift detected in {name}: {rel_path}"


def test_immutable_workspace_byte_identical(workspace_root):
    # 1. ref_repo_1fedf0e clean at pinned commit
    ref_dir = os.path.join(workspace_root, "ref_repo_1fedf0e")
    head = subprocess.check_output(["git", "-C", ref_dir, "rev-parse", "HEAD"], text=True).strip()
    assert head == "1fedf0e613343bdfa525889c800454c41b0394f7"
    st = subprocess.check_output(["git", "-C", ref_dir, "status", "--porcelain"], text=True).strip()
    assert st == "", f"ref_repo_1fedf0e is not clean: {st!r}"

    # 2. Check all snapshotted immutable dirs against pre-Phase-1 SHA-256 snapshot
    if not os.path.isfile(_SCRATCH_PRE_HASHES):
        pytest.skip("Pre-Phase-1 hash snapshot not found in scratch")
    pre = json.load(open(_SCRATCH_PRE_HASHES, "r", encoding="utf-8"))
    for rel, info in pre.items():
        fp = os.path.join(workspace_root, *rel.split("/"))
        assert os.path.isfile(fp), f"Immutable file missing: {rel}"
        got = hashlib.sha256(open(fp, "rb").read()).hexdigest()
        assert got == info["sha256"], f"Immutable file modified: {rel}"
