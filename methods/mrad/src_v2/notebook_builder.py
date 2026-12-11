"""Deterministic generator for unified Phase 1 notebooks in KAGGLE_READY_V2/.

Generates (with zero drift against ./src_v2/*.py):
  1. KAGGLE_READY_V2/MRAD_v2_backfill_cpu.ipynb        (Accelerator: None, 0 GPU)
  2. KAGGLE_READY_V2/MRAD_v2_eval_all_heads_gpu.ipynb  (Kaggle T4x2 Internet-OFF & Colab A100/L4/T4)

Enforces shipped defaults DRY_RUN = False and RUN_DIAGNOSTICS = False, and ensures every
code cell passes Python 3.11 ast.parse(..., feature_version=(3, 11)) without PEP 701 syntax.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import zlib
from typing import Any, Dict, List

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_V2_DIR = os.path.join(ROOT, "src_v2")
REF_REPO_DIR = os.path.join(ROOT, "ref_repo_1fedf0e")
OUT_V2_DIR = os.path.join(ROOT, "KAGGLE_READY_V2")

SRC_V2_MODULES: List[str] = [
    "__init__.py",
    "env_utils.py",
    "unified_metrics.py",
    "async_pro.py",
    "backfill_cpu.py",
    "shared_backbone_gate.py",
    "eval_all_heads.py",
    "phase2_splits.py",
    "phase2_retrieval_and_train.py",
    "phase2_eval_and_heatmaps.py",
    "phase3_master_export.py",
    "datasets/__init__.py",
    "datasets/base.py",
    "datasets/adapters.py",
]

REF_REPO_CORE_FILES: List[str] = [
    "AnomalyCLIP_lib/__init__.py",
    "AnomalyCLIP_lib/constants.py",
    "AnomalyCLIP_lib/CLIP.py",
    "AnomalyCLIP_lib/AnomalyCLIP.py",
    "AnomalyCLIP_lib/build_model.py",
    "AnomalyCLIP_lib/lora.py",
    "AnomalyCLIP_lib/model_load.py",
    "AnomalyCLIP_lib/simple_tokenizer.py",
    "AnomalyCLIP_lib/transform.py",
    "AnomalyCLIP_lib/bpe_simple_vocab_16e6.txt.gz",
    "models/__init__.py",
    "models/attention.py",
    "models/mlp.py",
    "models/prompt_learner.py",
    "utils/__init__.py",
    "utils/dataset.py",
    "utils/logger.py",
    "utils/loss.py",
    "utils/metrics.py",
    "utils/transforms.py",
    "mrad.py",
    "test.py",
]


def _pack_files(base_dir: str, rel_prefix: str, rel_paths: List[str]) -> Dict[str, Dict[str, str]]:
    bundle: Dict[str, Dict[str, str]] = {}
    for rel in rel_paths:
        fpath = os.path.join(base_dir, *rel.split("/"))
        with open(fpath, "rb") as f:
            raw = f.read()
        sha = hashlib.sha256(raw).hexdigest()
        b64 = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
        bundle[f"{rel_prefix}/{rel}"] = {"sha256": sha, "zlib_b64": b64}
    return bundle


def _pack_single_file(fpath: str, dst_rel: str) -> Dict[str, Dict[str, str]]:
    with open(fpath, "rb") as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()
    b64 = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    return {dst_rel: {"sha256": sha, "zlib_b64": b64}}


_UNPACK_HELPER_CODE = '''def _unpack_bundle(bundle_dict, base_dir):
    import base64, hashlib, os, sys, zlib
    written, verified = 0, 0
    for rel_path, entry in bundle_dict.items():
        dst = os.path.join(base_dir, *rel_path.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        exp_sha = entry["sha256"]
        if os.path.isfile(dst):
            with open(dst, "rb") as rf:
                got_sha = hashlib.sha256(rf.read()).hexdigest()
            if got_sha == exp_sha:
                verified += 1
                continue
        raw = zlib.decompress(base64.b64decode(entry["zlib_b64"]))
        assert hashlib.sha256(raw).hexdigest() == exp_sha, "Checksum mismatch: " + rel_path
        tmp = dst + ".tmp"
        with open(tmp, "wb") as wf:
            wf.write(raw)
        os.replace(tmp, dst)
        written += 1
    if base_dir not in sys.path:
        sys.path.insert(0, base_dir)
    return written, verified
'''


def build_backfill_cpu_notebook() -> str:
    src_bundle = _pack_files(SRC_V2_DIR, "src_v2", SRC_V2_MODULES)
    tfm_path = os.path.join(ROOT, "audit_phase0", "TABLE_FILL_MATRIX.csv")
    if os.path.isfile(tfm_path):
        src_bundle.update(_pack_single_file(tfm_path, "audit_phase0/TABLE_FILL_MATRIX.csv"))
    bundle_json = json.dumps(src_bundle, indent=2, sort_keys=True)

    cells: List[Any] = []

    cells.append(new_markdown_cell(
        """# MRAD v2 — Phase 1 Zero-GPU Artifact Verification & CPU Image Backfill (`MRAD_v2_backfill_cpu.ipynb`)

**Scope & Compute:** **0.00 GPU hours** (Kaggle Accelerator: **None**, or Colab CPU). Performs read-only SHA-256 verification of attached Kaggle sessions (`ahmed03aymann/mrad-baseline-gpu`, `ahmed03aymann/mrad-reverse-visa-gpu`, `ahmed03aymann/mrad-extra-datasets-groupb-gpu`, `ahmed03aymann/mrad-ksdd2-results`), checks Reverse `VisA` `.meta.json` / `run_manifest.json` provenance, enforces Spec Sec. 4.3 `scores.json` completeness, and backfills the 6 image-level metrics without touching historical artifacts."""
    ))

    # Cell 1: Configuration & Input Discovery Setup
    cells.append(new_code_cell(
        """# === CONFIGURATION & PLATFORM SETUP (0 GPU HOURS) ===
import os

DRY_RUN = False          # Shipped False! Tests set MRAD_V2_DRY_RUN=1 or override DRY_RUN=True on temp copies
RUN_DIAGNOSTICS = False  # Shipped False! When True, runs exploratory F5 k-fusion sweep ('exploratory, test-informed')
EFFECTIVE_DRY_RUN = bool(DRY_RUN or os.environ.get("MRAD_V2_DRY_RUN", "") == "1")

EXP_TAG = "paper_exact_lr5e-4_bce_seed111"
EXPECTED_K = 0.5
COLAB_MODE = "auto"      # 'auto' | 'drive' | 'kagglehub'
USE_KAGGLEHUB_DOWNLOAD = False  # Set True on Colab only if downloading missing Kaggle outputs via kagglehub
DRIVE_INPUT_DIR = "/content/drive/MyDrive/MRAD_v2_inputs"
EXPLICIT_SEARCH_ROOTS = None    # Optional list of explicit folders; None -> auto-discover Kaggle/Colab/Local

EXPECTED_KAGGLE_NOTEBOOK_OUTPUTS = [
    "ahmed03aymann/mrad-baseline-gpu",
    "ahmed03aymann/mrad-reverse-visa-gpu",
    "ahmed03aymann/mrad-extra-datasets-groupb-gpu",
    "ahmed03aymann/mrad-ksdd2-results",
]
print("Config initialized | DRY_RUN:", DRY_RUN, "| EFFECTIVE_DRY_RUN:", EFFECTIVE_DRY_RUN, "| RUN_DIAGNOSTICS:", RUN_DIAGNOSTICS)
"""
    ))

    # Cell 2: Unified src_v2 Materialization & Env/Credential Check
    cells.append(new_code_cell(
        f"""# === MATERIALIZE UNIFIED src_v2/ BUNDLE & CHECK ENVIRONMENT / CREDENTIALS ===
import tempfile

_EMBEDDED_SRC_V2_BUNDLE = {bundle_json}

{_UNPACK_HELPER_CODE}
if EFFECTIVE_DRY_RUN and os.environ.get("MRAD_V2_WORK_DIR"):
    WORK_ROOT = os.path.abspath(os.environ["MRAD_V2_WORK_DIR"])
elif os.path.isdir("/kaggle/working"):
    WORK_ROOT = "/kaggle/working"
elif "COLAB_GPU" in os.environ or os.path.isdir("/content"):
    WORK_ROOT = "/content/mrad_v2_work"
else:
    WORK_ROOT = os.path.abspath(os.getcwd())

os.makedirs(WORK_ROOT, exist_ok=True)
w_cnt, v_cnt = _unpack_bundle(_EMBEDDED_SRC_V2_BUNDLE, WORK_ROOT)
print("[src_v2 bootstrap] root:", WORK_ROOT, "| written:", w_cnt, "| verified:", v_cnt)

from src_v2.env_utils import check_kaggle_credentials, detect_runtime, resolve_search_roots, save_env_info
from src_v2.backfill_cpu import run_cpu_backfill_pipeline

RT = detect_runtime()
OUT_DIR = os.path.join(WORK_ROOT, "outputs", EXP_TAG, "backfill_cpu")
os.makedirs(OUT_DIR, exist_ok=True)
ENV_INFO = save_env_info(os.path.join(OUT_DIR, "env_info.json"), precision="fp32")
CREDS = check_kaggle_credentials()
print("Runtime:", RT, "| Python:", ENV_INFO["python_version"], "| PyTorch:", ENV_INFO["pytorch_version"])
print("Kaggle API creds available:", CREDS["available"], "| Source:", CREDS["source"])
if not CREDS["available"] and RT == "colab":
    print("[COLAB INSTRUCTIONS]", CREDS["instructions"])
"""
    ))

    # Cell 3: Resolve Search Roots (Kaggle / Colab Drive / kagglehub / Dry-Run Synthetic)
    cells.append(new_code_cell(
        """# === RESOLVE SEARCH ROOTS (AND SYNTHETIC FIXTURES IF EFFECTIVE_DRY_RUN=True) ===
if EFFECTIVE_DRY_RUN and os.environ.get("MRAD_V2_DRYRUN_INPUTS"):
    SEARCH_ROOTS = [os.path.abspath(os.environ["MRAD_V2_DRYRUN_INPUTS"])]
elif EFFECTIVE_DRY_RUN:
    # Self-contained synthetic dry-run fixture so CPU nbclient completes cleanly with 0 external downloads
    from src_v2.env_utils import CLIP_SHA256, KNOWN_RUN_B_VISA_SHAS, PINNED_COMMIT, atomic_json_dump, sha256_file
    _syn_root = os.path.join(OUT_DIR, "_dryrun_inputs", "mrad-baseline-gpu")
    _ev_dir = os.path.join(_syn_root, "results", EXP_TAG, "mvtec_tf_k0p5")
    os.makedirs(_ev_dir, exist_ok=True)
    _scores = [
        {"global_idx": 0, "cls": "bottle", "label": 0, "cls_label_idx": 0, "img_path": "bottle/test/good/000.png", "score": 0.15, "y_cls": 0.10, "topk_mean": 0.20},
        {"global_idx": 1, "cls": "bottle", "label": 0, "cls_label_idx": 1, "img_path": "bottle/test/good/001.png", "score": 0.25, "y_cls": 0.20, "topk_mean": 0.30},
        {"global_idx": 2, "cls": "bottle", "label": 1, "cls_label_idx": 0, "img_path": "bottle/test/broken/000.png", "score": 0.85, "y_cls": 0.80, "topk_mean": 0.90},
        {"global_idx": 3, "cls": "bottle", "label": 1, "cls_label_idx": 1, "img_path": "bottle/test/broken/001.png", "score": 0.95, "y_cls": 0.90, "topk_mean": 1.00},
    ]
    atomic_json_dump(os.path.join(_ev_dir, "scores.json"), _scores)
    atomic_json_dump(os.path.join(_ev_dir, "metrics.json"), {
        "exp_tag": EXP_TAG, "dataset": "mvtec", "model_type": "mrad-tf", "checkpoint_sha256": None,
        "mean": {"P-AUROC": 86.7, "PRO": 63.5, "I-AUROC": 100.0, "I-AP": 100.0},
        "per_category": {"bottle": {"P-AUROC": 86.7, "PRO": 63.5, "I-AUROC": 100.0, "I-AP": 100.0}},
    })
    atomic_json_dump(os.path.join(_ev_dir, "eval_config.json"), {
        "exp_tag": EXP_TAG, "dataset": "mvtec", "model_type": "mrad-tf", "checkpoint_sha256": None,
        "k": 0.5, "git_commit": PINNED_COMMIT, "clip_weights_sha256": CLIP_SHA256,
    })
    SEARCH_ROOTS = [_syn_root]
else:
    _d_roots = [DRIVE_INPUT_DIR, "/content/drive/MyDrive", "/content/drive/Shareddrives"] if RT == "colab" else None
    SEARCH_ROOTS = resolve_search_roots(runtime=RT, explicit_roots=EXPLICIT_SEARCH_ROOTS, drive_roots=_d_roots)
    if USE_KAGGLEHUB_DOWNLOAD and RT == "colab":
        if not CREDS["available"]:
            print("[WARNING] Skipping kagglehub downloads — missing Kaggle credentials:", CREDS["instructions"])
        else:
            import kagglehub
            for _slug in EXPECTED_KAGGLE_NOTEBOOK_OUTPUTS:
                try:
                    _dl_p = kagglehub.dataset_download(_slug)
                    if _dl_p not in SEARCH_ROOTS:
                        SEARCH_ROOTS.append(_dl_p)
                except Exception as _exc:
                    print("[kagglehub info] Could not pull", _slug, ":", repr(_exc))

print("Active SEARCH_ROOTS:", SEARCH_ROOTS)
"""
    ))

    # Cell 4: Run SHA-256 Artifact Reconciliation & Sec. 4.3 Backfill
    cells.append(new_code_cell(
        """# === RUN ARTIFACT SHA-256 RECONCILIATION & SEC. 4.3 0-GPU IMAGE BACKFILL ===
_tfm_in = os.path.join(WORK_ROOT, "audit_phase0", "TABLE_FILL_MATRIX.csv")
BACKFILL_REPORT = run_cpu_backfill_pipeline(
    SEARCH_ROOTS,
    OUT_DIR,
    table_fill_csv_in=_tfm_in if os.path.isfile(_tfm_in) else None,
    run_diagnostics=RUN_DIAGNOSTICS,
    expected_k=EXPECTED_K,
    max_depth=8,
)

_rec = BACKFILL_REPORT["reconciliation"]
print("Discovered manifests:", len(_rec["manifests"]), "| checkpoints:", len(_rec["checkpoints"]), "| banks:", len(_rec["memory_banks"]))
print("VERSION_MISMATCH_REJECTED count:", len(_rec["version_mismatches"]))
if _rec["version_mismatches"]:
    for _vm in _rec["version_mismatches"]:
        print("  [MISMATCH]", _vm)
print("Reverse VisA provenance:", _rec["reverse_visa_provenance"]["status"])
print("Verified Sec. 4.3 eval dirs:", BACKFILL_REPORT["verified_evals_count"], "| Rejected:", BACKFILL_REPORT["rejected_evals_count"])
print("TABLE_FILL_MATRIX cells updated:", BACKFILL_REPORT["table_cells_updated"])
print("Output report:", BACKFILL_REPORT["report_path"])
"""
    ))

    # Cell 5: Opt-in Diagnostics Summary + Consolidated Print
    cells.append(new_code_cell(
        """# === OPTIONAL F5 DIAGNOSTICS DISPLAY & SUMMARY ===
if RUN_DIAGNOSTICS and BACKFILL_REPORT.get("exploratory_f5_k_sweeps"):
    print("[DIAGNOSTIC ONLY — exploratory, test-informed] F5 k-fusion sweeps:")
    for _sw in BACKFILL_REPORT["exploratory_f5_k_sweeps"]:
        print(" ", _sw["scores_json"], "-> rows:", len(_sw["k_sweep"]))
else:
    print("RUN_DIAGNOSTICS is False — skipping exploratory sweeps.")

for _ve in BACKFILL_REPORT["verified_evals"]:
    print(
        "VERIFIED_COMPLETE |",
        _ve["dataset"],
        "|",
        _ve["variant"],
        "| n=",
        _ve["n_samples"],
        "| I-AUROC=",
        round(float(_ve["image_metrics_macro"]["Image AUROC"]), 2) if isinstance(_ve["image_metrics_macro"]["Image AUROC"], float) else _ve["image_metrics_macro"]["Image AUROC"],
        "| pixel_backfill=",
        _ve["pixel_backfill_allowed"],
        "(" + _ve["pixel_backfill_reason"] + ")",
    )
"""
    ))

    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.11.0"}
    nb.metadata["mrad_v2_notebook"] = {"name": "MRAD_v2_backfill_cpu", "gpu_required": False, "phase": "Phase 1"}

    os.makedirs(OUT_V2_DIR, exist_ok=True)
    out_path = os.path.join(OUT_V2_DIR, "MRAD_v2_backfill_cpu.ipynb")
    nbformat.validate(nb)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        nbformat.write(nb, f)
    return out_path


def build_eval_all_heads_gpu_notebook() -> str:
    src_bundle = _pack_files(SRC_V2_DIR, "src_v2", SRC_V2_MODULES)
    tfm_path = os.path.join(ROOT, "audit_phase0", "TABLE_FILL_MATRIX.csv")
    if os.path.isfile(tfm_path):
        src_bundle.update(_pack_single_file(tfm_path, "audit_phase0/TABLE_FILL_MATRIX.csv"))
    ref_bundle = _pack_files(REF_REPO_DIR, "MRAD", REF_REPO_CORE_FILES)

    src_bundle_json = json.dumps(src_bundle, indent=2, sort_keys=True)
    ref_bundle_json = json.dumps(ref_bundle, indent=2, sort_keys=True)

    cells: List[Any] = []

    cells.append(new_markdown_cell(
        """# MRAD v2 — Phase 1 Baseline Multi-Head Shared-Backbone Evaluation (`MRAD_v2_eval_all_heads_gpu.ipynb`)

**Scope Lock:** Phase 1 **baseline inference ONLY** using existing verified checkpoints (`mrad_ft_final.pth`, `mrad_clip_final.pth`) and memory banks (**ZERO retraining**, ZERO Phase 2 experiments).

- **Kaggle Mode:** Works top-to-bottom under **Save & Run All** with **Internet OFF** (`T4×2` / `P100`, target session cap `<= 4.0h`, remaining quota `29.0h`).
- **Colab Pro Mode:** Clean support for **A100 High-RAM** (target session cap `<= 2.0h`), **L4**, or **T4** via Google Drive mount or `kagglehub` (verified `391.16` compute units).
- **Parameterized Colab Compute Unit Formula:** `estimated_units = estimated_hours * live_UI_burn_rate` *(read the live burn rate per accelerator directly from the Colab UI; never assumed).*"""
    ))

    # Cell 1: Config, Batch Profiles, Pre-Flight & Budget Declaration
    cells.append(new_code_cell(
        f"""# === CELL 1: CONFIGURATION, BUDGET DECLARATION & FAIL-FAST PRE-FLIGHT ===
import datetime, gc, json, os, shutil, sys, time

DRY_RUN = False          # Shipped False! Local CPU tests copy and set DRY_RUN=True / MRAD_V2_DRY_RUN=1
RUN_DIAGNOSTICS = False  # Shipped False! Opt-in F3/F5 exploratory diagnostics ('exploratory, test-informed')
EFFECTIVE_DRY_RUN = bool(DRY_RUN or os.environ.get("MRAD_V2_DRY_RUN", "") == "1")

# Select ready batch profile: 'small' | 'medium' | 'large' | 'all_small_to_large'
BATCH_PROFILE = "small"
EXPLICIT_DATASETS = None   # Optional override list, e.g. ["sdd", "dagm"]

# Verified GPU Budget & Session Caps
KAGGLE_QUOTA_REMAINING_H = 15.0
COLAB_UNITS_AVAILABLE = 337.21
COLAB_LIVE_UI_BURN_RATE_PER_HOUR = None  # Fill from Colab UI Resources pane before estimating units!
SESSION_TARGET_HOURS = None  # None -> auto 3.8h on Kaggle (<=4h target) / 1.8h on Colab (<=2h target)
CANARY_BUDGET_SECONDS = 900.0  # Configurable GPU Canary wall-time gate (accommodates ViT-L/14 load + 8-image checks)

# Protocol Constants (Baseline Reproduction)
EXP_TAG = "paper_exact_lr5e-4_bce_seed111"
EXP_TAG_REVERSE = "paper_exact_lr5e-4_bce_seed111_rev_mvtec_to_visa"
IMAGE_SIZE = 518
SEED = 111
K_FUSION = 0.5
SIGMA = 4
ASYNC_WORKERS = 1          # Thread-safe single-worker PRO avoids Kaggle 30 GB CPU RAM OOM / BrokenProcessPool
ASYNC_INFLIGHT = 1         # Bounded queue prevents RAM spikes
FORCE_RETEST = False

# Optional TEAM_SPLIT dict: {{dataset_name: path_to_split_manifest_json_csv_txt}}
TEAM_SPLITS = {{}}

# Colab Input, Backup & Auto-Disconnect Controls
USE_KAGGLEHUB = False
DRIVE_INPUT_DIR = "/content/drive/MyDrive/MRAD_v2_inputs"
DRIVE_BACKUP_DIR = None  # Optional Colab path e.g. "/content/drive/MyDrive/MRAD_v2_eval_outputs" (lightweight only)
AUTO_DISCONNECT_COLAB = False  # Set True on Colab to call google.colab.runtime.unassign() after final backup
EXPLICIT_SEARCH_ROOTS = None

# Materialize embedded unified src_v2/ and pinned ref_repo_1fedf0e
_EMBEDDED_SRC_V2_BUNDLE = {src_bundle_json}
_EMBEDDED_REF_REPO_BUNDLE = {ref_bundle_json}

{_UNPACK_HELPER_CODE}
if EFFECTIVE_DRY_RUN and os.environ.get("MRAD_V2_WORK_DIR"):
    WORK_ROOT = os.path.abspath(os.environ["MRAD_V2_WORK_DIR"])
elif os.path.isdir("/kaggle/working"):
    WORK_ROOT = "/kaggle/working"
elif "COLAB_GPU" in os.environ or os.path.isdir("/content"):
    WORK_ROOT = "/content/mrad_v2_work"
else:
    WORK_ROOT = os.path.abspath(os.getcwd())

os.makedirs(WORK_ROOT, exist_ok=True)
_sw, _sv = _unpack_bundle(_EMBEDDED_SRC_V2_BUNDLE, WORK_ROOT)
_rw, _rv = _unpack_bundle(_EMBEDDED_REF_REPO_BUNDLE, WORK_ROOT)
print("[Bundles] src_v2 written/verified:", _sw, "/", _sv, "| MRAD ref written/verified:", _rw, "/", _rv)

import torch
from src_v2.datasets.adapters import auto_discover_all_datasets, get_adapter, get_batch_datasets, write_skipped_datasets_csv
from src_v2.env_utils import (
    CLIP_FILENAME, CLIP_SHA256, KNOWN_RUN_B_VISA_SHAS, PINNED_COMMIT,
    check_kaggle_credentials, detect_runtime, estimate_colab_compute_units,
    patch_ref_repo_copy, resolve_search_roots, resolve_workspace, save_env_info, setup_seed, sha256_file,
)
from src_v2.eval_all_heads import estimate_dataset_hours

RT = detect_runtime()
if not EFFECTIVE_DRY_RUN and RT == "colab":
    _drive_paths = [p for p in (DRIVE_BACKUP_DIR, DRIVE_INPUT_DIR) if p]
    if any(str(p).startswith("/content/drive") for p in _drive_paths) and not os.path.isdir("/content/drive/MyDrive"):
        from google.colab import drive as _colab_drive
        _colab_drive.mount("/content/drive")
WS = resolve_workspace(workspace_override=WORK_ROOT).ensure_dirs()
REPO_DIR = os.path.join(WORK_ROOT, "MRAD")
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

patch_ref_repo_copy(REPO_DIR, WS.clip_dir)

setup_seed(SEED, deterministic_algorithms=False)
HAS_CUDA = bool(torch.cuda.is_available())
DEVICE = "cuda:0" if HAS_CUDA else "cpu"
if not HAS_CUDA and not EFFECTIVE_DRY_RUN:
    raise RuntimeError("No CUDA GPU detected! Phase 1 baseline evaluation must run on Kaggle GPU or Colab GPU (set DRY_RUN=True only for local CPU mock tests).")

HW_PROFILE = "cpu"
if HAS_CUDA:
    _gpu_name = torch.cuda.get_device_properties(0).name.lower()
    if "a100" in _gpu_name:
        HW_PROFILE = "colab_a100"
    elif "l4" in _gpu_name:
        HW_PROFILE = "colab_l4"
    else:
        HW_PROFILE = "kaggle_t4"

if SESSION_TARGET_HOURS is None:
    SESSION_TARGET_HOURS = 1.8 if HW_PROFILE == "colab_a100" else (3.8 if RT == "kaggle" else 2.0)
if ASYNC_WORKERS is None:
    ASYNC_WORKERS = 1

OUT_ROOT = os.path.join(WS.outputs, EXP_TAG, "eval_all_heads")
os.makedirs(OUT_ROOT, exist_ok=True)
ENV_INFO = save_env_info(os.path.join(OUT_ROOT, "env_info.json"), precision="fp32", seed=SEED)
CREDS = check_kaggle_credentials()

# Print Budget & Parameterized Colab Unit Estimates (Unverified Projection)
_req_list = list(EXPLICIT_DATASETS) if EXPLICIT_DATASETS is not None else list(get_batch_datasets(BATCH_PROFILE))
_total_imgs = sum(int(get_adapter(d).descriptor.expected_test_total or 500) for d in _req_list)
_proj_t4_h = sum(estimate_dataset_hours(int(get_adapter(d).descriptor.expected_test_total or 500), has_pixel_masks=get_adapter(d).descriptor.has_pixel_masks, hardware_profile="kaggle_t4")[0] for d in _req_list)
_proj_a100_h = sum(estimate_dataset_hours(int(get_adapter(d).descriptor.expected_test_total or 500), has_pixel_masks=get_adapter(d).descriptor.has_pixel_masks, hardware_profile="colab_a100")[0] for d in _req_list)
_colab_units_est = estimate_colab_compute_units(_proj_a100_h * 0.85, _proj_a100_h * 1.25, COLAB_LIVE_UI_BURN_RATE_PER_HOUR, COLAB_UNITS_AVAILABLE)

print("Runtime:", RT, "| Device:", DEVICE, "| HW_PROFILE:", HW_PROFILE, "| Session target cap (h):", SESSION_TARGET_HOURS)
print("Batch profile:", BATCH_PROFILE, "| Datasets:", _req_list, "| Total test imgs:", _total_imgs)
print("[Unverified Projection] T4 est hours:", round(_proj_t4_h, 2), "| A100 est hours:", round(_proj_a100_h, 2))
print("[Colab Units Estimate]", json.dumps(_colab_units_est))
if RT == "colab" and not CREDS["available"] and USE_KAGGLEHUB:
    print("[COLAB CREDENTIAL INSTRUCTIONS]", CREDS["instructions"])
"""
    ))

    # Cell 2: Artifact, CLIP Weight & Dataset Auto-Discovery (max_depth=8)
    cells.append(new_code_cell(
        """# === CELL 1B: ARTIFACT, CLIP WEIGHTS & DEEP SLUG-AGNOSTIC DATASET DISCOVERY (max_depth=8) ===
from src_v2.backfill_cpu import reconcile_attached_artifacts
from src_v2.datasets.base import NormalizedAnomalyDatasetV2

if EFFECTIVE_DRY_RUN:
    # Build deterministic tiny synthetic datasets + tiny surrogate CLIP/banks/checkpoints in temp dir
    from PIL import Image
    import numpy as np
    import torch.nn as nn
    import torch.nn.functional as F
    from models.mlp import AnomalyMLP, MLP, Projector, average_neighbor
    from mrad import compute_patch_socre, compute_socre

    _dry_dir = os.path.join(OUT_ROOT, "_dryrun_fixtures")
    _ds_root = os.path.join(_dry_dir, "datasets")
    os.makedirs(_ds_root, exist_ok=True)
    # Create tiny HeadCT (image-only) and SDD (image+pixel) so both branches run end-to-end!
    _hc_root = os.path.join(_ds_root, "HeadCT_dry")
    for _lbl_name, _val in (("good", 20), ("hemorrhage", 210)):
        os.makedirs(os.path.join(_hc_root, "brain", "test", _lbl_name), exist_ok=True)
        for _i in range(4):
            Image.new("RGB", (32, 32), (_val + _i, 50, 80)).save(os.path.join(_hc_root, "brain", "test", _lbl_name, f"hc_{_i:02d}.png"))

    _sdd_root = os.path.join(_ds_root, "SDD_dry")
    os.makedirs(os.path.join(_sdd_root, "electrical commutators", "test", "good"), exist_ok=True)
    os.makedirs(os.path.join(_sdd_root, "electrical commutators", "test", "defect"), exist_ok=True)
    os.makedirs(os.path.join(_sdd_root, "electrical commutators", "ground_truth", "defect"), exist_ok=True)
    for _i in range(5):
        Image.new("RGB", (32, 32), (20 + _i, 40, 60)).save(os.path.join(_sdd_root, "electrical commutators", "test", "good", f"sdd_g_{_i:02d}.png"))
    for _i in range(5):
        Image.new("RGB", (32, 32), (200 + _i, 10, 10)).save(os.path.join(_sdd_root, "electrical commutators", "test", "defect", f"sdd_d_{_i:02d}.png"))
        _mk = np.zeros((32, 32), dtype=np.uint8)
        _mk[8:20, 8:20] = 255
        Image.fromarray(_mk).save(os.path.join(_sdd_root, "electrical commutators", "ground_truth", "defect", f"sdd_d_{_i:02d}.png"))

    DISCOVERED_DATASETS = {"headct": _hc_root, "sdd": _sdd_root}
    EXPLICIT_DATASETS_RUN = ["headct", "sdd"]
    DRY_IMAGE_SIZE = 32
else:
    _d_roots = [DRIVE_INPUT_DIR, "/content/drive/MyDrive", "/content/drive/Shareddrives"] if RT == "colab" else None
    SEARCH_ROOTS = resolve_search_roots(runtime=RT, explicit_roots=EXPLICIT_SEARCH_ROOTS, drive_roots=_d_roots)
    DISCOVERED_DATASETS = auto_discover_all_datasets(SEARCH_ROOTS, _req_list, max_depth=8)
    EXPLICIT_DATASETS_RUN = _req_list
    DRY_IMAGE_SIZE = IMAGE_SIZE

print("Discovered datasets:", {k: v for k, v in DISCOVERED_DATASETS.items()})
write_skipped_datasets_csv(os.path.join(OUT_ROOT, "SKIPPED_DATASETS.csv"), EXPLICIT_DATASETS_RUN, DISCOVERED_DATASETS)
"""
    ))

    # Cell 3: Load Backbone, Aux Memory Banks & Mandatory 8-Real-Image Shared-Backbone Hard-Stop Gate
    cells.append(new_code_cell(
        """# === CELL 2: CONFIGURABLE CANARY & MANDATORY 8-REAL-IMAGE SHARED-BACKBONE EQUIVALENCE HARD-STOP GATE ===
from src_v2.shared_backbone_gate import run_8_image_equivalence_gate

_t_canary0 = time.perf_counter()

if EFFECTIVE_DRY_RUN:
    import torch.nn as nn
    import torch.nn.functional as F
    from models.mlp import AnomalyMLP, MLP, Projector, average_neighbor
    from mrad import compute_patch_socre, compute_socre

    class _DryClip(nn.Module):
        def __init__(self):
            super().__init__()
            self.vis = nn.Conv2d(3, 48, kernel_size=4, stride=4)
            self.proj = nn.Linear(48, 32)
            self.txt = nn.Linear(32, 32)
        def encode_image(self, image, features_list, DPAM_layer=24):
            feat = F.adaptive_avg_pool2d(self.vis(image), (4, 4)).flatten(2).transpose(1, 2)
            pr = self.proj(feat)
            cls_tok = pr.mean(dim=1)
            return cls_tok, [feat] * 4, [cls_tok] * 4, [pr] * 4
        def encode_text_learn(self, prompts, tokenized_prompts, compound_prompts_text=None):
            return self.txt(prompts.mean(dim=2))

    class _DryPromptLearner(nn.Module):
        def __init__(self, clip_m, dd):
            super().__init__()
            self.ctx_pos = nn.Parameter(torch.randn(1, 1, 4, 32) * 0.02)
            self.ctx_neg = nn.Parameter(torch.randn(1, 1, 4, 32) * 0.02)
            self.register_buffer("tokenized_prompts", torch.zeros(2, 4, dtype=torch.long))
        def forward(self, cls_id=None, bias=None):
            b = bias.shape[0]
            p = torch.cat([self.ctx_pos.expand(b, -1, -1, -1) + bias[:, 0:1].unsqueeze(2), self.ctx_neg.expand(b, -1, -1, -1) + bias[:, 1:2].unsqueeze(2)], dim=1)
            return p, self.tokenized_prompts, None

    torch.manual_seed(SEED)
    CLIP_MODEL = _DryClip().eval()
    _g = torch.Generator().manual_seed(SEED)
    _ck = F.normalize(torch.randn(12, 32, generator=_g), dim=-1)
    _cv = F.one_hot(torch.tensor([i % 2 for i in range(12)]), num_classes=2).float()
    _pk = F.normalize(torch.randn(16, 48, generator=_g), dim=-1)
    _pv = F.one_hot(torch.tensor([i % 2 for i in range(16)]), num_classes=2).float()
    _heads_mods = {
        "mrad-tf": None,
        "mrad-ft": {"image_proj": MLP(d_model=32).eval(), "patch_proj": Projector(48, 32, length=2).eval()},
        "mrad-clip": {
            "image_proj": MLP(d_model=32).eval(), "patch_proj": Projector(48, 32, length=2).eval(),
            "prompt_learner": _DryPromptLearner(CLIP_MODEL, {}).eval(), "prompt_proj": AnomalyMLP(d_model=32).eval(),
        },
    }
    AUX_CONTEXTS = {
        "visa": {
            "cache_tuple": (_ck, _cv, _pk, _pv),
            "heads_modules": _heads_mods,
            "ckpt_shas": {"mrad-tf": None, "mrad-ft": "dry_ft_sha", "mrad-clip": "dry_clip_sha"},
            "bank_hashes": {"image_bank_sha256": "dry_img_bank", "patch_bank_sha256": "dry_pat_bank"},
        }
    }
    def _dry_transform(img):
        import numpy as np
        arr = np.asarray(img.resize((DRY_IMAGE_SIZE, DRY_IMAGE_SIZE)), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)
    def _dry_t_transform(mk):
        import numpy as np
        arr = (np.asarray(mk.resize((DRY_IMAGE_SIZE, DRY_IMAGE_SIZE)), dtype=np.float32) > 0).astype(np.float32)
        return torch.from_numpy(arr).unsqueeze(0)
    REPO_IMPORTS = {
        "average_neighbor": average_neighbor,
        "compute_socre": compute_socre,
        "compute_patch_socre": compute_patch_socre,
        "get_transform": lambda _a: (_dry_transform, _dry_t_transform),
    }
    _gate_ds_name = "sdd"
    _gate_work = os.path.join(OUT_ROOT, "_dry_gate_sdd")
    get_adapter(_gate_ds_name).prepare_and_audit(DISCOVERED_DATASETS[_gate_ds_name], _gate_work, strict=True)
    _gate_ds = NormalizedAnomalyDatasetV2(_gate_work, _gate_ds_name, transform=_dry_transform, target_transform=_dry_t_transform)
    _ref_gate_ds = None
else:
    import AnomalyCLIP_lib
    from models.mlp import AnomalyMLP, MLP, Projector, average_neighbor
    from models.prompt_learner import AnomalyCLIP_PromptLearner
    from mrad import build_cache_model, build_patch_cache_model, compute_patch_socre, compute_socre
    from utils.dataset import Dataset as RefDataset
    from utils.transforms import get_transform
    from src_v2.env_utils import torch_load_compat

    # Locate ViT-L-14-336px.pt and verify SHA-256
    _rec_arts = reconcile_attached_artifacts(SEARCH_ROOTS, max_depth=8)
    _clip_dest = os.path.join(WS.clip_dir, CLIP_FILENAME)
    if not os.path.isfile(_clip_dest):
        for _sr in SEARCH_ROOTS:
            for _dp, _, _fns in os.walk(_sr):
                if CLIP_FILENAME in _fns:
                    shutil.copy2(os.path.join(_dp, CLIP_FILENAME), _clip_dest)
                    break
            if os.path.isfile(_clip_dest):
                break
    if not os.path.isfile(_clip_dest):
        raise FileNotFoundError("Missing ViT-L-14-336px.pt under SEARCH_ROOTS for Internet-OFF execution.")
    assert sha256_file(_clip_dest) == CLIP_SHA256, "CLIP weights SHA-256 mismatch!"

    _dd = {"Prompt_length": 12, "learnabel_text_embedding_depth": 9, "learnabel_text_embedding_length": 4}
    CLIP_MODEL, _ = AnomalyCLIP_lib.load("ViT-L/14@336px", device=DEVICE, design_details=_dd)
    CLIP_MODEL.visual.DAPM_replace(DPAM_layer=24)
    for _p in CLIP_MODEL.parameters():
        _p.requires_grad_(False)
    CLIP_MODEL.eval()

    REPO_IMPORTS = {
        "MLP": MLP, "Projector": Projector, "AnomalyMLP": AnomalyMLP,
        "AnomalyCLIP_PromptLearner": AnomalyCLIP_PromptLearner,
        "average_neighbor": average_neighbor,
        "compute_socre": compute_socre, "compute_patch_socre": compute_patch_socre,
        "get_similarity_map": AnomalyCLIP_lib.get_similarity_map,
        "compute_similarity": AnomalyCLIP_lib.compute_similarity,
        "get_transform": get_transform,
    }
    # Helper to load verified banks & checkpoints per aux dataset present
    AUX_CONTEXTS = {}
    for _aux_needed in sorted({get_adapter(d).descriptor.aux_dataset for d in DISCOVERED_DATASETS}):
        _bank_hit = next((b for b in _rec_arts["memory_banks"] if b["aux_dataset"] == _aux_needed and b["status"] == "VERIFIED"), None)
        _ft_hit = next((c for c in _rec_arts["checkpoints"] if c.get("aux_dataset") == _aux_needed and c.get("model_type") == "mrad-ft" and c.get("status") == "VERIFIED" and c.get("meta_path", "").endswith("final.meta.json")), None)
        _cl_hit = next((c for c in _rec_arts["checkpoints"] if c.get("aux_dataset") == _aux_needed and c.get("model_type") == "mrad-clip" and c.get("status") == "VERIFIED" and c.get("meta_path", "").endswith("final.meta.json")), None)
        if not (_bank_hit and _ft_hit and _cl_hit):
            print("[WARNING] Skipping aux=" + _aux_needed + " — verified bank/checkpoints not attached under SEARCH_ROOTS.")
            continue
        _bdir = os.path.dirname(_bank_hit["counts_path"])
        _ck, _cv = build_cache_model(load_cache=True, clip_model=CLIP_MODEL, train_loader_cache=None, device=DEVICE, dir=os.path.join(_bdir, f"cache_model_{_aux_needed}.pt"))
        _pk, _pv = build_patch_cache_model(load_cache=True, clip_model=CLIP_MODEL, train_loader_cache=None, device=DEVICE, dir=os.path.join(_bdir, f"cache_patch_model_{_aux_needed}.pt"))
        _p_ft = torch_load_compat(_ft_hit["pth_path"], map_location="cpu")
        _p_cl = torch_load_compat(_cl_hit["pth_path"], map_location="cpu")
        _ip_dim, _im_dim = int(_pk.shape[1]), int(_ck.shape[1])
        _ft_im = MLP(d_model=_im_dim).to(DEVICE).eval(); _ft_im.load_state_dict(_p_ft["image_proj"])
        _ft_pt = Projector(_ip_dim, _im_dim, length=2).to(DEVICE).eval(); _ft_pt.load_state_dict(_p_ft["patch_proj"])
        _cl_im = MLP(d_model=_im_dim).to(DEVICE).eval(); _cl_im.load_state_dict(_p_cl["image_proj"])
        _cl_pt = Projector(_ip_dim, _im_dim, length=2).to(DEVICE).eval(); _cl_pt.load_state_dict(_p_cl["patch_proj"])
        _cl_pl = AnomalyCLIP_PromptLearner(CLIP_MODEL.to("cpu"), _dd); _cl_pl.load_state_dict(_p_cl["prompt_learner"]); _cl_pl.to(DEVICE).eval()
        _cl_pp = AnomalyMLP(d_model=_im_dim).to(DEVICE).eval(); _cl_pp.load_state_dict(_p_cl["prompt_proj"])
        CLIP_MODEL.to(DEVICE)
        AUX_CONTEXTS[_aux_needed] = {
            "cache_tuple": (_ck, _cv, _pk, _pv),
            "heads_modules": {
                "mrad-tf": None,
                "mrad-ft": {"image_proj": _ft_im, "patch_proj": _ft_pt},
                "mrad-clip": {"image_proj": _cl_im, "patch_proj": _cl_pt, "prompt_learner": _cl_pl, "prompt_proj": _cl_pp},
            },
            "ckpt_shas": {"mrad-tf": None, "mrad-ft": _ft_hit["actual_pth_sha256"], "mrad-clip": _cl_hit["actual_pth_sha256"]},
            "bank_hashes": {"image_bank_sha256": _bank_hit["image_bank_sha256"], "patch_bank_sha256": _bank_hit["patch_bank_sha256"]},
        }
    if not AUX_CONTEXTS:
        raise RuntimeError("No verified aux memory banks/checkpoints found! Attach Kaggle mrad-baseline-gpu / mrad-reverse-visa-gpu outputs.")
    _first_aux = "visa" if "visa" in AUX_CONTEXTS else sorted(AUX_CONTEXTS.keys())[0]
    _gate_ds_name = next((d for d in EXPLICIT_DATASETS_RUN if d in DISCOVERED_DATASETS and get_adapter(d).descriptor.aux_dataset == _first_aux), None)
    if _gate_ds_name is None:
        raise RuntimeError("No discovered dataset compatible with verified aux context for 8-image gate!")
    _gate_work = os.path.join(WS.work_data, "_canary_gate_" + _gate_ds_name)
    get_adapter(_gate_ds_name).prepare_and_audit(DISCOVERED_DATASETS[_gate_ds_name], _gate_work, strict=True)
    _pre, _tpre = get_transform(type("_Args", (), {"image_size": DRY_IMAGE_SIZE})())
    _gate_ds = NormalizedAnomalyDatasetV2(_gate_work, _gate_ds_name, transform=_pre, target_transform=_tpre)
    _ref_gate_ds = RefDataset(root=_gate_work, transform=_pre, target_transform=_tpre, dataset_name=_gate_ds_name, mode="test")

_gate_aux = get_adapter(_gate_ds_name).descriptor.aux_dataset
_gctx = AUX_CONTEXTS[_gate_aux]
_head_cfgs = [
    {
        "head": _h, "clip_model_name": "ViT-L/14@336px", "clip_weights_sha256": CLIP_SHA256,
        "image_size": DRY_IMAGE_SIZE, "features_list": [6, 12, 18, 24], "feature_map_layer": [0, 1, 2, 3],
        "dpam_layer": 24, "average_neighbor_kernels": (1, 3, 5), "sigma": SIGMA, "k": K_FUSION,
        "aux_dataset": _gate_aux, "memory_bank_hashes": _gctx["bank_hashes"],
    }
    for _h in ("mrad-tf", "mrad-ft", "mrad-clip")
]

GATE_REPORT = run_8_image_equivalence_gate(
    dataset=_gate_ds,
    clip_model=CLIP_MODEL,
    cache_tuple=_gctx["cache_tuple"],
    heads_modules=_gctx["heads_modules"],
    repo_imports=REPO_IMPORTS,
    head_configs=_head_cfgs,
    image_size=DRY_IMAGE_SIZE,
    sigma=SIGMA,
    k=K_FUSION,
    device=DEVICE,
    report_path=os.path.join(OUT_ROOT, "shared_backbone_gate_report.json"),
    ref_dataset_override=_ref_gate_ds,
)
_canary_elapsed = time.perf_counter() - _t_canary0
if _canary_elapsed > float(CANARY_BUDGET_SECONDS):
    raise RuntimeError(f"Configurable Canary Budget Exceeded: {_canary_elapsed:.1f}s > {CANARY_BUDGET_SECONDS}s")
print("8-Image Shared-Backbone Gate:", GATE_REPORT["status"], "| Canary elapsed s:", round(_canary_elapsed, 2))
print("Per-head gate max_map_abs_diff & max_score_abs_diff:", json.dumps(GATE_REPORT["per_head"]))
"""
    ))

    # Cell 4: Small-to-Large Batch Evaluation + Atomic Checkpoints + Budget Guard
    cells.append(new_code_cell(
        """# === CELL 3: SMALL-TO-LARGE BASELINE EVALUATION + ASYNC PRO + ATOMIC RESUME ===
from src_v2.eval_all_heads import run_phase1_batch

BATCH_SUMMARY = run_phase1_batch(
    output_root=OUT_ROOT,
    exp_tag=EXP_TAG,
    discovered_datasets=DISCOVERED_DATASETS,
    batch_profile=BATCH_PROFILE,
    explicit_datasets=EXPLICIT_DATASETS_RUN,
    session_target_hours=SESSION_TARGET_HOURS,
    hardware_profile=HW_PROFILE,
    clip_model=CLIP_MODEL,
    aux_contexts=AUX_CONTEXTS,
    repo_imports=REPO_IMPORTS,
    team_splits=TEAM_SPLITS,
    image_size=DRY_IMAGE_SIZE,
    k=K_FUSION,
    sigma=SIGMA,
    device=DEVICE,
    async_workers=ASYNC_WORKERS,
    async_inflight=ASYNC_INFLIGHT,
    executor_kind="thread",
    force_retest=FORCE_RETEST,
    run_diagnostics=RUN_DIAGNOSTICS,
    drive_backup_dir=None if EFFECTIVE_DRY_RUN else DRIVE_BACKUP_DIR,
)
print("Batch evaluation summary:")
print(json.dumps(BATCH_SUMMARY, indent=2))
"""
    ))

    # Cell 5: Opt-In Exploratory Diagnostics + Final Consolidated Report
    cells.append(new_code_cell(
        """# === CELL 4 & 5: OPT-IN DIAGNOSTICS (DEFAULT OFF), TABLE UPDATE & CONSOLIDATED SUMMARY ===
from src_v2.eval_all_heads import export_updated_table_fill_matrix, run_opt_in_exploratory_diagnostics

_diag_dir = os.path.join(OUT_ROOT, "exploratory_diagnostics")
DIAG_REPORT = run_opt_in_exploratory_diagnostics(
    output_dir=_diag_dir,
    datasets_out_dir=os.path.join(OUT_ROOT, "datasets"),
    discovered_datasets=DISCOVERED_DATASETS,
    search_roots=[] if EFFECTIVE_DRY_RUN else SEARCH_ROOTS,
    clip_model=CLIP_MODEL,
    aux_contexts=AUX_CONTEXTS,
    repo_imports=REPO_IMPORTS,
    run_diagnostics=RUN_DIAGNOSTICS,
    device=DEVICE,
    image_size=DRY_IMAGE_SIZE,
    sigma=SIGMA,
    k=K_FUSION,
)
print("Exploratory diagnostics executed:", DIAG_REPORT.get("executed"))

_base_tfm = os.path.join(WORK_ROOT, "audit_phase0", "TABLE_FILL_MATRIX.csv")
_upd_tfm_out = os.path.join(OUT_ROOT, "TABLE_FILL_MATRIX_UPDATED.csv")
if os.path.isfile(_base_tfm):
    _tfm_upd = export_updated_table_fill_matrix(_base_tfm, os.path.join(OUT_ROOT, "datasets"), _upd_tfm_out)
    print("Updated TABLE_FILL_MATRIX exported:", _tfm_upd)

if not EFFECTIVE_DRY_RUN and DRIVE_BACKUP_DIR:
    from src_v2.eval_all_heads import backup_lightweight_results_to_dir
    _b_res = backup_lightweight_results_to_dir(OUT_ROOT, DRIVE_BACKUP_DIR, dataset_name=None)
    print("Lightweight results backup:", _b_res)

print("=== PHASE 1 SESSION SUMMARY ===")
print("Newly completed datasets:", BATCH_SUMMARY["completed_newly"])
print("Resumed cached datasets:", BATCH_SUMMARY["resumed_cached"])
print("Skipped (not attached):", BATCH_SUMMARY["skipped_not_attached"])
print("Remaining (session budget guard):", BATCH_SUMMARY["budget_stopped_remaining"])
print("Manifest path:", BATCH_SUMMARY["manifest_path"])

if not EFFECTIVE_DRY_RUN and AUTO_DISCONNECT_COLAB and RT == "colab":
    try:
        from google.colab import runtime as _colab_rt
        time.sleep(5)
        print("Auto-disconnecting Colab runtime after lightweight backup...")
        _colab_rt.unassign()
    except Exception as _exc:
        print("[Colab auto-disconnect skipped]:", repr(_exc))
"""
    ))

    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.11.0"}
    nb.metadata["mrad_v2_notebook"] = {"name": "MRAD_v2_eval_all_heads_gpu", "gpu_required": True, "phase": "Phase 1"}

    os.makedirs(OUT_V2_DIR, exist_ok=True)
    out_path = os.path.join(OUT_V2_DIR, "MRAD_v2_eval_all_heads_gpu.ipynb")
    nbformat.validate(nb)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        nbformat.write(nb, f)
    return out_path


def build_improved_gpu_notebook() -> str:
    """Build KAGGLE_READY_V2/MRAD_v2_improved_gpu.ipynb (Phase 2 Aux Screening + Final FT+/CLIP+ Eval)."""
    src_bundle = _pack_files(SRC_V2_DIR, "src_v2", SRC_V2_MODULES)
    for cfg_name in ("phase2_ablation_grid.yaml", "final_ft_plus.yaml", "final_clip_plus.yaml"):
        cp = os.path.join(ROOT, "configs", cfg_name)
        if os.path.isfile(cp):
            src_bundle.update(_pack_single_file(cp, f"configs/{cfg_name}"))
        sp = cp + ".sha256"
        if os.path.isfile(sp):
            src_bundle.update(_pack_single_file(sp, f"configs/{cfg_name}.sha256"))
    ref_bundle = _pack_files(REF_REPO_DIR, "MRAD", REF_REPO_CORE_FILES)

    src_bundle_json = json.dumps(src_bundle, indent=2, sort_keys=True)
    ref_bundle_json = json.dumps(ref_bundle, indent=2, sort_keys=True)

    cells: List[Any] = []
    cells.append(new_markdown_cell(
        """# MRAD v2 — Phase 2 Auxiliary-Validated `MRAD-FT+` & `MRAD-CLIP+` (`MRAD_v2_improved_gpu.ipynb`)

**Scope Lock (`MRAD_V2_MASTER_SPEC.md` Phase 2 + Approved `PHASE2_CONTINUATION_PLAN.md`):**
- **8 Industrial Targets ONLY** (`mpdd`, `sdd`, `btad`, `ksdd2`, `dtd_synthetic`, `mvtec`, `visa`, `dagm`); Phase 1 medical benchmark results (`10` datasets) remain **LOCKED as final**.
- **Family-Level Held-Out Auxiliary Validation:** `VisA-aux` holds out `pcb1..pcb4` (trains on `8` non-PCB classes, keeping `macaroni1/2` unsplit); `MVTec-aux` holds out the `5` texture classes (`carpet, grid, leather, tile, wood`; trains on `10` object classes).
- **Strict Memory-Bank Isolation:** Target-test images/embeddings/masks NEVER enter any memory bank (`train_and_test_matched` Top-M applies the same retrieval rule strictly on the isolated auxiliary bank).
- **Final Target Eval Optimizations:** Evaluates **`FT+` and `CLIP+` ONLY** (skips re-running `MRAD-TF` to save ~33% wall-time on `dagm`), runs configurable Async CPU PRO (`1/1/thread` safe default on Kaggle 30GB RAM; `2/2/thread` default & scalable up to `4` on Colab A100/L4 High-RAM), and saves a **lightweight true-RGB `heatmap_pack/`** (`<=24` samples/dataset, `256x256`) so Phase 3 (`0` GPU) renders `220-DPI` RGB heatmaps directly."""
    ))

    # Cell 1: Configuration, Stage Selector, Async PRO Scaling, Budget & Bundle Materialization
    cells.append(new_code_cell(
        f"""# === CELL 1: PHASE 2 CONFIGURATION, ASYNC PRO SCALING & BUNDLE MATERIALIZATION ===
import datetime, gc, json, os, shutil, sys, time

DRY_RUN = False          # Shipped False! Local CPU tests set MRAD_V2_DRY_RUN=1 or override DRY_RUN=True
RUN_DIAGNOSTICS = False  # Shipped False! Keep exploratory diagnostics opt-in only
EFFECTIVE_DRY_RUN = bool(DRY_RUN or os.environ.get("MRAD_V2_DRY_RUN", "") == "1")

# Select Phase 2 Stage to execute in this session:
#   'aux_screen_visa_ft'   -> Wave 1 Session 2A: VisA-aux (8->4 pcb) MRAD-FT fast ablations
#   'aux_screen_visa_clip' -> Wave 1 Session 2A-CLIP: VisA-aux (8->4 pcb) MRAD-CLIP ablations
#   'aux_screen_mvtec_all' -> Wave 1 Session 2B: MVTec-aux (10 obj->5 tex) FT + CLIP ablations
#   'final_train_full_aux' -> Wave 2 Session 2C: Train frozen final_ft_plus.yaml (3 seeds) & final_clip_plus.yaml (1 seed)
#   'final_eval_industrial'-> Wave 2 Session 2D/2E: 8-image gate + FT+/CLIP+-only industrial target eval + heatmap pack
PHASE2_STAGE = "final_train_full_aux"

# For 'aux_screen_*': optional subset list of experiment names (None = full scope)
EXPLICIT_EXPERIMENTS = None

# For 'final_train_full_aux': choose ['visa'], ['mvtec'], or ['visa', 'mvtec']
FINAL_TRAIN_AUX_LIST = ["visa", "mvtec"]
FINAL_FT_CONFIG_PATH = None    # None -> uses WORK_ROOT/configs/final_ft_plus.yaml
FINAL_CLIP_CONFIG_PATH = None  # None -> uses WORK_ROOT/configs/final_clip_plus.yaml
EVAL_SEED = 111                # Primary seed (switch to 222 or 333 for multi-seed FT+ target eval)

# For 'final_eval_industrial':
#   'industrial_small'    -> mpdd, sdd, btad
#   'industrial_medium'   -> ksdd2, dtd_synthetic
#   'industrial_large'    -> mvtec, visa
#   'industrial_dagm'     -> dagm  (recommended on Colab A100 High-RAM!)
#   'industrial_non_dagm' -> mpdd, sdd, btad, ksdd2, dtd_synthetic, mvtec, visa
#   'all_industrial'      -> all 8 industrial targets
BATCH_PROFILE = "industrial_small"
EXPLICIT_DATASETS = None

# Configurable Async CPU PRO Knobs:
#   Leave None for safe hardware-aware defaults:
#     - Kaggle T4 (30GB RAM):      workers=1, inflight=1, executor='thread' (zero BrokenProcessPool OOMs)
#     - Colab A100/L4 High-RAM:    workers=2, inflight=2, executor='thread' (safe to set 3 or 4 on A100/L4!)
ASYNC_WORKERS = None
ASYNC_INFLIGHT = None
ASYNC_EXECUTOR_KIND = "thread"  # 'thread' recommended (shared RAM + GIL released in SciPy/skimage)

# Lightweight Heatmap Sample Pack for Phase 3 (0 GPU 220-DPI RGB heatmaps with GT contours & colorbars)
SAVE_HEATMAP_PACK = True
HEATMAP_PACK_SIZE = 256
HEATMAP_MAX_SAMPLES = 24

# Verified Remaining GPU Budget & Session Caps
KAGGLE_QUOTA_REMAINING_H = 15.0
COLAB_UNITS_AVAILABLE = 337.21
COLAB_LIVE_UI_BURN_RATE_PER_HOUR = None  # Read live rate from Colab UI Resources pane (never invented!)
SESSION_TARGET_HOURS = None  # None -> 3.8h Kaggle / 2.0h Colab A100 / 3.5h Colab L4
CANARY_BUDGET_SECONDS = 900.0

# Protocol & Runtime Controls
EXP_TAG = "phase2_industrial_v2"
IMAGE_SIZE = 518
BATCH_SIZE = 8
FT_EPOCHS = 1
CLIP_EPOCHS = 5
SIGMA = 4
USE_AMP = False
FORCE_RETRAIN = False
FORCE_RETEST = False
TEAM_SPLITS = {{}}

# Colab Input, Lightweight Backup (work_data/ EXCLUDED!) & Auto-Disconnect
DRIVE_INPUT_DIR = "/content/drive/MyDrive/MRAD_v2_inputs"
DRIVE_BACKUP_DIR = None        # e.g. "/content/drive/MyDrive/MRAD_v2_phase2_2C_train"
CKPT_DRIVE_DIR = None          # Optional read-only Drive dir from Session 2C when running 2D/2E in parallel
AUTO_DISCONNECT_COLAB = False  # Set True on unattended Colab runs to call runtime.unassign() at end
EXPLICIT_SEARCH_ROOTS = None

# Materialize ONE unified src_v2/ bundle + pinned ref_repo_1fedf0e
_EMBEDDED_SRC_V2_BUNDLE = {src_bundle_json}
_EMBEDDED_REF_REPO_BUNDLE = {ref_bundle_json}

{_UNPACK_HELPER_CODE}
if EFFECTIVE_DRY_RUN and os.environ.get("MRAD_V2_WORK_DIR"):
    WORK_ROOT = os.path.abspath(os.environ["MRAD_V2_WORK_DIR"])
elif os.path.isdir("/kaggle/working"):
    WORK_ROOT = "/kaggle/working"
elif "COLAB_GPU" in os.environ or os.path.isdir("/content"):
    WORK_ROOT = "/content/mrad_v2_work"
else:
    WORK_ROOT = os.path.abspath(os.getcwd())

os.makedirs(WORK_ROOT, exist_ok=True)
_sw, _sv = _unpack_bundle(_EMBEDDED_SRC_V2_BUNDLE, WORK_ROOT)
_rw, _rv = _unpack_bundle(_EMBEDDED_REF_REPO_BUNDLE, WORK_ROOT)
print("[Bundles] src_v2+configs written/verified:", _sw, "/", _sv, "| MRAD ref written/verified:", _rw, "/", _rv)

import torch
from src_v2.env_utils import (
    CLIP_FILENAME, CLIP_SHA256, PINNED_COMMIT,
    check_kaggle_credentials, detect_runtime, estimate_colab_compute_units,
    patch_ref_repo_copy, resolve_search_roots, resolve_workspace, save_env_info, setup_seed, torch_load_compat,
)
from src_v2.phase2_eval_and_heatmaps import resolve_async_pro_config, restore_phase2_artifacts_from_backup

RT = detect_runtime()
if not EFFECTIVE_DRY_RUN and RT == "colab":
    _drive_paths = [p for p in (DRIVE_BACKUP_DIR, DRIVE_INPUT_DIR, CKPT_DRIVE_DIR) if p]
    if any(str(p).startswith("/content/drive") for p in _drive_paths) and not os.path.isdir("/content/drive/MyDrive"):
        from google.colab import drive as _colab_drive
        _colab_drive.mount("/content/drive")
    if DRIVE_INPUT_DIR:
        _kj_src = os.path.join(DRIVE_INPUT_DIR, "kaggle.json")
        _kj_dst = os.path.expanduser("~/.kaggle/kaggle.json")
        if os.path.isfile(_kj_src) and not os.path.isfile(_kj_dst):
            os.makedirs(os.path.dirname(_kj_dst), exist_ok=True)
            shutil.copy2(_kj_src, _kj_dst)
            os.chmod(_kj_dst, 0o600)

WS = resolve_workspace(workspace_override=WORK_ROOT).ensure_dirs()
REPO_DIR = os.path.join(WORK_ROOT, "MRAD")
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
patch_ref_repo_copy(REPO_DIR, WS.clip_dir)

setup_seed(111, deterministic_algorithms=False)
HAS_CUDA = bool(torch.cuda.is_available())
DEVICE = "cuda:0" if HAS_CUDA else "cpu"
if not HAS_CUDA and not EFFECTIVE_DRY_RUN:
    raise RuntimeError("No CUDA GPU detected! Run Phase 2 on Kaggle GPU or Colab GPU (DRY_RUN=True is CPU test only).")

HW_PROFILE = "cpu"
if HAS_CUDA:
    _gname = torch.cuda.get_device_properties(0).name.lower()
    if "a100" in _gname:
        HW_PROFILE = "colab_a100"
    elif "l4" in _gname:
        HW_PROFILE = "colab_l4"
    else:
        HW_PROFILE = "kaggle_t4"

if SESSION_TARGET_HOURS is None:
    SESSION_TARGET_HOURS = 2.0 if HW_PROFILE == "colab_a100" else (3.5 if HW_PROFILE == "colab_l4" else 3.8)

PRO_CFG = resolve_async_pro_config(
    HW_PROFILE,
    async_workers=ASYNC_WORKERS,
    async_inflight=ASYNC_INFLIGHT,
    executor_kind=ASYNC_EXECUTOR_KIND,
)
OUT_ROOT = os.path.join(WORK_ROOT, "outputs", EXP_TAG)
os.makedirs(OUT_ROOT, exist_ok=True)
if not EFFECTIVE_DRY_RUN and DRIVE_BACKUP_DIR:
    if os.path.isdir(DRIVE_BACKUP_DIR):
        _restored = restore_phase2_artifacts_from_backup(OUT_ROOT, DRIVE_BACKUP_DIR)
        print("[Drive Restore] Restored from", DRIVE_BACKUP_DIR, ":", _restored["restored_dirs"])
    else:
        os.makedirs(DRIVE_BACKUP_DIR, exist_ok=True)
        print("[Drive Backup] Created fresh backup directory:", DRIVE_BACKUP_DIR)
ENV_INFO = save_env_info(os.path.join(OUT_ROOT, "env_info.json"), precision="fp16_amp" if USE_AMP else "fp32")
CREDS = check_kaggle_credentials()
COLAB_EST = estimate_colab_compute_units(1.0, float(SESSION_TARGET_HOURS), COLAB_LIVE_UI_BURN_RATE_PER_HOUR, COLAB_UNITS_AVAILABLE)
print("Runtime:", RT, "| HW:", HW_PROFILE, "| Stage:", PHASE2_STAGE, "| Session cap h:", SESSION_TARGET_HOURS)
print("Async PRO config:", PRO_CFG)
print("Colab unit estimator:", json.dumps(COLAB_EST))
"""
    ))

    # Cell 2: Input Discovery, CLIP Loading & Synthetic Dry-Run Fixtures
    cells.append(new_code_cell(
        """# === CELL 2: INPUT DISCOVERY, CLIP BACKBONE LOADING & DRY-RUN FIXTURES ===
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src_v2.datasets.adapters import auto_discover_all_datasets, get_adapter
from src_v2.datasets.base import NormalizedAnomalyDatasetV2
from src_v2.phase2_splits import AUX_FAMILY_SPLITS, PHASE2_INDUSTRIAL_TARGETS, build_auxiliary_split_dirs

DRY_IMAGE_SIZE = 32 if EFFECTIVE_DRY_RUN else int(IMAGE_SIZE)

if EFFECTIVE_DRY_RUN:
    # Self-contained synthetic industrial fixtures + tiny mock CLIP backbone for fast CPU nbclient verification
    _syn_root = os.path.join(OUT_ROOT, "_dryrun_phase2_fixtures")
    DISCOVERED_DATASETS = {}
    _syn_aux_dir = os.path.join(_syn_root, "visa_syn_work")
    os.makedirs(os.path.join(_syn_aux_dir, "imgs"), exist_ok=True)
    os.makedirs(os.path.join(_syn_aux_dir, "masks"), exist_ok=True)
    _meta_test = {}
    _rng = np.random.default_rng(111)
    for _cat in list(AUX_FAMILY_SPLITS["visa"]["train_categories"]) + list(AUX_FAMILY_SPLITS["visa"]["val_categories"]):
        _recs = []
        for _i in range(4):
            _anom = 0 if _i < 2 else 1
            _im_arr = _rng.integers(20, 235, size=(DRY_IMAGE_SIZE, DRY_IMAGE_SIZE, 3), dtype=np.uint8)
            if _anom == 1:
                _im_arr[8:20, 8:20, 0] = 250
            _ip = os.path.join(_syn_aux_dir, "imgs", f"{_cat}_{_i}.png")
            Image.fromarray(_im_arr, mode="RGB").save(_ip)
            _mp = ""
            if _anom == 1:
                _mk = np.zeros((DRY_IMAGE_SIZE, DRY_IMAGE_SIZE), dtype=np.uint8)
                _mk[8:20, 8:20] = 255
                _mp = os.path.join(_syn_aux_dir, "masks", f"{_cat}_{_i}_mask.png")
                Image.fromarray(_mk, mode="L").save(_mp)
            _recs.append({
                "img_path": _ip, "mask_path": _mp, "cls_name": _cat,
                "specie_name": "good" if _anom == 0 else "defect", "anomaly": _anom,
                "sample_id": f"visa:test:{_cat}:{_i:03d}",
            })
        _meta_test[_cat] = _recs
    from src_v2.env_utils import atomic_json_dump
    atomic_json_dump(os.path.join(_syn_aux_dir, "meta.json"), {"train": {}, "test": _meta_test})
    SYN_VISA_FULL_WORK = _syn_aux_dir

    # Also build synthetic MPDD target dir (all 6 official MPDD categories) for final target eval + heatmap pack dry-run
    _mpdd_src = os.path.join(_syn_root, "mpdd_src")
    for _cls in ("bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes"):
        for _sub, _is_a in (("good", False), ("scratch", True)):
            os.makedirs(os.path.join(_mpdd_src, _cls, "test", _sub), exist_ok=True)
            if _is_a:
                os.makedirs(os.path.join(_mpdd_src, _cls, "ground_truth", _sub), exist_ok=True)
            for _j in range(2):
                _arr = _rng.integers(30, 220, size=(DRY_IMAGE_SIZE, DRY_IMAGE_SIZE, 3), dtype=np.uint8)
                if _is_a:
                    _arr[6:18, 6:18, 1] = 245
                Image.fromarray(_arr, mode="RGB").save(os.path.join(_mpdd_src, _cls, "test", _sub, f"{_j:03d}.png"))
                if _is_a:
                    _mk = np.zeros((DRY_IMAGE_SIZE, DRY_IMAGE_SIZE), dtype=np.uint8)
                    _mk[6:18, 6:18] = 255
                    Image.fromarray(_mk, mode="L").save(os.path.join(_mpdd_src, _cls, "ground_truth", _sub, f"{_j:03d}_mask.png"))
    DISCOVERED_DATASETS["mpdd"] = _mpdd_src

    class _MockCLIP(nn.Module):
        def __init__(self):
            super().__init__()
            self.im_lin = nn.Linear(3, 16, bias=False)
            self.pat_lin = nn.Linear(3, 24, bias=False)
            self.proj_lin = nn.Linear(3, 16, bias=False)
        def encode_image(self, img, features_list, DPAM_layer=24):
            b = img.shape[0]
            im_f = self.im_lin(img.mean(dim=(2, 3)))
            pf_small = F.adaptive_avg_pool2d(img, (4, 4)).permute(0, 2, 3, 1).reshape(b, 16, 3)
            pf_1024 = self.pat_lin(pf_small)
            pf_768 = self.proj_lin(pf_small)
            return im_f, [pf_1024] * 4, None, [pf_768] * 4
        def encode_text_learn(self, prompts, tokenized, compound):
            b = prompts.shape[0]
            return prompts.reshape(b, 2, -1)

    class _MockProj(nn.Module):
        def __init__(self, in_dim, out_dim, length=2):
            super().__init__()
            self.l0 = nn.Linear(in_dim, out_dim)
            self.l1 = nn.Linear(in_dim, out_dim)
        def forward(self, x, idx=0):
            return self.l0(x) if idx == 0 else self.l1(x)

    class _MockMLP(nn.Module):
        def __init__(self, d_model=16):
            super().__init__()
            self.f1 = nn.Linear(d_model, d_model)
            self.f2 = nn.Linear(d_model, d_model)
        def forward(self, a, b):
            return self.f1(a), self.f2(b)

    class _MockAnomMLP(nn.Module):
        def __init__(self, d_model=16):
            super().__init__()
            self.fc = nn.Linear(d_model * 2, d_model * 2)
        def forward(self, a, b):
            return self.fc(torch.cat([a, b], dim=-1))

    class _MockPromptLearner(nn.Module):
        def __init__(self, clip_model, dd):
            super().__init__()
            self.ctx = nn.Parameter(torch.randn(1, 32) * 0.05)
        def forward(self, cls_id=None, bias=None):
            b = bias.shape[0]
            return self.ctx.expand(b, -1) + 0.1 * bias, None, []

    class _MockFocal(nn.Module):
        def forward(self, pred, gt):
            p = pred.clamp(1e-5, 1.0 - 1e-5)
            return F.binary_cross_entropy(p[:, 1, :, :], gt)

    class _MockDice(nn.Module):
        def forward(self, pred, gt):
            inter = (pred * gt).sum()
            return 1.0 - (2.0 * inter + 1e-5) / (pred.sum() + gt.sum() + 1e-5)

    def _mock_avg(x):
        return x

    def _mock_transform(args):
        sz = int(args.image_size)
        def _im_tf(im):
            arr = np.asarray(im.convert("RGB").resize((sz, sz)), dtype=np.float32) / 255.0
            return torch.from_numpy(arr).permute(2, 0, 1)
        def _mk_tf(mk):
            arr = np.asarray(mk.resize((sz, sz)), dtype=np.float32) / 255.0
            return torch.from_numpy(arr).unsqueeze(0)
        return _im_tf, _mk_tf

    CLIP_MODEL = _MockCLIP().to(DEVICE).eval()
    REPO_IMPORTS = {
        "MLP": _MockMLP, "Projector": _MockProj, "AnomalyMLP": _MockAnomMLP,
        "AnomalyCLIP_PromptLearner": _MockPromptLearner,
        "FocalLoss": _MockFocal, "BinaryDiceLoss": _MockDice,
        "average_neighbor": _mock_avg, "get_transform": _mock_transform,
    }
    print("[DRY_RUN] Mock CLIP backbone & synthetic VisA/MPDD fixtures initialized.")
else:
    _d_roots = [DRIVE_INPUT_DIR, "/content/drive/MyDrive", "/content/drive/Shareddrives"] if RT == "colab" else None
    SEARCH_ROOTS = resolve_search_roots(runtime=RT, explicit_roots=EXPLICIT_SEARCH_ROOTS, drive_roots=_d_roots)
    DISCOVERED_DATASETS = auto_discover_all_datasets(SEARCH_ROOTS, max_depth=8)
    print("Discovered datasets:", sorted(DISCOVERED_DATASETS.keys()))

    # Locate ViT-L-14-336px.pt across SEARCH_ROOTS
    _clip_dst = os.path.join(WS.clip_dir, CLIP_FILENAME)
    if not os.path.isfile(_clip_dst):
        for _sr in SEARCH_ROOTS:
            for _dp, _, _fns in os.walk(_sr):
                if CLIP_FILENAME in _fns:
                    shutil.copy2(os.path.join(_dp, CLIP_FILENAME), _clip_dst)
                    break
            if os.path.isfile(_clip_dst):
                break
    if not os.path.isfile(_clip_dst):
        raise FileNotFoundError("Missing ViT-L-14-336px.pt under SEARCH_ROOTS! Attach CLIP weights dataset.")

    import AnomalyCLIP_lib
    from models.mlp import AnomalyMLP, MLP, Projector, average_neighbor
    from models.prompt_learner import AnomalyCLIP_PromptLearner
    from utils.loss import BinaryDiceLoss, FocalLoss
    from utils.transforms import get_transform

    _dd = {"Prompt_length": 12, "learnabel_text_embedding_depth": 9, "learnabel_text_embedding_length": 4}
    CLIP_MODEL, _ = AnomalyCLIP_lib.load("ViT-L/14@336px", device=DEVICE, design_details=_dd)
    CLIP_MODEL.visual.DAPM_replace(DPAM_layer=24)
    for _p in CLIP_MODEL.parameters():
        _p.requires_grad_(False)
    CLIP_MODEL.eval()

    REPO_IMPORTS = {
        "MLP": MLP, "Projector": Projector, "AnomalyMLP": AnomalyMLP,
        "AnomalyCLIP_PromptLearner": AnomalyCLIP_PromptLearner,
        "FocalLoss": FocalLoss, "BinaryDiceLoss": BinaryDiceLoss,
        "average_neighbor": average_neighbor,
        "get_similarity_map": AnomalyCLIP_lib.get_similarity_map,
        "compute_similarity": AnomalyCLIP_lib.compute_similarity,
        "get_transform": get_transform,
    }
    SYN_VISA_FULL_WORK = None
    print("Loaded frozen CLIP ViT-L/14@336px on", DEVICE)
"""
    ))

    # Cell 3: Execute Selected Phase 2 Stage (Aux Screening / Final Train / Final Industrial Eval)
    cells.append(new_code_cell(
        """# === CELL 3: EXECUTE PHASE 2 STAGE (OR FULL END-TO-END CPU DRY-RUN) ===
from src_v2.phase2_eval_and_heatmaps import (
    load_head_modules_from_phase2_ckpt,
    run_phase2_8_image_equivalence_gate,
    run_phase2_aux_screening,
    run_phase2_industrial_target_batch,
)
from src_v2.phase2_retrieval_and_train import build_isolated_memory_banks_v2, run_phase2_training
from src_v2.phase2_splits import load_and_verify_config_yaml, save_frozen_config_yaml

_pre, _tpre = REPO_IMPORTS["get_transform"](type("_Args", (), {"image_size": DRY_IMAGE_SIZE})())
STAGE_OUTPUT = {}

def _prepare_aux_full_work(aux_name):
    if EFFECTIVE_DRY_RUN and aux_name == "visa" and SYN_VISA_FULL_WORK:
        return SYN_VISA_FULL_WORK, {"dataset_manifest_hash": "dryrun_visa_full"}
    if aux_name not in DISCOVERED_DATASETS:
        raise FileNotFoundError(f"Auxiliary dataset {aux_name!r} not discovered under SEARCH_ROOTS!")
    _wk = os.path.join(OUT_ROOT, "work_data", f"full_aux_{aux_name}")
    _aud = get_adapter(aux_name).prepare_and_audit(
        DISCOVERED_DATASETS[aux_name], _wk, strict=True
    )
    return _wk, _aud

if EFFECTIVE_DRY_RUN:
    # Full end-to-end CPU dry-run: split -> isolated bank -> mini screening -> freeze -> final train -> 8-img gate -> FT+/CLIP+ eval + heatmap pack
    _full_wk, _full_aud = _prepare_aux_full_work("visa")
    _split_info = build_auxiliary_split_dirs(_full_wk, "visa", os.path.join(OUT_ROOT, "aux_splits", "visa"))
    _tr_ds = NormalizedAnomalyDatasetV2(_split_info["aux_train_dir"], "visa", transform=_pre, target_transform=_tpre)
    _vl_ds = NormalizedAnomalyDatasetV2(_split_info["aux_val_dir"], "visa", transform=_pre, target_transform=_tpre)
    _vl_aud = json.load(open(os.path.join(_split_info["aux_val_dir"], "split_audit.json"), "r", encoding="utf-8"))

    _aux_cache, _aux_bmeta = build_isolated_memory_banks_v2(
        clip_model=CLIP_MODEL, dataset=_tr_ds,
        cache_dir=os.path.join(OUT_ROOT, "banks", "visa_aux_train"),
        bank_tag="visa_aux_train", aux_dataset="visa", split_kind="aux_train_only",
        device=DEVICE, average_neighbor_fn=REPO_IMPORTS["average_neighbor"],
        forbidden_categories=_split_info["val_categories"],
        forbidden_sample_ids=_split_info["val_sample_ids"],
        image_size=DRY_IMAGE_SIZE, batch_size=4,
    )
    _scr = run_phase2_aux_screening(
        aux_dataset="visa", aux_train_dataset=_tr_ds, aux_val_dataset=_vl_ds, aux_val_audit=_vl_aud,
        cache_tuple=_aux_cache, bank_manifest=_aux_bmeta, clip_model=CLIP_MODEL, repo_imports=REPO_IMPORTS,
        out_root=os.path.join(OUT_ROOT, "aux_screening", "visa"),
        explicit_experiments=[
            "ft_ctrl_paper_exact", "ft_ablation_a_no_cosine", "ft_ablation_b_warmup_ema",
            "ft_ablation_c_hflip_tta", "ft_ablation_d_multiperc_k05", "ft_ablation_e_infer_topm_64",
            "clip_ctrl_paper_exact", "clip_ablation_d_multiperc_k05",
        ],
        ft_epochs=1, clip_epochs=1, batch_size=4, image_size=DRY_IMAGE_SIZE, sigma=1,
        device=DEVICE, async_workers=1, async_inflight=1, executor_kind="thread",
    )

    # Train final FT+ and CLIP+ on full synthetic VisA and run 8-image gate + MPDD target eval (MRAD-TF SKIPPED!)
    _full_ds = NormalizedAnomalyDatasetV2(_full_wk, "visa", transform=_pre, target_transform=_tpre)
    _full_cache, _full_bmeta = build_isolated_memory_banks_v2(
        clip_model=CLIP_MODEL, dataset=_full_ds,
        cache_dir=os.path.join(OUT_ROOT, "banks", "visa_full_official"),
        bank_tag="visa_full_official", aux_dataset="visa", split_kind="full_aux_official",
        device=DEVICE, average_neighbor_fn=REPO_IMPORTS["average_neighbor"],
        image_size=DRY_IMAGE_SIZE, batch_size=4,
    )
    _ft_tr = run_phase2_training(
        exp_tag=EXP_TAG + "_ft_plus_s111", model_type="mrad-ft", aux_dataset="visa",
        split_kind="full_aux_official", save_dir=os.path.join(OUT_ROOT, "final_ckpts", "visa", "ft_plus_s111"),
        train_dataset=_full_ds, clip_model=CLIP_MODEL, cache_tuple=_full_cache, bank_manifest=_full_bmeta,
        repo_imports=REPO_IMPORTS, protocol="paper_exact", ft_epochs=1, batch_size=4,
        image_size=DRY_IMAGE_SIZE, seed=111, use_ft_scheduler=True, use_ema=True, device=DEVICE,
    )
    _cl_tr = run_phase2_training(
        exp_tag=EXP_TAG + "_clip_plus_s111", model_type="mrad-clip", aux_dataset="visa",
        split_kind="full_aux_official", save_dir=os.path.join(OUT_ROOT, "final_ckpts", "visa", "clip_plus_s111"),
        train_dataset=_full_ds, clip_model=CLIP_MODEL, cache_tuple=_full_cache, bank_manifest=_full_bmeta,
        repo_imports=REPO_IMPORTS, protocol="paper_exact", ft_epochs=1, clip_epochs=1, batch_size=4,
        image_size=DRY_IMAGE_SIZE, seed=111, use_ft_scheduler=False, use_ema=False, device=DEVICE,
    )
    _pdim, _idim = int(_full_cache[2].shape[1]), int(_full_cache[0].shape[1])
    _ft_mods, _ft_sha = load_head_modules_from_phase2_ckpt(
        ckpt_path=_ft_tr["final_path"], model_type="mrad-ft", clip_model=CLIP_MODEL,
        patch_in_dim=_pdim, img_dim=_idim, repo_imports=REPO_IMPORTS, device=DEVICE,
    )
    _cl_mods, _cl_sha = load_head_modules_from_phase2_ckpt(
        ckpt_path=_cl_tr["final_path"], model_type="mrad-clip", clip_model=CLIP_MODEL,
        patch_in_dim=_pdim, img_dim=_idim, repo_imports=REPO_IMPORTS, device=DEVICE,
    )
    _head_icfg = {
        "mrad-ft": {"k": 0.5, "top_m": None, "use_hflip_tta": False, "top_percentiles": [0.005, 0.01, 0.02], "percentile_weights": [0.3333, 0.3333, 0.3334]},
        "mrad-clip": {"k": 0.5, "top_m": 16, "use_hflip_tta": True, "top_percentiles": [0.01], "percentile_weights": [1.0]},
    }
    _mpdd_wk = os.path.join(OUT_ROOT, "work_data", "mpdd_gate")
    get_adapter("mpdd").prepare_and_audit(DISCOVERED_DATASETS["mpdd"], _mpdd_wk, strict=True)
    _mpdd_ds = NormalizedAnomalyDatasetV2(_mpdd_wk, "mpdd", transform=_pre, target_transform=_tpre)
    _gate = run_phase2_8_image_equivalence_gate(
        dataset=_mpdd_ds, clip_model=CLIP_MODEL, cache_tuple=_full_cache,
        heads_modules={"mrad-ft": _ft_mods, "mrad-clip": _cl_mods},
        head_inference_configs=_head_icfg, repo_imports=REPO_IMPORTS,
        image_size=DRY_IMAGE_SIZE, sigma=1, device=DEVICE,
        report_path=os.path.join(OUT_ROOT, "phase2_shared_backbone_gate_report.json"),
    )
    _batch = run_phase2_industrial_target_batch(
        output_root=os.path.join(OUT_ROOT, "final_eval"),
        exp_tag=EXP_TAG, discovered_datasets=DISCOVERED_DATASETS,
        batch_profile="industrial_small", explicit_datasets=["mpdd"],
        session_target_hours=1.0, hardware_profile=HW_PROFILE,
        clip_model=CLIP_MODEL,
        aux_contexts={"visa": {
            "cache_tuple": _full_cache,
            "heads_modules": {"mrad-ft": _ft_mods, "mrad-clip": _cl_mods},
            "head_inference_configs": _head_icfg,
            "ckpt_shas": {"mrad-ft": _ft_sha, "mrad-clip": _cl_sha},
        }},
        repo_imports=REPO_IMPORTS, image_size=DRY_IMAGE_SIZE, sigma=1, device=DEVICE,
        async_workers=1, async_inflight=1, executor_kind="thread",
        save_heatmap_pack=True, heatmap_pack_size=32, heatmap_max_samples=8,
    )
    STAGE_OUTPUT = {"dry_run_screening": _scr["completed_newly"], "gate_status": _gate["status"], "target_batch": _batch}

elif PHASE2_STAGE in ("aux_screen_visa_ft", "aux_screen_visa_clip", "aux_screen_mvtec_all"):
    _aux = "visa" if "visa" in PHASE2_STAGE else "mvtec"
    _scope = "ft_only" if PHASE2_STAGE.endswith("_ft") else ("clip_only" if PHASE2_STAGE.endswith("_clip") else "all")
    _full_wk, _ = _prepare_aux_full_work(_aux)
    _split_info = build_auxiliary_split_dirs(_full_wk, _aux, os.path.join(OUT_ROOT, "aux_splits", _aux))
    _tr_ds = NormalizedAnomalyDatasetV2(_split_info["aux_train_dir"], _aux, transform=_pre, target_transform=_tpre)
    _vl_ds = NormalizedAnomalyDatasetV2(_split_info["aux_val_dir"], _aux, transform=_pre, target_transform=_tpre)
    _vl_aud = json.load(open(os.path.join(_split_info["aux_val_dir"], "split_audit.json"), "r", encoding="utf-8"))
    _aux_cache, _aux_bmeta = build_isolated_memory_banks_v2(
        clip_model=CLIP_MODEL, dataset=_tr_ds,
        cache_dir=os.path.join(OUT_ROOT, "banks", f"{_aux}_aux_train"),
        bank_tag=f"{_aux}_aux_train", aux_dataset=_aux, split_kind="aux_train_only",
        device=DEVICE, average_neighbor_fn=REPO_IMPORTS["average_neighbor"],
        forbidden_categories=_split_info["val_categories"],
        forbidden_sample_ids=_split_info["val_sample_ids"],
        image_size=DRY_IMAGE_SIZE, batch_size=BATCH_SIZE,
    )
    STAGE_OUTPUT = run_phase2_aux_screening(
        aux_dataset=_aux, aux_train_dataset=_tr_ds, aux_val_dataset=_vl_ds, aux_val_audit=_vl_aud,
        cache_tuple=_aux_cache, bank_manifest=_aux_bmeta, clip_model=CLIP_MODEL, repo_imports=REPO_IMPORTS,
        out_root=os.path.join(OUT_ROOT, "aux_screening", _aux),
        screen_scope=_scope, explicit_experiments=EXPLICIT_EXPERIMENTS,
        ft_epochs=FT_EPOCHS, clip_epochs=CLIP_EPOCHS, batch_size=BATCH_SIZE,
        image_size=DRY_IMAGE_SIZE, sigma=SIGMA, device=DEVICE,
        async_workers=PRO_CFG["async_workers"], async_inflight=PRO_CFG["async_inflight"],
        executor_kind=PRO_CFG["executor_kind"], session_target_hours=SESSION_TARGET_HOURS,
        drive_backup_dir=DRIVE_BACKUP_DIR, amp=USE_AMP,
    )

elif PHASE2_STAGE == "final_train_full_aux":
    _ft_yaml = FINAL_FT_CONFIG_PATH or os.path.join(WORK_ROOT, "configs", "final_ft_plus.yaml")
    _cl_yaml = FINAL_CLIP_CONFIG_PATH or os.path.join(WORK_ROOT, "configs", "final_clip_plus.yaml")
    _ft_cfg, _ft_csha = load_and_verify_config_yaml(_ft_yaml, require_sidecar_sha=True)
    _cl_cfg, _cl_csha = load_and_verify_config_yaml(_cl_yaml, require_sidecar_sha=True)
    if _ft_cfg.get("status") != "FROZEN_FOR_TARGET_EVAL" or _cl_cfg.get("status") != "FROZEN_FOR_TARGET_EVAL":
        raise RuntimeError(
            "Refusing final full-aux training before auxiliary validation freeze! Update configs/final_ft_plus.yaml "
            "and configs/final_clip_plus.yaml with winning hyperparameters, set status='FROZEN_FOR_TARGET_EVAL', "
            "and regenerate .sha256 sidecars via save_frozen_config_yaml()."
        )
    _trained = {}
    for _aux in FINAL_TRAIN_AUX_LIST:
        _full_wk, _full_aud = _prepare_aux_full_work(_aux)
        _full_ds = NormalizedAnomalyDatasetV2(_full_wk, _aux, transform=_pre, target_transform=_tpre)
        _full_cache, _full_bmeta = build_isolated_memory_banks_v2(
            clip_model=CLIP_MODEL, dataset=_full_ds,
            cache_dir=os.path.join(OUT_ROOT, "banks", f"{_aux}_full_official"),
            bank_tag=f"{_aux}_full_official", aux_dataset=_aux, split_kind="full_aux_official",
            device=DEVICE, average_neighbor_fn=REPO_IMPORTS["average_neighbor"],
            image_size=DRY_IMAGE_SIZE, batch_size=BATCH_SIZE,
            dataset_manifest_hash=_full_aud.get("dataset_manifest_hash", "full_aux"),
        )
        _fh = _ft_cfg["per_aux"][_aux]
        _ch = _cl_cfg["per_aux"][_aux]
        _trained[_aux] = {"ft_plus": {}, "clip_plus": {}}
        for _sd in _fh.get("seeds", [111, 222, 333]):
            _trained[_aux]["ft_plus"][str(_sd)] = run_phase2_training(
                exp_tag=f"{EXP_TAG}_ft_plus_{_aux}_s{_sd}", model_type="mrad-ft", aux_dataset=_aux,
                split_kind="full_aux_official", save_dir=os.path.join(OUT_ROOT, "final_ckpts", _aux, f"ft_plus_s{_sd}"),
                train_dataset=_full_ds, clip_model=CLIP_MODEL, cache_tuple=_full_cache, bank_manifest=_full_bmeta,
                repo_imports=REPO_IMPORTS, protocol=_fh["protocol"], learning_rate=_fh["learning_rate"],
                cls_loss=_fh["cls_loss"], ft_epochs=int(_fh.get("ft_epochs", FT_EPOCHS)), batch_size=BATCH_SIZE,
                image_size=DRY_IMAGE_SIZE, seed=int(_sd), use_ft_scheduler=bool(_fh["use_ft_scheduler"]),
                use_ema=bool(_fh["use_ema"]), ema_decay_min=float(_fh.get("ema_decay_min", 0.90)),
                ema_decay_max=float(_fh.get("ema_decay_max", 0.995)), ema_warmup_steps=int(_fh.get("ema_warmup_steps", 100)),
                top_m_train=_fh.get("top_m_train"), amp=USE_AMP, device=DEVICE, force_retrain=FORCE_RETRAIN,
                dataset_manifest_hash=_full_aud.get("dataset_manifest_hash", "full_aux"),
            )
        _cl_seeds = _ch.get("seeds", [111])
        if len(_cl_seeds) > 1:
            print("[NOTE] Training multi-seed CLIP+ seeds:", _cl_seeds)
        for _sd in _cl_seeds:
            _trained[_aux]["clip_plus"][str(_sd)] = run_phase2_training(
                exp_tag=f"{EXP_TAG}_clip_plus_{_aux}_s{_sd}", model_type="mrad-clip", aux_dataset=_aux,
                split_kind="full_aux_official", save_dir=os.path.join(OUT_ROOT, "final_ckpts", _aux, f"clip_plus_s{_sd}"),
                train_dataset=_full_ds, clip_model=CLIP_MODEL, cache_tuple=_full_cache, bank_manifest=_full_bmeta,
                repo_imports=REPO_IMPORTS, protocol=_ch["protocol"], learning_rate=_ch["learning_rate"],
                cls_loss=_ch["cls_loss"], ft_epochs=int(_ch.get("ft_epochs", FT_EPOCHS)),
                clip_epochs=int(_ch.get("clip_epochs", CLIP_EPOCHS)), batch_size=BATCH_SIZE,
                image_size=DRY_IMAGE_SIZE, seed=int(_sd), use_ft_scheduler=bool(_ch.get("use_ft_scheduler", False)),
                use_clip_scheduler=bool(_ch.get("use_clip_scheduler", False)),
                use_ema=bool(_ch["use_ema"]), ema_decay_min=float(_ch.get("ema_decay_min", 0.90)),
                ema_decay_max=float(_ch.get("ema_decay_max", 0.995)), ema_warmup_steps=int(_ch.get("ema_warmup_steps", 100)),
                top_m_train=_ch.get("top_m_train"), amp=USE_AMP, device=DEVICE, force_retrain=FORCE_RETRAIN,
                dataset_manifest_hash=_full_aud.get("dataset_manifest_hash", "full_aux"),
            )
        if DRIVE_BACKUP_DIR:
            from src_v2.phase2_eval_and_heatmaps import backup_phase2_artifacts_to_dir
            backup_phase2_artifacts_to_dir(OUT_ROOT, DRIVE_BACKUP_DIR, include_banks_and_ckpts=True)
            print(f"[Drive Backup] Saved final_ckpts & banks after {_aux} -> {DRIVE_BACKUP_DIR}")
    STAGE_OUTPUT = {"ft_config_sha256": _ft_csha, "clip_config_sha256": _cl_csha, "trained": _trained}

elif PHASE2_STAGE == "final_eval_industrial":
    _ft_yaml = FINAL_FT_CONFIG_PATH or os.path.join(WORK_ROOT, "configs", "final_ft_plus.yaml")
    _cl_yaml = FINAL_CLIP_CONFIG_PATH or os.path.join(WORK_ROOT, "configs", "final_clip_plus.yaml")
    _ft_cfg, _ = load_and_verify_config_yaml(_ft_yaml, require_sidecar_sha=True)
    _cl_cfg, _ = load_and_verify_config_yaml(_cl_yaml, require_sidecar_sha=True)
    if _ft_cfg.get("status") != "FROZEN_FOR_TARGET_EVAL" or _cl_cfg.get("status") != "FROZEN_FOR_TARGET_EVAL":
        raise RuntimeError("Configs must have status='FROZEN_FOR_TARGET_EVAL' before running industrial target eval!")

    # Locate trained Phase 2 checkpoints + banks under OUT_ROOT, CKPT_DRIVE_DIR, DRIVE_BACKUP_DIR, or SEARCH_ROOTS
    _ckpt_search = [OUT_ROOT]
    for _extra_dir in (CKPT_DRIVE_DIR, DRIVE_BACKUP_DIR):
        if _extra_dir and os.path.isdir(_extra_dir) and _extra_dir not in _ckpt_search:
            _ckpt_search.append(_extra_dir)
    _ckpt_search.extend(SEARCH_ROOTS)
    def _find_file(rel_end):
        for _base in _ckpt_search:
            for _dp, _, _fns in os.walk(_base):
                for _fn in _fns:
                    _fp = os.path.join(_dp, _fn)
                    if _fp.replace(os.sep, "/").endswith(rel_end):
                        return _fp
        return None

    AUX_CONTEXTS = {}
    for _aux in ("visa", "mvtec"):
        _ft_p = _find_file(f"final_ckpts/{_aux}/ft_plus_s{EVAL_SEED}/mrad_ft_plus_final.pth")
        _cl_p = _find_file(f"final_ckpts/{_aux}/clip_plus_s{EVAL_SEED}/mrad_clip_plus_final.pth") or _find_file(f"final_ckpts/{_aux}/clip_plus_s111/mrad_clip_plus_final.pth")
        _bi_p = _find_file(f"cache_model_{_aux}_full_official.pt") or _find_file(f"cache_model_{_aux}.pt")
        _bp_p = _find_file(f"cache_patch_model_{_aux}_full_official.pt") or _find_file(f"cache_patch_model_{_aux}.pt")
        if not (_ft_p and _cl_p and _bi_p and _bp_p):
            continue
        _di = torch_load_compat(_bi_p, map_location="cpu")
        _dp_t = torch_load_compat(_bp_p, map_location="cpu")
        _ctup = (_di["keys"].to(DEVICE), _di["values"].to(DEVICE), _dp_t["keys"].to(DEVICE), _dp_t["values"].to(DEVICE))
        _pdim, _idim = int(_ctup[2].shape[1]), int(_ctup[0].shape[1])
        _fm, _fs = load_head_modules_from_phase2_ckpt(
            ckpt_path=_ft_p, model_type="mrad-ft", clip_model=CLIP_MODEL,
            patch_in_dim=_pdim, img_dim=_idim, repo_imports=REPO_IMPORTS, device=DEVICE,
        )
        _cm, _cs = load_head_modules_from_phase2_ckpt(
            ckpt_path=_cl_p, model_type="mrad-clip", clip_model=CLIP_MODEL,
            patch_in_dim=_pdim, img_dim=_idim, repo_imports=REPO_IMPORTS, device=DEVICE,
        )
        _fh, _ch = _ft_cfg["per_aux"][_aux], _cl_cfg["per_aux"][_aux]
        AUX_CONTEXTS[_aux] = {
            "cache_tuple": _ctup,
            "heads_modules": {"mrad-ft": _fm, "mrad-clip": _cm},
            "ckpt_shas": {"mrad-ft": _fs, "mrad-clip": _cs},
            "head_inference_configs": {
                "mrad-ft": {
                    "k": float(_fh["k"]), "top_m": _fh.get("top_m_infer"),
                    "use_hflip_tta": bool(_fh.get("use_hflip_tta", False)),
                    "top_percentiles": list(_fh.get("top_percentiles", [0.01])),
                    "percentile_weights": list(_fh.get("percentile_weights", [1.0])),
                },
                "mrad-clip": {
                    "k": float(_ch["k"]), "top_m": _ch.get("top_m_infer"),
                    "use_hflip_tta": bool(_ch.get("use_hflip_tta", False)),
                    "top_percentiles": list(_ch.get("top_percentiles", [0.01])),
                    "percentile_weights": list(_ch.get("percentile_weights", [1.0])),
                },
            },
        }
    if not AUX_CONTEXTS:
        raise RuntimeError("No trained Phase 2 checkpoints + banks found for final_eval_industrial!")

    # Mandatory 8-image shared-backbone equivalence gate on FT+ & CLIP+ BEFORE full target eval
    _t_gate0 = time.perf_counter()
    _g_aux = "visa" if "visa" in AUX_CONTEXTS else sorted(AUX_CONTEXTS.keys())[0]
    _g_ds_name = next((d for d in PHASE2_INDUSTRIAL_TARGETS if d in DISCOVERED_DATASETS and get_adapter(d).descriptor.aux_dataset == _g_aux), None)
    if _g_ds_name is None:
        raise RuntimeError("No attached industrial dataset matches loaded AUX_CONTEXTS for 8-image gate!")
    _g_wk = os.path.join(OUT_ROOT, "work_data", f"_gate_{_g_ds_name}")
    get_adapter(_g_ds_name).prepare_and_audit(DISCOVERED_DATASETS[_g_ds_name], _g_wk, strict=True)
    _g_ds = NormalizedAnomalyDatasetV2(_g_wk, _g_ds_name, transform=_pre, target_transform=_tpre)
    _gate = run_phase2_8_image_equivalence_gate(
        dataset=_g_ds, clip_model=CLIP_MODEL, cache_tuple=AUX_CONTEXTS[_g_aux]["cache_tuple"],
        heads_modules=AUX_CONTEXTS[_g_aux]["heads_modules"],
        head_inference_configs=AUX_CONTEXTS[_g_aux]["head_inference_configs"],
        repo_imports=REPO_IMPORTS, image_size=DRY_IMAGE_SIZE, sigma=SIGMA, device=DEVICE,
        report_path=os.path.join(OUT_ROOT, "phase2_shared_backbone_gate_report.json"),
    )
    if (time.perf_counter() - _t_gate0) > float(CANARY_BUDGET_SECONDS):
        raise RuntimeError("Phase 2 Canary Budget Exceeded!")
    print("Phase 2 8-Image Shared-Backbone Gate (FT+ & CLIP+ ONLY):", _gate["status"])

    _batch = run_phase2_industrial_target_batch(
        output_root=os.path.join(OUT_ROOT, "final_eval"),
        exp_tag=EXP_TAG, discovered_datasets=DISCOVERED_DATASETS,
        batch_profile=BATCH_PROFILE, explicit_datasets=EXPLICIT_DATASETS,
        session_target_hours=SESSION_TARGET_HOURS, hardware_profile=HW_PROFILE,
        clip_model=CLIP_MODEL, aux_contexts=AUX_CONTEXTS, repo_imports=REPO_IMPORTS,
        team_splits=TEAM_SPLITS, image_size=DRY_IMAGE_SIZE, sigma=SIGMA, device=DEVICE,
        async_workers=PRO_CFG["async_workers"], async_inflight=PRO_CFG["async_inflight"],
        executor_kind=PRO_CFG["executor_kind"],
        save_heatmap_pack=SAVE_HEATMAP_PACK, heatmap_pack_size=HEATMAP_PACK_SIZE,
        heatmap_max_samples=HEATMAP_MAX_SAMPLES, force_retest=FORCE_RETEST,
        drive_backup_dir=os.path.join(DRIVE_BACKUP_DIR, "final_eval") if DRIVE_BACKUP_DIR else None,
    )
    STAGE_OUTPUT = {"gate": _gate, "target_batch": _batch}
else:
    raise ValueError(f"Unknown PHASE2_STAGE: {PHASE2_STAGE!r}")

print("=== PHASE 2 STAGE COMPLETE ===")
print(json.dumps(STAGE_OUTPUT, indent=2, default=str)[:3000])
"""
    ))

    # Cell 4: Final Lightweight Backup & Optional Colab Auto-Disconnect
    cells.append(new_code_cell(
        """# === CELL 4: LIGHTWEIGHT DRIVE BACKUP (work_data/ EXCLUDED) & OPTIONAL COLAB UNASSIGN ===
if not EFFECTIVE_DRY_RUN and DRIVE_BACKUP_DIR:
    from src_v2.phase2_eval_and_heatmaps import backup_phase2_artifacts_to_dir
    _bk = backup_phase2_artifacts_to_dir(OUT_ROOT, DRIVE_BACKUP_DIR, include_banks_and_ckpts=True)
    print("Lightweight Phase 2 Drive backup complete (work_data/ excluded):", _bk)

if not EFFECTIVE_DRY_RUN and AUTO_DISCONNECT_COLAB and RT == "colab":
    try:
        from google.colab import runtime as _colab_rt
        time.sleep(5)
        print("Auto-disconnecting Colab runtime after lightweight backup...")
        _colab_rt.unassign()
    except Exception as _exc:
        print("[Colab auto-disconnect skipped]:", repr(_exc))
"""
    ))

    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.11.0"}
    nb.metadata["mrad_v2_notebook"] = {"name": "MRAD_v2_improved_gpu", "gpu_required": True, "phase": "Phase 2"}

    os.makedirs(OUT_V2_DIR, exist_ok=True)
    out_path = os.path.join(OUT_V2_DIR, "MRAD_v2_improved_gpu.ipynb")
    nbformat.validate(nb)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        nbformat.write(nb, f)
    return out_path


def build_master_export_cpu_notebook() -> str:
    src_bundle = _pack_files(SRC_V2_DIR, "src_v2", SRC_V2_MODULES)
    for cfg_name in ("phase2_ablation_grid.yaml", "final_ft_plus.yaml", "final_clip_plus.yaml"):
        cp = os.path.join(ROOT, "configs", cfg_name)
        if os.path.isfile(cp):
            src_bundle.update(_pack_single_file(cp, f"configs/{cfg_name}"))
        sp = cp + ".sha256"
        if os.path.isfile(sp):
            src_bundle.update(_pack_single_file(sp, f"configs/{cfg_name}.sha256"))
    bundle_json = json.dumps(src_bundle, indent=2, sort_keys=True)

    cells: List[Any] = []
    cells.append(new_markdown_cell(
        """# MRAD v2 — Phase 3 Zero-GPU Master Thesis Export (`MRAD_v2_master_export_cpu.ipynb`)

**Scope & Compute:** **0.00 GPU hours** (CPU-only). Non-destructively consolidates Phase 2 Wave 2 outputs (`2C_train`, `2D_non_dagm`, `2E_dagm`) into the canonical `outputs/phase2_industrial_v2/` layout while keeping Phase 1 (`outputs/paper_exact_lr5e-4_bce_seed111/`) and raw `sessions/` 100% untouched, then generates:
1. Unified thesis tables (`.csv`, `.xlsx`, `.md`, `.tex`) + multi-sheet `MRAD_V2_MASTER_THESIS_TABLES.xlsx`
2. 5 publication-grade **220-DPI** figures (`figures/*.png`)
3. 8 per-dataset + 1 hero **220-DPI true-RGB** anomaly heatmaps (`heatmaps/*.png`, zero gray fallbacks, zero GPU re-inference)
4. Master `RESULTS_PROVENANCE.csv`, `CHECKPOINT_AND_OUTPUT_INVENTORY.json`, `ENVIRONMENT_LOCK.json`, `REPRODUCTION_COMMANDS.md`, and clean submission **`MRAD_V2_THESIS_DELIVERABLES.zip`**."""
    ))

    # Cell 1: Configuration
    cells.append(new_code_cell(
        """# === CELL 1: CONFIGURATION (0 GPU HOURS) ===
import os

DRY_RUN = False          # Shipped False! Tests set MRAD_V2_DRY_RUN=1 or override DRY_RUN=True on temp copies
RUN_DIAGNOSTICS = False  # Shipped False!
EFFECTIVE_DRY_RUN = bool(DRY_RUN or os.environ.get("MRAD_V2_DRY_RUN", "") == "1")

RUN_CONSOLIDATE = True
WORKSPACE_ROOT = os.environ.get("MRAD_V2_WORKSPACE_ROOT") or os.path.abspath(os.getcwd())
EXPORT_DIR = os.environ.get("MRAD_V2_EXPORT_DIR") or None  # Default: <WORKSPACE_ROOT>/outputs/phase3_master_export

print("Phase 3 Master Export | DRY_RUN:", DRY_RUN, "| EFFECTIVE_DRY_RUN:", EFFECTIVE_DRY_RUN, "| RUN_DIAGNOSTICS:", RUN_DIAGNOSTICS)
print("WORKSPACE_ROOT:", WORKSPACE_ROOT)
"""
    ))

    # Cell 2: Materialize src_v2 bundle
    cells.append(new_code_cell(
        f"""# === CELL 2: MATERIALIZE UNIFIED src_v2/ BUNDLE ===
import json, sys, time

_EMBEDDED_SRC_V2_BUNDLE = {bundle_json}

{_UNPACK_HELPER_CODE}
if EFFECTIVE_DRY_RUN and os.environ.get("MRAD_V2_WORK_DIR"):
    WORK_ROOT = os.path.abspath(os.environ["MRAD_V2_WORK_DIR"])
    WORKSPACE_ROOT = WORK_ROOT
    os.makedirs(WORK_ROOT, exist_ok=True)
    w_cnt, v_cnt = _unpack_bundle(_EMBEDDED_SRC_V2_BUNDLE, WORK_ROOT)
    print("[src_v2 dry-run bootstrap] root:", WORK_ROOT, "| written:", w_cnt, "| verified:", v_cnt)
elif os.path.isdir(os.path.join(WORKSPACE_ROOT, "src_v2")):
    WORK_ROOT = WORKSPACE_ROOT
    if WORK_ROOT not in sys.path:
        sys.path.insert(0, WORK_ROOT)
    print("[src_v2 local workspace] using existing src_v2 in:", WORK_ROOT)
else:
    WORK_ROOT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath(os.getcwd())
    WORKSPACE_ROOT = WORK_ROOT
    os.makedirs(WORK_ROOT, exist_ok=True)
    w_cnt, v_cnt = _unpack_bundle(_EMBEDDED_SRC_V2_BUNDLE, WORK_ROOT)
    print("[src_v2 bootstrap] root:", WORK_ROOT, "| written:", w_cnt, "| verified:", v_cnt)

from src_v2.phase3_master_export import (
    ALL_14_COL_ORDER,
    FULL_18_ORDER,
    INDUSTRIAL_ORDER,
    run_phase3_master_export,
)
"""
    ))

    # Cell 3: Optional synthetic dry-run fixture builder
    cells.append(new_code_cell(
        """# === CELL 3: SYNTHETIC CPU FIXTURE (ONLY WHEN EFFECTIVE_DRY_RUN=True) ===
if EFFECTIVE_DRY_RUN:
    import csv
    import numpy as np
    from src_v2.env_utils import atomic_json_dump, sha256_file

    _p1_root = os.path.join(WORKSPACE_ROOT, "outputs", "paper_exact_lr5e-4_bce_seed111", "eval_all_heads_consolidated", "datasets")
    _p2_sess = os.path.join(WORKSPACE_ROOT, "outputs", "phase2_industrial_v2", "sessions")
    _a1 = os.path.join(WORKSPACE_ROOT, "audit_phase1_v2")
    _a2 = os.path.join(WORKSPACE_ROOT, "audit_phase2_v2")
    os.makedirs(_a1, exist_ok=True)
    os.makedirs(_a2, exist_ok=True)

    # Synthetic Phase 1 18-dataset metrics
    for _ds in FULL_18_ORDER:
        _dd = os.path.join(_p1_root, _ds)
        os.makedirs(_dd, exist_ok=True)
        for _hd in ("mrad-tf", "mrad-ft", "mrad-clip"):
            _htag = _hd.replace("-", "_")
            _m = {c: 85.0 for c in ALL_14_COL_ORDER}
            if _ds in ("headct", "brainmri", "br35h", "liver_ct"):
                for c in ALL_14_COL_ORDER[6:]:
                    _m[c] = "n/a (image-only)"
            if _ds in ("isic", "cvc_colondb", "cvc_clinicdb", "kvasir", "endo", "tn3k"):
                for c in ALL_14_COL_ORDER[:6]:
                    _m[c] = "n/a (pixel-only)"
            atomic_json_dump(
                os.path.join(_dd, f"metrics_14_{_htag}.json"),
                {"dataset": _ds, "model_type": _hd, "n_test_images": 100, "split_comparison_status": "MATCH_PAPER", "mean": _m},
            )
            atomic_json_dump(
                os.path.join(_dd, f"f2_pro_diagnostics_{_htag}.json"),
                {"per_category": {"cat0": {"official_200grid_diagnostics": {"fpr_max": 0.25}}}},
            )

    # Synthetic Phase 2 Wave 2 sessions (2C_train, 2D_non_dagm, 2E_dagm)
    for _aux in ("visa", "mvtec"):
        for _ck, _stem in (("ft_plus_s111", "mrad_ft_plus_final.pth"), ("clip_plus_s111", "mrad_clip_plus_final.pth")):
            _cp = os.path.join(_p2_sess, "2C_train", "final_ckpts", _aux, _ck, _stem)
            os.makedirs(os.path.dirname(_cp), exist_ok=True)
            with open(_cp, "wb") as _wf:
                _wf.write(b"dryrun_ckpt")

    for _ds in INDUSTRIAL_ORDER:
        _sname = "2E_dagm" if _ds == "dagm" else "2D_non_dagm"
        _dd = os.path.join(_p2_sess, _sname, "final_eval", "datasets", _ds)
        _hmd = os.path.join(_dd, "heatmap_pack")
        os.makedirs(_hmd, exist_ok=True)
        for _hd in ("mrad-ft", "mrad-clip"):
            _htag = _hd.replace("-", "_")
            atomic_json_dump(
                os.path.join(_dd, f"metrics_14_{_htag}.json"),
                {
                    "dataset": _ds, "head": _hd, "n_samples": 100, "n_categories": 1,
                    "split_comparison_status": "MATCH_PAPER", "paper_comparable": _ds not in ("sdd", "dagm"),
                    "checkpoint_sha256": "0" * 64, "mean_200grid_fpr_coverage_pct": 85.0,
                    "wall_time_s": 12.0, "peak_vram_mb": 1024.0, "evaluated_at_utc": "2026-12-10T00:00:00+00:00",
                    "macro_mean": {c: 86.5 for c in ALL_14_COL_ORDER},
                },
            )
        atomic_json_dump(
            os.path.join(_dd, f"{_ds}_completion.json"),
            {"dataset": _ds, "shared_wall_time_s": 12.0, "split_comparison_status": "MATCH_PAPER", "paper_comparable": True, "heads": ["mrad-ft", "mrad-clip"], "checkpoint_shas": {}},
        )
        _rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        _rgb[:, :, 0] = 180
        _rgb[8:24, 8:24, 1] = 220
        _gt = np.zeros((32, 32), dtype=np.uint8)
        _gt[10:22, 10:22] = 1
        _am = np.linspace(0.0, 1.0, 32 * 32, dtype=np.float32).reshape(32, 32).astype(np.float16)
        _npzp = os.path.join(_hmd, "sample_00.npz")
        np.savez_compressed(_npzp, rgb_u8=_rgb, gt_mask_u8=_gt, amap_mrad_ft_f16=_am, amap_mrad_clip_f16=_am)
        atomic_json_dump(
            os.path.join(_hmd, "heatmap_pack_manifest.json"),
            {
                "true_rgb_guaranteed": True, "selection_scope": "full_dataset_ranking_over_all_N_test_images",
                "total_dataset_samples": 100, "primary_rank_head": "mrad-clip", "total_saved_samples": 1,
                "total_pack_bytes": os.path.getsize(_npzp),
                "samples": [{
                    "sample_id": f"{_ds}_cat0_00", "cls_name": "cat0", "label": 1,
                    "buckets": ["full_set_best_tp_rank_1"], "npz_relpath": "sample_00.npz",
                    "per_head": {
                        "mrad-ft": {"fused_score": 0.91, "map_min": 0.0, "map_max": 1.0},
                        "mrad-clip": {"fused_score": 0.93, "map_min": 0.0, "map_max": 1.0},
                    },
                }],
            },
        )

    # Synthetic Wave 1 screening CSV
    with open(os.path.join(_a2, "WAVE1_SCREENING_ALL_CANDIDATES.csv"), "w", encoding="utf-8", newline="") as _cf:
        _w = csv.writer(_cf)
        _w.writerow(["aux_dataset", "model_type", "rank", "candidate_name", "eligible", "mean_5_delta", "Pixel_AUROC", "Image_AUROC", "Image_AP", "AUPRO_30", "PRO_30_official", "AUPRO_5", "F2_200grid_fpr_coverage_pct"])
        for _ax in ("visa", "mvtec"):
            for _mt, _cn in (("mrad-ft", "ft_ctrl_paper_exact"), ("mrad-ft", "ft_ablation_a_no_cosine"), ("mrad-ft", "ft_ablation_c_hflip_tta"), ("mrad-clip", "clip_ablation_c_hflip_tta")):
                _w.writerow([_ax, _mt, 1, _cn, True, 0.35, 92.0, 90.0, 91.0, 88.0, 85.0, 70.0, 80.0])
    print("[Dry-Run] Synthetic Phase 1 + Phase 2 fixture initialized under:", WORKSPACE_ROOT)
"""
    ))

    # Cell 4: Execute Master Export Pipeline & Print Summary
    cells.append(new_code_cell(
        """# === CELL 4: EXECUTE PHASE 3 MASTER EXPORT (0 GPU) ===
t0 = time.perf_counter()
EXPORT_SUMMARY = run_phase3_master_export(
    workspace_root=WORKSPACE_ROOT,
    export_dir=EXPORT_DIR,
    run_consolidate=RUN_CONSOLIDATE,
)
elapsed = round(time.perf_counter() - t0, 2)
print(f"=== PHASE 3 MASTER EXPORT COMPLETE in {elapsed:.2f}s ===")
print(json.dumps(EXPORT_SUMMARY, indent=2))
"""
    ))

    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.11.0"}
    nb.metadata["mrad_v2_notebook"] = {"name": "MRAD_v2_master_export_cpu", "gpu_required": False, "phase": "Phase 3"}

    os.makedirs(OUT_V2_DIR, exist_ok=True)
    out_path = os.path.join(OUT_V2_DIR, "MRAD_v2_master_export_cpu.ipynb")
    nbformat.validate(nb)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        nbformat.write(nb, f)
    return out_path


def build_all_phase1_notebooks() -> Dict[str, str]:
    from src_v2.env_utils import atomic_json_dump

    src_bundle = _pack_files(SRC_V2_DIR, "src_v2", SRC_V2_MODULES)
    tfm_path = os.path.join(ROOT, "audit_phase0", "TABLE_FILL_MATRIX.csv")
    if os.path.isfile(tfm_path):
        src_bundle.update(_pack_single_file(tfm_path, "audit_phase0/TABLE_FILL_MATRIX.csv"))
    for cfg_name in ("phase2_ablation_grid.yaml", "final_ft_plus.yaml", "final_clip_plus.yaml"):
        cp = os.path.join(ROOT, "configs", cfg_name)
        if os.path.isfile(cp):
            src_bundle.update(_pack_single_file(cp, f"configs/{cfg_name}"))
        sp = cp + ".sha256"
        if os.path.isfile(sp):
            src_bundle.update(_pack_single_file(sp, f"configs/{cfg_name}.sha256"))
    ref_bundle = _pack_files(REF_REPO_DIR, "MRAD", REF_REPO_CORE_FILES)
    bundles_p = os.path.join(OUT_V2_DIR, "mrad_v2_bundles.json")
    atomic_json_dump(
        bundles_p,
        {"_EMBEDDED_SRC_V2_BUNDLE": src_bundle, "_EMBEDDED_REF_REPO_BUNDLE": ref_bundle},
        indent=2,
    )
    return {
        "backfill_cpu": build_backfill_cpu_notebook(),
        "eval_all_heads_gpu": build_eval_all_heads_gpu_notebook(),
        "improved_gpu": build_improved_gpu_notebook(),
        "master_export_cpu": build_master_export_cpu_notebook(),
        "bundles_json": bundles_p,
    }


if __name__ == "__main__":
    built = build_all_phase1_notebooks()
    for k, p in built.items():
        print(f"Built {k}: {p} ({os.path.getsize(p):,} bytes)")
