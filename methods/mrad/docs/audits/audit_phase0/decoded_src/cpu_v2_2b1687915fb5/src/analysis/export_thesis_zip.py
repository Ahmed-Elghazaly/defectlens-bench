"""Thesis artifact packager exporting <EXP_TAG>_thesis_artifacts.zip (Part XVII §40).

Includes: JSON summaries, CSV tables, LaTeX .tex tables, paper comparison, per-category metrics,
env_info.json, run_manifest.json/md, history.json, logs, high-resolution figures (PNG/PDF),
heatmaps, dataset audit summaries, and checkpoint .meta.json sidecars.
Strictly EXCLUDES large .pth/.pt weights, raw datasets, and raw .npz map arrays.
"""

from __future__ import annotations

import os
import zipfile
from typing import Any, Dict, List, Optional

INCLUDED_EXTENSIONS = {
    ".json",
    ".csv",
    ".tex",
    ".md",
    ".txt",
    ".png",
    ".pdf",
}
EXCLUDED_EXTENSIONS = {
    ".pth",
    ".pt",
    ".npz",
    ".tar",
    ".xz",
    ".gz",
    ".zip",
    ".bin",
    ".safetensors",
}


def export_thesis_artifacts_zip(
    exp_res_root: str,
    exp_tag: str,
    *,
    ckpt_exp_dir: Optional[str] = None,
    out_zip_path: Optional[str] = None,
    extra_files: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Bundle all lightweight thesis artifacts into <EXP_TAG>_thesis_artifacts.zip."""
    if not os.path.isdir(exp_res_root):
        raise FileNotFoundError(f"Experiment results directory does not exist: {exp_res_root}")

    zip_path = out_zip_path or os.path.join(exp_res_root, f"{exp_tag}_thesis_artifacts.zip")
    tmp_zip = zip_path + ".tmp"
    included: List[str] = []
    excluded: List[str] = []

    def _should_include(abs_path: str) -> bool:
        ext = os.path.splitext(abs_path)[1].lower()
        if ext in EXCLUDED_EXTENSIONS:
            return False
        if ext not in INCLUDED_EXTENSIONS:
            return False
        if os.path.abspath(abs_path) in (os.path.abspath(zip_path), os.path.abspath(tmp_zip)):
            return False
        return True

    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            # 1. Experiment results tree (JSON, CSV, TEX, MD, logs, 200+ DPI PNG/PDF figures & heatmaps)
            for dp, _, fns in os.walk(exp_res_root):
                for fn in sorted(fns):
                    fp = os.path.join(dp, fn)
                    rel = os.path.relpath(fp, exp_res_root).replace("\\", "/")
                    if _should_include(fp):
                        arcname = f"{exp_tag}/results/{rel}"
                        zf.write(fp, arcname=arcname)
                        included.append(arcname)
                    else:
                        excluded.append(rel)

            # 2. Checkpoint metadata sidecars, history.json, exp_meta.json, training log.txt (NEVER .pth!)
            if ckpt_exp_dir and os.path.isdir(ckpt_exp_dir):
                for dp, _, fns in os.walk(ckpt_exp_dir):
                    for fn in sorted(fns):
                        fp = os.path.join(dp, fn)
                        rel = os.path.relpath(fp, ckpt_exp_dir).replace("\\", "/")
                        if _should_include(fp):
                            arcname = f"{exp_tag}/checkpoints_metadata/{rel}"
                            zf.write(fp, arcname=arcname)
                            included.append(arcname)
                        else:
                            excluded.append(f"ckpt/{rel}")

            # 3. Optional extra reports (e.g. Phase 1 audit reports)
            for ef in extra_files or []:
                if os.path.isfile(ef) and _should_include(ef):
                    arcname = f"{exp_tag}/reports/{os.path.basename(ef)}"
                    zf.write(ef, arcname=arcname)
                    included.append(arcname)

        os.replace(tmp_zip, zip_path)
    except Exception:
        if os.path.exists(tmp_zip):
            try:
                os.remove(tmp_zip)
            except OSError:
                pass
        raise

    return {
        "zip_path": zip_path,
        "zip_size_bytes": os.path.getsize(zip_path),
        "included_count": len(included),
        "excluded_count": len(excluded),
        "included_files": included,
        "excluded_files_sample": excluded[:20],
    }
