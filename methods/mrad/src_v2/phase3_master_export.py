"""Phase 3 Zero-GPU Master Export Engine: Wave 2 Consolidation, Unified Tables, 220-DPI Figures, RGB Heatmaps & Thesis ZIP.

Consumes ONE immutable Phase 1 consolidated directory + Wave 1/Wave 2 Phase 2 outputs (zero raw datasets, zero GPU)
and produces all Spec Phase 3 Deliverables #1-#7:
  1. Canonical Phase 2 consolidation (`outputs/phase2_industrial_v2/`) without touching raw `sessions/` or Phase 1.
  2. Multi-format tables (CSV, styled XLSX, Markdown, LaTeX booktabs):
       - mrad_expanded_team_table.{csv,xlsx,md,tex}         (Phase 1 full 18/18 baseline across all 14 metrics)
       - mrad_paper_vs_old_vs_improved.{csv,xlsx,md,tex}    (Phase 2 8/8 industrial: Paper vs Phase 1 vs FT+/CLIP+ + deltas)
       - mrad_wave1_screening_ablations.{csv,xlsx,md,tex}   (Wave 1 50/50 screening & ablation ledger)
       - MRAD_V2_MASTER_THESIS_TABLES.xlsx                  (Unified multi-sheet thesis workbook)
  3. Publication 220-DPI figures (`figures/*.png`) including Phase 1 vs Phase 2 bars, delta heatmaps, F2/F4 causal proof,
     Wave 1 ablation leaderboards, and 18-dataset overview.
  4. True-RGB 220-DPI anomaly heatmaps (`heatmaps/*.png`) rendered directly from saved `heatmap_pack/` archives
     (colorbars with exact unscaled [min, max], GT contours, zero gray fallbacks, exact full-set ranking provenance).
  5. Updated `RESULTS_PROVENANCE.csv`, `CHECKPOINT_AND_OUTPUT_INVENTORY.json`, `ENVIRONMENT_LOCK.json`,
     `REPRODUCTION_COMMANDS.md`, and clean submission `MRAD_V2_THESIS_DELIVERABLES.zip` (excluding raw datasets & large binaries).

Python 3.11-3.13 compatible syntax only (zero skimage dependency).
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd

from src_v2.env_utils import atomic_json_dump, save_env_info, sha256_file
from src_v2.phase2_splits import PHASE2_INDUSTRIAL_TARGETS

# Canonical display names & tiers for all 18 evaluated datasets
DATASET_DISPLAY: Dict[str, Tuple[str, str, str, bool]] = {
    # id: (Display Name, Domain, Tier, Paper Comparable)
    "mvtec": ("MVTec-AD", "Industrial", "OFFICIAL_PAPER_MAIN", True),
    "visa": ("VisA", "Industrial", "OFFICIAL_PAPER_MAIN", True),
    "btad": ("BTAD", "Industrial", "OFFICIAL_PAPER_MAIN", True),
    "mpdd": ("MPDD", "Industrial", "OFFICIAL_PAPER_MAIN", True),
    "dtd_synthetic": ("DTD-Synthetic", "Industrial", "OFFICIAL_PAPER_MAIN", True),
    "ksdd2": ("KSDD2", "Industrial", "OFFICIAL_PAPER_MAIN", True),
    "sdd": ("SDD", "Industrial", "OFFICIAL_PAPER_MAIN", False),
    "dagm": ("DAGM", "Industrial", "OFFICIAL_PAPER_MAIN", False),
    "headct": ("HeadCT", "Medical (Image-Only)", "OFFICIAL_PAPER_MAIN", True),
    "brainmri": ("BrainMRI", "Medical (Image-Only)", "OFFICIAL_PAPER_MAIN", True),
    "br35h": ("Br35H", "Medical (Image-Only)", "OFFICIAL_PAPER_MAIN", True),
    "isic": ("ISIC", "Medical (Pixel-Only)", "OFFICIAL_PAPER_MAIN", True),
    "cvc_colondb": ("CVC-ColonDB", "Medical (Pixel-Only)", "OFFICIAL_PAPER_MAIN", True),
    "cvc_clinicdb": ("CVC-ClinicDB", "Medical (Pixel-Only)", "OFFICIAL_PAPER_MAIN", True),
    "kvasir": ("Kvasir", "Medical (Pixel-Only)", "OFFICIAL_PAPER_MAIN", True),
    "endo": ("Endo", "Medical (Pixel-Only)", "OFFICIAL_PAPER_MAIN", True),
    "liver_ct": ("Liver CT", "Medical (Image-Only)", "OFFICIAL_PAPER_APPENDIX_C6", True),
    "tn3k": ("TN3K", "Medical (Pixel-Only)", "EXPLORATORY_TEAM_PDF", False),
}

INDUSTRIAL_ORDER: Tuple[str, ...] = (
    "mvtec",
    "visa",
    "btad",
    "mpdd",
    "dtd_synthetic",
    "ksdd2",
    "sdd",
    "dagm",
)
INDUSTRIAL_MATCH_PAPER: Tuple[str, ...] = ("mvtec", "visa", "btad", "mpdd", "dtd_synthetic", "ksdd2")
FULL_18_ORDER: Tuple[str, ...] = (
    "mvtec",
    "visa",
    "btad",
    "mpdd",
    "dtd_synthetic",
    "ksdd2",
    "sdd",
    "dagm",
    "headct",
    "brainmri",
    "br35h",
    "isic",
    "cvc_colondb",
    "cvc_clinicdb",
    "kvasir",
    "endo",
    "liver_ct",
    "tn3k",
)

ALL_14_COL_ORDER: Tuple[str, ...] = (
    "Image AUROC",
    "Image F1-max",
    "Image AP",
    "Image AUPR",
    "Image TPR @1% FPR",
    "Image TPR @5% FPR",
    "Pixel AUROC",
    "Pixel F1-max",
    "Pixel AP",
    "Pixel PR area (adeval)",
    "Pixel AUPR",
    "AUPRO @30%",
    "PRO @30% (MRAD grid)",
    "AUPRO @5%",
)

P2_COMPARE_METRICS: Tuple[str, ...] = (
    "Image AUROC",
    "Image AP",
    "Image F1-max",
    "Pixel AUROC",
    "Pixel AP",
    "Pixel F1-max",
    "PRO @30% (MRAD grid)",
    "AUPRO @30%",
    "AUPRO @5%",
)

PAPER_TABLE1_INDUSTRIAL: Dict[str, Dict[str, Dict[str, float]]] = {
    "mvtec": {
        "mrad-ft": {"Pixel AUROC": 92.2, "PRO @30% (MRAD grid)": 85.4, "Image AUROC": 92.3, "Image AP": 96.6},
        "mrad-clip": {"Pixel AUROC": 93.0, "PRO @30% (MRAD grid)": 86.8, "Image AUROC": 94.0, "Image AP": 97.4},
    },
    "visa": {
        "mrad-ft": {"Pixel AUROC": 95.9, "PRO @30% (MRAD grid)": 89.1, "Image AUROC": 85.5, "Image AP": 87.8},
        "mrad-clip": {"Pixel AUROC": 95.9, "PRO @30% (MRAD grid)": 88.0, "Image AUROC": 85.7, "Image AP": 88.3},
    },
    "btad": {
        "mrad-ft": {"Pixel AUROC": 94.7, "PRO @30% (MRAD grid)": 74.3, "Image AUROC": 94.5, "Image AP": 97.7},
        "mrad-clip": {"Pixel AUROC": 95.4, "PRO @30% (MRAD grid)": 72.8, "Image AUROC": 92.8, "Image AP": 94.2},
    },
    "mpdd": {
        "mrad-ft": {"Pixel AUROC": 97.4, "PRO @30% (MRAD grid)": 90.6, "Image AUROC": 79.9, "Image AP": 80.6},
        "mrad-clip": {"Pixel AUROC": 97.9, "PRO @30% (MRAD grid)": 90.6, "Image AUROC": 81.8, "Image AP": 83.4},
    },
    "dtd_synthetic": {
        "mrad-ft": {"Pixel AUROC": 97.2, "PRO @30% (MRAD grid)": 90.8, "Image AUROC": 94.1, "Image AP": 97.8},
        "mrad-clip": {"Pixel AUROC": 98.1, "PRO @30% (MRAD grid)": 89.8, "Image AUROC": 96.0, "Image AP": 98.4},
    },
    "ksdd2": {
        "mrad-ft": {"Pixel AUROC": 98.8, "PRO @30% (MRAD grid)": 89.8, "Image AUROC": 92.9, "Image AP": 86.6},
        "mrad-clip": {"Pixel AUROC": 98.9, "PRO @30% (MRAD grid)": 95.6, "Image AUROC": 95.1, "Image AP": 88.9},
    },
}


def _copy_if_newer_or_missing(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size == src.stat().st_size:
        return
    shutil.copy2(src, dst)


def _copy_tree_safe(src_dir: Path, dst_dir: Path) -> int:
    count = 0
    if not src_dir.is_dir():
        return 0
    for fp in sorted(src_dir.rglob("*")):
        if fp.is_file():
            rel = fp.relative_to(src_dir)
            _copy_if_newer_or_missing(fp, dst_dir / rel)
            count += 1
    return count


def consolidate_phase2_outputs(
    phase2_root: str,
    *,
    sessions_subdir: str = "sessions",
) -> Dict[str, Any]:
    """Copy Wave 1 & Wave 2 raw session exports into canonical outputs/phase2_industrial_v2/ without modifying sessions/."""
    p2 = Path(phase2_root).resolve()
    sess = p2 / sessions_subdir
    if not sess.is_dir():
        raise FileNotFoundError(f"Phase 2 sessions directory not found: {sess}")

    s2c = sess / "2C_train"
    s2d = sess / "2D_non_dagm"
    s2e = sess / "2E_dagm"

    copied_summary: Dict[str, Any] = {}
    # 1. Banks & Checkpoints from 2C_train
    copied_summary["banks_files"] = _copy_tree_safe(s2c / "banks", p2 / "banks")
    copied_summary["final_ckpts_files"] = _copy_tree_safe(s2c / "final_ckpts", p2 / "final_ckpts")

    # 2. Wave 1 aux_screening & aux_splits (if present)
    w1_copied = 0
    for w1_sess in ("2A_visa_ft", "2A_visa_clip", "2B_mvtec_all"):
        if (sess / w1_sess / "aux_screening").is_dir():
            w1_copied += _copy_tree_safe(sess / w1_sess / "aux_screening", p2 / "aux_screening")
        if (sess / w1_sess / "aux_splits").is_dir():
            w1_copied += _copy_tree_safe(sess / w1_sess / "aux_splits", p2 / "aux_splits")
    copied_summary["wave1_screening_files"] = w1_copied

    # 3. Wave 2 final_eval/datasets (8/8 industrial) + gate reports
    ds_dst_root = p2 / "final_eval" / "datasets"
    ds_sources: Dict[str, str] = {}
    for sname, sdir in (("2D_non_dagm", s2d), ("2E_dagm", s2e)):
        src_ds_root = sdir / "final_eval" / "datasets"
        if not src_ds_root.is_dir():
            src_ds_root = sdir / "datasets"
        if src_ds_root.is_dir():
            for d in sorted(src_ds_root.iterdir()):
                if d.is_dir():
                    if d.name in ds_sources:
                        raise RuntimeError(f"Duplicate Wave 2 dataset {d.name} in {ds_sources[d.name]} and {sname}")
                    _copy_tree_safe(d, ds_dst_root / d.name)
                    ds_sources[d.name] = sname
        # Copy gate report & batch summary cleanly into final_eval/sessions_meta/<sname>/
        meta_dst = p2 / "final_eval" / "sessions_meta" / sname
        for mfn in ("phase2_shared_backbone_gate_report.json", "env_info.json"):
            if (sdir / mfn).is_file():
                _copy_if_newer_or_missing(sdir / mfn, meta_dst / mfn)
        for bs_cand in (sdir / "final_eval" / "phase2_target_batch_summary.json", sdir / "phase2_target_batch_summary.json"):
            if bs_cand.is_file():
                _copy_if_newer_or_missing(bs_cand, meta_dst / "phase2_target_batch_summary.json")
                break

    missing_ind = [d for d in INDUSTRIAL_ORDER if d not in ds_sources]
    if missing_ind:
        raise RuntimeError(f"Consolidation failed — missing industrial datasets: {missing_ind}")

    # Build consolidated Phase 2 manifest with SHA-256 checksums
    ckpt_inv: Dict[str, Any] = {}
    for aux in ("visa", "mvtec"):
        ckpt_inv[aux] = {}
        for ckn, stem in (
            ("ft_plus_s111", "mrad_ft_plus_final.pth"),
            ("ft_plus_s222", "mrad_ft_plus_final.pth"),
            ("ft_plus_s333", "mrad_ft_plus_final.pth"),
            ("clip_plus_s111", "mrad_clip_plus_final.pth"),
        ):
            fp = p2 / "final_ckpts" / aux / ckn / stem
            if fp.is_file():
                ckpt_inv[aux][ckn] = {"path": str(fp), "size_bytes": fp.stat().st_size, "sha256": sha256_file(str(fp))}

    ds_inv: Dict[str, Any] = {}
    for ds in INDUSTRIAL_ORDER:
        dd = ds_dst_root / ds
        comp = json.loads((dd / f"{ds}_completion.json").read_text(encoding="utf-8"))
        hm = json.loads((dd / "heatmap_pack" / "heatmap_pack_manifest.json").read_text(encoding="utf-8"))
        ds_inv[ds] = {
            "source_session": ds_sources[ds],
            "wall_time_s": comp.get("shared_wall_time_s"),
            "split_comparison_status": comp.get("split_comparison_status"),
            "paper_comparable": comp.get("paper_comparable"),
            "heads": comp.get("heads"),
            "checkpoint_shas": comp.get("checkpoint_shas"),
            "heatmap_pack_samples": hm.get("total_saved_samples"),
            "heatmap_pack_bytes": hm.get("total_pack_bytes"),
        }

    manifest = {
        "schema_version": "mrad_phase2_consolidated_v1",
        "consolidated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "phase2_root": str(p2),
        "raw_sessions_untouched": True,
        "industrial_datasets_count": len(ds_inv),
        "copied_counts": copied_summary,
        "checkpoints": ckpt_inv,
        "datasets": ds_inv,
    }
    man_path = p2 / "consolidated_phase2_manifest.json"
    atomic_json_dump(str(man_path), manifest)
    return manifest


# ---------------------------------------------------------------------------
# Formatting & Multi-Format Table Writers (CSV, XLSX, Markdown, LaTeX)
# ---------------------------------------------------------------------------

def _fmt_val(v: Any, decimals: int = 2) -> str:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return f"{float(v):.{decimals}f}" if math.isfinite(float(v)) else "n/a"
    if v is None or v == "":
        return "n/a"
    s = str(v)
    if s.startswith("n/a"):
        return "n/a"
    return s


def _fmt_delta(v: Any, decimals: int = 2) -> str:
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
        return f"{float(v):+.{decimals}f}"
    return "n/a"


def _tex_escape(s: Any) -> str:
    txt = str(s)
    for ch, rep in (("\\", "\\textbackslash{}"), ("_", "\\_"), ("%", "\\%"), ("&", "\\&"), ("#", "\\#")):
        txt = txt.replace(ch, rep)
    return txt


def _write_dataframe_all_formats(
    df: pd.DataFrame,
    out_dir: Path,
    stem: str,
    *,
    title: str,
    caption: str,
    tex_label: str,
    tex_cols: Optional[Sequence[str]] = None,
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_p = out_dir / f"{stem}.csv"
    xlsx_p = out_dir / f"{stem}.xlsx"
    md_p = out_dir / f"{stem}.md"
    tex_p = out_dir / f"{stem}.tex"

    df.to_csv(csv_p, index=False, encoding="utf-8")

    # Styled Excel workbook
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = stem[:31]
    _populate_excel_sheet(ws, df, title=title)
    wb.save(xlsx_p)

    # Markdown
    cols = list(df.columns)
    lines = [f"# {title}", "", f"_{caption}_", "", "| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            val = row[c]
            if isinstance(val, float) and math.isfinite(val):
                cells.append(f"{val:+.4f}" if c.startswith("d_") or c.startswith("Δ") else f"{val:.4f}")
            elif val is None or (isinstance(val, float) and not math.isfinite(val)):
                cells.append("n/a")
            else:
                cells.append(str(val).replace("|", "/"))
        lines.append("| " + " | ".join(cells) + " |")
    md_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Clean booktabs LaTeX table
    tcols = list(tex_cols) if tex_cols else cols
    align = "l" * min(3, len(tcols)) + "r" * max(0, len(tcols) - min(3, len(tcols)))
    tlines = [
        "% Auto-generated by src_v2/phase3_master_export.py (booktabs required)",
        "\\begin{table*}[htbp]",
        "\\centering",
        "\\scriptsize",
        f"\\caption{{{_tex_escape(caption)}}}",
        f"\\label{{{tex_label}}}",
        f"\\begin{{tabular}}{{{align}}}",
        "\\toprule",
        " & ".join(f"\\textbf{{{_tex_escape(c)}}}" for c in tcols) + " \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        rcells = []
        for c in tcols:
            val = row[c]
            if isinstance(val, float) and math.isfinite(val):
                rcells.append(f"{val:+.2f}" if (c.startswith("d_") or c.startswith("Δ")) else f"{val:.2f}")
            elif val is None or (isinstance(val, float) and not math.isfinite(val)):
                rcells.append("n/a")
            else:
                rcells.append(_tex_escape(val))
        tlines.append(" & ".join(rcells) + " \\\\")
    tlines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    tex_p.write_text("\n".join(tlines) + "\n", encoding="utf-8")

    return {"csv": str(csv_p), "xlsx": str(xlsx_p), "md": str(md_p), "tex": str(tex_p)}


def _populate_excel_sheet(ws: Any, df: pd.DataFrame, *, title: str) -> None:
    hdr_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    hdr_font = Font(color="FFFFFF", bold=True, size=10)
    title_font = Font(color="1F4E78", bold=True, size=12)
    zebra_fill = PatternFill(start_color="F2F5F9", end_color="F2F5F9", fill_type="solid")

    ws.cell(row=1, column=1, value=title).font = title_font
    cols = list(df.columns)
    for ci, col_name in enumerate(cols, start=1):
        cell = ws.cell(row=3, column=ci, value=col_name)
        cell.fill = hdr_fill
        cell.font = hdr_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for ri, (_, row) in enumerate(df.iterrows(), start=4):
        is_zebra = (ri % 2 == 1)
        for ci, col_name in enumerate(cols, start=1):
            v = row[col_name]
            if isinstance(v, float) and not math.isfinite(v):
                v = "n/a"
            cell = ws.cell(row=ri, column=ci, value=v)
            if isinstance(v, float):
                cell.number_format = "+0.00;-0.00;0.00" if (col_name.startswith("d_") or col_name.startswith("Δ")) else "0.00"
            if is_zebra:
                cell.fill = zebra_fill

    ws.freeze_panes = "A4"
    for ci, col_name in enumerate(cols, start=1):
        max_len = max([len(str(col_name))] + [len(str(v)) for v in df[col_name].tolist()[:50]])
        ws.column_dimensions[get_column_letter(ci)].width = min(38, max(11, max_len + 3))


# ---------------------------------------------------------------------------
# Data Loading & Unified Table Builders
# ---------------------------------------------------------------------------

def _load_p1_dataset_head(p1_consol: Path, ds: str, head: str) -> Dict[str, Any]:
    htag = head.replace("-", "_")
    p = p1_consol / "datasets" / ds / f"metrics_14_{htag}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _load_p1_f2_coverage(p1_consol: Path, ds: str, head: str) -> Optional[float]:
    htag = head.replace("-", "_")
    p = p1_consol / "datasets" / ds / f"f2_pro_diagnostics_{htag}.json"
    if not p.is_file():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    per_cat = d.get("per_category_diagnostics") or d.get("per_category") or {}
    vals = []
    for cinfo in per_cat.values():
        gdiag = cinfo.get("official_200grid_diagnostics") if isinstance(cinfo, dict) else None
        if isinstance(gdiag, dict) and isinstance(gdiag.get("fpr_max"), (int, float)):
            vals.append(min(100.0, (float(gdiag["fpr_max"]) / 0.30) * 100.0))
    return round(float(np.mean(vals)), 2) if vals else None


def _load_p2_dataset_head(p2_root: Path, ds: str, head: str) -> Dict[str, Any]:
    htag = head.replace("-", "_")
    p = p2_root / "final_eval" / "datasets" / ds / f"metrics_14_{htag}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def build_phase1_expanded_table(p1_consol: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for ds in FULL_18_ORDER:
        disp, dom, tier, paper_comp = DATASET_DISPLAY[ds]
        aux = "MVTec-AD" if ds == "visa" else "VisA"
        for head, hlabel in (("mrad-tf", "MRAD-TF"), ("mrad-ft", "MRAD-FT"), ("mrad-clip", "MRAD-CLIP")):
            m = _load_p1_dataset_head(p1_consol, ds, head)
            mm = m.get("mean", {})
            cov = _load_p1_f2_coverage(p1_consol, ds, head)
            row: Dict[str, Any] = {
                "Dataset": disp,
                "dataset_id": ds,
                "Domain": dom,
                "Benchmark Tier": tier,
                "Split Status": m.get("split_comparison_status", "MATCH_PAPER"),
                "Paper Comparable": paper_comp,
                "Aux -> Target": f"{aux} -> {disp}",
                "Variant": hlabel,
                "Test N": m.get("n_test_images"),
            }
            for col in ALL_14_COL_ORDER:
                v = mm.get(col)
                row[col] = round(float(v), 4) if isinstance(v, (int, float)) else "n/a"
            row["F2 200-Grid FPR Cov (%)"] = cov if cov is not None else "n/a"
            rows.append(row)

    # Append official 14 MATCH_PAPER aggregates (11 pixel / 9 image) and extended 18-dataset aggregates
    for agg_label, ds_subset in (
        ("MACRO MEAN (14 MATCH_PAPER Official Main)", [d for d in FULL_18_ORDER if DATASET_DISPLAY[d][2] == "OFFICIAL_PAPER_MAIN" and DATASET_DISPLAY[d][3]]),
        ("MACRO MEAN (All 18 Extended incl. SDD/DAGM/Liver/TN3K)", list(FULL_18_ORDER)),
    ):
        for hlabel in ("MRAD-TF", "MRAD-FT", "MRAD-CLIP"):
            sub = [r for r in rows if r["dataset_id"] in ds_subset and r["Variant"] == hlabel]
            agg_row: Dict[str, Any] = {
                "Dataset": agg_label,
                "dataset_id": "MACRO_AGG",
                "Domain": "Aggregate",
                "Benchmark Tier": "AGGREGATE",
                "Split Status": "MACRO_MEAN",
                "Paper Comparable": ("MATCH_PAPER" in agg_label),
                "Aux -> Target": "Macro across valid datasets",
                "Variant": hlabel,
                "Test N": sum(int(r["Test N"]) for r in sub if isinstance(r["Test N"], (int, float))),
            }
            for col in ALL_14_COL_ORDER:
                vals = [float(r[col]) for r in sub if isinstance(r[col], (int, float))]
                agg_row[col] = round(float(np.mean(vals)), 4) if vals else "n/a"
            covs = [float(r["F2 200-Grid FPR Cov (%)"]) for r in sub if isinstance(r["F2 200-Grid FPR Cov (%)"], (int, float))]
            agg_row["F2 200-Grid FPR Cov (%)"] = round(float(np.mean(covs)), 2) if covs else "n/a"
            rows.append(agg_row)

    return pd.DataFrame(rows)


def build_phase2_industrial_comparison_table(p1_consol: Path, p2_root: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for ds in INDUSTRIAL_ORDER:
        disp, _, tier, paper_comp = DATASET_DISPLAY[ds]
        aux = "MVTec-AD" if ds == "visa" else "VisA"
        for head, p1_lbl, p2_lbl in (
            ("mrad-ft", "MRAD-FT (Phase 1)", "MRAD-FT+ (Phase 2 H-Flip TTA)"),
            ("mrad-clip", "MRAD-CLIP (Phase 1)", "MRAD-CLIP+ (Phase 2 H-Flip TTA)"),
        ):
            m1 = _load_p1_dataset_head(p1_consol, ds, head)
            m2 = _load_p2_dataset_head(p2_root, ds, head)
            mm1 = m1.get("mean", {})
            mm2 = m2.get("macro_mean", {})
            cov1 = _load_p1_f2_coverage(p1_consol, ds, head)
            cov2 = m2.get("mean_200grid_fpr_coverage_pct")
            paper_ref = PAPER_TABLE1_INDUSTRIAL.get(ds, {}).get(head, {}) if paper_comp else {}

            row: Dict[str, Any] = {
                "Dataset": disp,
                "dataset_id": ds,
                "Head": "FT+" if head == "mrad-ft" else "CLIP+",
                "Aux -> Target": f"{aux} -> {disp}",
                "Split Status": m2.get("split_comparison_status", "MATCH_PAPER"),
                "Paper Comparable": paper_comp,
                "Note": "" if paper_comp else "team split, not paper-comparable",
                "Test N": m2.get("n_samples"),
            }
            for mk, short in (
                ("Image AUROC", "I-AUROC"),
                ("Image AP", "I-AP"),
                ("Image F1-max", "I-F1"),
                ("Pixel AUROC", "P-AUROC"),
                ("Pixel AP", "P-AP"),
                ("Pixel F1-max", "P-F1"),
                ("PRO @30% (MRAD grid)", "PRO@30"),
                ("AUPRO @30%", "AUPRO@30"),
                ("AUPRO @5%", "AUPRO@5"),
            ):
                v1 = round(float(mm1[mk]), 4)
                v2 = round(float(mm2[mk]), 4)
                dv = round(v2 - v1, 4)
                if mk in ("Image AUROC", "Image AP", "Pixel AUROC", "PRO @30% (MRAD grid)"):
                    pv = paper_ref.get(mk)
                    row[f"Paper {short}"] = round(float(pv), 1) if pv is not None else "n/a"
                row[f"P1 {short}"] = v1
                row[f"P2 {short}"] = v2
                row[f"d_{short}"] = dv
            row["P1 F2 Cov (%)"] = cov1 if cov1 is not None else "n/a"
            row["P2 F2 Cov (%)"] = cov2 if cov2 is not None else "n/a"
            row["d_F2 Cov (%)"] = round(float(cov2) - float(cov1), 2) if (cov1 is not None and cov2 is not None) else "n/a"
            row["P2 Wall (s)"] = m2.get("wall_time_s")
            rows.append(row)

    # Append 6-dataset MATCH_PAPER macro mean and 8-dataset all-industrial macro mean
    for agg_name, ds_sub, is_pc in (
        ("MEAN (6 MATCH_PAPER Industrial)", INDUSTRIAL_MATCH_PAPER, True),
        ("MEAN (All 8 Industrial incl. SDD/DAGM)", INDUSTRIAL_ORDER, False),
    ):
        for h_short in ("FT+", "CLIP+"):
            sub = [r for r in rows if r["dataset_id"] in ds_sub and r["Head"] == h_short]
            agg: Dict[str, Any] = {
                "Dataset": agg_name,
                "dataset_id": "MACRO_AGG",
                "Head": h_short,
                "Aux -> Target": "Macro Mean",
                "Split Status": "MATCH_PAPER" if is_pc else "EXTENDED_8_INDUSTRIAL",
                "Paper Comparable": is_pc,
                "Note": "" if is_pc else "includes SDD/DAGM team splits",
                "Test N": sum(int(r["Test N"]) for r in sub),
            }
            for col in list(rows[0].keys()):
                if col in agg:
                    continue
                vals = [float(r[col]) for r in sub if isinstance(r[col], (int, float))]
                if col == "P2 Wall (s)":
                    agg[col] = round(float(sum(vals)), 2) if vals else "n/a"
                elif col.startswith("Paper ") and not is_pc:
                    agg[col] = "n/a"
                else:
                    agg[col] = round(float(np.mean(vals)), 4) if vals else "n/a"
            rows.append(agg)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 220-DPI Publication Figures
# ---------------------------------------------------------------------------

def render_all_220dpi_figures(
    *,
    df_p1: pd.DataFrame,
    df_p2: pd.DataFrame,
    df_w1: pd.DataFrame,
    f2_csv_path: Path,
    figures_dir: Path,
) -> Dict[str, str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFBFD",
        "axes.grid": True,
        "grid.alpha": 0.3,
    })
    out_figs: Dict[str, str] = {}

    # Fig 1: Phase 1 vs Phase 2 Industrial Bar Comparison (8 datasets x 4 headline metrics)
    ind_ft = df_p2[(df_p2["dataset_id"] != "MACRO_AGG") & (df_p2["Head"] == "FT+")].copy()
    ind_cl = df_p2[(df_p2["dataset_id"] != "MACRO_AGG") & (df_p2["Head"] == "CLIP+")].copy()
    x_labels = [
        f"{r['Dataset']}*" if not r["Paper Comparable"] else r["Dataset"]
        for _, r in ind_cl.iterrows()
    ]
    x = np.arange(len(x_labels))
    w = 0.20

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.2), dpi=220)
    metric_panels = [
        ("P-AUROC", "Pixel AUROC (%)"),
        ("I-AUROC", "Image AUROC (%)"),
        ("AUPRO@30", "Continuous AUPRO @30% (%)"),
        ("PRO@30", "Official 200-Grid PRO @30% (%)"),
    ]
    for ax, (short, ylabel) in zip(axes.ravel(), metric_panels):
        b1 = ax.bar(x - 1.5 * w, ind_ft[f"P1 {short}"].astype(float), w, label="MRAD-FT (Phase 1)", color="#8FAADC")
        b2 = ax.bar(x - 0.5 * w, ind_ft[f"P2 {short}"].astype(float), w, label="MRAD-FT+ (Phase 2 TTA)", color="#2F5597")
        b3 = ax.bar(x + 0.5 * w, ind_cl[f"P1 {short}"].astype(float), w, label="MRAD-CLIP (Phase 1)", color="#F4B183")
        b4 = ax.bar(x + 1.5 * w, ind_cl[f"P2 {short}"].astype(float), w, label="MRAD-CLIP+ (Phase 2 TTA)", color="#C55A11")
        ax.set_title(ylabel, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=22, ha="right")
        lo = min(
            ind_ft[f"P1 {short}"].astype(float).min(),
            ind_cl[f"P1 {short}"].astype(float).min(),
        )
        ax.set_ylim(max(0.0, lo - 8.0), 101.5)
        ax.set_ylabel("%")
        if short == "P-AUROC":
            ax.legend(loc="lower right", ncol=2, frameon=True)
    fig.suptitle(
        "MRAD v2 Industrial Benchmarks (8/8): Phase 1 Baseline vs. Phase 2 H-Flip TTA (FT+ & CLIP+)\n"
        "(*SDD and DAGM use non-paper splits: 'team split, not paper-comparable')",
        fontsize=12, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p1 = figures_dir / "fig01_industrial_phase1_vs_phase2_bars.png"
    fig.savefig(p1, dpi=220)
    plt.close(fig)
    out_figs["fig01_industrial_bars"] = str(p1)

    # Fig 2: Diverging Delta Heatmap (Phase 2 - Phase 1 across 8 industrial datasets x 9 metrics)
    d_cols = ["d_I-AUROC", "d_I-AP", "d_I-F1", "d_P-AUROC", "d_P-AP", "d_P-F1", "d_PRO@30", "d_AUPRO@30", "d_AUPRO@5"]
    d_labels = ["I-AUROC", "I-AP", "I-F1", "P-AUROC", "P-AP", "P-F1", "PRO@30", "AUPRO@30", "AUPRO@5"]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=220)
    for ax, sub_df, htitle in (
        (axes[0], df_p2[df_p2["Head"] == "FT+"], "MRAD-FT+ Delta (Phase 2 - Phase 1, pts)"),
        (axes[1], df_p2[df_p2["Head"] == "CLIP+"], "MRAD-CLIP+ Delta (Phase 2 - Phase 1, pts)"),
    ):
        mat = sub_df[d_cols].astype(float).to_numpy()
        yl = [
            "MEAN (6 Match)" if r["Dataset"].startswith("MEAN (6")
            else ("MEAN (All 8)" if r["Dataset"].startswith("MEAN (All") else (f"{r['Dataset']}*" if not r["Paper Comparable"] else r["Dataset"]))
            for _, r in sub_df.iterrows()
        ]
        im = ax.imshow(mat, cmap="RdYlGn", vmin=-3.0, vmax=3.0, aspect="auto")
        ax.set_xticks(np.arange(len(d_labels)))
        ax.set_xticklabels(d_labels, rotation=32, ha="right")
        ax.set_yticks(np.arange(len(yl)))
        ax.set_yticklabels(yl)
        ax.axhline(7.5, color="black", linewidth=1.6)
        ax.set_title(htitle, fontweight="bold")
        for r_i in range(mat.shape[0]):
            for c_i in range(mat.shape[1]):
                val = mat[r_i, c_i]
                tcol = "white" if abs(val) > 2.1 else "black"
                ax.text(c_i, r_i, f"{val:+.2f}", ha="center", va="center", fontsize=7.5, color=tcol, fontweight="bold" if r_i >= 8 else "normal")
        fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03, label="Δ (percentage points)")
    fig.suptitle("Phase 2 Industrial Improvement Matrix (FT+ & CLIP+ vs. Phase 1 Baseline)", fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p2 = figures_dir / "fig02_phase2_delta_heatmap.png"
    fig.savefig(p2, dpi=220)
    plt.close(fig)
    out_figs["fig02_delta_heatmap"] = str(p2)

    # Fig 3: F2 & F4 Causal Analysis (Left: 14-dataset FT PRO vs AUPRO colored by FPR cov; Right: Controlled F4 Cosine ON vs OFF)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.8, 5.6), dpi=220)
    if f2_csv_path.is_file():
        df_f2 = pd.read_csv(f2_csv_path)
        ft_f2 = df_f2[df_f2["head"] == "mrad-ft"].copy()
        sc = axL.scatter(
            ft_f2["PRO_200grid_official"],
            ft_f2["AUPRO_30_continuous"],
            c=ft_f2["official_200grid_fpr_coverage_pct"],
            cmap="viridis",
            s=85,
            edgecolors="black",
            linewidths=0.7,
            vmin=0.0,
            vmax=100.0,
        )
        axL.plot([35, 100], [35, 100], "--", color="gray", linewidth=1.1, label="y = x (Perfect Agreement)")
        _lbl_offsets = {
            "cvc_clinicdb": (-62, -10),
            "cvc_colondb": (6, 3),
            "endo": (6, -9),
            "isic": (6, -6),
            "visa": (6, 3),
            "mvtec": (6, 2),
        }
        for _, r in ft_f2.iterrows():
            ds_k = str(r["dataset"])
            ox, oy = _lbl_offsets.get(ds_k, (5, 3))
            axL.annotate(
                ds_k,
                (float(r["PRO_200grid_official"]), float(r["AUPRO_30_continuous"])),
                textcoords="offset points",
                xytext=(ox, oy),
                fontsize=7.6,
            )
        fig.colorbar(sc, ax=axL, label="200-Grid FPR Coverage of [0, 0.30] (%)")
        axL.set_xlabel("Official 200-Grid PRO @30% (%)")
        axL.set_ylabel("Continuous AUPRO @30% (%)")
        axL.set_title("Phase 1 F2 Regime Split (14 Pixel Datasets, MRAD-FT)", fontweight="bold")
        axL.set_xlim(35, 100)
        axL.set_ylim(45, 101)
        axL.legend(loc="lower right")

    # Right panel: Wave 1 Controlled F4 Scheduler Causal Proof (Cosine ON vs OFF inside mrad-ft)
    f4_pairs = [
        ("VisA s111", "visa", "ft_ctrl_paper_exact", "ft_ablation_a_no_cosine"),
        ("VisA s222", "visa", "ft_ablation_a_s222_cosine", "ft_ablation_a_s222_no_cosine"),
        ("MVTec s111", "mvtec", "ft_ctrl_paper_exact", "ft_ablation_a_no_cosine"),
    ]
    labels_f4, cov_on, cov_off, pro_on, pro_off, aupro_on, aupro_off = [], [], [], [], [], [], []
    for lbl, aux_k, n_on, n_off in f4_pairs:
        r_on = df_w1[(df_w1["aux_dataset"] == aux_k) & (df_w1["candidate_name"] == n_on)]
        r_off = df_w1[(df_w1["aux_dataset"] == aux_k) & (df_w1["candidate_name"] == n_off)]
        if len(r_on) and len(r_off):
            labels_f4.append(lbl)
            cov_on.append(float(r_on.iloc[0]["F2_200grid_fpr_coverage_pct"]))
            cov_off.append(float(r_off.iloc[0]["F2_200grid_fpr_coverage_pct"]))
            pro_on.append(float(r_on.iloc[0]["PRO_30_official"]))
            pro_off.append(float(r_off.iloc[0]["PRO_30_official"]))
            aupro_on.append(float(r_on.iloc[0]["AUPRO_30"]))
            aupro_off.append(float(r_off.iloc[0]["AUPRO_30"]))
    xf4 = np.arange(len(labels_f4))
    wf4 = 0.14
    axR.bar(xf4 - 2.5 * wf4, cov_on, wf4, label="FPR Cov % (Cosine ON)", color="#2E75B6")
    axR.bar(xf4 - 1.5 * wf4, cov_off, wf4, label="FPR Cov % (No Cosine)", color="#BDD7EE", hatch="//", edgecolor="#1F4E78")
    axR.bar(xf4 - 0.5 * wf4, pro_on, wf4, label="PRO@30 (Cosine ON)", color="#C55A11")
    axR.bar(xf4 + 0.5 * wf4, pro_off, wf4, label="PRO@30 (No Cosine)", color="#F8CBAD", hatch="//", edgecolor="#833C0C")
    axR.bar(xf4 + 1.5 * wf4, aupro_on, wf4, label="AUPRO@30 (Cosine ON)", color="#548235")
    axR.bar(xf4 + 2.5 * wf4, aupro_off, wf4, label="AUPRO@30 (No Cosine)", color="#C5E0B4", hatch="//", edgecolor="#385723")
    axR.set_xticks(xf4)
    axR.set_xticklabels(labels_f4)
    axR.set_ylim(0, 124)
    axR.set_ylabel("Percentage (%)")
    axR.set_title("Wave 1 Controlled F4 Causal Proof: Cosine ON vs. OFF", fontweight="bold")
    axR.legend(loc="upper center", ncol=2, fontsize=7.5, frameon=True)
    fig.suptitle("Diagnostic Proof Linking F4 Scheduler Calibration to F2 200-Grid PRO Collapse", fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p3 = figures_dir / "fig03_f2_f4_causal_pro_vs_aupro.png"
    fig.savefig(p3, dpi=220)
    plt.close(fig)
    out_figs["fig03_f2_f4_causal"] = str(p3)

    # Fig 4: Wave 1 Screening Leaderboards (4 panels)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5), dpi=220)
    panels_w1 = [
        ("visa", "mrad-ft", "VisA-Aux (8->4 PCB): MRAD-FT (16 Runs)"),
        ("visa", "mrad-clip", "VisA-Aux (8->4 PCB): MRAD-CLIP (9 Runs)"),
        ("mvtec", "mrad-ft", "MVTec-Aux (10 Obj->5 Tex): MRAD-FT (16 Runs)"),
        ("mvtec", "mrad-clip", "MVTec-Aux (10 Obj->5 Tex): MRAD-CLIP (9 Runs)"),
    ]
    for ax, (aux_k, mt_k, ptitle) in zip(axes.ravel(), panels_w1):
        sub = df_w1[(df_w1["aux_dataset"] == aux_k) & (df_w1["model_type"] == mt_k)].sort_values("rank", ascending=False)
        vals = sub["mean_5_delta"].astype(float).clip(lower=-15.0).to_numpy()
        raw_vals = sub["mean_5_delta"].astype(float).to_numpy()
        names = [str(n).replace("ft_", "").replace("clip_", "") for n in sub["candidate_name"]]
        cols_bar = []
        for _, r in sub.iterrows():
            if "hflip_tta" in str(r["candidate_name"]):
                cols_bar.append("#2E7D32")
            elif bool(r["eligible"]):
                cols_bar.append("#4A86E8")
            else:
                cols_bar.append("#C62828")
        y_pos = np.arange(len(names))
        ax.barh(y_pos, vals, color=cols_bar, alpha=0.88)
        ax.axvline(0.0, color="black", linewidth=0.9)
        ax.axvline(0.15, color="#2E7D32", linestyle="--", linewidth=0.9, label="Min gain +0.15")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=7.5)
        ax.set_xlabel("Mean 5-Metric Delta vs. PAPER_EXACT Control (clipped at -15)")
        ax.set_title(ptitle, fontweight="bold")
        vmin_p = min(float(np.min(vals)), -0.15)
        vmax_p = max(float(np.max(vals)), 0.20)
        xspan = max(vmax_p - vmin_p, 0.3)
        pad = 0.02 * xspan
        left_lim = -15.4 if vmin_p <= -14.5 else (vmin_p - 0.22 * xspan)
        right_lim = vmax_p + 0.24 * xspan
        ax.set_xlim(left_lim, right_lim)
        for yi, (cv, rv) in enumerate(zip(vals, raw_vals)):
            if rv < -15.0:
                ax.text(cv + 0.25, yi, f"{rv:+.2f} [clipped]", va="center", ha="left", fontsize=6.8, color="white", fontweight="bold")
            elif cv >= 0:
                ax.text(cv + pad, yi, f"{rv:+.2f}", va="center", ha="left", fontsize=7.0, color="#111111")
            else:
                ax.text(cv - pad, yi, f"{rv:+.2f}", va="center", ha="right", fontsize=7.0, color="#111111")
    fig.suptitle(
        "Phase 2 Wave 1 Auxiliary Screening Leaderboards (50/50 Candidates)\n"
        "Green = Frozen Winner (H-Flip TTA) | Blue = Eligible | Red = Disqualified by Pre-Registered Guardrail",
        fontsize=11.5, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p4 = figures_dir / "fig04_wave1_ablation_leaderboard.png"
    fig.savefig(p4, dpi=220)
    plt.close(fig)
    out_figs["fig04_wave1_leaderboards"] = str(p4)

    # Fig 5: Full 18-Dataset Overview (8 Industrial + 10 Medical)
    fig, (ax_im, ax_px) = plt.subplots(2, 1, figsize=(15.0, 8.8), dpi=220)
    # Top: Image-level AUROC across 12 image-scored datasets
    im_ds = [d for d in FULL_18_ORDER if d not in ("isic", "cvc_colondb", "cvc_clinicdb", "kvasir", "endo", "tn3k")]
    x_im = np.arange(len(im_ds))
    w_o = 0.22
    tf_im = [float(df_p1[(df_p1["dataset_id"] == d) & (df_p1["Variant"] == "MRAD-TF")]["Image AUROC"].iloc[0]) for d in im_ds]
    ft_im = [float(df_p1[(df_p1["dataset_id"] == d) & (df_p1["Variant"] == "MRAD-FT")]["Image AUROC"].iloc[0]) for d in im_ds]
    cl_im = [float(df_p1[(df_p1["dataset_id"] == d) & (df_p1["Variant"] == "MRAD-CLIP")]["Image AUROC"].iloc[0]) for d in im_ds]
    cl2_im = [
        float(df_p2[(df_p2["dataset_id"] == d) & (df_p2["Head"] == "CLIP+")]["P2 I-AUROC"].iloc[0])
        if d in INDUSTRIAL_ORDER else np.nan
        for d in im_ds
    ]
    ax_im.bar(x_im - 1.5 * w_o, tf_im, w_o, label="MRAD-TF (P1)", color="#A5A5A5")
    ax_im.bar(x_im - 0.5 * w_o, ft_im, w_o, label="MRAD-FT (P1)", color="#5B9BD5")
    ax_im.bar(x_im + 0.5 * w_o, cl_im, w_o, label="MRAD-CLIP (P1)", color="#ED7D31")
    ax_im.bar(x_im[:8] + 1.5 * w_o, cl2_im[:8], w_o, label="MRAD-CLIP+ (P2 Industrial)", color="#C00000")
    ax_im.axvline(7.5, color="black", linestyle="--", linewidth=1.2)
    ax_im.text(3.5, 101.0, "Industrial (8 Datasets: Phase 1 + Phase 2)", ha="center", fontweight="bold", fontsize=9)
    ax_im.text(9.5, 101.0, "Medical Image-Only (4 Datasets: Phase 1 Final)", ha="center", fontweight="bold", fontsize=9)
    ax_im.set_xticks(x_im)
    ax_im.set_xticklabels([DATASET_DISPLAY[d][0] + ("*" if not DATASET_DISPLAY[d][3] else "") for d in im_ds], rotation=18, ha="right")
    ax_im.set_ylim(50, 108)
    ax_im.set_ylabel("Image AUROC (%)")
    ax_im.set_title("Image-Level Anomaly Detection Across All 12 Image-Labeled Benchmarks", fontweight="bold")

    # Bottom: Pixel-level AUROC across 14 pixel-mask datasets
    px_ds = [d for d in FULL_18_ORDER if d not in ("headct", "brainmri", "br35h", "liver_ct")]
    x_px = np.arange(len(px_ds))
    tf_px = [float(df_p1[(df_p1["dataset_id"] == d) & (df_p1["Variant"] == "MRAD-TF")]["Pixel AUROC"].iloc[0]) for d in px_ds]
    ft_px = [float(df_p1[(df_p1["dataset_id"] == d) & (df_p1["Variant"] == "MRAD-FT")]["Pixel AUROC"].iloc[0]) for d in px_ds]
    cl_px = [float(df_p1[(df_p1["dataset_id"] == d) & (df_p1["Variant"] == "MRAD-CLIP")]["Pixel AUROC"].iloc[0]) for d in px_ds]
    cl2_px = [
        float(df_p2[(df_p2["dataset_id"] == d) & (df_p2["Head"] == "CLIP+")]["P2 P-AUROC"].iloc[0])
        if d in INDUSTRIAL_ORDER else np.nan
        for d in px_ds
    ]
    ax_px.bar(x_px - 1.5 * w_o, tf_px, w_o, label="MRAD-TF (P1)", color="#A5A5A5")
    ax_px.bar(x_px - 0.5 * w_o, ft_px, w_o, label="MRAD-FT (P1)", color="#5B9BD5")
    ax_px.bar(x_px + 0.5 * w_o, cl_px, w_o, label="MRAD-CLIP (P1)", color="#ED7D31")
    ax_px.bar(x_px[:8] + 1.5 * w_o, cl2_px[:8], w_o, label="MRAD-CLIP+ (P2 Industrial)", color="#C00000")
    ax_px.axvline(7.5, color="black", linestyle="--", linewidth=1.2)
    ax_px.text(3.5, 102.0, "Industrial (8 Datasets: Phase 1 + Phase 2)", ha="center", fontweight="bold", fontsize=9)
    ax_px.text(10.5, 102.0, "Medical Pixel-Only (6 Datasets: Phase 1 Final)", ha="center", fontweight="bold", fontsize=9)
    ax_px.set_xticks(x_px)
    ax_px.set_xticklabels([DATASET_DISPLAY[d][0] + ("*" if not DATASET_DISPLAY[d][3] else "") for d in px_ds], rotation=18, ha="right")
    ax_px.set_ylim(60, 108)
    ax_px.set_ylabel("Pixel AUROC (%)")
    ax_px.set_title("Pixel-Level Anomaly Localization Across All 14 Mask-Annotated Benchmarks", fontweight="bold")

    handles, labels = ax_im.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4, frameon=True, fontsize=9)
    fig.suptitle("MRAD v2 Complete 18-Dataset Benchmark Overview (*non-paper split or exploratory N/R)", fontsize=12, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    p5 = figures_dir / "fig05_full_18_benchmark_overview.png"
    fig.savefig(p5, dpi=220)
    plt.close(fig)
    out_figs["fig05_full_18_overview"] = str(p5)

    return out_figs


# ---------------------------------------------------------------------------
# 220-DPI True-RGB Anomaly Heatmaps (Directly from Saved heatmap_pack/)
# ---------------------------------------------------------------------------

def _pick_representative_samples(samples: List[Dict[str, Any]], max_rows: int = 4) -> List[Dict[str, Any]]:
    """Deterministically select up to 4 samples covering best_tp, hard_fn, hard_fp, and category diversity."""
    picked: List[Dict[str, Any]] = []
    seen: set = set()

    def _add_by_bucket(prefix: str) -> None:
        for s in samples:
            if s["sample_id"] in seen:
                continue
            if any(str(b).startswith(prefix) for b in s.get("buckets", [])):
                picked.append(s)
                seen.add(s["sample_id"])
                return

    _add_by_bucket("full_set_best_tp")
    _add_by_bucket("full_set_hard_fn")
    _add_by_bucket("full_set_hard_fp")
    # 4th row: pick a second distinct-category anomaly if available, else next best_tp
    picked_cats = {p["cls_name"] for p in picked}
    for s in samples:
        if s["sample_id"] not in seen and int(s["label"]) == 1 and s["cls_name"] not in picked_cats:
            picked.append(s)
            seen.add(s["sample_id"])
            break
    for s in samples:
        if len(picked) >= max_rows:
            break
        if s["sample_id"] not in seen:
            picked.append(s)
            seen.add(s["sample_id"])
    return picked[:max_rows]


def _short_sample_label(sample_id: str, max_len: int = 24) -> str:
    parts = [p for p in str(sample_id).split(":") if p]
    if len(parts) >= 2:
        cand = parts[-2] + "/" + parts[-1]
    else:
        cand = str(sample_id)
    if len(cand) > max_len:
        cand = "..." + cand[-(max_len - 3):]
    return cand


def _short_bucket_label(bkt: str) -> str:
    b = str(bkt)
    if b.startswith("full_set_best_tp"):
        return "Best TP"
    if b.startswith("full_set_hard_fn"):
        return "Hard FN"
    if b.startswith("full_set_hard_fp"):
        return "Hard FP"
    if b.startswith("cat_best_tp"):
        return "Cat Best TP"
    return b[:18]


def _draw_overlay_panel(
    ax: Any,
    rgb_u8: np.ndarray,
    gt_u8: np.ndarray,
    amap_f32: np.ndarray,
    vmin: float,
    vmax: float,
    title: str,
    fig: Any,
) -> None:
    ax.imshow(rgb_u8)
    lo = float(vmin)
    hi = float(vmax) if float(vmax) > float(vmin) + 1e-8 else float(vmin) + 1e-4
    hm = ax.imshow(amap_f32, cmap="turbo", alpha=0.52, norm=Normalize(vmin=lo, vmax=hi))
    if np.any(gt_u8 > 0):
        ax.contour(gt_u8, levels=[0.5], colors=["#00FF7F"], linewidths=1.35)
    ax.set_title(title, fontsize=8.2, fontweight="bold", pad=5)
    ax.axis("off")
    cb = fig.colorbar(hm, ax=ax, fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=6.8)


def render_all_220dpi_rgb_heatmaps(p2_root: Path, heatmaps_dir: Path) -> Dict[str, Any]:
    """Render 8 per-dataset 220-DPI true-RGB grids + 1 hero 8-dataset showcase montage (zero gray fallbacks)."""
    heatmaps_dir.mkdir(parents=True, exist_ok=True)
    rendered_files: Dict[str, str] = {}
    index_records: List[Dict[str, Any]] = []
    hero_samples: List[Tuple[str, Dict[str, Any], Path]] = []

    for ds in INDUSTRIAL_ORDER:
        disp = DATASET_DISPLAY[ds][0]
        hm_dir = p2_root / "final_eval" / "datasets" / ds / "heatmap_pack"
        man = json.loads((hm_dir / "heatmap_pack_manifest.json").read_text(encoding="utf-8"))
        if not man.get("true_rgb_guaranteed"):
            raise RuntimeError(f"Heatmap pack for {ds} does not guarantee true RGB!")
        chosen = _pick_representative_samples(man["samples"], max_rows=4)
        hero_samples.append((ds, chosen[0], hm_dir))

        n_rows = len(chosen)
        fig, axes = plt.subplots(n_rows, 4, figsize=(14.0, 3.35 * n_rows + 0.6), dpi=220)
        if n_rows == 1:
            axes = np.expand_dims(axes, axis=0)

        for r_i, srec in enumerate(chosen):
            npzp = hm_dir / srec["npz_relpath"]
            z = np.load(npzp)
            rgb = z["rgb_u8"]
            gt = z["gt_mask_u8"]
            ft_map = z["amap_mrad_ft_f16"].astype(np.float32)
            cl_map = z["amap_mrad_clip_f16"].astype(np.float32)

            lbl_txt = "ANOM" if int(srec["label"]) == 1 else "NORM"
            bkt = _short_bucket_label(srec["buckets"][0] if srec.get("buckets") else "ranked")
            cls_short = str(srec["cls_name"])[:24]
            id_short = _short_sample_label(srec["sample_id"], max_len=22)
            ft_m = srec["per_head"]["mrad-ft"]
            cl_m = srec["per_head"]["mrad-clip"]

            # Col 0: True RGB + GT contour
            ax0 = axes[r_i, 0]
            ax0.imshow(rgb)
            if np.any(gt > 0):
                ax0.contour(gt, levels=[0.5], colors=["#00FF7F"], linewidths=1.35)
            ax0.set_title(f"{cls_short} [{lbl_txt}] | {bkt}\nID: {id_short}", fontsize=7.6, fontweight="bold", pad=5)
            ax0.axis("off")

            # Col 1: GT Mask overlay on True RGB
            ax1 = axes[r_i, 1]
            ax1.imshow(rgb)
            if np.any(gt > 0):
                overlay = np.zeros((gt.shape[0], gt.shape[1], 4), dtype=np.float32)
                overlay[gt > 0] = [0.0, 1.0, 0.45, 0.55]
                ax1.imshow(overlay)
                ax1.contour(gt, levels=[0.5], colors=["#00FF7F"], linewidths=1.2)
            ax1.set_title("Ground-Truth Mask (Green)" if np.any(gt > 0) else "Ground-Truth: Normal (No Defect)", fontsize=7.9, pad=5)
            ax1.axis("off")

            # Col 2: MRAD-FT+ overlay + colorbar
            _draw_overlay_panel(
                axes[r_i, 2], rgb, gt, ft_map,
                ft_m["map_min"], ft_m["map_max"],
                f"MRAD-FT+ (score={ft_m['fused_score']:.3f})", fig,
            )
            # Col 3: MRAD-CLIP+ overlay + colorbar
            _draw_overlay_panel(
                axes[r_i, 3], rgb, gt, cl_map,
                cl_m["map_min"], cl_m["map_max"],
                f"MRAD-CLIP+ (score={cl_m['fused_score']:.3f})", fig,
            )

        fig.suptitle(
            f"{disp} — True-RGB Phase 2 Anomaly Heatmaps (220 DPI | Green = GT Contour)\n"
            f"Selection: {man['selection_scope']} over ALL N={man['total_dataset_samples']:,} test images (primary rank: {man['primary_rank_head']})",
            fontsize=10.5, fontweight="bold", y=0.985,
        )
        fig.tight_layout(rect=[0.02, 0.0, 0.99, 0.935], h_pad=1.0, w_pad=0.8)
        out_p = heatmaps_dir / f"grid_{ds}_220dpi.png"
        fig.savefig(out_p, dpi=220, bbox_inches="tight", pad_inches=0.14)
        plt.close(fig)
        rendered_files[ds] = str(out_p)
        index_records.append({
            "dataset": ds,
            "display_name": disp,
            "png_file": out_p.name,
            "png_sha256": sha256_file(str(out_p)),
            "dpi": 220,
            "true_rgb": True,
            "selection_scope": man["selection_scope"],
            "total_dataset_samples": man["total_dataset_samples"],
            "pack_saved_samples": man["total_saved_samples"],
            "rendered_sample_ids": [s["sample_id"] for s in chosen],
        })

    # Hero 8-dataset showcase montage (8 rows x 4 cols)
    fig, axes = plt.subplots(len(hero_samples), 4, figsize=(14.0, 2.72 * len(hero_samples) + 0.9), dpi=220)
    if len(hero_samples) == 1:
        axes = np.expand_dims(axes, axis=0)
    for r_i, (ds, srec, hm_dir) in enumerate(hero_samples):
        disp = DATASET_DISPLAY[ds][0]
        z = np.load(hm_dir / srec["npz_relpath"])
        rgb = z["rgb_u8"]
        gt = z["gt_mask_u8"]
        ft_map = z["amap_mrad_ft_f16"].astype(np.float32)
        cl_map = z["amap_mrad_clip_f16"].astype(np.float32)
        ft_m = srec["per_head"]["mrad-ft"]
        cl_m = srec["per_head"]["mrad-clip"]

        axes[r_i, 0].imshow(rgb)
        if np.any(gt > 0):
            axes[r_i, 0].contour(gt, levels=[0.5], colors=["#00FF7F"], linewidths=1.2)
        cls_s = str(srec["cls_name"])[:24]
        axes[r_i, 0].set_title(f"{disp}: {cls_s} (Best TP)", fontsize=8.2, fontweight="bold", pad=6)
        axes[r_i, 0].axis("off")

        axes[r_i, 1].imshow(rgb)
        if np.any(gt > 0):
            ov = np.zeros((gt.shape[0], gt.shape[1], 4), dtype=np.float32)
            ov[gt > 0] = [0.0, 1.0, 0.45, 0.55]
            axes[r_i, 1].imshow(ov)
            axes[r_i, 1].contour(gt, levels=[0.5], colors=["#00FF7F"], linewidths=1.1)
        axes[r_i, 1].set_title("Ground Truth", fontsize=8.2, fontweight="bold", pad=6)
        axes[r_i, 1].axis("off")

        _draw_overlay_panel(axes[r_i, 2], rgb, gt, ft_map, ft_m["map_min"], ft_m["map_max"], f"FT+ ({ft_m['fused_score']:.3f})", fig)
        _draw_overlay_panel(axes[r_i, 3], rgb, gt, cl_map, cl_m["map_min"], cl_m["map_max"], f"CLIP+ ({cl_m['fused_score']:.3f})", fig)

    fig.suptitle(
        "MRAD v2 Phase 2 Industrial Showcase (8/8 Datasets) — True-RGB Heatmaps with GT Contours & Colorbars (220 DPI)",
        fontsize=11.8, fontweight="bold", y=0.988,
    )
    fig.tight_layout(rect=[0.015, 0.0, 0.99, 0.958], h_pad=1.2, w_pad=0.8)
    hero_p = heatmaps_dir / "hero_8_industrial_datasets_220dpi.png"
    fig.savefig(hero_p, dpi=220, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    rendered_files["hero_8_industrial"] = str(hero_p)

    hm_index = {
        "schema_version": "mrad_phase3_heatmap_index_v1",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "dpi": 220,
        "true_rgb_guaranteed": True,
        "zero_gray_fallbacks": True,
        "hero_montage": {"file": hero_p.name, "sha256": sha256_file(str(hero_p))},
        "per_dataset_grids": index_records,
    }
    atomic_json_dump(str(heatmaps_dir / "HEATMAP_INDEX.json"), hm_index)
    return hm_index


# ---------------------------------------------------------------------------
# Provenance, Inventory, Reproduction Docs & Clean Thesis ZIP
# ---------------------------------------------------------------------------

def _build_master_excel_workbook(
    out_xlsx: Path,
    *,
    df_p1: pd.DataFrame,
    df_p2: pd.DataFrame,
    df_w1: pd.DataFrame,
    audit_p1_dir: Path,
) -> str:
    wb = openpyxl.Workbook()
    ws0 = wb.active
    ws0.title = "Phase2_Industrial_Compare"
    _populate_excel_sheet(ws0, df_p2, title="MRAD v2 Phase 2 Industrial Comparison (Paper vs Phase 1 vs FT+/CLIP+)")

    ws1 = wb.create_sheet("Phase1_Full_18_Baseline")
    _populate_excel_sheet(ws1, df_p1, title="MRAD v2 Phase 1 Full 18-Dataset Baseline (14 Unified Metrics)")

    ws2 = wb.create_sheet("Wave1_50_Screening")
    _populate_excel_sheet(ws2, df_w1, title="MRAD v2 Phase 2 Wave 1 Auxiliary Screening (50/50 Candidates)")

    for sheet_name, csv_p, stitle in (
        ("F2_Diagnostics_14px", audit_p1_dir / "F2_FULL_DIAGNOSTICS_SUMMARY.csv", "Phase 1 Full-Set F2 PRO vs AUPRO Diagnostics"),
        ("Dataset_Protocol_Matrix", audit_p1_dir / "DATASET_PROTOCOL_MATRIX_PHASE1_VERIFIED.csv", "Deduplicated Dataset & Split Protocol Matrix"),
    ):
        if csv_p.is_file():
            df_extra = pd.read_csv(csv_p)
            ws_e = wb.create_sheet(sheet_name[:31])
            _populate_excel_sheet(ws_e, df_extra, title=stitle)

    wb.save(out_xlsx)
    return str(out_xlsx)


def _update_master_provenance_csv(
    p1_prov_csv: Path,
    p2_root: Path,
    df_w1: pd.DataFrame,
    out_csv: Path,
) -> str:
    rows: List[Dict[str, Any]] = []
    if p1_prov_csv.is_file():
        with open(p1_prov_csv, "r", encoding="utf-8") as f:
            rows.extend(list(csv.DictReader(f)))
    base_fields = list(rows[0].keys()) if rows else [
        "record_group", "run_id", "model_variant", "dataset_and_split", "aux_dataset",
        "metric", "value", "team_pdf_value", "paper_value", "seed", "config_summary",
        "checkpoint_path_and_sha256", "feature_extraction_settings",
        "training_duration_and_optimizer", "metric_impl_and_version",
        "evaluation_script", "output_artifact", "timestamp_utc",
        "provenance_status", "f6_classification", "notes",
    ]

    # Append Phase 2 Wave 2 industrial final_eval records (8 datasets x 2 heads x 9 metrics = 144 rows)
    for ds in INDUSTRIAL_ORDER:
        disp, _, _, paper_comp = DATASET_DISPLAY[ds]
        aux_key = "mvtec" if ds == "visa" else "visa"
        aux_lbl = "MVTec-AD (full official bank)" if aux_key == "mvtec" else "VisA (full official bank)"
        for head, hlbl, opt_desc, ck_stem in (
            (
                "mrad-ft",
                "MRAD-FT+",
                "1 ep Adam lr=5e-4 betas=(0.5,0.999) + CosineAnnealingLR (PAPER_EXACT); H-Flip TTA (2.0x)",
                "ft_plus_s111/mrad_ft_plus_final.pth",
            ),
            (
                "mrad-clip",
                "MRAD-CLIP+",
                "6 ep (1 FT + 5 CLIP const LR=5e-4, PAPER_EXACT); H-Flip TTA (2.0x)",
                "clip_plus_s111/mrad_clip_plus_final.pth",
            ),
        ):
            m = _load_p2_dataset_head(p2_root, ds, head)
            mm = m.get("macro_mean", {})
            paper_ref = PAPER_TABLE1_INDUSTRIAL.get(ds, {}).get(head, {}) if paper_comp else {}
            ds_split_desc = f"{disp} test (N={m.get('n_samples')}, {m.get('n_categories')} cats, {m.get('split_comparison_status')})"
            ck_info = f"outputs/phase2_industrial_v2/final_ckpts/{aux_key}/{ck_stem} | sha256:{m.get('checkpoint_sha256', '')}"
            rel_art = f"outputs/phase2_industrial_v2/final_eval/datasets/{ds}/metrics_14_{head.replace('-', '_')}.json"
            for mk in P2_COMPARE_METRICS:
                val = mm.get(mk)
                pv = paper_ref.get(mk, "NOT_IN_PAPER_OR_TEAM_SPLIT")
                rec = {k: "" for k in base_fields}
                mapping = {
                    "record_group": "PHASE2_WAVE2_INDUSTRIAL",
                    "run_id": f"phase2_industrial_v2__{ds}",
                    "model_variant": hlbl,
                    "dataset_and_split": ds_split_desc,
                    "aux_dataset": aux_lbl,
                    "metric": mk,
                    "value": round(float(val), 4) if isinstance(val, (int, float)) else "n/a",
                    "team_pdf_value": "NEW_PHASE2_IMPROVED",
                    "paper_value": pv,
                    "seed": "111",
                    "config_summary": "PAPER_EXACT=True; LR=5e-4; cls_loss=bce; k=0.5; use_hflip_tta=True; top_m=None; image_size=518",
                    "checkpoint_path_and_sha256": ck_info,
                    "feature_extraction_settings": "CLIP ViT-L/14@336px (SHA 3035c92b...); DPAM_layer=24; features=[6,12,18,24]; avg_neighbor(1,3,5); H-Flip TTA",
                    "training_duration_and_optimizer": opt_desc,
                    "metric_impl_and_version": "src_v2/unified_metrics.py (official 200-grid PRO + continuous AUPRO@30/@5 + AP/AUPR/F1)",
                    "evaluation_script": "src_v2/phase2_eval_and_heatmaps.py (MRAD_v2_improved_gpu.ipynb Wave 2)",
                    "output_artifact": rel_art,
                    "timestamp_utc": m.get("evaluated_at_utc", ""),
                    "provenance_status": "VERIFIED_PHASE2_WAVE2",
                    "f6_classification": "PHASE2_IMPROVED_HFLIP_TTA",
                    "notes": (
                        f"paper_comparable={paper_comp}; F2_200grid_cov={m.get('mean_200grid_fpr_coverage_pct')}%; "
                        f"wall_s={m.get('wall_time_s')}; peak_vram_mb={m.get('peak_vram_mb')}"
                    ),
                }
                for k, v in mapping.items():
                    if k in rec:
                        rec[k] = v
                rows.append(rec)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=base_fields)
        w.writeheader()
        w.writerows(rows)
    return str(out_csv)


def rebuild_submission_zip(export_dir: str, workspace_root: str) -> Dict[str, Any]:
    """Build or refresh MRAD_V2_THESIS_DELIVERABLES.zip cleanly (excluding raw datasets & large binaries)."""
    out_dir = Path(export_dir).resolve()
    root = Path(workspace_root).resolve()
    zip_path = out_dir / "MRAD_V2_THESIS_DELIVERABLES.zip"
    tmp_zip = out_dir / "MRAD_V2_THESIS_DELIVERABLES.zip.tmp"
    zip_entries = 0
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in sorted(out_dir.rglob("*")):
            if fp.is_file() and not fp.name.startswith("MRAD_V2_THESIS_DELIVERABLES.zip"):
                zf.write(fp, arcname=f"phase3_master_export/{fp.relative_to(out_dir).as_posix()}")
                zip_entries += 1
        for fp in sorted((root / "configs").rglob("*")):
            if fp.is_file():
                zf.write(fp, arcname=f"configs/{fp.relative_to(root / 'configs').as_posix()}")
                zip_entries += 1
        for pkg in ("src_v2", "tests_v2"):
            for fp in sorted((root / pkg).rglob("*")):
                if fp.is_file() and "__pycache__" not in fp.parts and fp.suffix != ".pyc":
                    zf.write(fp, arcname=f"{pkg}/{fp.relative_to(root / pkg).as_posix()}")
                    zip_entries += 1
    os.replace(tmp_zip, zip_path)
    zip_sha = sha256_file(str(zip_path))
    return {
        "path": str(zip_path),
        "size_bytes": zip_path.stat().st_size,
        "size_mb": round(zip_path.stat().st_size / (1024.0 ** 2), 2),
        "sha256": zip_sha,
        "entries_count": zip_entries,
    }


def run_phase3_master_export(
    *,
    workspace_root: str,
    phase1_consolidated_dir: Optional[str] = None,
    phase2_root: Optional[str] = None,
    export_dir: Optional[str] = None,
    run_consolidate: bool = True,
) -> Dict[str, Any]:
    """Execute complete 0-GPU Phase 3 master export pipeline and build clean thesis submission ZIP."""
    root = Path(workspace_root).resolve()
    p1_dir = Path(phase1_consolidated_dir).resolve() if phase1_consolidated_dir else (root / "outputs" / "paper_exact_lr5e-4_bce_seed111" / "eval_all_heads_consolidated")
    p2_dir = Path(phase2_root).resolve() if phase2_root else (root / "outputs" / "phase2_industrial_v2")
    out_dir = Path(export_dir).resolve() if export_dir else (root / "outputs" / "phase3_master_export")
    audit_p1 = root / "audit_phase1_v2"
    audit_p2 = root / "audit_phase2_v2"

    out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    heatmaps_dir = out_dir / "heatmaps"
    tables_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)
    heatmaps_dir.mkdir(exist_ok=True)

    # Step 1: Consolidate Wave 2 into canonical Phase 2 layout (non-destructive!)
    p2_manifest = consolidate_phase2_outputs(str(p2_dir)) if run_consolidate else json.loads(
        (p2_dir / "consolidated_phase2_manifest.json").read_text(encoding="utf-8")
    )

    # Step 2: Build unified tables (CSV, XLSX, MD, TEX)
    df_p1 = build_phase1_expanded_table(p1_dir)
    df_p2 = build_phase2_industrial_comparison_table(p1_dir, p2_dir)
    w1_csv = audit_p2 / "WAVE1_SCREENING_ALL_CANDIDATES.csv"
    df_w1 = pd.read_csv(w1_csv)

    t1 = _write_dataframe_all_formats(
        df_p1, tables_dir, "mrad_expanded_team_table",
        title="MRAD v2 Phase 1 Expanded 18-Dataset Baseline (All 14 Unified Metrics)",
        caption="MRAD-TF, MRAD-FT, and MRAD-CLIP across all 18 evaluated datasets (14 MATCH_PAPER main + SDD/DAGM team splits + App. C.6 Liver CT + exploratory TN3K).",
        tex_label="tab:mrad_expanded_18",
        tex_cols=["Dataset", "Variant", "Image AUROC", "Image AP", "Image F1-max", "Pixel AUROC", "Pixel AP", "AUPRO @30%", "PRO @30% (MRAD grid)", "AUPRO @5%"],
    )
    t2 = _write_dataframe_all_formats(
        df_p2, tables_dir, "mrad_paper_vs_old_vs_improved",
        title="MRAD v2 Phase 2 Industrial Comparison: Paper vs. Phase 1 Baseline vs. Phase 2 FT+ & CLIP+",
        caption="8/8 industrial datasets comparing Phase 1 Baseline vs. Phase 2 H-Flip TTA (FT+ and CLIP+). SDD and DAGM use non-paper splits and are excluded from the 6-dataset paper-comparable macro mean.",
        tex_label="tab:mrad_phase2_industrial",
        tex_cols=["Dataset", "Head", "P1 I-AUROC", "P2 I-AUROC", "d_I-AUROC", "P1 P-AUROC", "P2 P-AUROC", "d_P-AUROC", "P1 AUPRO@30", "P2 AUPRO@30", "d_AUPRO@30", "P1 PRO@30", "P2 PRO@30", "d_PRO@30"],
    )
    t3 = _write_dataframe_all_formats(
        df_w1, tables_dir, "mrad_wave1_screening_ablations",
        title="MRAD v2 Phase 2 Wave 1 Auxiliary Validation Screening (50/50 Candidates)",
        caption="Complete Wave 1 auxiliary screening across VisA-aux (8->4 PCB) and MVTec-aux (10 Obj->5 Tex), including disqualified and degenerate Top-M runs.",
        tex_label="tab:mrad_wave1_ablations",
        tex_cols=["aux_dataset", "model_type", "rank", "candidate_name", "eligible", "mean_5_delta", "Pixel_AUROC", "Image_AUROC", "Image_AP", "AUPRO_30", "PRO_30_official", "AUPRO_5", "F2_200grid_fpr_coverage_pct"],
    )
    master_xlsx = _build_master_excel_workbook(
        tables_dir / "MRAD_V2_MASTER_THESIS_TABLES.xlsx",
        df_p1=df_p1, df_p2=df_p2, df_w1=df_w1, audit_p1_dir=audit_p1,
    )

    # Step 3: Render 220-DPI publication figures
    figs = render_all_220dpi_figures(
        df_p1=df_p1, df_p2=df_p2, df_w1=df_w1,
        f2_csv_path=audit_p1 / "F2_FULL_DIAGNOSTICS_SUMMARY.csv",
        figures_dir=figures_dir,
    )

    # Step 4: Render 220-DPI true-RGB heatmaps from saved heatmap_pack/
    hm_index = render_all_220dpi_rgb_heatmaps(p2_dir, heatmaps_dir)

    # Step 5: Master provenance, environment lock, reproduction commands & SHA-256 inventory
    prov_csv = _update_master_provenance_csv(
        audit_p1 / "RESULTS_PROVENANCE.csv", p2_dir, df_w1, out_dir / "RESULTS_PROVENANCE.csv"
    )
    env_lock_p = str(out_dir / "ENVIRONMENT_LOCK.json")
    save_env_info(env_lock_p, precision="cpu_export")

    repro_md = out_dir / "REPRODUCTION_COMMANDS.md"
    repro_md.write_text(
        "\n".join([
            "# MRAD v2 Reproduction & Verification Commands",
            "",
            "## 1. Local CPU Verification (`pytest` + Python 3.11 AST + Immutability + `nbclient` Dry-Runs)",
            "```bash",
            "python -B -m pytest tests_v2 -v -p no:cacheprovider",
            "python -B -X utf8 tests_v2/run_nbclient_dryrun.py",
            "```",
            "",
            "## 2. Rebuild Unified `KAGGLE_READY_V2/` Notebooks & Bundle",
            "```bash",
            "python -B -m src_v2.notebook_builder",
            "```",
            "",
            "## 3. Execute Phase 3 Master Export (`0 GPU`)",
            "```bash",
            "python -B -c \"from src_v2.phase3_master_export import run_phase3_master_export; run_phase3_master_export(workspace_root='.')\"",
            "```",
            "",
            "## 4. Frozen Wave 2 Configs",
            f"- `configs/final_ft_plus.yaml` (SHA-256: `{sha256_file(str(root / 'configs' / 'final_ft_plus.yaml'))}`)",
            f"- `configs/final_clip_plus.yaml` (SHA-256: `{sha256_file(str(root / 'configs' / 'final_clip_plus.yaml'))}`)",
            "",
        ]),
        encoding="utf-8",
    )

    # Copy key audit files into out_dir/metadata/
    meta_dir = out_dir / "metadata"
    meta_dir.mkdir(exist_ok=True)
    for src_f, dst_name in (
        (root / "METRICS.md", "METRICS.md"),
        (audit_p1 / "TABLE_FILL_MATRIX.csv", "TABLE_FILL_MATRIX.csv"),
        (audit_p1 / "DATASET_PROTOCOL_MATRIX_PHASE1_VERIFIED.csv", "DATASET_PROTOCOL_MATRIX.csv"),
        (p1_dir / "SKIPPED_DATASETS.csv", "SKIPPED_DATASETS.csv"),
        (audit_p1 / "F2_FULL_DIAGNOSTICS_SUMMARY.csv", "F2_FULL_DIAGNOSTICS_SUMMARY.csv"),
        (audit_p1 / "F2_FULL_DIAGNOSTICS_ANALYSIS.md", "F2_FULL_DIAGNOSTICS_ANALYSIS.md"),
        (audit_p1 / "PHASE1_CLOSEOUT_AUDIT.md", "PHASE1_CLOSEOUT_AUDIT.md"),
        (audit_p2 / "WAVE1_SCREENING_DECISION_REPORT.md", "WAVE1_SCREENING_DECISION_REPORT.md"),
        (audit_p2 / "WAVE2_INTEGRITY_AUDIT.json", "WAVE2_INTEGRITY_AUDIT.json"),
        (p2_dir / "consolidated_phase2_manifest.json", "consolidated_phase2_manifest.json"),
    ):
        if src_f.is_file():
            shutil.copy2(src_f, meta_dir / dst_name)

    # Inventory SHA-256 of all Phase 3 outputs + Phase 2 checkpoints/banks + configs
    output_inventory: List[Dict[str, Any]] = []
    for fp in sorted(out_dir.rglob("*")):
        if fp.is_file() and fp.suffix != ".zip":
            output_inventory.append({
                "relpath": str(fp.relative_to(out_dir)).replace("\\", "/"),
                "size_bytes": fp.stat().st_size,
                "sha256": sha256_file(str(fp)),
            })

    inv_doc = {
        "schema_version": "mrad_phase3_inventory_v1",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "phase2_checkpoints_and_banks": p2_manifest.get("checkpoints", {}),
        "frozen_configs": {
            "final_ft_plus.yaml": sha256_file(str(root / "configs" / "final_ft_plus.yaml")),
            "final_clip_plus.yaml": sha256_file(str(root / "configs" / "final_clip_plus.yaml")),
            "phase2_ablation_grid.yaml": sha256_file(str(root / "configs" / "phase2_ablation_grid.yaml")),
        },
        "phase3_output_files": output_inventory,
    }
    inv_p = out_dir / "CHECKPOINT_AND_OUTPUT_INVENTORY.json"
    atomic_json_dump(str(inv_p), inv_doc)

    # Step 6: Build clean thesis submission ZIP (excluding raw datasets & large .pth/.pt weights)
    zip_info = rebuild_submission_zip(str(out_dir), str(root))

    summary = {
        "schema_version": "mrad_phase3_export_summary_v1",
        "exported_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "export_dir": str(out_dir),
        "tables": {"expanded_18": t1, "industrial_p1_vs_p2": t2, "wave1_screening": t3, "master_xlsx": master_xlsx},
        "figures_220dpi": figs,
        "heatmaps_220dpi_count": len(hm_index["per_dataset_grids"]) + 1,
        "heatmap_index": str(heatmaps_dir / "HEATMAP_INDEX.json"),
        "provenance_csv": prov_csv,
        "inventory_json": str(inv_p),
        "submission_zip": zip_info,
    }
    atomic_json_dump(str(out_dir / "PHASE3_EXPORT_SUMMARY.json"), summary)
    return summary
