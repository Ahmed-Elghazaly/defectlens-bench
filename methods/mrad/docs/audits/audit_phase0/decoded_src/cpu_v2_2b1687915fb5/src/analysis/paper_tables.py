"""Immutable Paper reference tables (arXiv:2602.00522), automated Delta comparisons, and JSON/CSV/MD/LaTeX exporters."""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, List, Optional

from src.env_utils import atomic_json_dump, atomic_write_text

# Group A — Paper Benchmark Reproduction (Table 1)
PAPER_TABLE1_GROUP_A: Dict[str, Dict[str, Dict[str, float]]] = {
    "mvtec": {
        "MRAD-TF":   {"P-AUROC": 86.7, "PRO": 63.5, "I-AUROC": 79.0, "I-AP": 90.0},
        "MRAD-FT":   {"P-AUROC": 92.2, "PRO": 85.4, "I-AUROC": 92.3, "I-AP": 96.6},
        "MRAD-CLIP": {"P-AUROC": 93.0, "PRO": 86.8, "I-AUROC": 94.0, "I-AP": 97.4},
    },
    "visa": {
        "MRAD-TF":   {"P-AUROC": 91.0, "PRO": 71.0, "I-AUROC": 75.0, "I-AP": 79.1},
        "MRAD-FT":   {"P-AUROC": 95.9, "PRO": 89.1, "I-AUROC": 85.5, "I-AP": 87.8},
        "MRAD-CLIP": {"P-AUROC": 95.9, "PRO": 88.0, "I-AUROC": 85.7, "I-AP": 88.3},
    },
}

# Group B — Extended Cross-Domain Benchmark (Paper Table 1 industrial datasets)
PAPER_TABLE1_GROUP_B: Dict[str, Dict[str, Dict[str, float]]] = {
    "mpdd": {
        "MRAD-TF":   {"P-AUROC": 92.7, "PRO": 76.2, "I-AUROC": 67.9, "I-AP": 73.8},
        "MRAD-FT":   {"P-AUROC": 97.4, "PRO": 90.6, "I-AUROC": 79.9, "I-AP": 80.6},
        "MRAD-CLIP": {"P-AUROC": 97.9, "PRO": 90.6, "I-AUROC": 81.8, "I-AP": 83.4},
    },
    "btad": {
        "MRAD-TF":   {"P-AUROC": 80.5, "PRO": 36.3, "I-AUROC": 86.3, "I-AP": 90.3},
        "MRAD-FT":   {"P-AUROC": 94.7, "PRO": 74.3, "I-AUROC": 94.5, "I-AP": 97.7},
        "MRAD-CLIP": {"P-AUROC": 95.4, "PRO": 72.8, "I-AUROC": 92.8, "I-AP": 94.2},
    },
    "dtd_synthetic": {
        "MRAD-TF":   {"P-AUROC": 90.7, "PRO": 73.8, "I-AUROC": 79.1, "I-AP": 89.6},
        "MRAD-FT":   {"P-AUROC": 97.2, "PRO": 90.8, "I-AUROC": 94.1, "I-AP": 97.8},
        "MRAD-CLIP": {"P-AUROC": 98.1, "PRO": 89.8, "I-AUROC": 96.0, "I-AP": 98.4},
    },
    "ksdd2": {
        "MRAD-TF":   {"P-AUROC": 94.9, "PRO": 87.1, "I-AUROC": 90.4, "I-AP": 82.6},
        "MRAD-FT":   {"P-AUROC": 98.8, "PRO": 89.8, "I-AUROC": 92.9, "I-AP": 86.6},
        "MRAD-CLIP": {"P-AUROC": 98.9, "PRO": 95.6, "I-AUROC": 95.1, "I-AP": 88.9},
    },
}

PAPER_TABLE4_EFFICIENCY: Dict[str, Dict[str, Any]] = {
    "MRAD-TF":   {"params_reported": 0,         "inf_ms_rtx3090": 198.3, "time_per_epoch_s_3090": None, "model_size_mb": 0,  "mem_gb_3090": None},
    "MRAD-FT":   {"params_reported": 2_755_584, "inf_ms_rtx3090": 198.8, "time_per_epoch_s_3090": 334,  "model_size_mb": 10, "mem_gb_3090": 7.8},
    "MRAD-CLIP": {"params_reported": 9_491_968, "inf_ms_rtx3090": 203.0, "time_per_epoch_s_3090": 353,  "model_size_mb": 54, "mem_gb_3090": 9.4},
}

PAPER_TABLE9_STABILITY: Dict[str, Dict[str, float]] = {
    "MRAD-FT":   {"P-AUROC_mean": 92.2, "I-AUROC_mean": 91.9, "max_deviation_pt": 0.5},
    "MRAD-CLIP": {"P-AUROC_mean": 92.7, "I-AUROC_mean": 93.6, "max_deviation_pt": 0.4},
}

# Fine-grained MVTec-AD Tables 13-16 from arXiv:2602.00522
PAPER_MVTEC_FINEGRAINED: Dict[str, Dict[str, Dict[str, float]]] = {
    "P-AUROC": {
        "MRAD-TF":   {"bottle": 81.9, "cable": 70.1, "capsule": 90.1, "carpet": 97.0, "grid": 93.0, "hazelnut": 90.1, "leather": 99.0, "metal_nut": 75.6, "pill": 81.0, "screw": 91.3, "tile": 93.7, "toothbrush": 87.7, "transistor": 67.0, "wood": 96.4, "zipper": 86.9, "mean": 86.7},
        "MRAD-FT":   {"bottle": 90.6, "cable": 78.7, "capsule": 97.0, "carpet": 99.5, "grid": 98.1, "hazelnut": 97.1, "leather": 99.0, "metal_nut": 74.3, "pill": 92.8, "screw": 97.5, "tile": 96.8, "toothbrush": 96.5, "transistor": 71.2, "wood": 98.1, "zipper": 95.2, "mean": 92.2},
        "MRAD-CLIP": {"bottle": 92.2, "cable": 78.4, "capsule": 97.8, "carpet": 99.4, "grid": 98.4, "hazelnut": 97.5, "leather": 99.1, "metal_nut": 79.4, "pill": 91.3, "screw": 97.6, "tile": 97.0, "toothbrush": 96.1, "transistor": 75.0, "wood": 98.0, "zipper": 96.7, "mean": 93.0},
    },
    "PRO": {
        "MRAD-TF":   {"bottle": 62.5, "cable": 24.7, "capsule": 57.8, "carpet": 89.9, "grid": 78.5, "hazelnut": 67.5, "leather": 97.3, "metal_nut": 38.9, "pill": 48.3, "screw": 68.9, "tile": 88.5, "toothbrush": 42.0, "transistor": 43.9, "wood": 91.1, "zipper": 52.6, "mean": 63.5},
        "MRAD-FT":   {"bottle": 82.0, "cable": 65.3, "capsule": 92.4, "carpet": 98.0, "grid": 92.7, "hazelnut": 92.2, "leather": 97.1, "metal_nut": 68.0, "pill": 91.2, "screw": 89.4, "tile": 93.1, "toothbrush": 87.0, "transistor": 55.1, "wood": 95.0, "zipper": 82.4, "mean": 85.4},
        "MRAD-CLIP": {"bottle": 84.7, "cable": 69.8, "capsule": 94.7, "carpet": 96.5, "grid": 84.8, "hazelnut": 92.9, "leather": 97.8, "metal_nut": 75.7, "pill": 92.6, "screw": 90.4, "tile": 91.3, "toothbrush": 89.5, "transistor": 58.7, "wood": 94.3, "zipper": 88.2, "mean": 86.8},
    },
    "I-AUROC": {
        "MRAD-TF":   {"bottle": 81.5, "cable": 68.2, "capsule": 78.6, "carpet": 96.3, "grid": 92.1, "hazelnut": 65.6, "leather": 100.0, "metal_nut": 33.9, "pill": 69.1, "screw": 64.5, "tile": 99.6, "toothbrush": 79.4, "transistor": 71.2, "wood": 99.3, "zipper": 85.6, "mean": 79.0},
        "MRAD-FT":   {"bottle": 91.9, "cable": 81.8, "capsule": 92.3, "carpet": 100.0, "grid": 99.1, "hazelnut": 93.9, "leather": 100.0, "metal_nut": 71.3, "pill": 86.4, "screw": 87.5, "tile": 99.7, "toothbrush": 95.6, "transistor": 86.8, "wood": 98.9, "zipper": 99.6, "mean": 92.3},
        "MRAD-CLIP": {"bottle": 92.7, "cable": 92.0, "capsule": 96.4, "carpet": 100.0, "grid": 98.9, "hazelnut": 93.0, "leather": 100.0, "metal_nut": 78.8, "pill": 85.8, "screw": 86.7, "tile": 99.7, "toothbrush": 97.2, "transistor": 89.1, "wood": 99.0, "zipper": 99.9, "mean": 94.0},
    },
    "I-AP": {
        "MRAD-TF":   {"bottle": 94.1, "cable": 80.4, "capsule": 94.0, "carpet": 98.9, "grid": 97.3, "hazelnut": 77.5, "leather": 100.0, "metal_nut": 76.0, "pill": 89.5, "screw": 84.5, "tile": 99.8, "toothbrush": 91.8, "transistor": 70.6, "wood": 99.8, "zipper": 95.8, "mean": 90.0},
        "MRAD-FT":   {"bottle": 97.7, "cable": 89.5, "capsule": 98.4, "carpet": 100.0, "grid": 99.7, "hazelnut": 97.0, "leather": 100.0, "metal_nut": 93.3, "pill": 97.1, "screw": 95.4, "tile": 99.9, "toothbrush": 98.3, "transistor": 83.6, "wood": 99.7, "zipper": 99.9, "mean": 96.6},
        "MRAD-CLIP": {"bottle": 97.9, "cable": 95.4, "capsule": 99.2, "carpet": 100.0, "grid": 99.6, "hazelnut": 96.6, "leather": 100.0, "metal_nut": 95.2, "pill": 97.0, "screw": 94.5, "tile": 99.9, "toothbrush": 98.9, "transistor": 86.4, "wood": 99.7, "zipper": 100.0, "mean": 97.4},
    },
}


def _latex_escape(val: Any) -> str:
    s = str(val)
    for ch, rep in (("\\", "\\textbackslash{}"), ("_", "\\_"), ("%", "\\%"), ("&", "\\&"), ("#", "\\#")):
        s = s.replace(ch, rep)
    return s


def export_table_bundle(
    rows: List[Dict[str, Any]],
    columns: List[str],
    out_stem: str,
    *,
    caption: str = "",
    label: str = "tab:mrad",
) -> Dict[str, str]:
    """Write a table consistently to .json, .csv, .md, and LaTeX .tex (booktabs)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_stem)), exist_ok=True)
    p_json = out_stem + ".json"
    p_csv = out_stem + ".csv"
    p_md = out_stem + ".md"
    p_tex = out_stem + ".tex"

    atomic_json_dump(p_json, {"caption": caption, "columns": columns, "rows": rows})

    with open(p_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})

    # Markdown
    md_lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(str(r.get(c, "")) for c in columns) + " |")
    atomic_write_text(p_md, "\n".join(md_lines) + "\n")

    # LaTeX (booktabs)
    col_spec = "l" + "r" * (len(columns) - 1)
    tex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{_latex_escape(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(_latex_escape(c) for c in columns) + " \\\\",
        "\\midrule",
    ]
    for r in rows:
        tex_lines.append(" & ".join(_latex_escape(r.get(c, "--")) for c in columns) + " \\\\")
    tex_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    atomic_write_text(p_tex, "\n".join(tex_lines) + "\n")

    return {"json": p_json, "csv": p_csv, "markdown": p_md, "latex": p_tex}


def build_paper_comparison(
    eval_summaries: Dict[str, Dict[str, Any]],
    dataset_name: str,
) -> List[Dict[str, Any]]:
    """Compute automated Delta = Ours - Paper, % diff, and regression flags (Part XIII §34)."""
    ds = dataset_name.strip().lower().replace("-", "_")
    ref_table = PAPER_TABLE1_GROUP_A.get(ds) or PAPER_TABLE1_GROUP_B.get(ds) or {}
    rows: List[Dict[str, Any]] = []
    for run_label, payload in eval_summaries.items():
        base_model = run_label.split(" (")[0]
        ours_mean = payload.get("mean", payload)
        ref_m = ref_table.get(base_model, {})
        for metric in ("P-AUROC", "PRO", "I-AUROC", "I-AP"):
            if metric not in ours_mean or ours_mean[metric] is None:
                continue
            ov = float(ours_mean[metric])
            pv = ref_m.get(metric)
            if pv is not None:
                delta = round(ov - pv, 3)
                pct = round((delta / pv) * 100.0, 3) if pv != 0 else None
                if delta <= -2.0:
                    flag = "REGRESSION_MAJOR"
                elif delta <= -1.0:
                    flag = "REGRESSION_MINOR"
                elif delta >= 1.0:
                    flag = "IMPROVED"
                else:
                    flag = "WITHIN_1PT"
            else:
                delta, pct, flag = None, None, "NO_PAPER_REF"
            rows.append({
                "Dataset": dataset_name,
                "Model": run_label,
                "Metric": metric,
                "Paper": pv if pv is not None else "--",
                "Ours": round(ov, 2),
                "Delta": f"{delta:+.2f}" if delta is not None else "--",
                "PctDiff": f"{pct:+.2f}%" if pct is not None else "--",
                "Flag": flag,
            })
    return rows


def build_paper_vs_repo_table() -> List[Dict[str, str]]:
    """Source-verified Paper vs. Pinned Repo (1fedf0e) vs. Our Implementation table (Part XIII §35)."""
    return [
        {
            "Dimension": "CLIP Backbone Freezing",
            "Paper (arXiv:2602.00522)": "Vision & text encoders frozen (Sec. 3.3, 4.1, A.3.2)",
            "Official Repo (1fedf0e)": "Only calls model.eval(); NEVER sets requires_grad=False (85.7M text params leak grads in Stage 2)",
            "Our Implementation": "Explicit freeze_clip_backbone() (requires_grad=False, .eval()); verified 0 CLIP grads, intact prompt grads",
        },
        {
            "Dimension": "Stage 1 / Stage 2 Schedulers",
            "Paper (arXiv:2602.00522)": "No LR scheduler mentioned",
            "Official Repo (1fedf0e)": "CosineAnnealingLR ONLY on standalone mrad-ft; constant LR on mrad-clip Stage 1 & Stage 2",
            "Our Implementation": "Preserves repo default under immutable baseline; exposes explicit --use_ft_scheduler ablation toggle",
        },
        {
            "Dimension": "Classification Loss (Stage 1)",
            "Paper (arXiv:2602.00522)": "BCE(Y_cls, y) (Eq. 12)",
            "Official Repo (1fedf0e)": "F.cross_entropy(logits / 0.07, label) on softmax probabilities",
            "Our Implementation": "PAPER_EXACT=True -> validated BCE on p_anom=logits[:,1]; PAPER_EXACT=False -> official CE(probs/0.07)",
        },
        {
            "Dimension": "Segmentation Loss & Bg Dice",
            "Paper (arXiv:2602.00522)": "Focal + Dice (Eq. 12); Sec. 3.3 states same losses for Stage 2",
            "Official Repo (1fedf0e)": "Stage 1: Focal + fg Dice only; Stage 2: Focal + fg Dice + bg Dice (no image_loss, image_proj frozen)",
            "Our Implementation": "Preserves exact baseline; Stage 2 skips discarded seg_loss; exposes --use_bg_dice_stage1 ablation toggle",
        },
        {
            "Dimension": "Stage 2 Projection Freezing",
            "Paper (arXiv:2602.00522)": "Only text-side parameters trained in Stage 2",
            "Official Repo (1fedf0e)": "Calls patch_proj.train() every epoch; freezes patch_proj AFTER Stage 2 batch 0 forward; never freezes image_proj",
            "Our Implementation": "Freezes patch_proj & image_proj (.eval(), requires_grad=False) BEFORE Stage 2 batch 0 & on resume; compute_patch_socre in torch.no_grad()",
        },
        {
            "Dimension": "Prompt Templates & Deep Prompts",
            "Paper (arXiv:2602.00522)": "'good object' / 'damaged object', E=12, 4 replaced tokens",
            "Official Repo (1fedf0e)": "'{}' ('object.', NO 'good') / 'damaged {}', depth 9, AnomalyCLIP.py:269 forces .half() on deep prompts",
            "Our Implementation": "Preserved verbatim for baseline fidelity; documented explicitly in audit",
        },
        {
            "Dimension": "Image-Level Score Fusion",
            "Paper (arXiv:2602.00522)": "S(I) = Y_cls^a + TopKMean(M_hat) (Eq. 9 <=> k=0.5)",
            "Official Repo (1fedf0e)": "(1 - k) * TopKMean + k * Y_cls^a with default k = 0.7",
            "Our Implementation": "PAPER_EXACT=True -> k=0.5; PAPER_EXACT=False -> k=0.7; k=0.7 single-factor ablation supported",
        },
        {
            "Dimension": "Memory Bank & Similarity Dropout",
            "Paper (arXiv:2602.00522)": "VisA 2162/3093, MVTec 1725/2976; rho_seg=20%, rho_cls=5%, tau=1",
            "Official Repo (1fedf0e)": "Uses average_neighbor(1,3,5) + bilinear 37x37 mask==1; matches 2162/3093 & rho=20%/5%",
            "Our Implementation": "Exact math preserved + B=1-safe squeeze + SHA-256 checksum & manifest validation",
        },
        {
            "Dimension": "Epochs & Checkpoint Selection",
            "Paper (arXiv:2602.00522)": "1 FT + 5 CLIP epochs; no test-set epoch selection documented",
            "Official Repo (1fedf0e)": "run.sh evaluates all epochs 1..6 in parallel",
            "Our Implementation": "Reports prespecified final epoch as headline; optional CLIP_EPOCHS_TO_TEST=[2,3,4,5,'final'] marked exploratory",
        },
        {
            "Dimension": "Trainable Parameters (Table 4)",
            "Paper (arXiv:2602.00522)": "FT: 2,755,584 (10 MB); CLIP: 9,491,968 (54 MB)",
            "Official Repo (1fedf0e)": "FT: 2,755,584 (10.5 MiB); CLIP: 14,214,400 (54.6 MiB); only 3,979,776 active (72% dead)",
            "Our Implementation": "All 5 parameter definitions reported transparently; dead mlp & compound_prompt_projections preserved untouched",
        },
    ]


def discover_training_histories(
    search_roots: List[str],
    exp_tag: str,
    *,
    max_depth: int = 8,
) -> Dict[str, Dict[str, Any]]:
    """Discover history.json files for exp_tag across search_roots (up to max_depth=8).

    Returns a dict keyed by canonical model display name ('MRAD-FT', 'MRAD-CLIP')
    mapping to {'path': ..., 'history': ...}.
    """
    prune = {".git", "__pycache__", ".pytest_cache", "maps", "raw_data", "data", "MVTEC", "VISA"}
    found: Dict[str, Dict[str, Any]] = {}
    visited_real = set()

    for root in search_roots:
        if not root or not os.path.isdir(root):
            continue
        base_depth = root.rstrip("/\\").count(os.sep)
        for dp, dns, fns in os.walk(root, followlinks=True):
            real_dp = os.path.realpath(dp)
            if real_dp in visited_real:
                dns[:] = []
                continue
            visited_real.add(real_dp)
            depth = dp.count(os.sep) - base_depth
            dns[:] = [d for d in sorted(dns) if d not in prune]
            if depth > max_depth:
                dns[:] = []
                continue
            if "history.json" in fns:
                parent = os.path.basename(os.path.dirname(dp))
                cur = os.path.basename(dp)
                if parent != exp_tag and exp_tag not in dp.replace("\\", "/").split("/"):
                    continue
                hp = os.path.join(dp, "history.json")
                try:
                    hist = json.load(open(hp, "r", encoding="utf-8"))
                except Exception:
                    continue
                mtype = str(hist.get("model_type") or cur).lower()
                if "mrad-ft" in mtype or mtype.startswith("mrad_ft"):
                    key = "MRAD-FT"
                elif "mrad-clip" in mtype or mtype.startswith("mrad_clip"):
                    key = "MRAD-CLIP"
                else:
                    key = str(hist.get("model_type") or cur)
                if key not in found or len(hist.get("epochs") or []) > len(found[key]["history"].get("epochs") or []):
                    found[key] = {"path": hp, "history": hist}
    return found


def build_efficiency_table(
    eval_summaries: Dict[str, Dict[str, Any]],
    training_summaries: Optional[Dict[str, Any]] = None,
    parameter_audits: Optional[Dict[str, Any]] = None,
    memory_bank_manifest: Optional[Dict[str, Any]] = None,
    history_by_model: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Construct Paper Table 4 style model complexity and efficiency comparison table (Part XII §33).

    Populates TrainTime_s and TrainPeakVRAM_MB from:
      1. Scalar fields in training_summaries (total_train_time_s, peak_train_vram_mb),
      2. Embedded training_summaries[model]['history'], or
      3. Automatic fallback to discovered history.json payloads passed via history_by_model.
    """
    bank_entries = "--"
    bank_mb = "--"
    if memory_bank_manifest:
        ib = memory_bank_manifest.get("image_bank", {})
        pb = memory_bank_manifest.get("patch_bank", {})
        if ib and pb:
            bank_entries = f"{ib.get('entries', '?')}/{pb.get('entries', '?')}"
            tot_b = (ib.get("size_bytes", 0) or 0) + (pb.get("size_bytes", 0) or 0)
            bank_mb = f"{tot_b / (1024**2):.2f}"

    default_params = {
        "MRAD-TF":   (0, 0, 428_756_225, 0),
        "MRAD-FT":   (2_755_584, 2_755_584, 428_756_225, 2_755_584),
        "MRAD-CLIP": (14_214_400, 14_214_400, 428_756_225, 3_979_776),
    }

    def _lookup_history(base_name: str) -> Optional[Dict[str, Any]]:
        if not history_by_model:
            return None
        for k_try in (base_name, base_name.lower(), base_name.lower().replace("-", "_")):
            val = history_by_model.get(k_try)
            if isinstance(val, dict):
                if "history" in val and isinstance(val["history"], dict):
                    return val["history"]
                if "epochs" in val:
                    return val
        return None

    rows: List[Dict[str, Any]] = []
    for name, ev in eval_summaries.items():
        base = name.split(" (")[0]
        t = ev.get("timings_and_resources", {})
        tot_p, tr_p, fr_p, act_p = default_params.get(base, ("--", "--", "--", "--"))
        tr_info = (training_summaries or {}).get(base, {})
        tr_time_val = tr_info.get("total_train_time_s") if isinstance(tr_info, dict) else None
        tr_vram_val = tr_info.get("peak_train_vram_mb") if isinstance(tr_info, dict) else None

        hist = tr_info.get("history") if isinstance(tr_info, dict) else None
        if not (isinstance(hist, dict) and hist.get("epochs")):
            hist = _lookup_history(base)
        if isinstance(hist, dict) and hist.get("epochs"):
            eps = hist["epochs"]
            if tr_time_val is None:
                times = [float(e["epoch_time_s"]) for e in eps if isinstance(e, dict) and e.get("epoch_time_s") is not None]
                if times:
                    tr_time_val = sum(times)
            if tr_vram_val is None:
                vrams = [float(e["peak_vram_mb"]) for e in eps if isinstance(e, dict) and e.get("peak_vram_mb") is not None]
                if vrams:
                    tr_vram_val = max(vrams)

        tr_time_s = f"{float(tr_time_val):.1f}" if tr_time_val is not None else "--"
        tr_vram = f"{float(tr_vram_val):.1f}" if tr_vram_val is not None else "--"
        rows.append({
            "Model": name,
            "ArchParams": f"{tot_p:,}" if isinstance(tot_p, int) else tot_p,
            "ActiveGradParams": f"{act_p:,}" if isinstance(act_p, int) else act_p,
            "FrozenCLIPParams": f"{fr_p:,}" if isinstance(fr_p, int) else fr_p,
            "BankEntries": bank_entries,
            "BankMB": bank_mb,
            "TrainTime_s": tr_time_s,
            "TrainPeakVRAM_MB": tr_vram,
            "InferPeakVRAM_MB": t.get("peak_vram_mb", "--"),
            "FwdLatency_ms": t.get("warmed_forward_ms_per_img", "--"),
            "FwdFPS": t.get("warmed_forward_fps", "--"),
            "EvalInf_s": t.get("inference_loop_time_s", "--"),
            "EvalPRO_s": t.get("pro_time_s", "--"),
            "EvalTotal_s": t.get("total_eval_time_s", "--"),
        })
    return rows
