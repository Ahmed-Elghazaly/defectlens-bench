"""Publication-quality (200+ DPI) CPU plotting, full-dataset hardest ranking & heatmap rendering."""

from __future__ import annotations

import glob
import math
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


HIGHLIGHT_CATEGORIES = {"screw", "cable", "transistor", "metal_nut"}


def _save_fig(fig: plt.Figure, out_png: str, dpi: int = 220, save_pdf: bool = False) -> List[str]:
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    saved = [out_png]
    fig.savefig(out_png, dpi=max(200, int(dpi)), bbox_inches="tight")
    if save_pdf:
        out_pdf = os.path.splitext(out_png)[0] + ".pdf"
        fig.savefig(out_pdf, bbox_inches="tight")
        saved.append(out_pdf)
    plt.close(fig)
    return saved


def plot_training_curves(
    history: Dict[str, Any],
    out_png: str,
    *,
    title: Optional[str] = None,
    dpi: int = 220,
    save_pdf: bool = False,
) -> List[str]:
    """Plot Stage 1 (seg_loss, image_loss, total_loss, lr) and Stage 2 (clip_loss) without fabricating missing epochs."""
    epochs_data = history.get("epochs", [])
    if not epochs_data:
        raise ValueError("history['epochs'] is empty; cannot plot training curves.")

    ft_eps = [e for e in epochs_data if e.get("stage") == "ft"]
    cl_eps = [e for e in epochs_data if e.get("stage") == "clip"]

    fig, axes = plt.subplots(1, 2 if cl_eps else 1, figsize=(12 if cl_eps else 6.5, 4.5), squeeze=False)
    ax0 = axes[0][0]
    if ft_eps:
        xs = [e["epoch"] for e in ft_eps]
        for key, lbl, mk in (("seg_loss", "seg_loss", "o"), ("image_loss", "image_loss", "s"), ("total_loss", "total_loss", "^")):
            ys = [e.get(key) for e in ft_eps]
            if any(y is not None for y in ys):
                ax0.plot(xs, ys, marker=mk, linewidth=2, label=lbl)
        ax0.set_title("Stage 1 (FT): Segmentation, Image & Total Loss")
        ax0.set_xlabel("Epoch")
        ax0.set_ylabel("Loss")
        ax0.grid(True, alpha=0.3)
        ax0.legend(loc="upper left")
        lrs = [e.get("lr_end") for e in ft_eps]
        if any(v is not None for v in lrs):
            ax0_r = ax0.twinx()
            ax0_r.plot(xs, lrs, linestyle="--", color="gray", marker="x", label="lr_end")
            ax0_r.set_ylabel("Learning Rate", color="gray")

    if cl_eps:
        ax1 = axes[0][1]
        xs = [e["epoch"] for e in cl_eps]
        ys = [e.get("clip_loss") for e in cl_eps]
        ax1.plot(xs, ys, marker="o", linewidth=2, color="tab:red", label="clip_loss")
        # Mark any missing epoch gap transparently!
        if len(xs) >= 2:
            expected_range = set(range(min(xs), max(xs) + 1))
            missing = sorted(expected_range - set(xs))
            if missing:
                ax1.annotate(
                    f"Missing epoch log(s): {missing}",
                    xy=(0.05, 0.92),
                    xycoords="axes fraction",
                    color="darkred",
                    fontsize=8,
                )
        ax1.set_title("Stage 2 (CLIP Alignment): clip_loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("CLIP Loss")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

    fig.suptitle(title or f"MRAD Training Curves ({history.get('model_type', '')} | {history.get('exp_tag', '')})", fontsize=12)
    fig.tight_layout()
    return _save_fig(fig, out_png, dpi=dpi, save_pdf=save_pdf)


def plot_per_category_grouped_bars(
    eval_summaries: Dict[str, Dict[str, Any]],
    out_dir: str,
    *,
    dataset_name: str = "mvtec",
    dpi: int = 220,
    save_pdf: bool = False,
) -> List[str]:
    """Create grouped per-category bar charts across models for P-AUROC, PRO, I-AUROC, and I-AP."""
    os.makedirs(out_dir, exist_ok=True)
    models = list(eval_summaries.keys())
    if not models:
        return []
    cats = sorted({c for ev in eval_summaries.values() for c in ev.get("per_category", {}).keys()})
    if not cats:
        return []

    saved_all: List[str] = []
    for metric in ("P-AUROC", "PRO", "I-AUROC", "I-AP"):
        has_any = any(
            eval_summaries[m].get("per_category", {}).get(c, {}).get(metric) is not None
            for m in models for c in cats
        )
        if not has_any:
            continue

        x = np.arange(len(cats))
        width = 0.8 / max(1, len(models))
        fig, ax = plt.subplots(figsize=(max(10, 0.75 * len(cats)), 5.0))
        for idx, m in enumerate(models):
            vals = [
                float(eval_summaries[m].get("per_category", {}).get(c, {}).get(metric) or 0.0)
                for c in cats
            ]
            offset = (idx - (len(models) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width=width, label=m, alpha=0.88)

        # Highlight key categories + lowest outlier on last model
        last_vals = [
            float(eval_summaries[models[-1]].get("per_category", {}).get(c, {}).get(metric) or 0.0)
            for c in cats
        ]
        min_idx = int(np.argmin(last_vals))
        tick_labels = []
        for i, c in enumerate(cats):
            lbl = c + (" *" if c in HIGHLIGHT_CATEGORIES else "") + (" [min]" if i == min_idx else "")
            tick_labels.append(lbl)

        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels, rotation=38, ha="right", fontsize=9)
        ax.set_ylabel(f"{metric} (%)")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
        ax.set_title(f"{dataset_name.upper()} Per-Category {metric} (* = highlighted focus categories)")
        fig.tight_layout()
        out_p = os.path.join(out_dir, f"per_category_{dataset_name}_{metric.lower().replace('-', '_')}.png")
        saved_all.extend(_save_fig(fig, out_p, dpi=dpi, save_pdf=save_pdf))
    return saved_all


def plot_roc_pr_and_score_distributions(
    scores_by_model: Dict[str, List[Dict[str, Any]]],
    out_dir: str,
    *,
    dataset_name: str = "mvtec",
    dpi: int = 220,
    save_pdf: bool = False,
) -> List[str]:
    """Plot image-level ROC curves, PR curves, and normal-vs-anomaly score distributions."""
    os.makedirs(out_dir, exist_ok=True)
    valid_models = {}
    for m, recs in scores_by_model.items():
        y = np.array([int(r["label"]) for r in recs], dtype=int)
        s = np.array([float(r["score"]) for r in recs], dtype=float)
        if len(np.unique(y)) == 2:
            valid_models[m] = (y, s)
    if not valid_models:
        return []

    saved: List[str] = []
    # 1. Combined ROC + PR curves
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for m, (y, s) in valid_models.items():
        fpr, tpr, _ = roc_curve(y, s)
        auroc = roc_auc_score(y, s) * 100.0
        ax_roc.plot(fpr, tpr, linewidth=2, label=f"{m} (AUROC={auroc:.2f}%)")
        prec, rec, _ = precision_recall_curve(y, s)
        ap = average_precision_score(y, s) * 100.0
        ax_pr.plot(rec, prec, linewidth=2, label=f"{m} (AP={ap:.2f}%)")

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title(f"{dataset_name.upper()} Pooled Image-Level ROC")
    ax_roc.grid(True, alpha=0.3)
    ax_roc.legend(loc="lower right")

    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title(f"{dataset_name.upper()} Pooled Image-Level Precision-Recall")
    ax_pr.grid(True, alpha=0.3)
    ax_pr.legend(loc="lower left")

    fig.tight_layout()
    saved.extend(_save_fig(fig, os.path.join(out_dir, f"roc_pr_{dataset_name}.png"), dpi=dpi, save_pdf=save_pdf))

    # 2. Normal vs. Anomaly score distributions per model
    n_m = len(valid_models)
    fig, axes = plt.subplots(1, n_m, figsize=(4.6 * n_m, 4.0), squeeze=False)
    for ax, (m, (y, s)) in zip(axes[0], valid_models.items()):
        ax.hist(s[y == 0], bins=30, alpha=0.65, density=True, color="tab:blue", label=f"Normal (n={(y==0).sum()})")
        ax.hist(s[y == 1], bins=30, alpha=0.65, density=True, color="tab:red", label=f"Anomaly (n={(y==1).sum()})")
        ax.set_title(m)
        ax.set_xlabel("Fused Anomaly Score")
        ax.set_ylabel("Density")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"{dataset_name.upper()} Image-Level Score Distributions", fontsize=12)
    fig.tight_layout()
    saved.extend(_save_fig(fig, os.path.join(out_dir, f"score_dist_{dataset_name}.png"), dpi=dpi, save_pdf=save_pdf))
    return saved


def plot_cross_dataset_generalization(
    dataset_summaries: Dict[str, Dict[str, Dict[str, Any]]],
    out_png: str,
    *,
    dpi: int = 220,
    save_pdf: bool = False,
    metrics: Tuple[str, ...] = ("P-AUROC", "PRO", "I-AUROC", "I-AP"),
) -> List[str]:
    """Grouped bar chart comparing MRAD variants across Group A and Group B datasets."""
    datasets = list(dataset_summaries.keys())
    if not datasets:
        return []
    models = sorted({m for ds_d in dataset_summaries.values() for m in ds_d.keys()})
    active_metrics = [
        met for met in metrics
        if any(
            dataset_summaries[d].get(m, {}).get("mean", {}).get(met) is not None
            for d in datasets for m in models
        )
    ]
    if not active_metrics:
        return []

    n_met = len(active_metrics)
    ncols = 2 if n_met > 1 else 1
    nrows = math.ceil(n_met / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.4 * ncols, 4.6 * nrows), squeeze=False)
    flat_axes = axes.ravel()
    for ax in flat_axes[n_met:]:
        ax.axis("off")

    x = np.arange(len(datasets))
    width = 0.8 / max(1, len(models))

    for ax, metric in zip(flat_axes, active_metrics):
        for idx, m in enumerate(models):
            vals = [float(dataset_summaries[d].get(m, {}).get("mean", {}).get(metric) or 0.0) for d in datasets]
            offset = (idx - (len(models) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width=width, label=m, alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels([d.upper() for d in datasets], rotation=25, ha="right")
        ax.set_ylabel(f"{metric} (%)")
        ax.set_ylim(0, 105)
        ax.set_title(f"Cross-Domain Generalization — {metric}")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    return _save_fig(fig, out_png, dpi=dpi, save_pdf=save_pdf)


def plot_multi_epoch_progression(
    epoch_rows: List[Dict[str, Any]],
    out_png: str,
    *,
    dataset_name: str = "mvtec",
    dpi: int = 220,
    save_pdf: bool = False,
) -> List[str]:
    """Plot exploratory MRAD-CLIP multi-epoch progression across P-AUROC, PRO, I-AUROC, I-AP."""
    if not epoch_rows:
        return []
    labels = [str(r["Epoch"]) for r in epoch_rows]
    xs = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for metric, mk in (("P-AUROC", "o"), ("PRO", "s"), ("I-AUROC", "^"), ("I-AP", "d")):
        ys = [r.get(metric) for r in epoch_rows]
        if any(isinstance(y, (int, float)) for y in ys):
            y_plot = [float(y) if isinstance(y, (int, float)) else np.nan for y in ys]
            ax.plot(xs, y_plot, marker=mk, linewidth=2, label=metric)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlabel("MRAD-CLIP Checkpoint Epoch (Exploratory vs. Prespecified Final)")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title(f"{dataset_name.upper()} — MRAD-CLIP Multi-Epoch Progression (Diagnostic/Exploratory)")
    fig.tight_layout()
    return _save_fig(fig, out_png, dpi=dpi, save_pdf=save_pdf)


def rank_hardest_images_full_dataset(
    scores_list: List[Dict[str, Any]],
    *,
    top_n_global: int = 5,
    normalize_by_category: bool = True,
) -> Dict[str, Any]:
    """Rank hardest normal (false alarms) & hardest defective (missed defects) on 100% of test images.

    Computes BOTH:
      1. Exact within-category hardest normal & hardest defective.
      2. Global top-N hardest normal & hardest defective using category-z-normalized scores
         (eliminating cross-category calibration bias) alongside raw-score rankings for transparency.
    """
    if not scores_list:
        raise ValueError("Empty scores_list provided for hardest-image ranking.")

    by_cls: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in scores_list:
        by_cls[str(r["cls"])].append(dict(r))

    # Compute per-category mean/std for justified cross-category z-normalization
    enriched: List[Dict[str, Any]] = []
    per_category: Dict[str, Dict[str, Optional[Dict[str, Any]]]] = {}
    for cls, recs in sorted(by_cls.items()):
        vals = np.array([float(r["score"]) for r in recs], dtype=float)
        mu = float(vals.mean())
        sd = float(vals.std()) if vals.size > 1 else 1.0
        sd_safe = sd if sd > 1e-9 else 1.0
        for r in recs:
            r["z_score"] = (float(r["score"]) - mu) / sd_safe
            enriched.append(r)
        norms = [r for r in recs if int(r["label"]) == 0]
        anoms = [r for r in recs if int(r["label"]) == 1]
        per_category[cls] = {
            "hardest_normal": max(norms, key=lambda x: float(x["score"])) if norms else None,
            "hardest_defective": min(anoms, key=lambda x: float(x["score"])) if anoms else None,
            "n_normal": len(norms),
            "n_anomaly": len(anoms),
        }

    all_norms = [r for r in enriched if int(r["label"]) == 0]
    all_anoms = [r for r in enriched if int(r["label"]) == 1]
    score_key = "z_score" if normalize_by_category else "score"

    global_hardest_normal = sorted(all_norms, key=lambda x: -float(x[score_key]))[:top_n_global]
    global_hardest_defective = sorted(all_anoms, key=lambda x: float(x[score_key]))[:top_n_global]

    return {
        "total_images_ranked": len(enriched),
        "ranking_scope": "FULL_DATASET_100PCT",
        "global_score_mode": "category_z_normalized" if normalize_by_category else "raw_score",
        "per_category": per_category,
        "global_hardest_normal": global_hardest_normal,
        "global_hardest_defective": global_hardest_defective,
    }


def resolve_rgb_image_path(
    path: str,
    data_root: Optional[str] = None,
    *,
    dataset: Optional[str] = None,
    data_roots_by_dataset: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """Resolve an image path across relocated sessions (e.g. Kaggle GPU -> Kaggle CPU).

    Handles absolute paths recorded in Notebook 1 (e.g. `/kaggle/working/data/MVTEC/...`)
    by normalizing path separators and iteratively probing `os.path.join(root, *parts[i:])`.
    """
    if path and os.path.isfile(path):
        return path

    roots: List[str] = []
    if data_roots_by_dataset:
        if dataset:
            ds_key = dataset.strip().lower().replace("-", "_")
            for k_try in (ds_key, dataset):
                r = data_roots_by_dataset.get(k_try)
                if r and r not in roots:
                    roots.append(r)
        if data_root and data_root not in roots:
            roots.append(data_root)
        for r in data_roots_by_dataset.values():
            if r and r not in roots:
                roots.append(r)
    elif data_root:
        roots.append(data_root)

    if not path or not roots:
        return None

    norm_p = str(path).replace("\\", "/")
    parts = [p for p in norm_p.split("/") if p]
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for i in range(len(parts)):
            sub_parts = parts[i:]
            # Skip bare Windows drive letters like 'D:' when joining under a relocated root
            if sub_parts and len(sub_parts[0]) == 2 and sub_parts[0][1] == ":":
                continue
            cand = os.path.join(root, *sub_parts)
            if os.path.isfile(cand):
                return cand
    return None


def _load_rgb_image(
    path: str,
    data_root: Optional[str],
    size: int,
    *,
    dataset: Optional[str] = None,
    data_roots_by_dataset: Optional[Dict[str, str]] = None,
) -> np.ndarray:
    resolved = resolve_rgb_image_path(
        path,
        data_root,
        dataset=dataset,
        data_roots_by_dataset=data_roots_by_dataset,
    )
    if resolved:
        with Image.open(resolved) as im:
            return np.asarray(im.convert("RGB").resize((size, size)))
    return np.full((size, size, 3), 127, dtype=np.uint8)


def load_npz_maps_dir(maps_dir: str) -> Dict[Tuple[str, int, int], Dict[str, Any]]:
    out: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    for f in sorted(glob.glob(os.path.join(maps_dir, "*.npz"))):
        base = os.path.basename(f)[:-4]
        parts = base.split("__")
        if len(parts) != 3:
            continue
        cls, lab, k = parts[0], int(parts[1]), int(parts[2])
        with np.load(f) as z:
            out[(cls, lab, k)] = {
                "file": f,
                "amap": z["amap"].astype(np.float32),
                "gt": z["gt"].astype(np.uint8),
                "path": str(z["path"]),
                "score": float(z["score"]),
                "label": int(z["label"]),
                "cls": str(z["cls"]),
                "dataset": str(z["dataset"]) if "dataset" in z else "",
            }
    return out


def _resolve_scale(
    model_name: str,
    cls: str,
    runs_maps: Dict[str, Dict[Tuple[str, int, int], Dict[str, Any]]],
    category_quantiles_by_model: Optional[Dict[str, Dict[str, Any]]],
    scale_mode: str = "p1_p99",
) -> Tuple[float, float, bool]:
    """Resolve (lo, hi, is_full_category_scale) using true full-category quantiles when available."""
    q_dict = (category_quantiles_by_model or {}).get(model_name, {}).get(cls)
    if q_dict:
        if scale_mode == "p1_p99" and "p01" in q_dict and "p99" in q_dict:
            lo, hi = float(q_dict["p01"]), float(q_dict["p99"])
        else:
            lo, hi = float(q_dict["min"]), float(q_dict["max"])
        return lo, max(hi, lo + 1e-6), True
    # Fallback strictly labeled as sampled-only!
    vals = [v["amap"] for (c, _, _), v in runs_maps[model_name].items() if c == cls]
    lo = min(float(v.min()) for v in vals)
    hi = max(float(v.max()) for v in vals)
    return lo, max(hi, lo + 1e-6), False


def render_publication_heatmaps(
    runs_maps: Dict[str, Dict[Tuple[str, int, int], Dict[str, Any]]],
    category_quantiles_by_model: Optional[Dict[str, Dict[str, Any]]],
    out_dir: str,
    *,
    data_root: Optional[str] = None,
    data_roots_by_dataset: Optional[Dict[str, str]] = None,
    target: str = "mvtec",
    dpi: int = 220,
    save_pdf: bool = False,
    scale_mode: str = "p1_p99",
    max_anom: int = 3,
    max_norm: int = 1,
) -> List[str]:
    """Render 200+ DPI per-category grids & overview figure with colorbars and true full-category scales."""
    os.makedirs(out_dir, exist_ok=True)
    names = [n for n, m in runs_maps.items() if m]
    if not names:
        return []
    classes = sorted({c for m in runs_maps.values() for (c, _, _) in m})
    saved: List[str] = []

    for cls in classes:
        keys = sorted({(l, k) for m in runs_maps.values() for (c, l, k) in m if c == cls}, key=lambda t: (-t[0], t[1]))
        rows = [t for t in keys if t[0] == 1][:max_anom] + [t for t in keys if t[0] == 0][:max_norm]
        if not rows:
            continue
        ncol = 2 + len(names)
        fig, axes = plt.subplots(len(rows), ncol, figsize=(3.0 * ncol + 0.6, 2.9 * len(rows)), squeeze=False)
        all_full = True
        last_im = None
        for r, (lab, k) in enumerate(rows):
            ref = next(runs_maps[n][(cls, lab, k)] for n in names if (cls, lab, k) in runs_maps[n])
            sz = ref["amap"].shape[0]
            ds_hint = ref.get("dataset") or target
            img = _load_rgb_image(
                ref["path"], data_root, sz, dataset=ds_hint, data_roots_by_dataset=data_roots_by_dataset
            )
            axes[r][0].imshow(img)
            axes[r][0].set_ylabel("Defective" if lab else "Normal", fontsize=9, fontweight="bold")
            if r == 0:
                axes[r][0].set_title("Original", fontsize=10)
            axes[r][1].imshow(img)
            if ref["gt"].max() > 0:
                axes[r][1].contour(ref["gt"], levels=[0.5], colors="lime", linewidths=1.3)
            if r == 0:
                axes[r][1].set_title("Ground Truth", fontsize=10)

            for j, n in enumerate(names):
                ax = axes[r][2 + j]
                ax.imshow(img)
                rec = runs_maps[n].get((cls, lab, k))
                if rec is not None:
                    lo, hi, is_full = _resolve_scale(n, cls, runs_maps, category_quantiles_by_model, scale_mode)
                    all_full = all_full and is_full
                    norm_map = np.clip((rec["amap"] - lo) / (hi - lo), 0.0, 1.0)
                    last_im = ax.imshow(norm_map, cmap="jet", alpha=0.5, vmin=0.0, vmax=1.0)
                    title_txt = f"{n}\nscore={rec['score']:.3f}" if r == 0 else f"score={rec['score']:.3f}"
                    ax.set_title(title_txt, fontsize=8.5)
        for ax in axes.ravel():
            ax.set_xticks([])
            ax.set_yticks([])
        if last_im is not None:
            cbar = fig.colorbar(last_im, ax=axes.ravel().tolist(), shrink=0.75, pad=0.02)
            cbar.set_label(f"Normalized Anomaly Score ({scale_mode})", fontsize=8.5)
        scale_badge = "Full-Category Quantile Scale" if all_full else "SAMPLED-ONLY SCALE"
        fig.suptitle(f"{target.upper()} / {cls} — {scale_badge}", fontsize=11, fontweight="bold")
        safe_cls = cls.replace(" ", "_").replace("/", "_")
        saved.extend(_save_fig(fig, os.path.join(out_dir, f"heatmap_{safe_cls}.png"), dpi=dpi, save_pdf=save_pdf))

    # Overview panel (first defective sample per category for final model)
    best = names[-1]
    items = [
        (c, min(k for (cc, l, k) in runs_maps[best] if cc == c and l == 1))
        for c in classes
        if any(cc == c and l == 1 for (cc, l, _) in runs_maps[best])
    ]
    if items:
        ncol = min(5, len(items))
        nrow = math.ceil(len(items) / ncol)
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 3.1 * nrow), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        last_im = None
        for ax, (c, k) in zip(axes.ravel(), items):
            rec = runs_maps[best][(c, 1, k)]
            ds_hint = rec.get("dataset") or target
            img = _load_rgb_image(
                rec["path"], data_root, rec["amap"].shape[0], dataset=ds_hint, data_roots_by_dataset=data_roots_by_dataset
            )
            lo, hi, _ = _resolve_scale(best, c, runs_maps, category_quantiles_by_model, scale_mode)
            norm_map = np.clip((rec["amap"] - lo) / (hi - lo), 0.0, 1.0)
            ax.imshow(img)
            last_im = ax.imshow(norm_map, cmap="jet", alpha=0.5, vmin=0.0, vmax=1.0)
            if rec["gt"].max() > 0:
                ax.contour(rec["gt"], levels=[0.5], colors="lime", linewidths=1.1)
            ax.set_title(f"{c} (s={rec['score']:.2f})", fontsize=9)
        if last_im is not None:
            fig.colorbar(last_im, ax=axes.ravel().tolist(), shrink=0.7, pad=0.02, label="Normalized Score")
        fig.suptitle(f"{best} on {target.upper()} — Overview (Green = GT Contour)", fontsize=12, fontweight="bold")
        saved.extend(_save_fig(fig, os.path.join(out_dir, f"overview_{best.replace(' ', '_')}.png"), dpi=dpi, save_pdf=save_pdf))
    return saved


def render_hardest_panels(
    hardest_ranking: Dict[str, Any],
    runs_maps: Dict[str, Dict[Tuple[str, int, int], Dict[str, Any]]],
    category_quantiles_by_model: Optional[Dict[str, Dict[str, Any]]],
    out_dir: str,
    *,
    data_root: Optional[str] = None,
    data_roots_by_dataset: Optional[Dict[str, str]] = None,
    target: str = "mvtec",
    dpi: int = 220,
    save_pdf: bool = False,
) -> List[str]:
    """Render 200+ DPI hardest-normal & hardest-defective panels grounded in 100% full-dataset scores."""
    os.makedirs(out_dir, exist_ok=True)
    names = [n for n, m in runs_maps.items() if m]
    saved: List[str] = []

    def _draw_list(records: List[Dict[str, Any]], title: str, fname: str) -> None:
        if not records:
            return
        ncol = 2 + len(names)
        fig, axes = plt.subplots(len(records), ncol, figsize=(3.0 * ncol + 0.5, 2.9 * len(records)), squeeze=False)
        last_im = None
        any_missing_map = False
        for r, rec in enumerate(records):
            cls = str(rec["cls"])
            lab = int(rec["label"])
            k = int(rec.get("cls_label_idx", 0))
            sz = 518
            first_map = next((runs_maps[n][(cls, lab, k)] for n in names if (cls, lab, k) in runs_maps[n]), None)
            if first_map is not None:
                sz = first_map["amap"].shape[0]
            img = _load_rgb_image(
                str(rec.get("img_path", "")),
                data_root,
                sz,
                dataset=target,
                data_roots_by_dataset=data_roots_by_dataset,
            )
            axes[r][0].imshow(img)
            z_txt = f"\nz={rec['z_score']:+.2f}" if "z_score" in rec else ""
            axes[r][0].set_ylabel(f"{cls}\n{'Defective' if lab else 'Normal'}{z_txt}", fontsize=8.5, fontweight="bold")
            if r == 0:
                axes[r][0].set_title("Original", fontsize=9.5)
            axes[r][1].imshow(img)
            if first_map is not None and first_map["gt"].max() > 0:
                axes[r][1].contour(first_map["gt"], levels=[0.5], colors="lime", linewidths=1.2)
            if r == 0:
                axes[r][1].set_title("Ground Truth", fontsize=9.5)

            for j, n in enumerate(names):
                ax = axes[r][2 + j]
                ax.imshow(img)
                mrec = runs_maps[n].get((cls, lab, k))
                if mrec is not None:
                    lo, hi, _ = _resolve_scale(n, cls, runs_maps, category_quantiles_by_model)
                    norm_map = np.clip((mrec["amap"] - lo) / (hi - lo), 0.0, 1.0)
                    last_im = ax.imshow(norm_map, cmap="jet", alpha=0.5, vmin=0.0, vmax=1.0)
                    ax.set_title(f"{n}\ns={mrec['score']:.3f}" if r == 0 else f"s={mrec['score']:.3f}", fontsize=8.5)
                else:
                    any_missing_map = True
                    ax.text(0.5, 0.5, "Map not dumped\n(sampled stride)\nscore={:.3f}".format(float(rec["score"])),
                            ha="center", va="center", transform=ax.transAxes, fontsize=8,
                            bbox=dict(facecolor="white", alpha=0.8))
                    if r == 0:
                        ax.set_title(n, fontsize=8.5)

        for ax in axes.ravel():
            ax.set_xticks([])
            ax.set_yticks([])
        if last_im is not None:
            fig.colorbar(last_im, ax=axes.ravel().tolist(), shrink=0.75, pad=0.02, label="Normalized Score")
        badge = "FULL-DATASET RANKED" + (" (pixel maps sampled-only)" if any_missing_map else "")
        fig.suptitle(f"{title} [{badge}]", fontsize=10.5, fontweight="bold")
        saved.extend(_save_fig(fig, os.path.join(out_dir, fname), dpi=dpi, save_pdf=save_pdf))

    _draw_list(
        hardest_ranking.get("global_hardest_normal", []),
        f"{target.upper()}: Hardest Normal (False Alarms) [{hardest_ranking.get('global_score_mode')}]",
        "hardest_normal_overall.png",
    )
    _draw_list(
        hardest_ranking.get("global_hardest_defective", []),
        f"{target.upper()}: Hardest Defective (Missed Defects) [{hardest_ranking.get('global_score_mode')}]",
        "hardest_defective_overall.png",
    )
    return saved
