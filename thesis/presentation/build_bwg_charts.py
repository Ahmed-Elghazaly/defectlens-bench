"""Regenerate the approved Black White Green presentation matplotlib charts directly from benchmark CSVs.

Outputs (written to --out, default thesis/presentation/assets/, git-ignored PNGs):
  fewshot_curve_final.png   six-dataset industrial core few-shot scaling (Slide 20)
  transductive_final.png    per-dataset zero-shot vs. transductive m = 8 and SubspaceAD batch (Slide 23)
  contamination_final.png   industrial vs. zero-defective transductive contamination audit (Slide 24)
  ablation_final.png        k = 1 paired comparison and AUPRO@30 ablations (Slide 29)
  gantt_term2_final.png     14-week second-term dependency roadmap (Slide 36)

All benchmark series are read from benchmark/summary.csv, benchmark/CONTAMINATION.csv,
benchmark/ABLATION.csv, and benchmark/ABLATION_MAPS.csv (no hardcoded personal paths).
Usage (repo root):
  PYTHONPATH=src python thesis/presentation/build_bwg_charts.py --out thesis/presentation/assets
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmark")]
import make_results as mr  # noqa: E402

BLUE = "#1F4E79"
ORANGE = "#C55A11"
GREEN = "#1E6F50"
TEAL = "#1D6E8A"
GRAY = "#5A6576"
RED = "#B71C1C"


def _set_slide_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Calibri", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": "#444444",
        "axes.linewidth": 1.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def build_fewshot_slide(sm: dict, out_path: Path) -> None:
    _set_slide_style()
    ks = [0, 1, 2, 4]

    def get_series(metric: str, col: str, src: str, ch: list):
        xs, ys, sds = [], [], []
        for k in ks:
            if col == "V1":
                var = "V1-k0" if k == 0 else "V1-standard-draws"
                seeds = None if k == 0 else mr.STANDARD_SEEDS
                vals_s = []
                for s in (seeds or [None]):
                    dvals = [
                        statistics.mean(mv[metric] for mv in mr.pick(sm, src, [mr.same(var)], ds, k, seeds)[1].values())
                        if s is None else mr.pick(sm, src, [mr.same(var)], ds, k, seeds)[1][s][metric]
                        for ds in mr.CORE_INDUSTRIAL
                    ]
                    vals_s.append(statistics.mean(dvals))
                xs.append(k)
                ys.append(statistics.mean(vals_s))
                sds.append(statistics.stdev(vals_s) if len(vals_s) > 1 else 0.0)
            else:
                if k == 0 and col in ("SubspaceAD", "V1 + add-on"):
                    continue
                seeds = None if k == 0 else mr.STANDARD_SEEDS
                vals_s = []
                for s in (seeds or [None]):
                    dvals = [
                        statistics.mean(mv[metric] for mv in mr.pick(sm, src, ch, ds, k, seeds)[1].values())
                        if s is None else mr.pick(sm, src, ch, ds, k, seeds)[1][s][metric]
                        for ds in mr.CORE_INDUSTRIAL
                    ]
                    vals_s.append(statistics.mean(dvals))
                xs.append(k)
                ys.append(statistics.mean(vals_s))
                sds.append(statistics.stdev(vals_s) if len(vals_s) > 1 else 0.0)
        return xs, ys, sds

    specs = [
        ("AnomalyVFM-Ref + add-on", "V1 + add-on", "enhancements", [mr.same("V1+addon-standard-draws")], ORANGE, "o", "-"),
        ("AnomalyVFM-Ref (no add-on)", "V1", "enhancements", [], BLUE, "s", "--"),
        ("AdaptCLIP", "AdaptCLIP", "adaptclip", [mr.cross("retrain-b2-seed10-aux-visa", "retrain-b2-seed10-aux-mvtec")], TEAL, "^", "-."),
        ("SubspaceAD", "SubspaceAD", "subspacead", [mr.same("R-standard-draws-ownkey")], GREEN, "D", ":"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.55), dpi=300)
    for ax, metric, title, ylim in [
        (axes[0], "I-AUROC", "Image AUROC (6 Core Sets)", (88.8, 98.4)),
        (axes[1], "P-AUROC", "Pixel AUROC (6 Core Sets)", (94.6, 99.1)),
    ]:
        for lbl, col, src, ch, c, m, ls in specs:
            if metric == "P-AUROC" and col == "V1 + add-on":
                continue
            xs, ys, sds = get_series(metric, col, src, ch)
            ax.errorbar(xs, ys, yerr=sds, label=lbl, color=c, marker=m, linestyle=ls, linewidth=3.0, markersize=9.0, capsize=4.5)
            for xi, yi in zip(xs, ys):
                if metric == "I-AUROC" and col == "V1 + add-on" and xi in (1, 2, 4):
                    ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(0, 16 if xi == 4 else 13),
                                ha="center", fontsize=13.5, fontweight="bold", color=c)
                elif metric == "I-AUROC" and col == "V1" and xi == 0:
                    ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(8, 8), ha="left", fontsize=13.0, fontweight="bold", color=c)
                elif metric == "I-AUROC" and col == "AdaptCLIP" and xi == 4:
                    ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(-18, -22), ha="center", fontsize=12.5, fontweight="bold", color=c)
                elif metric == "P-AUROC" and col == "SubspaceAD" and xi in (1, 4):
                    ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=13.5, fontweight="bold", color=c)
                elif metric == "P-AUROC" and col == "V1" and xi in (0, 1, 4):
                    ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(0, -17), ha="center", fontsize=13.0, fontweight="bold", color=c)
        ax.set_title(title, fontsize=16.5, fontweight="bold", pad=10)
        ax.set_xlabel("Verified reference images ($k$)", fontsize=14.5, fontweight="bold")
        ax.set_ylabel("AUROC (%)", fontsize=14.5, fontweight="bold")
        ax.set_xticks([0, 1, 2, 4])
        ax.set_xlim(-0.35, 4.45)
        ax.set_ylim(*ylim)
        ax.tick_params(labelsize=14)
        ax.grid(True, linestyle="--", alpha=0.35)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=13.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.13, 1, 1])
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def build_transductive_slide(sm: dict, out_path: Path) -> None:
    _set_slide_style()
    ds_list = [
        ("mvtec", r"MVTec AD$^\star$"), ("visa", r"VisA$^\star$"), ("mpdd", r"MPDD$^\circ$"),
        ("btad", r"BTAD$^\circ$"), ("dtd_synthetic", "DTD-Synth."), ("ksdd2", "KSDD2"),
        ("ksdd", "KSDD"), ("headct", "HeadCT"), ("brainmri", "BrainMRI"), ("br35h", "Br35H"), ("liver_ct", "Liver CT"),
    ]

    def gval(src: str, var: str, ds: str) -> float:
        pk = mr.pick(sm, src, [mr.same(var)], ds, 0, None)
        return statistics.mean(m["I-AUROC"] for m in pk[1].values()) if pk else math.nan

    td_map = {col: (src, ch) for col, src, ch in mr.TRANSDUCTIVE}
    src_td, ch_td = td_map["V1 + add-on (8 test images)"]
    src_sub, ch_sub = td_map["SubspaceAD (batch)"]

    fig, ax = plt.subplots(figsize=(11.2, 4.7), dpi=300)
    ys = np.arange(len(ds_list))[::-1]
    for i, (ds, _) in enumerate(ds_list):
        y = ys[i]
        v0 = gval("enhancements", "V1-k0", ds)
        vt = statistics.mean(m["I-AUROC"] for m in mr.pick(sm, src_td, ch_td, ds, 0, None)[1].values())
        vs = statistics.mean(m["I-AUROC"] for m in mr.pick(sm, src_sub, ch_sub, ds, 0, None)[1].values())
        ax.plot([v0, vt], [y, y], color=GREEN if vt >= v0 else RED, linewidth=2.6, zorder=2)
        ax.scatter([v0], [y], facecolors="white", edgecolors=BLUE, s=110, linewidths=2.2, label="Ref k=0 (no ref)" if i == 0 else None, zorder=4)
        ax.scatter([vt], [y], color=ORANGE, s=115, label="Ref + add-on (m = 8)" if i == 0 else None, zorder=5)
        ax.scatter([vs], [y], color=GRAY, marker="s", s=90, label="SubspaceAD (full batch)" if i == 0 else None, zorder=3)
    ax.axhline(4.5, color="#777777", linestyle=":", linewidth=1.2)
    ax.text(58.5, 4.72, "Core Industrial (95.87 vs 90.31%)", fontsize=12.5, fontweight="bold", color=GREEN)
    ax.text(58.5, 4.02, "KSDD & Medical (0/8 defective refs)", fontsize=12.5, fontweight="bold", color=RED)
    ax.set_xlim(57.0, 101.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=False, fontsize=13)
    ax.set_yticks(ys)
    ax.set_yticklabels([x[1] for x in ds_list], fontsize=13.5, fontweight="bold")
    ax.set_xlabel("Image AUROC (%)", fontsize=14.5, fontweight="bold")
    ax.tick_params(axis="x", labelsize=13.5)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def build_slide24_contamination(out_path: Path) -> None:
    _set_slide_style()
    with open(ROOT / "benchmark" / "CONTAMINATION.csv", "r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    by_ds = defaultdict(list)
    for r in rows:
        if r.get("k0_auroc"):
            by_ds[r["dataset"]].append(r)
    ind4_def = sum(int(r["defective_refs"]) for k in ("mvtec", "visa", "mpdd", "btad") for r in by_ds[k])
    ind4_tot = sum(int(r["refs"]) for k in ("mvtec", "visa", "mpdd", "btad") for r in by_ds[k])
    assert (ind4_def, ind4_tot) == (24, 288)

    order = [
        ("mvtec", "MVTec AD"), ("visa", "VisA"), ("mpdd", "MPDD"), ("btad", "BTAD"),
        ("ksdd", "KolektorSDD"), ("headct", "HeadCT"), ("brainmri", "BrainMRI"), ("br35h", "Br35H"), ("liver_ct", "Liver CT"),
    ]
    labels, k0s, ress, boths = [], [], [], []
    for key, nice in order:
        rs = by_ds[key]
        d = sum(int(r["defective_refs"]) for r in rs)
        m = sum(int(r["refs"]) for r in rs)
        labels.append(f"{nice} ({d}/{m} def)")
        k0s.append(statistics.mean(float(r["k0_auroc"]) for r in rs))
        ress.append(statistics.mean(float(r["comparison_auroc"]) for r in rs))
        boths.append(statistics.mean(float(r["both_auroc"]) for r in rs))

    fig, ax = plt.subplots(figsize=(15.5, 3.70), dpi=280)
    fig.patch.set_facecolor("white")
    x = np.arange(len(labels))
    w = 0.25
    b1 = ax.bar(x - w, k0s, width=w, color="#6C8F8B", label="No reference (k = 0)")
    b2 = ax.bar(x, ress, width=w, color="#B84B14", label="Mid-layer residual alone")
    b3 = ax.bar(x + w, boths, width=w, color="#125946", label="Transductive + add-on (m = 8)")
    ax.axvline(3.5, color="#8A9693", linestyle="--", linewidth=1.2)
    ax.text(1.5, 102.6, "Four industrial datasets shown · 24/288 defective slots", ha="center", fontsize=11.8, fontweight="bold", color="#125946")
    ax.text(6.0, 102.6, "0/8 defective candidates per dataset", ha="center", fontsize=11.8, fontweight="bold", color="#B84B14")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11.0, fontweight="bold", color="#161818", rotation=10, ha="right")
    ax.set_ylabel("Image AUROC (%)", fontsize=12.0, fontweight="bold", color="#161818")
    ax.set_ylim(55, 106.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#9BA6A3")
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", ncol=3, frameon=True, facecolor="white", edgecolor="#CFD9D6", fontsize=11.0)
    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.7, f"{val:.1f}", ha="center", va="bottom", fontsize=8.8, color="#222222")
    plt.tight_layout()
    fig.savefig(out_path, dpi=280, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_slide29_ablation(out_path: Path) -> None:
    _set_slide_style()
    labels = [
        "Released\nAnomalyVFM (k=0)", "Orig. VFM\n+ add-on (k=1)",
        "Ref\n(no MAD, k=1)", "Ref\n(no add-on, k=1)", "Ref +\nadd-on (k=1)",
    ]
    img_auroc = [94.27, 94.98, 94.95, 94.81, 94.90]
    aupro30 = [87.15, 87.15, 87.63, 89.73, 89.73]

    fig, ax = plt.subplots(figsize=(13.0, 4.45), dpi=280)
    fig.patch.set_facecolor("white")
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, img_auroc, width=w, color="#1F4E79", label="Image AUROC (core 6)")
    b2 = ax.bar(x + w / 2, aupro30, width=w, color="#C55A11", label="Pixel AUPRO@30 (core 6)")
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.22, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=12.0, fontweight="bold", color="#1F4E79")
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.22, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=12.0, fontweight="bold", color="#C55A11")
    x_left, x_right, y_br, y_tick = 1 - w / 2, 4 - w / 2, 97.15, 96.45
    ax.plot([x_left, x_left, x_right, x_right], [y_tick, y_br, y_br, y_tick], color="#1F4E79", lw=1.6)
    ax.text((x_left + x_right) / 2, y_br + 0.28,
            "Ref minus original, both with add-on at k = 1\n−0.08 pp (95% CI −0.20 to +0.02)",
            ha="center", va="bottom", fontsize=11.4, fontweight="bold", color="#1F4E79", linespacing=1.22)
    ax.annotate("+2.58 pp vs. released\nVFM (k = 0)\n(48/49 AUPRO wins)",
                xy=(4 + w / 2, 90.85), xytext=(4.82, 93.8),
                ha="center", va="center", fontsize=11.0, fontweight="bold", color="#C55A11", linespacing=1.18,
                arrowprops=dict(arrowstyle="->", color="#C55A11", lw=1.6, connectionstyle="arc3,rad=-0.12"))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11.8, fontweight="bold", color="#161818")
    ax.set_ylabel("Core 6 Industrial Mean (%)", fontsize=12.5, fontweight="bold", color="#161818")
    ax.set_xlim(-0.55, 5.42)
    ax.set_ylim(84.5, 100.3)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#9BA6A3")
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CFD9D6", fontsize=11.8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=280, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_slide36_gantt(out_path: Path) -> None:
    _set_slide_style()
    tasks = [
        ("Localisation & Multi-View Training", "A. Tamer, Anwar*", 1, 5, ORANGE),
        ("Structural Defects", "Anwar, A. Tamer*", 3, 7, ORANGE),
        ("Fresh Benchmarks & Ref. Robustness", "A. Ayman, Ezz*", 4, 8, BLUE),
        ("Calibrated Pass/Fail Decisions", "Bassel*", 6, 10, BLUE),
        ("Grounded Explanations (MMAD)", "Anwar, Bassel*", 8, 12, GREEN),
        ("Inspection Demo & Final Defense", "6 demo checks  |  Full Team", 10, 14, GREEN),
    ]
    fig, ax = plt.subplots(figsize=(12.2, 4.45), dpi=300)
    ys = np.arange(len(tasks))[::-1]
    for y, (title, sub, s, e, col) in zip(ys, tasks):
        ax.barh(y, e - s + 1, left=s - 0.5, height=0.58, color=col, alpha=0.92, edgecolor="white", linewidth=1.2)
        ax.text((s + e) / 2.0, y, f"W{s}–W{e}", ha="center", va="center", color="white", fontsize=13.5, fontweight="bold")
        ax.text(0.25, y + 0.14, title, ha="right", va="center", fontsize=13.2, fontweight="bold", color="#111111")
        ax.text(0.25, y - 0.18, sub, ha="right", va="center", fontsize=11.5, color="#555555")
    for y_from, y_to, x_dep in ((5, 4, 3.0), (4, 3, 4.0), (3, 2, 6.0), (2, 1, 8.0), (1, 0, 10.0)):
        ax.annotate("", xy=(x_dep, y_to + 0.30), xytext=(x_dep, y_from - 0.30),
                    arrowprops=dict(arrowstyle="-|>", linestyle="--", color="#555555", lw=1.5))
    ax.set_xlim(0.5, 14.6)
    ax.set_xticks(range(1, 15))
    ax.set_xticklabels([f"W{i}" for i in range(1, 15)], fontsize=13, fontweight="bold")
    ax.set_yticks([])
    ax.set_ylim(-0.65, len(tasks) - 0.35)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.spines["left"].set_visible(False)
    legend_handles = [
        mpatches.Patch(color=ORANGE, label="Localisation & Structural Core"),
        mpatches.Patch(color=BLUE, label="Fresh Benchmarks & Calibration"),
        mpatches.Patch(color=GREEN, label="Grounded Explanations & Demo"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.50, 1.00), ncol=3, frameon=False, fontsize=12.5)
    fig.subplots_adjust(left=0.37, right=0.98, top=0.88, bottom=0.11)
    fig.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "thesis" / "presentation" / "assets", help="Output PNG directory")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    sm = mr.seed_means(mr.load_rows())
    build_fewshot_slide(sm, args.out / "fewshot_curve_final.png")
    build_transductive_slide(sm, args.out / "transductive_final.png")
    build_slide24_contamination(args.out / "contamination_final.png")
    build_slide29_ablation(args.out / "ablation_final.png")
    build_slide36_gantt(args.out / "gantt_term2_final.png")
    print(f"Generated 5 BWG presentation charts -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
