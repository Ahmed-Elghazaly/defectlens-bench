"""Regenerate the approved final vector charts for the first-term thesis directly from benchmark files.

Outputs (thesis/figures/, git-ignored PDFs):
  fewshot_curve.pdf             six-dataset industrial core image and pixel AUROC vs. verified references k
  transductive.pdf              per-dataset zero-shot vs. transductive (m = 8) and SubspaceAD batch I-AUROC
  fig_4_10_ablation_seeds.pdf   (a) image detection and pixel localisation ablations; (b) three-seed spread

All benchmark series are read from benchmark/summary.csv via benchmark/make_results.py (no hardcoded local paths).
Usage (repo root):
  PYTHONPATH=src python thesis/data/make_final_charts.py [--out thesis/figures]
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmark")]
import make_results as mr  # noqa: E402

BLUE = "#1F4E79"
ORANGE = "#C55A11"
THESIS_GREEN = "#2E7D32"
TEAL = "#1D6E8A"
GRAY = "#5A6576"
RED = "#B71C1C"


def _set_thesis_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "axes.spines.top": True,
        "axes.spines.right": True,
    })


def build_fewshot(sm: dict, out_path: Path) -> None:
    _set_thesis_style()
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
        ("SubspaceAD", "SubspaceAD", "subspacead", [mr.same("R-standard-draws-ownkey")], THESIS_GREEN, "D", ":"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), dpi=300)
    for ax, metric, title, ylim in [
        (axes[0], "I-AUROC", "Image AUROC (6 Core Industrial Sets)", (88.5, 97.6)),
        (axes[1], "P-AUROC", "Pixel AUROC (6 Core Industrial Sets)", (94.5, 99.2)),
    ]:
        for lbl, col, src, ch, c, m, ls in specs:
            if metric == "P-AUROC" and col == "V1 + add-on":
                continue
            xs, ys, sds = get_series(metric, col, src, ch)
            ax.errorbar(xs, ys, yerr=sds, label=lbl, color=c, marker=m, linestyle=ls,
                        linewidth=1.8, markersize=5.0, capsize=2.5)
            for xi, yi in zip(xs, ys):
                if metric == "I-AUROC" and col == "V1 + add-on" and xi in (1, 2, 4):
                    ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points",
                                xytext=(0, 8 if xi != 1 else 10), ha="center", fontsize=7.5, fontweight="bold", color=c)
                elif metric == "I-AUROC" and col == "V1" and xi == 0:
                    ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points",
                                xytext=(6, 7), ha="left", fontsize=7.5, fontweight="bold", color=c)
                elif metric == "P-AUROC" and col == "SubspaceAD" and xi in (1, 4):
                    ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points",
                                xytext=(0, 7), ha="center", fontsize=7.5, fontweight="bold", color=c)
                elif metric == "P-AUROC" and col == "V1" and xi in (0, 1, 4):
                    ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points",
                                xytext=(0, -13), ha="center", fontsize=7.5, fontweight="bold", color=c)
        ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
        ax.set_xlabel("Verified reference images ($k$)", fontsize=9)
        ax.set_ylabel("AUROC (%)", fontsize=9)
        ax.set_xticks([0, 1, 2, 4])
        ax.set_xlim(-0.35, 4.45)
        ax.set_ylim(*ylim)
        ax.tick_params(labelsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.35)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.13, 1, 1])
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def build_transductive(sm: dict, out_path: Path) -> None:
    _set_thesis_style()
    ds_list = [
        ("mvtec", r"MVTec AD$^\star$"), ("visa", r"VisA$^\star$"), ("mpdd", r"MPDD$^\circ$"), ("btad", r"BTAD$^\circ$"),
        ("dtd_synthetic", "DTD-Synth."), ("ksdd2", "KSDD2"), ("ksdd", "KSDD§"), ("dagm", "DAGM§"),
        ("headct", "HeadCT"), ("brainmri", "BrainMRI"), ("br35h", "Br35H"), ("liver_ct", "Liver CT§"),
    ]

    def gval(src: str, var: str, ds: str) -> float:
        pk = mr.pick(sm, src, [mr.same(var)], ds, 0, None)
        return statistics.mean(m["I-AUROC"] for m in pk[1].values()) if pk else math.nan

    td_map = {col: (src, ch) for col, src, ch in mr.TRANSDUCTIVE}
    src_td, ch_td = td_map["V1 + add-on (8 test images)"]
    src_sub, ch_sub = td_map["SubspaceAD (batch)"]

    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=300)
    ys = np.arange(len(ds_list))[::-1]
    for i, (ds, _) in enumerate(ds_list):
        y = ys[i]
        v0 = gval("enhancements", "V1-k0", ds)
        vt = statistics.mean(m["I-AUROC"] for m in mr.pick(sm, src_td, ch_td, ds, 0, None)[1].values())
        vs = statistics.mean(m["I-AUROC"] for m in mr.pick(sm, src_sub, ch_sub, ds, 0, None)[1].values())
        ax.plot([v0, vt], [y, y], color=THESIS_GREEN if vt >= v0 else RED, linewidth=1.7, zorder=2)
        ax.scatter([v0], [y], facecolors="white", edgecolors=BLUE, s=45, linewidths=2.0,
                   label="AnomalyVFM-Ref (k = 0, no ref.)" if i == 0 else None, zorder=4)
        ax.scatter([vt], [y], color=ORANGE, s=48,
                   label="AnomalyVFM-Ref + add-on (m = 8)" if i == 0 else None, zorder=5)
        ax.scatter([vs], [y], color=GRAY, marker="s", s=36,
                   label="SubspaceAD (full test batch)" if i == 0 else None, zorder=3)
    ax.axhline(3.5, color="#888888", linestyle=":", linewidth=1.0)
    ax.set_xlim(55, 102)
    ax.set_yticks(ys)
    ax.set_yticklabels([x[1] for x in ds_list], fontsize=8.5)
    ax.set_xlabel("Image AUROC (%)", fontsize=9)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def build_fig_4_10(out_path: Path) -> None:
    """Fig. 4.10: (a) image detection and pixel localisation (metric-only legend, per-group k); (b) three-seed spread."""
    _set_thesis_style()
    with open(ROOT / "benchmark" / "ABLATION.csv", newline="", encoding="utf-8") as fh:
        abl_rows = {(r["group"], r["row"]): r for r in csv.DictReader(fh)}
    with open(ROOT / "benchmark" / "ABLATION_MAPS.csv", newline="", encoding="utf-8") as fh:
        map_rows = {(r["run"], r["metric"]): r for r in csv.DictReader(fh)}
    with open(ROOT / "benchmark" / "SEEDS.csv", newline="", encoding="utf-8") as fh:
        seed_rows = list(csv.DictReader(fh))

    def s_core(regime: str, k: str, model: str, col: str) -> float:
        for r in seed_rows:
            if r["regime"] == regime and r["k"] == k and r["model"] == model and r["metric"] == "I-AUROC" and r["dataset"] == "core":
                return float(r[col])
        raise KeyError((regime, k, model, col))

    iauroc = [
        float(map_rows[("vfm", "I-AUROC")]["k0"]),
        float(abl_rows[("model", "original AnomalyVFM + add-on")]["core_k1"]),
        float(abl_rows[("compare block", "no median / MAD normalisation")]["core_k1"]),
        float(abl_rows[("model", "without the add-on")]["core_k1"]),
        float(abl_rows[("model", "full model")]["core_k1"]),
    ]
    aupro = [
        float(map_rows[("vfm", "AUPRO@30")]["k0"]),
        float(map_rows[("vfm", "AUPRO@30")]["k0"]),
        float(map_rows[("nomad", "AUPRO@30")]["k1"]),
        float(map_rows[("ref", "AUPRO@30")]["k1"]),
        float(map_rows[("ref", "AUPRO@30")]["k1"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(6.45, 3.18), dpi=300)
    ax = axes[0]
    cats = [
        "Released\nVFM\n(k=0)",
        "Orig. VFM\n+ add-on\n(k=1)*",
        "Ref\n(no MAD,\nk=1)",
        "Ref\n(no add-on,\nk=1)",
        "Ref +\nadd-on\n(k=1)",
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, iauroc, w, color=BLUE, label="Image AUROC")
    b2 = ax.bar(x + w / 2, aupro, w, color=ORANGE, label="Pixel AUPRO@30")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.28, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=6.5, linespacing=1.08)
    ax.set_ylim(84.0, 97.4)
    ax.set_ylabel("Core 6 Industrial Mean (%)", fontsize=8.4)
    ax.set_title("(a) Image detection and pixel localisation", fontsize=8.8, fontweight="bold", pad=6)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.tick_params(axis="y", labelsize=7.8)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=6.8)

    ax2 = axes[1]
    regimes = ["k=0", "k=1", "k=2", "k=4", "Transd."]
    keys = [
        ("zero-shot", "0", "AnomalyVFM-Ref"),
        ("few-shot", "1", "AnomalyVFM-Ref + add-on"),
        ("few-shot", "2", "AnomalyVFM-Ref + add-on"),
        ("few-shot", "4", "AnomalyVFM-Ref + add-on"),
        ("transductive", "8", "AnomalyVFM-Ref + add-on"),
    ]
    s12 = [s_core(*k, "s12") for k in keys]
    s13 = [s_core(*k, "s13") for k in keys]
    s14 = [s_core(*k, "s14") for k in keys]
    rivals = [94.26, 93.19, 93.96, 94.77, 90.31]
    rx = np.arange(len(regimes))
    ax2.scatter(rx, s12, color=ORANGE, s=40, marker="o", label="Seed 12 (table)", zorder=5)
    ax2.scatter(rx, s13, color=BLUE, s=34, marker="^", label="Seed 13", zorder=4)
    ax2.scatter(rx, s14, color=TEAL, s=34, marker="v", label="Seed 14", zorder=4)
    ax2.plot(rx, rivals, color=GRAY, linestyle="--", marker="D", linewidth=1.2, markersize=4.0, label="Best rival", zorder=3)
    for i in range(len(rx)):
        ax2.plot([rx[i], rx[i]], [min(s12[i], s13[i], s14[i]), max(s12[i], s13[i], s14[i])],
                 color="#999999", linewidth=1.4, zorder=2)
    ax2.set_xticks(rx)
    ax2.set_xticklabels(regimes, fontsize=7.8)
    ax2.set_ylim(89.5, 97.6)
    ax2.set_ylabel("Core 6 I-AUROC (%)", fontsize=8.4)
    ax2.set_title("(b) Three seeds: stable at k ≥ 1, not k = 0", fontsize=8.8, fontweight="bold", pad=6)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.tick_params(axis="y", labelsize=7.8)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CCCCCC", ncol=2, fontsize=6.6)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "thesis" / "figures", help="Output directory for PDF figures")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    sm = mr.seed_means(mr.load_rows())
    build_fewshot(sm, args.out / "fewshot_curve.pdf")
    build_transductive(sm, args.out / "transductive.pdf")
    build_fig_4_10(args.out / "fig_4_10_ablation_seeds.pdf")
    print(f"Generated 3 approved vector charts -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
