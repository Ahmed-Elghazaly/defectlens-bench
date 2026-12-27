"""Write the thesis charts (vector PDF) from the repository's result files; no plotted number is typed by hand.

Why: every chart must show exactly the numbers of the thesis tables. Values come from benchmark/make_results.py's
own tables (the same cells as RESULTS.md and thesis/tables) and from benchmark/BOOTSTRAP.csv.
Colours: one fixed hue per method in every chart (validated categorical palette, light mode: blue, orange, aqua,
yellow, violet; all pass the colour-blind checks; values are also printed or tabulated, so low-contrast hues are
never the only cue). Our model with and without its add-on shares one hue (solid vs dashed / hollow).
Outputs (thesis/figures/): fewshot_curve.pdf, zeroshot_groups.pdf, bootstrap_forest.pdf,
transductive.pdf.
Usage (repo root): PYTHONPATH=src uv run --no-project --python 3.12 --with numpy --with scipy --with scikit-learn
  --with matplotlib python thesis/data/make_figures.py
"""

from __future__ import annotations

import csv
import math
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmark"))
import make_results as mr  # noqa: E402

OUT = ROOT / "thesis" / "figures"
# FIG_STYLE=slides: the same charts in a sans-serif face for the presentation deck, written to FIG_OUT
SLIDES = os.environ.get("FIG_STYLE") == "slides"
if SLIDES:
    OUT = Path(os.environ["FIG_OUT"])
MODEL = "AnomalyVFM-Ref"
COLOR = {"AdaptCLIP": "#257de0", "AnomalyVFM": "#f47230", "MRAD": "#00b894", "SubspaceAD": "#f2a600",
         MODEL: "#6a4ce2"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "sans-serif" if SLIDES else "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "DejaVu Serif"],
    "font.sans-serif": ["Inter", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "pdf.fonttype": 42,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    **({"font.size": 11.5, "axes.titlesize": 12, "axes.labelsize": 11.5, "xtick.labelsize": 11,
        "ytick.labelsize": 11, "legend.fontsize": 11} if SLIDES else {}),  # slides: read from a distance
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
})


def cells(sm: dict, methods: list, metric: str, shots: int, seeds, dss) -> dict[str, dict[str, str]]:
    """{row name: {column: cell text}} of one benchmark table (row names as RESULTS.md prints them)."""
    regime = "few-shot" if seeds else "zero-shot"
    lines = mr.table(sm, methods, metric, shots, seeds, dss, regime, None)
    names = [c for c, _, _ in methods]
    out = {}
    for line in lines[2:]:
        parts = [c.strip() for c in line.strip().strip("|").split("|")]
        out[parts[0].strip("*").replace(" §", "")] = dict(zip(names, parts[1:], strict=True))
    return out


def mean_sd(text: str) -> tuple[float, float]:
    m = re.match(r"(\d+\.\d+)(?: ± (\d+\.\d+))?", text or "")
    return (float(m.group(1)), float(m.group(2) or 0.0)) if m else (math.nan, math.nan)


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fewshot_curve(sm: dict) -> None:
    """Core industrial mean (6 sets) against the number of good photos k, image and pixel AUROC."""
    core = "Industrial, core (6)"
    zs = {m: cells(sm, mr.ZERO_SHOT, m, 0, None, tuple(mr.DATASETS)) for m in ("I-AUROC", "P-AUROC")}
    fs = {(m, k): cells(sm, mr.FEW_SHOT, m, k, mr.STANDARD_SEEDS, mr.FEW_SHOT_DATASETS)
          for m in ("I-AUROC", "P-AUROC") for k in mr.SHOTS}
    series = [("AdaptCLIP", "AdaptCLIP", "AdaptCLIP", "o", "-"), ("SubspaceAD", "SubspaceAD", None, "s", "-"),
              (MODEL, "V1", "V1", "D", "--"), (f"{MODEL} + add-on", "V1 + add-on", None, "D", "-")]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.7))
    for ax, metric in zip(axes, ("I-AUROC", "P-AUROC"), strict=True):
        for label, col, zcol, marker, ls in series:
            ks, ys, es = [], [], []
            if zcol is not None:
                y, _ = mean_sd(zs[metric][core][zcol])
                ks, ys, es = [0], [y], [0.0]
            for k in mr.SHOTS:
                y, e = mean_sd(fs[(metric, k)][core][col])
                ks.append(k), ys.append(y), es.append(e)
            hue = COLOR[MODEL if col.startswith("V1") else label]
            ax.errorbar(ks, ys, yerr=es, color=hue, marker=marker, ms=5, lw=1.6, ls=ls, capsize=2.5,
                        mfc="white" if ls == "--" else hue, mec=hue, label=label)
        ax.set_xticks([0, 1, 2, 4])
        ax.set_xlabel("good photos per class, $k$")
        name = f"{'Image' if metric == 'I-AUROC' else 'Pixel'} AUROC (%)"
        ax.set_title(name if SLIDES else f"{name}, mean of 6 industrial sets")  # slides: the caption says which sets
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(w_pad=2.0, rect=(0, 0.08, 1, 1))
    save(fig, "fewshot_curve.pdf")


def zeroshot_groups(sm: dict) -> None:
    """Zero-shot group means as dots (no zero baseline needed): industrial (6 core sets) and medical sets, image and
    pixel AUROC; the value is printed next to each dot."""
    cols = [("AdaptCLIP", "AdaptCLIP", "o"), ("AnomalyVFM", "AnomalyVFM (released)", "o"), ("MRAD-TF", "MRAD-TF", "v"),
            ("MRAD-FT", "MRAD-FT", "s"), ("MRAD-CLIP", "MRAD-CLIP", "o"), (MODEL + " ($k = 0$)", "V1", "D")]
    panels = [("I-AUROC", "Industrial, core (6)", "Image AUROC (%)\nindustrial, 6 sets"),
              ("I-AUROC", "Medical, image-level (4)", "Image AUROC (%)\nmedical, 4 sets"),
              ("P-AUROC", "Industrial, core (6)", "Pixel AUROC (%)\nindustrial, 6 sets"),
              ("P-AUROC", "Medical, pixel-level (7)", "Pixel AUROC (%)\nmedical, 7 sets")]
    tabs = {m: cells(sm, mr.ZERO_SHOT, m, 0, None, tuple(mr.DATASETS)) for m in ("I-AUROC", "P-AUROC")}
    fig, axes = plt.subplots(1, 4, figsize=(6.4, 2.5), sharey=True)
    for ax, (metric, group, title) in zip(axes, panels, strict=True):
        vals = [mean_sd(tabs[metric][group][c])[0] for _, c, _ in cols]
        for i, ((name, _, marker), v) in enumerate(zip(cols, vals, strict=True)):
            hue = COLOR["MRAD"] if name.startswith("MRAD") else COLOR[MODEL if name.startswith(MODEL) else name]
            ax.scatter([v], [i], s=34, color=hue, marker=marker, edgecolor="white", lw=0.8, zorder=3)
            ax.text(v + 0.9, i, f"{v:.1f}", va="center", ha="left", fontsize=7.5, color=INK)
        ax.set_xlim(76, 101)
        ax.set_xticks([80, 90, 100])
        ax.set_title(title, fontsize=8.5)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(cols)), [n for n, _, _ in cols])
    axes[0].invert_yaxis()  # shared y: invert once, first column on top
    fig.tight_layout(w_pad=0.4)
    save(fig, "zeroshot_groups.pdf")


def bootstrap_forest() -> None:
    """Paired I-AUROC differences (our model + add-on minus a rival) with 95 % bootstrap intervals, k = 1 and 4."""
    with open(ROOT / "benchmark" / "BOOTSTRAP.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    core = [d for d in mr.CORE_FEW_SHOT]
    rivals = [("AdaptCLIP", "o"), ("SubspaceAD", "s")]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6), sharey=True)
    for ax, k in zip(axes, (1, 4), strict=True):
        for j, (rival, marker) in enumerate(rivals):
            for i, ds in enumerate(core):
                hit = [r for r in rows if r["regime"] == "few-shot" and int(r["shots"]) == k and r["dataset"] == ds
                       and {r["method_a"], r["method_b"]} == {"V1 + add-on", rival} and not r["note"]]
                if not hit:
                    continue
                r = hit[0]
                sign = 1.0 if r["method_a"] == "V1 + add-on" else -1.0
                d, lo, hi = (sign * float(r["diff"]), sign * float(r["lo"]), sign * float(r["hi"]))
                lo, hi = min(lo, hi), max(lo, hi)
                y = i + (j - 0.5) * 0.32
                ax.plot([lo, hi], [y, y], color=COLOR[rival], lw=1.6, solid_capstyle="round")
                ax.scatter([d], [y], color=COLOR[rival], marker=marker, s=26, zorder=3, edgecolor="white", lw=0.8,
                           label=f"minus {rival}" if i == 0 else None)
        ax.axvline(0, color=INK2, lw=0.9)
        ax.set_title(f"$k = {k}$ good photo{'s' if k > 1 else ''}")
        ax.set_xlabel("AUROC difference (points)" if SLIDES else "difference in image AUROC (points)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(core)), [mr.DATASETS[d].name for d in core])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, [f"{MODEL} + add-on {lab}" for lab in labels], loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(w_pad=1.5, rect=(0, 0.08, 1, 1))
    save(fig, "bootstrap_forest.pdf")


def transductive(sm: dict) -> None:
    """Image AUROC per dataset: our model with no photo, with 8 test photos as references, and SubspaceAD's batch."""
    zs = cells(sm, mr.ZERO_SHOT, "I-AUROC", 0, None, tuple(mr.DATASETS))
    td = cells(sm, mr.TRANSDUCTIVE, "I-AUROC", 0, None, tuple(mr.DATASETS))
    rows = [n for n in td if not n.startswith(("Industrial", "Few-shot", "Medical"))
            and not math.isnan(mean_sd(td[n]["V1 (8 test images)"])[0])]
    fig, ax = plt.subplots(figsize=(6.3, 3.3))
    for i, name in enumerate(rows):
        base = mean_sd(zs[name]["V1"])[0]
        zt = mean_sd(td[name]["V1 + add-on (8 test images)"])[0]
        sub = mean_sd(td[name]["SubspaceAD (batch)"])[0]
        ax.plot([base, zt], [i, i], color=COLOR[MODEL], lw=1.4, zorder=2)
        ax.scatter([base], [i], s=30, facecolor="white", edgecolor=COLOR[MODEL], lw=1.4, zorder=3,
                   label=f"{MODEL}, no photo" if i == 0 else None)
        ax.scatter([zt], [i], s=30, color=COLOR[MODEL], zorder=3,
                   label=f"{MODEL} + add-on, 8 test photos" if i == 0 else None)
        ax.scatter([sub], [i], s=30, color=COLOR["SubspaceAD"], marker="s", zorder=3, edgecolor="white", lw=0.6,
                   label="SubspaceAD, batch (all test photos)" if i == 0 else None)
    ax.set_yticks(range(len(rows)), rows)
    ax.invert_yaxis()
    ax.set_xlabel("image AUROC (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8)
    save(fig, "transductive.pdf")


def main() -> None:
    if "--overwrite-approved" not in sys.argv:
        raise SystemExit(
            "Use thesis/data/make_final_charts.py for the approved final charts.\n"
            "Pass --overwrite-approved only if you intentionally want to run the legacy chart generator."
        )
    OUT.mkdir(exist_ok=True)
    sm = mr.seed_means(mr.load_rows())
    fewshot_curve(sm)
    zeroshot_groups(sm)
    bootstrap_forest()
    transductive(sm)
    print(f"thesis/figures: {sorted(p.name for p in OUT.glob('*.pdf'))}")


if __name__ == "__main__":
    main()
