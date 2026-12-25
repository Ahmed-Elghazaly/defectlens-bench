"""Page layout of the photo figures (called by make_photo_figures.py, which chooses, scales and checks the maps).

Every panel is square: the evaluator compares maps and masks after resizing the whole photo to 256 x 256 px, so the
photos are shown the same way. Red over the grey photo = the map (as rarity on normal photos, see
make_photo_figures.py); blue outline = the ground-truth mask; the number under a map = its pixel AP (%) on that photo.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SIDE = 256
NAMES = {"mvtec": "MVTec AD", "visa": "VisA", "mpdd": "MPDD", "btad": "BTAD", "liver_ct": "Liver CT"}
LABEL = {"01": "class 01", "03": "class 03", "liver_ct": "", "metal_plate": "metal plate",
         "bracket_black": "black bracket"}
HEAD = {("adaptclip", 1): "AdaptCLIP\n$k = 1$", ("subspacead", 1): "SubspaceAD\n$k = 1$",
        ("subspacead", 4): "SubspaceAD\n$k = 4$", ("vfm", 0): "AnomalyVFM\n$k = 0$",
        ("ref", 0): "AnomalyVFM-Ref\n$k = 0$", ("ref", 1): "AnomalyVFM-Ref\n$k = 1$",
        ("ref", 4): "AnomalyVFM-Ref\n$k = 4$"}
WIDTH = 6.3  # inches, the thesis text width
INK, MUTED = "#1a1a1a", "#5a5a5a"


def photo(path: Path, side: int = SIDE) -> np.ndarray:
    """(side, side, 3) float in [0, 1]."""
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((side, side), Image.Resampling.BICUBIC), dtype=np.float32) / 255


def overlay(rgb: np.ndarray, heat: np.ndarray, red: tuple) -> np.ndarray:
    """The photo in light grey with the map as red on top; heat (SIDE, SIDE) in [0, 1] is the red's opacity."""
    grey = 0.35 + 0.65 * rgb.mean(axis=2, keepdims=True)  # lifted, so that red is readable on dark photos
    a = 0.9 * heat[..., None]
    return grey * (1 - a) + np.asarray(red, dtype=np.float32) * a


class Pack:
    """The photos of the image-pack notebook."""

    def __init__(self, root: Path):
        self.root = root
        self.items = json.loads((root / "PACK.json").read_text())

    def test(self, ds: str, c: str, image: str) -> np.ndarray:
        hit = [p for p in self.items if (p["kind"], p["dataset"], p["class"], p["id"]) == ("test", ds, c, image)]
        return photo(self.root / hit[0]["file"])

    def refs(self, ds: str, c: str) -> list[np.ndarray]:
        hit = sorted((p for p in self.items if (p["kind"], p["dataset"], p["class"]) == ("ref", ds, c)),
                     key=lambda p: p["rank"])
        return [photo(self.root / p["file"]) for p in hit]


def bare(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def grid(panels, pack: Pack, rows: list[dict], columns: list[tuple[str, int]], out: Path, red, blue) -> None:
    """One row per photo: first reference photo, test photo with the mask outline, one column per (method, k)."""
    import matplotlib.pyplot as plt

    n = len(columns) + 2
    fig, axes = plt.subplots(len(rows), n, figsize=(WIDTH, (WIDTH - 0.55) / n * 1.17 * len(rows) + 0.34),
                             squeeze=False)
    for r, g in enumerate(rows):
        ds, c, image = g["dataset"], g["class"], g["id"]
        rgb = pack.test(ds, c, image)
        for ax in axes[r]:
            bare(ax)
        axes[r][0].imshow(pack.refs(ds, c)[0], interpolation="lanczos")
        axes[r][1].imshow(rgb, interpolation="lanczos")
        mask = None
        for ax, (method, k) in zip(axes[r][2:], columns, strict=True):
            heat, ap, mask = panels.get(method, ds, c, k, image)
            ax.imshow(overlay(rgb, heat, red), interpolation="lanczos")
            ax.contour(mask, levels=[0.5], colors=[blue], linewidths=0.6)
            ax.set_xlabel(f"{100 * ap:.1f}", fontsize=8, color=INK, labelpad=1.5)
        axes[r][1].contour(mask, levels=[0.5], colors=[blue], linewidths=0.8)
        text = NAMES[ds] + (f"\n{LABEL.get(c, c)}" if LABEL.get(c, c) else "")
        axes[r][0].set_ylabel(text, fontsize=8, color=INK, labelpad=3)
    heads = ["Reference\nimage", "Test image\nand mask", *(HEAD[m] for m in columns)]
    for ax, head in zip(axes[0], heads, strict=True):
        ax.set_title(head, fontsize=7.1, color=INK, pad=3)
    fig.subplots_adjust(left=0.065, right=0.998, top=1 - 0.33 / fig.get_figheight(), bottom=0.13 / fig.get_figheight(),
                        wspace=0.04, hspace=0.17)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def matched_view(ref: np.ndarray, best: np.ndarray) -> np.ndarray:
    """The test photo rebuilt from the reference: every patch replaced by the reference patch the block matched to it.

    ref (S, S, 3): the reference photo; best (G, G): index in the bank of one photo = view x G*G + token, the views
    being the photo rotated by 0, 90, 180, 270 degrees (rot90, as torch.rot90 in the model's input)."""
    g = best.shape[0]
    side = ref.shape[0] // g
    out = np.zeros((g * side, g * side, 3), dtype=np.float32)
    views = [np.rot90(ref[:g * side, :g * side], r, axes=(0, 1)) for r in range(4)]
    for y in range(g):
        for x in range(g):
            view, token = divmod(int(best[y, x]), g * g)
            r, c = divmod(token, g)
            out[y * side:(y + 1) * side, x * side:(x + 1) * side] = \
                views[view][r * side:(r + 1) * side, c * side:(c + 1) * side]
    return out


def compare_block(panels, pack: Pack, rows: list[dict], trace_root: Path, out: Path, red, blue) -> None:
    """The compare block on real photos: test photo, reference, matched patches, s, z, final map without / with it."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ramp = LinearSegmentedColormap.from_list("red", ["#ffffff", red])
    heads = ["Test image\nand mask", "Reference\nimage", "Nearest\nreference patches", "Residual $s$",
             "Normalised\nresidual $z$", "Final map\n$k = 0$", "Final map\n$k = 1$"]
    n = len(heads)
    fig, axes = plt.subplots(len(rows), n, figsize=(WIDTH, (WIDTH - 0.4) / n * 1.17 * len(rows) + 0.34), squeeze=False)
    for r, g in enumerate(rows):
        ds, c, image = g["dataset"], g["class"], g["id"]
        with np.load(trace_root / f"{ds}__{c}.npz", allow_pickle=False) as z:
            i = [str(x) for x in z["ids"]].index(image)
            s, zz, best, ref_name = z["s"][i], z["z"][i], z["best"][i], str(z["refs"][0])
        first = [p for p in pack.items if (p["kind"], p["dataset"], p["class"], p["rank"]) == ("ref", ds, c, 0)][0]
        if Path(ref_name).name != first["id"]:
            raise ValueError(f"{ds} {c}: the trace used {ref_name}, the pack has {first['id']}")
        rgb = pack.test(ds, c, image)
        heat0, ap0, mask = panels.get("ref", ds, c, 0, image)
        heat1, ap1, _ = panels.get("ref", ds, c, 1, image)
        ref_big = photo(pack.root / first["file"], 16 * s.shape[0])
        shown = [rgb, pack.refs(ds, c)[0], matched_view(ref_big, best), None, None, overlay(rgb, heat0, red),
                 overlay(rgb, heat1, red)]
        under = ["", "", "", f"0 to {s.max():.2f}", f"0 to {zz.max():.0f}", f"AP {100 * ap0:.1f}",
                 f"AP {100 * ap1:.1f}"]
        for j, ax in enumerate(axes[r]):
            bare(ax)
            if shown[j] is None:
                m = s if j == 3 else zz
                ax.imshow(m, cmap=ramp, vmin=0, vmax=float(m.max()), extent=(-0.5, SIDE - 0.5, SIDE - 0.5, -0.5),
                          interpolation="nearest")
            else:
                ax.imshow(np.clip(shown[j], 0, 1), extent=(-0.5, SIDE - 0.5, SIDE - 0.5, -0.5), interpolation="lanczos")
            if j not in (1, 2):
                ax.contour(mask, levels=[0.5], colors=[blue], linewidths=0.6)
            ax.set_xlabel(under[j], fontsize=8, color=INK, labelpad=1.5)
        text = NAMES[ds] + f"\n{LABEL.get(c, c)}"
        axes[r][0].set_ylabel(text, fontsize=8, color=INK, labelpad=3)
    for ax, head in zip(axes[0], heads, strict=True):
        ax.set_title(head, fontsize=7.1, color=INK, pad=3)
    fig.subplots_adjust(left=0.055, right=0.998, top=1 - 0.33 / fig.get_figheight(), bottom=0.13 / fig.get_figheight(),
                        wspace=0.04, hspace=0.17)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def brain_case(pack: Pack, ex: dict, out: Path) -> None:
    """A defective BrainMRI photo and the 8 test photos the transductive setting takes as its references."""
    import matplotlib.pyplot as plt

    b = ex["transductive"]
    names = [b["id"], *(r["id"] for r in b["references"])]
    fig, axes = plt.subplots(1, 9, figsize=(WIDTH, WIDTH / 9 + 0.2))
    for j, (ax, name) in enumerate(zip(axes, names, strict=True)):
        bare(ax)
        ax.imshow(pack.test(b["dataset"], b["class"], name), interpolation="lanczos")
        ax.set_title("Test image" if j == 0 else f"Ref. {j}", fontsize=7.6, color=INK, pad=3)
        ax.set_xlabel("defective" if j == 0 or b["references"][j - 1]["defective"] else "normal", fontsize=7.6,
                      color=INK, labelpad=1.5)
    fig.subplots_adjust(left=0.002, right=0.998, top=0.86, bottom=0.14, wspace=0.05)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def style() -> None:
    """The thesis charts' serif text (make_figures.py)."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "Times",
                                                                "DejaVu Serif"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42})


def draw_all(panels, ex: dict, pack_root: Path, trace_root: Path, figures: Path, columns, red, blue) -> None:
    style()
    pack = Pack(pack_root)
    typical = [g for g in ex["grid"] if g["what"] == "typical"]
    main = [g for g in typical if g["class"] != "transistor"]
    grid(panels, pack, main, columns, figures / "comparison_grid.pdf", red, blue)
    grid(panels, pack, [g for g in ex["grid"] if g["what"] == "failure"], columns, figures / "comparison_fail.pdf",
         red, blue)
    steps = [("ref", 0), ("ref", 1), ("ref", 4), ("subspacead", 1), ("subspacead", 4)]
    grid(panels, pack, [g for g in typical if g["class"] in ("transistor", "pcb1", "metal_plate")], steps,
         figures / "shots_progress.pdf", red, blue)
    brain_case(pack, ex, figures / "brain_references.pdf")
    traced = [g for g in typical if (trace_root / f"{g['dataset']}__{g['class']}.npz").exists()]
    if traced:
        compare_block(panels, pack, traced, trace_root, figures / "compare_block.pdf", red, blue)


def draw_slides(panels, ex: dict, pack_root: Path, trace_root: Path, out: Path, columns, red, blue) -> None:
    """The same figures with three rows each, so that a slide can show them large enough, in the slides' sans-serif."""
    import matplotlib.pyplot as plt

    style()
    plt.rcParams.update({"font.family": "sans-serif", "mathtext.fontset": "stixsans", "font.sans-serif":
                         ["Inter", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]})  # as in make_figures.py
    pack = Pack(pack_root)
    typical = {g["class"]: g for g in ex["grid"] if g["what"] == "typical"}
    grid(panels, pack, [typical[c] for c in ("hazelnut", "pcb1", "metal_plate")], columns, out / "slide_grid.pdf", red,
         blue)
    grid(panels, pack, [g for g in ex["grid"] if g["what"] == "failure"], columns, out / "slide_fail.pdf", red, blue)
    compare_block(panels, pack, [typical[c] for c in ("hazelnut", "pcb1", "transistor")], trace_root,
                  out / "slide_compare.pdf", red, blue)
