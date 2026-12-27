"""Build the approved 39-slide Black White Green first-term defense presentation (PowerPoint).

Canvas: 20.0 x 11.25 in (1440 x 810 pt; scale 1.5), Helvetica World typography, stark white (#FFFFFF),
black (#0D0E0E), deep emerald (#125946), sage (#6C8F8B), warm rust (#B84B14), and tri-tone footer bar.
All essential text is >= 18.0 effective pt; all 39 slides include speaker notes and verified benchmark
numbers read from thesis/tables/values.tex.

Usage (repo root):
  python thesis/presentation/build_bwg_deck.py --check-only
  python thesis/presentation/build_bwg_deck.py --assets-dir PATH_TO_PNGS [--template PATH_TO_TPL] --out OUT.pptx
"""
from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
THESIS_VALUES = ROOT / "thesis" / "tables" / "values.tex"
ASSETS = HERE / "assets"
TPL: Path | None = None
OUT_PPTX = ROOT / "thesis" / "final-delivery" / "DefectLens_Black_White_Green.pptx"
KVASIR_AUPRO_DELTA = 7.17  # Verified pooled 16-image Kvasir-SEG shift (518 vs. 256 px; Thesis Section 4.9)

TITLE = "Towards Reliable Zero- and Few-Shot Defect Detection Using Vision Foundation Models"
SUBTITLE = "Graduation Project – First-Term Defense"
DATE_STR = "December 2026"
SUPERVISOR = "Dr. Ahmed Elsayed"
TEAM_LINE_1 = "Ahmed Tamer Atef  •  Ahmed Ayman AbdelMoneim"
TEAM_LINE_2 = "Anwar Mohammed Anwar  •  Ezz Eldien Khaled  •  Bassel Ali Ahmed"
INSTITUTION = "Alexandria University · Faculty of Engineering · Computer & Communication Engineering"
MODEL = "AnomalyVFM-Ref"
CORE = "Industrial, core (6)"

# Black White Green theme palette & typography
FONT_H = "Helvetica World Bold"
FONT_B = "Helvetica World"
FONT_BB = "Helvetica World Bold"
C_BG = "FFFFFF"
C_ACC = "125946"
C_ACC2 = "6C8F8B"
C_WARN = "B84B14"
C_TITLE = "0D0E0E"
C_TEXT = "161818"
C_MUTED = "4A5552"
C_RULE = "CFD9D6"
C_HDR_BG = "125946"
C_HDR_FG = "FFFFFF"
C_ALT = "F5F8F7"
C_HI = "E1EFEA"
C_WRN_BG = "FDF1E9"

REFERENCES = [
    "[1] Radford et al., CLIP, ICML 2021.",
    "[2] Oquab et al., DINOv2, TMLR 2024.",
    "[3] Heinrich et al., RADIOv2.5, CVPR 2025.",
    "[4] Gao et al., AdaptCLIP, AAAI 2026.",
    "[5] Fučka et al., AnomalyVFM, CVPR 2026.",
    "[6] Xu et al., MRAD, ICLR 2026.",
    "[7] Lendering et al., SubspaceAD, CVPR 2026.",
    "[8] MVTec AD (CVPR 19); VisA (ECCV 22).",
    "[9] Efron & Tibshirani, Bootstrap (94); AUPRO (20).",
    "[10] Real-IAD (24); MVTec AD 2 (26); Conformal.",
]

FULL_REFERENCES_NOTE = (
    "Selected references for this talk (the full bibliography appears in the thesis): "
    "[1] Radford et al., CLIP, ICML 2021; [2] Oquab et al., DINOv2, TMLR 2024; "
    "[3] Heinrich et al., RADIOv2.5, CVPR 2025; Dosovitskiy et al., ViT, ICLR 2021; "
    "Hu et al., LoRA, ICLR 2022; Liu et al., DoRA, ICML 2024; "
    "Roth et al., PatchCore, CVPR 2022; Defard et al., PaDiM, 2020; Zavrtanik et al., DRAEM, ICCV 2021; "
    "Jeong et al., WinCLIP, CVPR 2023; Zhou et al., AnomalyCLIP, ICLR 2024; Cao et al., AdaCLIP, ECCV 2024; "
    "Li et al., MuSc, ICLR 2024; Damm et al., AnomalyDINO, WACV 2025; "
    "[4] Gao et al., AdaptCLIP, AAAI 2026; [5] Fucka, Zavrtanik & Skocaj, AnomalyVFM, CVPR 2026; "
    "[6] Xu et al., MRAD, ICLR 2026; [7] Lendering, Akdag & Bondarev, SubspaceAD, CVPR 2026; "
    "[8] Bergmann et al., MVTec AD (CVPR 2019), VisA (ECCV 2022), MPDD (2021), BMAD (2023); "
    "[9] Efron & Tibshirani (1994), Bergmann et al. AUPRO (CVPR 2020); "
    "[10] Real-IAD (CVPR 2024), MVTec AD 2 (IJCV 2026), MVTec LOCO (IJCV 2022), Angelopoulos & Bates (FTML 2023), AnomalyGPT (AAAI 2024), MMAD (ICLR 2025)."
)


def rgb(hex_str: str) -> RGBColor:
    h = hex_str.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def load_values() -> dict[str, str]:
    txt = THESIS_VALUES.read_text(encoding="utf-8")
    out: dict[str, str] = {}
    for m in re.finditer(r"\\expandafter\\def\\csname dlv@([^\\]+)\\endcsname\{([^}]*)\}", txt):
        out[m.group(1)] = m.group(2)
    return out


def set_booktabs_borders(cell, top_hex: str | None, bot_hex: str | None, top_pt: float = 0.0, bot_pt: float = 0.0) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        for ex in tcPr.findall(qn(f"a:{edge}")):
            tcPr.remove(ex)
    for edge, col, wpt in [("lnL", None, 0), ("lnR", None, 0), ("lnT", top_hex, top_pt), ("lnB", bot_hex, bot_pt)]:
        ln = OxmlElement(f"a:{edge}")
        if col and wpt > 0:
            ln.set("w", str(int(wpt * 12700)))
            ln.set("cap", "flat")
            sf = OxmlElement("a:solidFill")
            clr = OxmlElement("a:srgbClr")
            clr.set("val", col.lstrip("#"))
            sf.append(clr)
            ln.append(sf)
        else:
            ln.append(OxmlElement("a:noFill"))
        tcPr.append(ln)


class Canvas:
    """Canonical 13.3333 x 7.5 in Standard coordinate system scaled by s = 1.5 to 20.0 x 11.25 in.
    Every size parameter is in effective pt (= actual pt * 960 / 1440)."""

    def __init__(self, slide):
        self.slide = slide
        self.s = 20.0 / 13.3333

    def X(self, u: float):
        return Inches(u * self.s)

    def Y(self, u: float):
        return Inches(u * self.s)

    def pt(self, eff_pt: float):
        return Pt(round(eff_pt * self.s, 1))

    def rule(self, x: float, y: float, w: float, h: float, fill_hex: str):
        sh = self.slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, self.X(x), self.Y(y), self.X(w), self.Y(h))
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill_hex)
        sh.line.fill.background()
        return sh

    def textbox(
        self, x: float, y: float, w: float, h: float, text: str,
        size: float = 20.0, color_hex: str = C_TEXT, bold: bool = False,
        italic: bool = False, heading: bool = False, align=PP_ALIGN.LEFT,
        valign=MSO_ANCHOR.TOP, margin_lr: float = 0.03, margin_tb: float = 0.02,
        line_spacing: float = 1.14,
    ):
        tb = self.slide.shapes.add_textbox(self.X(x), self.Y(y), self.X(w), self.Y(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = valign
        tf.margin_left = self.X(margin_lr)
        tf.margin_right = self.X(margin_lr)
        tf.margin_top = self.Y(margin_tb)
        tf.margin_bottom = self.Y(margin_tb)
        fname = FONT_H if heading else (FONT_BB if bold else FONT_B)
        col = rgb(color_hex)
        lines = text.split("\n")
        for idx, line in enumerate(lines):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.alignment = align
            p.line_spacing = line_spacing
            p.space_after = Pt(2 * self.s) if idx < len(lines) - 1 else Pt(0)
            r = p.add_run()
            r.text = line
            r.font.name = fname
            r.font.size = self.pt(size)
            r.font.bold = bold
            r.font.italic = italic
            r.font.color.rgb = col
        return tb

    def bullets(
        self, x: float, y: float, w: float, h: float, items: list[str],
        size: float = 19.0, color_hex: str = C_TEXT, accent_prefix: bool = True,
        space_after: float = 5.5, line_spacing: float = 1.13,
    ):
        tb = self.slide.shapes.add_textbox(self.X(x), self.Y(y), self.X(w), self.Y(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = self.X(0.03)
        tf.margin_right = self.X(0.03)
        tf.margin_top = self.Y(0.02)
        tf.margin_bottom = self.Y(0.02)
        body_col = rgb(color_hex)
        acc_col = rgb(C_ACC)
        for idx, item in enumerate(items):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.line_spacing = line_spacing
            p.space_after = Pt(space_after * self.s) if idx < len(items) - 1 else Pt(0)
            rb = p.add_run()
            rb.text = "▸  "
            rb.font.name = FONT_BB
            rb.font.size = self.pt(size)
            rb.font.bold = True
            rb.font.color.rgb = acc_col
            if accent_prefix and ":" in item and item.index(":") <= 44:
                head, tail = item.split(":", 1)
                r1 = p.add_run()
                r1.text = head + ":"
                r1.font.name = FONT_BB
                r1.font.size = self.pt(size)
                r1.font.bold = True
                r1.font.color.rgb = body_col
                r2 = p.add_run()
                r2.text = tail
                r2.font.name = FONT_B
                r2.font.size = self.pt(size)
                r2.font.color.rgb = body_col
            else:
                r = p.add_run()
                r.text = item
                r.font.name = FONT_B
                r.font.size = self.pt(size)
                r.font.color.rgb = body_col
        return tb

    def picture_fit(self, img_path: Path, x: float, y: float, w: float, h: float):
        with Image.open(img_path) as im:
            iw, ih = im.size
        scale = min(w / iw, h / ih)
        pw, ph = iw * scale, ih * scale
        px = x + (w - pw) / 2.0
        py = y + (h - ph) / 2.0
        return self.slide.shapes.add_picture(str(img_path), self.X(px), self.Y(py), self.X(pw), self.Y(ph))

    def takeaway_bar(self, x: float, y: float, w: float, h: float, text: str, size: float = 18.2):
        self.rule(x, y + 0.04, 0.055, h - 0.08, C_ACC)
        self.textbox(x + 0.16, y, w - 0.18, h, text, size=size, color_hex=C_TITLE, bold=True, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.12)


def draw_bwg_chrome(c: Canvas, s: dict[str, Any], total: int) -> None:
    fill = c.slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb(C_BG)
    # Tri-tone Black / Sage / Emerald bottom bar (signature BWG template identity)
    c.rule(0.0, 7.31, 4.444, 0.19, "000000")
    c.rule(4.444, 7.31, 4.445, 0.19, C_ACC2)
    c.rule(8.889, 7.31, 4.444, 0.19, C_ACC)
    if s["kind"] not in ("cover", "closing"):
        c.rule(0.58, 6.96, 12.17, 0.015, C_RULE)
        c.textbox(0.58, 6.98, 3.0, 0.31, DATE_STR, size=13.0, color_hex=C_MUTED, valign=MSO_ANCHOR.MIDDLE)
        c.textbox(3.8, 6.98, 5.7, 0.31, s.get("sec_label", ""), size=13.0, color_hex=C_ACC, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        if s.get("show_page", True):
            c.textbox(10.2, 6.98, 2.55, 0.31, f"{s['index']} / {total}", size=13.0, color_hex="000000", bold=True, align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE)


def draw_header(c: Canvas, title: str) -> float:
    x, w = 0.58, 12.17
    n = len(title)
    tsize = 31.0 if n <= 44 else (28.5 if n <= 60 else (26.5 if n <= 74 else 25.0))
    c.textbox(x, 0.16, w, 0.94, title, size=tsize, color_hex=C_TITLE, bold=True, heading=True, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.05)
    c.rule(x, 1.14, 1.35, 0.045, C_ACC)
    c.rule(x + 1.35, 1.158, w - 1.35, 0.012, C_RULE)
    return 1.28


# =============================================================================
# LAYOUT RENDERERS (ALL ESSENTIAL CONTENT >= 18.0 EFFECTIVE PT, ZERO BOXES)
# =============================================================================

def render_cover(c: Canvas, s: dict[str, Any]) -> None:
    x, w = 0.85, 11.6
    c.textbox(x, 1.05, w, 0.48, s["subtitle"].upper(), size=18.5, color_hex=C_ACC, bold=True)
    c.rule(x, 1.58, 1.6, 0.055, C_ACC)
    c.textbox(x, 1.78, w, 1.85, s["title"], size=34.0, color_hex=C_TITLE, bold=True, heading=True, line_spacing=1.12)
    c.rule(x, 3.82, w, 0.018, C_RULE)
    c.textbox(x, 4.08, 8.1, 0.36, "PRESENTED BY", size=18.0, color_hex=C_ACC, bold=True)
    c.textbox(x, 4.50, 8.2, 0.95, "\n".join(s["team_lines"]), size=18.5, color_hex=C_TEXT, line_spacing=1.32)
    c.textbox(x + 8.35, 4.08, 3.1, 0.36, "SUPERVISED BY", size=18.0, color_hex=C_ACC, bold=True)
    c.textbox(x + 8.35, 4.50, 3.1, 0.55, s["supervisor"], size=20.5, color_hex=C_TITLE, bold=True)
    c.textbox(x, 5.76, w, 0.50, s["institution"], size=18.0, color_hex=C_MUTED, bold=True)
    c.textbox(x, 6.26, 4.0, 0.40, s["date"], size=18.0, color_hex=C_ACC, bold=True)


def render_agenda(c: Canvas, s: dict[str, Any]) -> None:
    y0 = draw_header(c, s["title"])
    x = 0.70
    row_h = 1.03
    for i, (num, heading, desc) in enumerate(s["items"]):
        y = y0 + 0.12 + i * row_h
        c.textbox(x, y, 0.95, 0.78, num, size=32.0, color_hex=C_ACC, bold=True, heading=True, valign=MSO_ANCHOR.MIDDLE)
        c.rule(x + 1.02, y + 0.12, 0.035, 0.58, C_ACC2)
        c.textbox(x + 1.25, y + 0.02, 10.6, 0.42, heading, size=22.5, color_hex=C_TITLE, bold=True)
        c.textbox(x + 1.25, y + 0.46, 10.6, 0.42, desc, size=18.5, color_hex=C_MUTED)
        if i < len(s["items"]) - 1:
            c.rule(x + 1.25, y + 0.93, 10.6, 0.01, C_RULE)


def render_fig_strip_points(c: Canvas, s: dict[str, Any]) -> None:
    y0 = draw_header(c, s["title"])
    c.picture_fit(ASSETS / s["figure"], 0.58, y0 + 0.02, 12.17, 3.22)
    y_col = y0 + 3.36
    col_w = 5.85
    for idx, (ctitle, cdesc) in enumerate(s["columns"]):
        cx = 0.60 + idx * 6.26
        c.rule(cx, y_col, 0.9, 0.04, C_ACC)
        c.textbox(cx, y_col + 0.08, col_w, 0.40, ctitle, size=21.5, color_hex=C_TITLE, bold=True)
        c.textbox(cx, y_col + 0.48, col_w, 0.62, cdesc, size=18.5, color_hex=C_TEXT)
    c.rule(6.66, y_col + 0.06, 0.015, 0.95, C_RULE)
    c.takeaway_bar(0.60, 6.06, 12.13, 0.80, s["takeaway"], size=18.5)


def render_fig_takeaway(c: Canvas, s: dict[str, Any]) -> None:
    y0 = draw_header(c, s["title"])
    bullets = s["bullets"]
    b_h = 2.04 if len(bullets) == 3 else 1.42
    fig_h = 6.82 - y0 - b_h - 0.12
    c.picture_fit(ASSETS / s["figure"], 0.54, y0 + 0.02, 12.25, fig_h)
    c.rule(0.58, y0 + fig_h + 0.06, 12.17, 0.015, C_RULE)
    c.bullets(0.58, y0 + fig_h + 0.12, 12.17, b_h, bullets, size=18.0, space_after=3.5, line_spacing=1.10)


def render_fig_full_caption(c: Canvas, s: dict[str, Any]) -> None:
    y0 = draw_header(c, s["title"])
    cap_h = 0.98
    fig_h = 6.85 - y0 - cap_h - 0.12
    c.picture_fit(ASSETS / s["figure"], 0.42, y0 + 0.02, 12.49, fig_h)
    c.takeaway_bar(0.58, 6.85 - cap_h, 12.17, cap_h, s["caption"], size=18.2)


def render_fig_left_points_right(c: Canvas, s: dict[str, Any]) -> None:
    y0 = draw_header(c, s["title"])
    ratio = s.get("fig_ratio", 0.58)
    total_w = 12.17
    fig_w = total_w * ratio - 0.18
    txt_x = 0.58 + fig_w + 0.34
    txt_w = total_w - fig_w - 0.34
    c.picture_fit(ASSETS / s["figure"], 0.56, y0 + 0.06, fig_w, 5.48)
    c.rule(txt_x - 0.17, y0 + 0.18, 0.015, 5.20, C_RULE)
    pts = s["points"]
    step = 5.30 / len(pts)
    for i, (ptitle, pbody) in enumerate(pts):
        py = y0 + 0.14 + i * step
        c.rule(txt_x, py, 0.65, 0.04, C_ACC)
        c.textbox(txt_x, py + 0.08, txt_w, 0.42, ptitle, size=20.5, color_hex=C_TITLE, bold=True)
        c.textbox(txt_x, py + 0.50, txt_w, step - 0.56, pbody, size=18.5, color_hex=C_TEXT, line_spacing=1.14)


def render_two_figures_strip(c: Canvas, s: dict[str, Any]) -> None:
    y0 = draw_header(c, s["title"])
    w_half = 5.95
    c.textbox(0.58, y0, w_half, 0.38, s["label_left"], size=18.5, color_hex=C_TITLE, bold=True, align=PP_ALIGN.CENTER)
    c.textbox(6.80, y0, w_half, 0.38, s["label_right"], size=18.5, color_hex=C_TITLE, bold=True, align=PP_ALIGN.CENTER)
    c.picture_fit(ASSETS / s["fig_left"], 0.58, y0 + 0.40, w_half, 4.18)
    c.picture_fit(ASSETS / s["fig_right"], 6.80, y0 + 0.40, w_half, 4.18)
    c.rule(6.66, y0 + 0.45, 0.015, 4.05, C_RULE)
    c.takeaway_bar(0.58, 6.00, 12.17, 0.86, s["takeaway"], size=18.2)


def render_top_bottom_figures(c: Canvas, s: dict[str, Any]) -> None:
    """Custom layout for S24 Contamination Audit (wide top bar chart) + BrainMRI 9-image strip (bottom)."""
    y0 = draw_header(c, s["title"])
    c.picture_fit(ASSETS / s["fig_top"], 0.48, y0 - 0.02, 12.37, 2.75)
    c.rule(0.58, y0 + 2.76, 12.17, 0.015, C_RULE)
    c.textbox(0.58, y0 + 2.81, 12.17, 0.34, s["label_bottom"], size=18.0, color_hex=C_ACC, bold=True)
    c.picture_fit(ASSETS / s["fig_bottom"], 0.58, y0 + 3.16, 12.17, 1.48)
    c.takeaway_bar(0.58, 6.02, 12.17, 0.84, s["takeaway"], size=18.0)


def render_baseline_pair_io(c: Canvas, s: dict[str, Any]) -> None:
    """P10 clean 2-row baseline layout: each row has 1 clear principle on the left + real Input -> Output on the right!"""
    y0 = draw_header(c, s["title"])
    row_h = 2.66
    for i, item in enumerate(s["rows"]):
        ry = y0 + 0.08 + i * (row_h + 0.14)
        if i > 0:
            c.rule(0.58, ry - 0.08, 12.17, 0.015, C_RULE)
        # Left column: method name + 1-line principle + query label (no box!)
        c.rule(0.58, ry + 0.06, 0.90, 0.045, C_ACC)
        c.textbox(0.58, ry + 0.16, 5.55, 0.44, item["name"], size=22.5, color_hex=C_TITLE, bold=True)
        c.textbox(0.58, ry + 0.62, 5.55, 1.18, item["principle"], size=18.8, color_hex=C_TEXT, line_spacing=1.15)
        c.textbox(0.58, ry + 1.94, 5.55, 0.60, item["io_label"], size=18.0, color_hex=C_ACC, bold=True, line_spacing=1.12)
        # Right column: Input image -> arrow -> Output map (HUGE, crystal clear!)
        c.textbox(6.45, ry, 2.50, 0.34, item["in_cap"], size=18.0, color_hex=C_MUTED, bold=True, align=PP_ALIGN.CENTER)
        c.picture_fit(ASSETS / item["in_img"], 6.45, ry + 0.36, 2.50, 2.15)
        c.textbox(9.05, ry + 1.15, 0.85, 0.60, "→", size=34.0, color_hex=C_ACC, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        c.textbox(9.98, ry, 2.75, 0.34, item["out_cap"], size=18.0, color_hex=C_ACC, bold=True, align=PP_ALIGN.CENTER)
        c.picture_fit(ASSETS / item["out_img"], 9.98, ry + 0.36, 2.75, 2.15)


def render_lead_and_numbered(c: Canvas, s: dict[str, Any]) -> None:
    y0 = draw_header(c, s["title"])
    c.textbox(0.60, y0 + 0.06, 12.13, 0.92, s["lead"], size=20.5, color_hex=C_TEXT, line_spacing=1.18)
    c.rule(0.60, y0 + 1.06, 12.13, 0.015, C_RULE)
    step = 1.40
    for i, (tag, body) in enumerate(s["items"]):
        y = y0 + 1.24 + i * step
        c.textbox(0.60, y, 2.45, 1.05, tag, size=20.5, color_hex=C_ACC, bold=True, heading=True, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.08)
        c.rule(3.16, y + 0.14, 0.04, 0.78, C_ACC2)
        c.textbox(3.38, y + 0.04, 9.35, 1.15, body, size=19.2, color_hex=C_TEXT, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.16)
        if i < len(s["items"]) - 1:
            c.rule(3.38, y + 1.26, 9.35, 0.01, C_RULE)


def render_open_metrics_2x2(c: Canvas, s: dict[str, Any]) -> None:
    y0 = draw_header(c, s["title"])
    c.rule(6.66, y0 + 0.22, 0.015, 5.20, C_RULE)
    c.rule(0.60, y0 + 2.80, 12.13, 0.015, C_RULE)
    coords = [(0.60, y0 + 0.16), (6.95, y0 + 0.16), (0.60, y0 + 2.98), (6.95, y0 + 2.98)]
    for (cx, cy), (hero, sub, desc) in zip(coords, s["items"]):
        c.rule(cx, cy, 0.95, 0.045, C_ACC)
        c.textbox(cx, cy + 0.10, 5.75, 0.72, hero, size=30.0 if len(hero) < 16 else 26.5, color_hex=C_ACC, bold=True, heading=True)
        c.textbox(cx, cy + 0.84, 5.75, 0.42, sub, size=20.5, color_hex=C_TITLE, bold=True)
        c.textbox(cx, cy + 1.28, 5.75, 1.15, desc, size=18.5, color_hex=C_TEXT, line_spacing=1.15)


def render_two_open_columns(c: Canvas, s: dict[str, Any]) -> None:
    y0 = draw_header(c, s["title"])
    c.rule(6.66, y0 + 0.18, 0.015, 5.18, C_RULE)
    for cx, title, bullets in [(0.60, s["left_title"], s["left_bullets"]), (6.95, s["right_title"], s["right_bullets"])]:
        c.rule(cx, y0 + 0.12, 1.1, 0.045, C_ACC)
        c.textbox(cx, y0 + 0.24, 5.75, 0.54, title, size=23.0, color_hex=C_TITLE, bold=True)
        c.bullets(cx, y0 + 0.94, 5.75, 4.65, bullets, size=19.2, accent_prefix=False, space_after=12.0, line_spacing=1.20)


def render_three_open_columns(c: Canvas, s: dict[str, Any]) -> None:
    y0 = draw_header(c, s["title"])
    col_w, gap = 3.78, 0.40
    for i, (title, effect, remedy) in enumerate(s["columns"]):
        cx = 0.58 + i * (col_w + gap)
        if i > 0:
            c.rule(cx - gap / 2.0, y0 + 0.22, 0.015, 5.10, C_RULE)
        c.rule(cx, y0 + 0.16, 1.0, 0.05, C_ACC if i != 2 else C_WARN)
        c.textbox(cx, y0 + 0.30, col_w, 0.68, title, size=21.5, color_hex=C_TITLE, bold=True)
        c.textbox(cx, y0 + 1.10, col_w, 2.05, effect, size=19.0, color_hex=C_TEXT, line_spacing=1.18)
        c.rule(cx, y0 + 3.26, col_w - 0.3, 0.015, C_RULE)
        c.textbox(cx, y0 + 3.42, col_w, 1.85, remedy, size=18.5, color_hex=C_ACC, bold=True, line_spacing=1.18)


def render_clean_table(c: Canvas, s: dict[str, Any]) -> None:
    """Booktabs-style table strictly enforcing >= 18.0 effective pt on EVERY header and cell (P24+P25)."""
    y0 = draw_header(c, s["title"])
    headers = s["headers"]
    rows = s["rows"]
    col_ws = s["col_widths"]
    scale_w = 12.17 / sum(col_ws)
    col_ws = [w * scale_w for w in col_ws]
    hi_rows = set(s.get("highlight_rows", []))
    warn_rows = set(s.get("warn_rows", []))
    has_takeaway = bool(s.get("takeaway"))
    has_subnote = bool(s.get("subnote"))

    avail_h = ((5.06 if has_subnote else 5.98) if has_takeaway else 6.72) - y0 - 0.08
    n_rows = 1 + len(rows)
    row_h = min(avail_h / n_rows, 1.15)
    tbl_h = row_h * n_rows
    y_tbl = y0 + 0.04

    shape = c.slide.shapes.add_table(n_rows, len(headers), c.X(0.58), c.Y(y_tbl), c.X(12.17), c.Y(tbl_h))
    tbl = shape.table
    for ci, cw in enumerate(col_ws):
        tbl.columns[ci].width = c.X(cw)

    # STRICT P24 FLOOR: never below 18.0 effective pt!
    cell_pt = 19.0 if len(rows) <= 3 else (18.5 if len(rows) <= 4 else 18.0)
    hdr_pt = cell_pt + 0.5

    hdr_h = min(0.56, row_h * 0.80)
    tbl.rows[0].height = c.Y(hdr_h)
    for ci, htxt in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = c.X(0.08)
        cell.margin_right = c.X(0.06)
        cell.margin_top = c.Y(0.03)
        cell.margin_bottom = c.Y(0.03)
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(C_HDR_BG)
        set_booktabs_borders(cell, C_ACC, C_ACC, top_pt=1.5 * c.s, bot_pt=1.5 * c.s)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = htxt
        r.font.name = FONT_BB
        r.font.size = c.pt(hdr_pt)
        r.font.bold = True
        r.font.color.rgb = rgb(C_HDR_FG)

    body_row_h = (tbl_h - hdr_h) / len(rows)
    for ri, row in enumerate(rows):
        tbl.rows[ri + 1].height = c.Y(body_row_h)
        is_last = ri == len(rows) - 1
        bg = C_HI if ri in hi_rows else (C_WRN_BG if ri in warn_rows else (C_ALT if ri % 2 == 1 else C_BG))
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = c.X(0.08)
            cell.margin_right = c.X(0.06)
            cell.margin_top = c.Y(0.03)
            cell.margin_bottom = c.Y(0.03)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(bg)
            set_booktabs_borders(cell, None, C_ACC if is_last else C_RULE, top_pt=0.0, bot_pt=(1.4 if is_last else 0.6) * c.s)
            tf = cell.text_frame
            tf.word_wrap = True
            for li, line in enumerate(str(val).split("\n")):
                p = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
                p.alignment = PP_ALIGN.LEFT
                p.line_spacing = 1.06
                r = p.add_run()
                r.text = line
                is_b = (ci == 0)
                r.font.name = FONT_BB if is_b else FONT_B
                r.font.size = c.pt(cell_pt)
                r.font.bold = is_b
                r.font.color.rgb = rgb(C_TITLE if (ci == 0 and ri in hi_rows) else C_TEXT)

    if has_subnote:
        y_sn = y_tbl + tbl_h + 0.14
        c.rule(0.58, y_sn, 0.055, 0.78, C_WARN)
        c.textbox(0.74, y_sn - 0.02, 12.01, 0.82, s["subnote"], size=18.2, color_hex=C_TEXT, bold=False, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.14)
    if has_takeaway:
        c.takeaway_bar(0.58, 6.08, 12.17, 0.78, s["takeaway"], size=18.0)


def render_references(c: Canvas, s: dict[str, Any]) -> None:
    y0 = draw_header(c, s["title"])
    refs = s["refs"]
    mid = (len(refs) + 1) // 2
    c.rule(6.66, y0 + 0.14, 0.015, 4.75, C_RULE)
    c.textbox(0.58, y0 + 0.14, 5.88, 4.80, "\n".join(refs[:mid]), size=18.0, color_hex=C_TEXT, line_spacing=1.35)
    c.textbox(6.88, y0 + 0.14, 5.88, 4.80, "\n".join(refs[mid:]), size=18.0, color_hex=C_TEXT, line_spacing=1.35)
    c.takeaway_bar(0.58, 6.08, 12.17, 0.76, "The full bibliography appears in the thesis.", size=18.0)


def render_closing(c: Canvas, s: dict[str, Any]) -> None:
    c.rule(5.66, 2.25, 2.0, 0.06, C_ACC)
    c.textbox(1.0, 2.50, 11.33, 1.30, s["title"], size=52.0, color_hex=C_TITLE, bold=True, heading=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    c.textbox(1.0, 3.85, 11.33, 0.72, s["subtitle"], size=26.0, color_hex=C_ACC, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    c.textbox(1.0, 5.35, 11.33, 0.50, s["footer_line"], size=18.0, color_hex=C_MUTED, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)


RENDERERS = {
    "cover": render_cover,
    "agenda": render_agenda,
    "fig_strip_points": render_fig_strip_points,
    "fig_takeaway": render_fig_takeaway,
    "fig_full_caption": render_fig_full_caption,
    "fig_left_points_right": render_fig_left_points_right,
    "two_figures_strip": render_two_figures_strip,
    "top_bottom_figures": render_top_bottom_figures,
    "baseline_pair_io": render_baseline_pair_io,
    "lead_and_numbered": render_lead_and_numbered,
    "open_metrics_2x2": render_open_metrics_2x2,
    "two_open_columns": render_two_open_columns,
    "three_open_columns": render_three_open_columns,
    "clean_table": render_clean_table,
    "references": render_references,
    "closing": render_closing,
}


def build_slides() -> list[dict[str, Any]]:
    V = load_values()
    kv_aupro = KVASIR_AUPRO_DELTA

    def v(k: str) -> str:
        return V[k]

    def p(k: str) -> str:
        return f"{V[k]}%"

    slides: list[dict[str, Any]] = []

    def add(s: dict[str, Any]) -> None:
        s["index"] = len(slides) + 1
        slides.append(s)

    # FRONT MATTER (S01-S02)
    add({
        "id": "s01_cover", "kind": "cover", "sec_label": "", "show_page": False,
        "title": TITLE, "subtitle": SUBTITLE, "supervisor": SUPERVISOR,
        "team_lines": [TEAM_LINE_1, TEAM_LINE_2], "institution": INSTITUTION, "date": DATE_STR,
        "notes": "Welcome the examination committee. Introduce our five-member team, Dr. Ahmed Elsayed, and our first-term graduation project evaluating and extending vision foundation models for zero- and few-shot defect detection.",
    })
    add({
        "id": "s02_agenda", "kind": "agenda", "sec_label": "OVERVIEW", "show_page": True,
        "title": "Presentation Roadmap",
        "items": [
            ("01", "Problem & Research Questions", "Real defects, three settings, factory changeover, and three core questions."),
            ("02", "Background, Metrics & Datasets", "Four detector families, real-defect metrics, and 18 datasets."),
            ("03", "Methods & AnomalyVFM-Ref", "Four reproduced baselines (real I/O), compare block, and layer-18 add-on."),
            ("04", "Benchmark, Maps, Ablations & Cost", "18-dataset results, 5-dataset maps, ablations, three seeds, and T4 timing."),
            ("05", "Conclusions & Term-2 Plan", "Direct question answers, live limitations, and 14-week execution roadmap."),
        ],
        "notes": "Preview our five sections for this 20-minute defense. Section progress stays visible in the footer throughout.",
    })

    # SECTION 1 — INTRODUCTION (S03-S06)
    SEC1 = "1/5 · INTRODUCTION"
    add({
        "id": "s03_problem", "kind": "fig_strip_points", "sec_label": SEC1, "show_page": True,
        "title": "Defects Are Rare and Varied—Models Must Learn Normal Parts",
        "figure": "fig_1_1_defects.png",
        "columns": [
            ("Image Score  a(x)", "Decides whether the part looks defective to accept or reject it."),
            ("Pixel Map  M(x)", "Shows where to inspect the part and supports localisation metrics."),
        ],
        "takeaway": "Central question: How reliably can one vision foundation model find unseen defects with zero or a few reference images?",
        "notes": "Walk across five real normal-versus-defective examples: MVTec bottle and transistor, VisA PCB, MPDD bracket, and Liver CT. Because defects are rare and unpredictable, anomaly detection learns normal appearance and outputs both an image score and a pixel map.",
    })
    add({
        "id": "s04_settings", "kind": "fig_takeaway", "sec_label": SEC1, "show_page": True,
        "title": "Three Inspection Settings Defined on the Same Real Query",
        "figure": "fig_1_2_settings.png",
        "bullets": [
            "Zero-shot (k = 0): sees only the query image—no target reference images.",
            "Few-shot (k = 1, 2, 4): sees k verified normal reference images (3 fixed draws).",
            "Transductive (m = 8): sees an unlabelled test batch and picks candidate reference images.",
        ],
        "notes": "Using the same MVTec AD bottle query, contrast what the model is allowed to see in each regime. Verified normal training images are called 'reference images', while unverified test-batch selections are called 'candidate reference images'.",
    })
    add({
        "id": "s05_motivation_rqs", "kind": "lead_and_numbered", "sec_label": SEC1, "show_page": True,
        "title": "Factory Changeovers Need Reliable Zero- and Few-Shot Benchmarks",
        "lead": "When a line switches to a new part, engineers have no defective samples and only a few conforming parts—yet paper tables cannot be compared directly.",
        "items": [
            ("Detector\nrankings", "Under a common evaluation protocol, how do zero-shot and few-shot detector rankings vary across datasets and between image detection and pixel localisation?"),
            ("Few-shot\ngains", "Can one checkpoint maintain zero-shot performance at k = 0 and improve both detection and localisation as it receives verified reference images?"),
            ("Unlabelled\nreferences", "Without verified reference images, when does selecting candidate references from an unlabelled test batch help or hurt compared with zero-shot inference?"),
        ],
        "notes": "Start from the practical factory changeover need before evaluation mechanics. These three questions—Detector rankings, Few-shot gains, and Unlabelled references—drive every experiment and are answered directly under the same topic names on Slide 33.",
    })
    add({
        "id": "s06_contributions", "kind": "open_metrics_2x2", "sec_label": SEC1, "show_page": True,
        "title": "Four Quantified First-Term Contributions",
        "items": [
            ("4 Methods", "Audited Reproductions", "AdaptCLIP, AnomalyVFM, MRAD from official code; SubspaceAD re-implemented and verified."),
            ("18 Datasets", "Unified 14-Metric Harness", "Fixed splits, 256 px maps, shared draws (10, 20, 30), paired bootstrap, and single-T4 timing."),
            (f"{p(f'I-AUROC|fs1|V1 + add-on|{CORE}')} → {p(f'I-AUROC|fs4|V1 + add-on|{CORE}')}", f"{MODEL} + Controlled Audits", "Compare block + pre-registered layer-18 add-on; controlled ablations and three seeds isolate map vs. image gains."),
            ("3.5–17.6 pp", "Five Protocol Pitfalls", "Quantified AP formula, resolution AUPRO, 200-step PRO grid, 96 px mask loss, and duplicate draws."),
        ],
        "notes": "Highlight four concrete Term-1 achievements backed by reproducible runs, ablations, multi-seed checks, contamination counts, and controlled single-T4 timings.",
    })

    # SECTION 2 — BACKGROUND & DATASETS (S07-S10)
    SEC2 = "2/5 · BACKGROUND"
    add({
        "id": "s07_related_work", "kind": "clean_table", "sec_label": SEC2, "show_page": True,
        "title": "Four Detector Families Leave a Single-Model Zero-to-Few-Shot Gap",
        "headers": ["Family", "Representative Methods", "Target Data Needed", "Main Gap"],
        "col_widths": [2.4, 3.7, 2.7, 3.4],
        "rows": [
            ["Full-shot", "PatchCore, PaDiM, DRAEM", "Hundreds of normal parts", "Fails on day-one changeover"],
            ["CLIP-based", "WinCLIP, AdaptCLIP, MRAD", "Zero/few + aux. masks", "Depends on aux. defect data"],
            ["VFM-only", "AnomalyDINO, SubspaceAD", "k ≥ 1 refs or full batch", "Cannot run at k = 0"],
            ["Synthetic RADIO", "AnomalyVFM → Ref (ours)", "k = 0, 1, 2, 4 or batch", "Maps still trail SubspaceAD"],
        ],
        "highlight_rows": [3],
        "takeaway": "Two gaps: published tables are incomparable across evaluators, and no single prior model spans k = 0, k ≥ 1, and batch mode.",
        "notes": "Place our four reproduced methods inside the literature. Full-shot methods need hundreds of normal images; CLIP methods rely on auxiliary labelled defects; DINOv2 subspace methods cannot run inductively at k = 0; AnomalyVFM runs only at k = 0 until we extend it.",
    })
    add({
        "id": "s08_metrics", "kind": "fig_left_points_right", "sec_label": SEC2, "show_page": True,
        "title": "Evaluation Metrics Illustrated on One Real Multi-Region Defect",
        "figure": "fig_2_1_metrics.png",
        "fig_ratio": 0.61,
        "points": [
            ("Image AUROC", "Probability a defective part outscores a normal one (main image metric; threshold-free)."),
            ("Pixel AP (P-AP)", "Strict pixel precision–recall area; penalises false alarms on <1–2% defect pixels."),
            ("AUPRO@30", "Equal-weight per-region overlap up to 30% FPR—small chips count as much as large cracks."),
        ],
        "notes": "Walk through MVTec AD bottle/broken_small/001 with three unequal defect regions scored by released AnomalyVFM at 256 px. At the shown threshold, missing a small chip pulls equal-region PRO down to 62.4% while pixel-weighted TPR stays at 83.6%.",
    })
    add({
        "id": "s09_datasets", "kind": "two_figures_strip", "sec_label": SEC2, "show_page": True,
        "title": "18 Public Benchmarks: 8 Industrial + 10 Medical Stress Tests",
        "fig_left": "fig_2_3_datasets_ind_sub.png", "label_left": "8 industrial datasets",
        "fig_right": "fig_2_3_datasets_med_sub.png", "label_right": "10 medical datasets",
        "takeaway": "70 classes · 13,181 normal & 10,793 defective test images · 8 sets provide normal D_train · no clinical claims.",
        "notes": "Industrial inspection is our primary target (6 core sets + KolektorSDD + DAGM 2007). The 10 medical datasets serve strictly as cross-domain transfer stress tests across CT, MRI, colonoscopy, ultrasound, and dermoscopy; only Liver CT has normal training slices, normal/abnormal tests, and masks.",
    })
    add({
        "id": "s10_methods_overview", "kind": "clean_table", "sec_label": SEC2, "show_page": True,
        "title": "Four Reproduced Methods Span Three Foundation Backbones",
        "headers": ["Method (Venue)", "Frozen Backbone", "Trained Parts", "Settings"],
        "col_widths": [2.9, 3.3, 3.6, 2.4],
        "rows": [
            ["AdaptCLIP (AAAI 26)", "CLIP ViT-L/14 (518 px)", "3 adapters (1.8 M, aux. masks)", "Zero, Few-shot"],
            ["AnomalyVFM (CVPR 26)", "RADIOv2.5-L/16 (768 px)", "DoRA + decoder (35.4 M, synth.)", "Zero-shot"],
            ["MRAD (ICLR 26)", "CLIP ViT-L/14 (518 px)", "Memory + FT/CLIP heads", "Zero-shot"],
            ["SubspaceAD (CVPR 26)", "DINOv2-G/14 (672 px)", "None (closed-form 99% PCA)", "Few-shot, Batch"],
        ],
        "takeaway": "Code audit (§2.4): AdaptCLIP & MRAD use 518 × 518 inputs and bilinearly interpolate CLIP's positional grid from 24 × 24 to 37 × 37 ([CLS] preserved).",
        "notes": "Each method represents one detector family: CLIP adapters, synthetic-trained RADIO, CLIP memory retrieval, and training-free DINOv2 PCA. Both AdaptCLIP and MRAD pre-train on CLIP ViT-L/14@336px (24x24 patch grid), resize inputs to 518x518, and bilinearly interpolate the 2D positional embedding grid to 37x37 while preserving the class token.",
    })

    # SECTION 3 — METHODS & ANOMALYVFM-REF (S11-S15)
    SEC3 = "3/5 · METHODS & OUR MODEL"
    add({
        "id": "s11_baselines_clip", "kind": "baseline_pair_io", "sec_label": SEC3, "show_page": True,
        "title": "CLIP Baselines: One Core Idea and Real Input → Output Each",
        "rows": [
            {
                "name": "AdaptCLIP  (Zero- & Few-Shot)",
                "principle": "Trains visual, textual, and prompt–query adapters on one auxiliary dataset to match patches against text and k reference images.",
                "io_label": "Example: MVTec AD bottle/broken_small/000 (k = 1)",
                "in_img": "p10_bottle000_input.png", "in_cap": "Input + GT mask",
                "out_img": "p10_adaptclip_out.png", "out_cap": "AdaptCLIP k = 1 map",
            },
            {
                "name": "MRAD  (Zero-Shot Retrieval)",
                "principle": "Retrieves normal and anomalous prototypes from a labelled auxiliary CLIP memory by soft attention (TF, FT, and CLIP heads).",
                "io_label": "Example: MVTec AD bottle/broken_small/000 (k = 0)",
                "in_img": "p10_bottle000_input.png", "in_cap": "Input + GT mask",
                "out_img": "p10_mrad_out.png", "out_cap": "MRAD-FT k = 0 map",
            },
        ],
        "notes": "Show each CLIP baseline via one concrete principle and its genuine output on the same MVTec AD bottle query instead of tiny unreadable architecture boxes.",
    })
    add({
        "id": "s12_baselines_vfm", "kind": "baseline_pair_io", "sec_label": SEC3, "show_page": True,
        "title": "Vision-Only Baselines: Synthetic Training vs. Training-Free PCA",
        "rows": [
            {
                "name": "AnomalyVFM  (Zero-Shot Synthetic)",
                "principle": "Adapts frozen RADIOv2.5 with rank-64 DoRA and a 1-block decoder on 6,400 FLUX synthetic pairs (no real aux. data).",
                "io_label": "Example: MVTec AD bottle/broken_small/000 (k = 0)",
                "in_img": "p10_bottle000_input.png", "in_cap": "Input + GT mask",
                "out_img": "p10_anomalyvfm_out.png", "out_cap": "AnomalyVFM k = 0",
            },
            {
                "name": "SubspaceAD  (Training-Free PCA)",
                "principle": "Fits a closed-form 99%-variance PCA subspace on frozen DINOv2-G patches from k rotated references or the test batch.",
                "io_label": "Separate query: VisA pcb1/bad/045 (k = 1, 96.4% AP)",
                "in_img": "p10_subspacead_visa_in.png", "in_cap": "VisA pcb1 + GT",
                "out_img": "p10_subspacead_visa_out.png", "out_cap": "SubspaceAD k = 1",
            },
        ],
        "notes": "Contrast the two vision-only baselines on real outputs. Note explicitly that SubspaceAD is shown on a verified VisA pcb1 query (96.4% P-AP, R-standard-draws) rather than bottle/000 because saved SubspaceAD spatial maps cover the comparison-grid classes.",
    })
    add({
        "id": "s13_our_model", "kind": "fig_takeaway", "sec_label": SEC3, "show_page": True,
        "title": "AnomalyVFM-Ref at a Glance",
        "figure": "diag_ref_sub.png",
        "bullets": [
            "Compare block (525 K params): nearest-patch residual + per-image MAD norm refines spatial decoder maps.",
            "Residual add-on (no training): layer-18 top-1% raw cosine residual from query & ref branches lifts image logit (ℓ + 4r).",
            "Single checkpoint across regimes: at k = 0 both paths bypass (c = 0, score = h); transductive uses layers 9–15 (m = 8).",
        ],
        "notes": "Updated architecture diagram showing frozen RADIOv2.5 base weights, trainable rank-64 DoRA adapters, both query and reference layer-18 paths entering the training-free add-on, and the clean k = 0 bypass (c = 0, final score = h).",
    })
    add({
        "id": "s14_compare_trace", "kind": "fig_full_caption", "sec_label": SEC3, "show_page": True,
        "title": "Real CompareBlock Trace: Local Contrast vs. Whole-Image Shifts",
        "figure": "slide_compare_sub.png",
        "caption": "Raw s isolates hazelnut/pcb1 defects, whereas missing transistor lifts s globally (image AUROC 94.9→69.8%; pixel AP below). Built-in k = 0 (bank = None) gives Dec(q), c = 0 vs. Dec(q + c) at k = 1 (draw seed 10; no separate fixed-k run).",
        "notes": "Walk across the real recovered CompareBlock trace for hazelnut, pcb1, and transistor (reference draw seed 10). Separate image-level AUROC for raw s vs. MAD z (94.9% -> 69.8% on transistor) from the per-image pixel AP printed below each map. For the final two columns, explain that because the encoder runs once per query in eval mode and bank=None forces c = 0 with no other reference path into the decoder (and the residual add-on is score-only), the built-in no-reference path yields Dec(q) with c = 0 while k = 1 yields Dec(q + c). This visual comparison did not involve a separate fixed-k intervention; the separately retrained no-block control belongs in the ablation section (Table 4.9 / Slide 29).",
    })
    add({
        "id": "s15_addon_plain", "kind": "two_open_columns", "sec_label": SEC3, "show_page": True,
        "title": "Plain-Language Intuition Behind the Training-Free Score Add-On",
        "left_title": "Few-Shot (Verified Refs)",
        "left_bullets": [
            "The compare block sharpened maps but barely changed the yes/no image score.",
            "We score the worst 1% of raw layer-18 patch mismatches against references and add 4× directly to the image score (chosen on MVTec + VisA only).",
        ],
        "right_title": "Transductive (Unlabelled)",
        "right_bullets": [
            "Without verified references, score the unlabelled test batch at k = 0 and select the 8 most normal-looking images (excluding the query).",
            "Apply the same training-free residual add-on on mid-layers 9–15 (λ = 4), locked by the pre-registered selection rule.",
        ],
        "notes": "Plain-language intuition without raw weight jargon. Unnormalised intermediate features keep sharp local detail and survive whole-image missing-part shifts that per-image MAD normalisation cancels. Exact pre-registered selection details: few-shot searched layers {12, 18, final}, top-1% mean vs max, uncalibrated vs LOO, and lambda in {2^-4..2^4} on MVTec AD + VisA dev draws 42-46 (selecting layer 18, top-1%, uncalibrated, lambda=4; dev mean 97.02%). Transductive sensitivity sweep over m = 1, 2, 4, 8 rose monotonically to 96.87% at m = 8 (layers 9-15, top-1%, lambda=4; m = 16 was not run).",
    })

    # SECTION 4 — BENCHMARK, RESULTS, MAPS, ABLATIONS & COST (S16-S32)
    SEC4 = "4/5 · BENCHMARK & RESULTS"
    add({
        "id": "s16_reproduction", "kind": "clean_table", "sec_label": SEC4, "show_page": True,
        "title": "MRAD-FT on VisA has the largest reproduction gap (−3.33 pp)",
        "headers": ["Method", "Dataset & Setting", "Reference", "Ours", "Audit Verdict"],
        "col_widths": [2.7, 2.9, 1.9, 2.0, 2.7],
        "rows": [
            ["AdaptCLIP (retrain, s10)", "MVTec → VisA (0-shot)", "84.8", "85.2", "Matches (+0.4 pp)"],
            ["AdaptCLIP (retrain, s10)", "VisA → MVTec (4-shot)", "96.6", "96.9", "Matches (+0.3 pp)"],
            ["AnomalyVFM", "MVTec / VisA (0-shot)", "96.45 / 92.89*", "96.46 / 92.86", "Matches released files"],
            ["MRAD-FT", "MVTec / VisA (0-shot)", "92.3 / 85.5", "92.42 / 82.17", "VisA −3.33 pp (open)"],
            ["SubspaceAD", "MVTec (1 / 4-shot)", "97.1 / 98.0", "95.84 / 97.99", "Matches k = 4 (5-seed)"],
        ],
        "warn_rows": [3],
        "takeaway": "*AnomalyVFM paper Table 2 differs from released files; MRAD VisA features match exactly (0.0 diff) while upstream LR/fusion defaults differ.",
        "notes": "AdaptCLIP authors' checkpoints also match within 0.2 pp (85.0 / 96.6); both table rows show our benchmark retrain (seed 10: 85.2 / 96.9). SubspaceAD official README reports 97.1 / 97.5 / 98.0 for 1 / 2 / 4-shot (1 seed); our 5-seed re-implementation achieves 95.84 / 96.55 / 97.99. On MRAD VisA we ruled out counts, resolution, and CLIP feature drift (max diff 0.0) and matched 95.88% P-AUROC, leaving the −3.33 pp FT gap honestly open.",
    })
    add({
        "id": "s17_protocol", "kind": "fig_takeaway", "sec_label": SEC4, "show_page": True,
        "title": "Identical Predictions Shift 3.5–17.6 pp Under Different Protocols",
        "figure": "fig_4_2_protocol_diff_sub.png",
        "bullets": [
            "One evaluator (v1.3.1): 14 metrics from exact counts on 256 × 256 maps and original labels.",
            "Locked splits & draws: canonical test lists and identical reference draws (seeds 10, 20, 30).",
            "MRAD's 200-step grid scores 73.15% PRO@30 vs. 87.08% exact AUPRO@30 (+13.93 pp) on identical maps.",
        ],
        "notes": "Empirical justification for our unified benchmark. Scoring resolution alone shifts AdaptCLIP Kvasir and TN3K AUPRO@30 by +17.1 and +17.6 pp without changing a single model weight.",
    })
    add({
        "id": "s18_bootstrap", "kind": "fig_takeaway", "sec_label": SEC4, "show_page": True,
        "title": "Paired Stratified Bootstrap Tests Test-Image Sampling Uncertainty",
        "figure": "bootstrap_forest_v4.png",
        "bullets": [
            "Rule in one sentence: Resample test images 1,000× per class; mark ♦ only if 95% CI excludes 0 across rival families and lead ≥ 0.10 pp.",
            "Under the selected add-on settings, 291 of 432 computable image-AUROC pairs have 95% CIs excluding zero.",
            "Three separate axes: test-image bootstrap CI, 3-draw SD (k-shot), and 3-seed SD (training).",
        ],
        "notes": "Walk through one interval on the forest plot in plain words: an interval wholly right of zero means AnomalyVFM-Ref + add-on leads significantly with respect to test-image sampling. Stars mark pre-registered selection sets; circles mark earlier-dev exposure.",
    })
    add({
        "id": "s19_zeroshot", "kind": "fig_takeaway", "sec_label": SEC4, "show_page": True,
        "title": "Zero-Shot: Rankings Invert Across Domains and Metrics",
        "figure": "zeroshot_v41.png",
        "bullets": [
            f"Industrial: AnomalyVFM ({p(f'I-AUROC|zs|AnomalyVFM (released)|{CORE}')}) & Ref s12 ({p(f'I-AUROC|zs|V1|{CORE}')}) lead images; MRAD-FT leads pixels (96.54%).",
            "Medical (tied 89.20% mean): MRAD-FT leads HeadCT (96.99%†) & Liver CT (64.82%); MRAD-CLIP leads BrainMRI (97.25%†) & Br35H (98.09%†).",
            "Medical pixels & seed caveat: Ref leads Med7 P-AUROC (90.37%), while k = 0 image parity holds on 1 of 3 seeds.",
        ],
        "notes": "All four bar panels are computed directly from benchmark/summary.csv. Notice the clean rank inversions: no single zero-shot detector wins everywhere, and MRAD brain results come from recorded runs (†) without saved maps.",
    })
    add({
        "id": "s20_fewshot", "kind": "fig_takeaway", "sec_label": SEC4, "show_page": True,
        "title": "Few-Shot: Ref + Add-On Leads Images; SubspaceAD Maps",
        "figure": "fewshot_curve_final.png",
        "bullets": [
            f"Primary seed 12 (k = 0 → 1 → 2 → 4): Ref + add-on rises {p(f'I-AUROC|zs|V1|{CORE}')} → {p(f'I-AUROC|fs1|V1 + add-on|{CORE}')} → {p(f'I-AUROC|fs2|V1 + add-on|{CORE}')} → {p(f'I-AUROC|fs4|V1 + add-on|{CORE}')} (3/3 seeds lead at k = 1, 2, 4; k = 0 parity is 1/3).",
            f"Pixel maps: SubspaceAD leads every pixel metric ({p(f'P-AUROC|fs1|SubspaceAD|{CORE}')} → {p(f'P-AUROC|fs4|SubspaceAD|{CORE}')} core P-AUROC).",
            "Non-selection scope: Outside MVTec/VisA, the add-on gains at k = 4 (96.06%) but dips at k = 1 (94.31%).",
        ],
        "notes": "Clearly distinguish designated primary seed-12 curve values across k = 0, 1, 2, 4 from the 3-seed cross-training check (Slide 30: 3/3 seeds lead rivals across core few-shot k = 1, 2, 4 and separately in transductive mode m = 8, while zero-shot parity holds on only 1/3 seeds).",
    })
    add({
        "id": "s21_fewshot_nuance", "kind": "clean_table", "sec_label": SEC4, "show_page": True,
        "title": "Exposure Tiers & Single-Shot Pose Risk (Primary Seed 12)",
        "headers": ["Evaluation Tier (Fixed k, Seed 12)", "Ref (no add-on)", "Ref + add-on", "Verified Boundary"],
        "col_widths": [3.5, 2.4, 2.4, 3.9],
        "rows": [
            ["Core 6 (k = 1, 2, 4)", "94.81 / 95.37 / 95.60%", "94.90 / 95.85 / 96.58%", "3/3 seeds lead core k = 1, 2, 4"],
            ["Excl. MVTec, VisA (4 sets; k = 1 / 4)", "94.59 / 95.52%", "94.31 / 96.06%", "Add-on hurts k = 1 MPDD (87.45→84.84), helps k = 4"],
            ["Strictly unexposed (2 sets; k = 1 / 4)", "98.52 / 98.70%", "98.38 / 98.55%", "Beats AdaptCLIP (98.20) & Subspace (97.11)"],
        ],
        "subnote": "Separate zero-shot → 1-shot + add-on pose risk: MVTec AD capsule drops 95.7 → 81.1% (recovers to 97.5% at k = 4); MPDD bracket_white drops 86.7 → 75.9% (85.2% at k = 4, still −1.5 pp vs. k = 0).",
        "takeaway": "The uncalibrated selected settings resolved the old duplicate-draw k = 2 dip, while single-class k = 1 pose dips remain.",
        "notes": "Keep the two comparisons strictly distinct: the table compares Ref without vs. with the add-on at fixed k (draws 10, 20, 30; primary seed 12), showing MPDD drops 87.45% -> 84.84% at fixed k = 1. Below the table, the separate zero-shot (k = 0) to 1-shot + add-on comparison shows MVTec AD capsule (a selection dataset: 95.65 -> 81.11 -> 97.45%) and MPDD bracket_white (86.67 -> 75.89 -> 85.15%, still −1.52 pp below k = 0).",
    })
    add({
        "id": "s22_shots_progress", "kind": "fig_full_caption", "sec_label": SEC4, "show_page": True,
        "title": "Few-Shot Map Progression: Biggest Gain Comes at k = 1",
        "figure": "shots_progress_sub.png",
        "caption": "Reference draw seed 10 maps for Ref (k = 0, 1, 4) beside SubspaceAD (k = 1, 4; R-standard-draws rotation key). Adding k = 1 lifts per-image P-AP (+5.5 to +21.8 pp); k = 4 adds smaller gains while SubspaceAD keeps sharper coverage.",
        "notes": "Walk across three identical queries: missing transistor, VisA pcb1, and MPDD rusty metal plate (reference draw seed 10). Disclose explicitly that SubspaceAD's saved spatial maps use the R-standard-draws rotation key (verified within 0.0001 pp against its per-class scores) rather than the headline table's ownkey run.",
    })
    add({
        "id": "s23_transductive", "kind": "fig_takeaway", "sec_label": SEC4, "show_page": True,
        "title": "Transductive m = 8 Lifts Industry (+1.54 pp) & Liver CT, Hurts Brain",
        "figure": "transductive_final.png",
        "bullets": [
            f"Industrial core: Ref + add-on rises {p(f'I-AUROC|zs|V1|{CORE}')} → {p(f'I-AUROC|td|V1 + add-on (8 test images)|{CORE}')} (vs. SubspaceAD batch 90.31%; all 3/3 training seeds lead).",
            "MPDD & Liver CT: avoids SubspaceAD's 62.25% MPDD collapse (87.96%) and lifts Liver CT 60.58 → 65.13%.",
            "Failure sets: drops −1.8 to −6.8 pp on HeadCT, BrainMRI, Br35H, and industrial KolektorSDD.",
        ],
        "notes": "Show clearly that transductive behaviour does not split blindly into 'all industrial good, all medical bad'—Liver CT actually improves (+4.55 pp) while industrial KolektorSDD drops (−6.81 pp).",
    })
    add({
        "id": "s24_contamination", "kind": "top_bottom_figures", "sec_label": SEC4, "show_page": True,
        "title": "Contamination Audit: All 8 Brain & KSDD References Are Normal",
        "label_top": "",
        "fig_top": "contamination_final.png",
        "label_bottom": "BrainMRI Query (/yes/Y39.jpg) & 8 Ordered Normal References (Ref. 1, 3, 4 Are Duplicate Scans)",
        "fig_bottom": "brain_references_v41.png",
        "takeaway": "0/8 defective on brain sets, KSDD & Liver CT: brain sets & KSDD declined (KSDD cause open), while Liver CT improved (60.58 → 65.13%).",
        "notes": "Complete refutation of the contamination hypothesis on medical brain scans and KolektorSDD. Exact defective slot scopes from contamination_summary.csv: 24/288 defective slots across the four displayed industrial datasets (MVTec AD, VisA, MPDD, BTAD), and 24/392 across the full six-set core including DTD-Synthetic (0/96) and KolektorSDD2 (0/8). On HeadCT, BrainMRI, Br35H, KolektorSDD, and Liver CT, all 8 selected candidates are normal (0/8 defective): the three brain sets and KolektorSDD declined under weak residual ranking (74–83%; KolektorSDD's underlying cause remains open), whereas Liver CT improved from 60.58% to 65.13%. On BrainMRI Y39.jpg, References 1, 3, and 4 are duplicate copies of the exact same T2 scan.",
    })
    add({
        "id": "s25_qual_grid_1", "kind": "fig_full_caption", "sec_label": SEC4, "show_page": True,
        "title": "Five-Dataset Map Comparison (1/2): MVTec, VisA & MPDD",
        "figure": "comparison_grid_group1_sub.png",
        "caption": "Median-AP queries (ref. draw seed 10): Ref k = 1 lifts P-AP on hazelnut (73.6→85.5%), pcb1 (22.0→43.8%), and metal plate (76.9→90.8%), while AdaptCLIP & SubspaceAD (R-standard-draws) cover full rust and fine PCB pins more cleanly.",
        "notes": "First three rows of our verified five-dataset comparison grid (reference draw seed 10), split across two slides so every heatmap and AP label is legible from the back of the room. Red encodes class-normal pixel rarity (display scaling only); blue outlines ground truth; SubspaceAD maps use the R-standard-draws rotation key.",
    })
    add({
        "id": "s26_qual_grid_2", "kind": "fig_full_caption", "sec_label": SEC4, "show_page": True,
        "title": "Five-Dataset Map Comparison (2/2): BTAD & BMAD Liver CT",
        "figure": "comparison_grid_group2_sub.png",
        "caption": "Same 7 columns & rarity scale (draw seed 10; SubspaceAD R-standard-draws). On BTAD 01, Ref k = 1 rises 6.8→30.4% AP yet activates on the normal centre (SubspaceAD 66.5%); on Liver CT all methods stay 29.4–39.1% AP.",
        "notes": "Completes all five required datasets without omitting BTAD or Liver CT. Contrast how SubspaceAD suppresses BTAD 01's normal central hole while AnomalyVFM-Ref's synthetic-trained decoder continues firing on it.",
    })
    add({
        "id": "s27_qual_fail", "kind": "fig_takeaway", "sec_label": SEC4, "show_page": True,
        "title": "Localisation Failures on MPDD and BTAD",
        "figure": "comparison_fail_sub.png",
        "bullets": [
            "MPDD black bracket (top): tiny rim hole under metallic glare—every method fires on normal edges (0.6–6.8% AP).",
            "BTAD class 03 (bottom): Ref k = 1 lifts 6.0 → 13.2% AP yet still activates on the normal centre (SubspaceAD 86.1%).",
            "Explanations to test (Term 2): synthetic-box decoder bias, BTAD normal-ring activation, and 48×48 feature blur.",
        ],
        "notes": "Two authentic 5th-percentile failure rows from comparison_fail.pdf (reference draw seed 10; VisA pcb1 is shown on Slide 25). Treat the listed factors as candidate explanations to test in the second-term localisation and multi-view training task rather than proven single causes; SubspaceAD maps use R-standard-draws.",
    })
    add({
        "id": "s28_history", "kind": "clean_table", "sec_label": SEC4, "show_page": True,
        "title": "Enhancement Path: Key Lesson From Each Development Step",
        "headers": ["Development Step", "Lesson Learned (Dev Draws 42–46)"],
        "col_widths": [4.4, 7.8],
        "rows": [
            ["1. Fixed SubspaceAD fusion (Failed)", "Hard-blending weak single runs hurts severely (MPDD −11.42 pp)."],
            ["2. CompareBlock alone & TTA (Mixed)", "Refines pixel maps, but barely moves image scores; 12-view TTA failed."],
            ["3. First layer-12 add-on (Replaced)", "Raw mid-layer residuals lift image scores (+0.72 pp), but exposed MPDD/BTAD."],
            ["4. Pre-registered re-selection (Adopted)", "Locked on MVTec + VisA only: layer 18, top-1%, λ = 4 (no LOO; 97.02%)."],
        ],
        "highlight_rows": [3],
        "warn_rows": [0],
        "takeaway": "Exposure tiers kept explicit: ★ MVTec/VisA (selection) · ◦ MPDD/BTAD (earlier dev) · unmarked = strictly unexposed.",
        "notes": "Lead with the lesson from each stage rather than reading a dense log. Full dev-draw numbers (draws 42-46): CompareBlock alone gave MVTec +0.17 pp (target +1.0) and BTAD −2.43 pp; first layer-12 add-on raised the 4-set dev mean (MPDD, VisA, MVTec, BTAD across k=1,2,4) from 93.74% to 94.46%; the pre-registered re-selection ran strictly on MVTec + VisA (97.02% vs 96.39% old settings) and preserved MPDD/BTAD exposure transparently.",
    })
    add({
        "id": "s29_ablation", "kind": "fig_takeaway", "sec_label": SEC4, "show_page": True,
        "title": "Ablations: Add-On Drives Image Gain; Ref k = 1 Lifts Maps",
        "figure": "ablation_final.png",
        "bullets": [
            "Across k = 1, 2, 4, Ref and original VFM with the same add-on score 95.77% and 95.76% I-AUROC. The paired difference is +0.02 pp (95% CI −0.07 to +0.10).",
            "Pixel maps: Ref (k = 1) beats released AnomalyVFM (k = 0) on AUPRO@30 (87.15 → 89.73%; 48/49 classes; P-AP 44/49).",
            "Component checks: removing MAD keeps k = 1 AUPRO@30 at 87.63%; removing 30% ref drop weakens zero-shot maps (84.85%).",
        ],
        "notes": "Emphasize both exact paired image-AUROC statistics (Ref with add-on minus original AnomalyVFM with the same add-on): at k = 1, Ref scores 94.8955% vs original 94.9793%, paired difference −0.0839 pp (95% CI −0.1966 to +0.0229 pp); averaged over k = 1, 2, 4, Ref scores 95.7736% vs original 95.7553%, paired difference +0.0184 pp (95% CI −0.0718 to +0.1047 pp). The two settings yield opposite signs and both 95% intervals include zero, so neither superiority nor equivalence follows. For the 48/49 AUPRO@30 class wins, explicitly compare Ref at k = 1 against released AnomalyVFM at k = 0—do not attribute the pixel gain solely to retraining because reference availability also changes (compare no-MAD Ref at k = 1 = 87.63%).",
    })
    add({
        "id": "s30_seeds", "kind": "fig_takeaway", "sec_label": SEC4, "show_page": True,
        "title": "Three Training Seeds: 3/3 Few-Shot & Batch, 1/3 at k = 0",
        "figure": "seeds_v4.png",
        "bullets": [
            "Core few-shot & transductive: all 3/3 seeds lead rivals at k = 1, 2, 4 and separately in transductive mode (m = 8; SD 0.19–0.71 pp).",
            "Zero-shot (k = 0): parity with AnomalyVFM holds for only 1/3 seeds (primary seed 12: 94.33% vs. 92.90% / 92.30%).",
            "Scope: training seed 12 stays in main tables (fixed a priori; all 18 sets); 3-seed check covers core 6 only.",
        ],
        "notes": "Three independent training seeds (12, 13, 14) on the exact same 6,400 synthetic samples isolate training-seed spread from draw seeds (10, 20, 30) and test-image bootstrap uncertainty.",
    })
    add({
        "id": "s31_pitfalls", "kind": "fig_takeaway", "sec_label": SEC4, "show_page": True,
        "title": "Reproduced Protocol Pitfalls: Mask Loss & AUPRO Shift",
        "figure": "fig_4_14_findings_sub.png",
        "bullets": [
            "96 px bilinear resizing erases 2 of 52 KolektorSDD defective masks, flipping both labels to normal.",
            f"518 → 256 px resizing shifts MRAD-FT Kvasir AUPRO@30 by {kv_aupro:+.2f} pp pooled (P-AUROC flat).",
            "AdaptCLIP reports trapezoidal PR area (−3.5 pp); 16 of 531 industrial draws repeat a reference image.",
        ],
        "notes": "Direct empirical evidence on real KolektorSDD and Kvasir-SEG masks showing why protocol harmonisation changes conclusions.",
    })
    add({
        "id": "s32_cost", "kind": "clean_table", "sec_label": SEC4, "show_page": True,
        "title": "Single-T4 Profiling: Ref + Add-On Runs in 163–208 ms",
        "headers": ["Method", "k", "Params (M)", "Model ms", "Peak VRAM", "Ref Setup"],
        "col_widths": [3.8, 0.9, 2.0, 1.9, 1.8, 1.8],
        "rows": [
            ["AdaptCLIP* (FP32)", "1 / 4", "431 (1.8 tr.)", "585 / 583", "2.3 / 2.4 GB", "0.5 / 2.1 s"],
            ["MRAD-FT / CLIP* (FP32)", "0", "432 / 443", "565 / 575", "2.2 GB", "–"],
            ["SubspaceAD (FP16)", "1 / 4", "825 (0 tr.)", "316 / 317", "3.9 GB", "11.8 / 49.3 s"],
            ["AnomalyVFM / Ref (FP16)", "0", "356 (36 tr.)", "145", "1.6 GB", "–"],
            ["AnomalyVFM-Ref + add-on", "1", "356 (36 tr.)", "163", "1.7 GB", "0.7 s"],
            ["AnomalyVFM-Ref + add-on", "4", "356 (36 tr.)", "208", "2.1 GB", "3.0 s"],
        ],
        "highlight_rows": [4, 5],
        "takeaway": "One NVIDIA T4, bs = 1, 83 MVTec bottle images (disk load adds 40–46 ms). *AdaptCLIP & MRAD run FP32 in released code.",
        "notes": "Avoid an unqualified speed ranking because AdaptCLIP and MRAD run FP32 while AnomalyVFM-Ref and SubspaceAD run FP16 autocast. Against FP16-matched SubspaceAD, Ref + add-on is 1.5–1.9× faster with half the VRAM and 16× faster 4-shot reference setup.",
    })

    # SECTION 5 — CONCLUSIONS, LIMITATIONS & TERM-2 PLAN (S33-S39)
    SEC5 = "5/5 · CONCLUSIONS & TERM-2"
    add({
        "id": "s33_conclusions", "kind": "clean_table", "sec_label": SEC5, "show_page": True,
        "title": "Conclusions: Direct Answers to the Research Questions",
        "headers": ["Topic", "One-Sentence Answer", "Key Verified Results", "Boundary / Open Cause"],
        "col_widths": [1.70, 3.20, 3.15, 4.15],
        "rows": [
            ["Detector\nrankings", "No detector led across all datasets and metrics.", "Ind. Img: VFM 94.26 / Ref 94.33%; Pix: MRAD-FT 96.54%; Med4 tie 89.20%.", "Ref k = 0 parity on 1/3 seeds; MRAD brain = recorded (†)."],
            ["Few-shot\ngains", "References improved both metrics, but only one seed matched the zero-shot baseline.", "Core 6 I-AUROC: 94.33→96.58% (s12); Pix: Subspace 98.41→98.66%.", "Ref vs. orig. VFM (both + add-on, mean k = 1, 2, 4): CI [−0.07, +0.10] pp; superiority & equivalence unestablished."],
            ["Unlabelled\nreferences", "Batch m = 8 lifts industry & Liver CT, hurts brain & KSDD.", "Core 6: 95.87% (+1.54); Liver CT +4.6 pp; Brain/KSDD −1.8 to −6.8 pp.", "0/8 defective refs; weak residual (74–83%); KSDD cause open."],
        ],
        "highlight_rows": [1],
        "takeaway": "Scope: bootstrap CI = test-image sampling · draw SD = seeds 10, 20, 30 · 3-seed check = core 6 · ★ MVTec/VisA · ◦ MPDD/BTAD.",
        "notes": "Direct 1-sentence answer to each research question using the exact same topic names as Slide 5 (Detector rankings, Few-shot gains, Unlabelled references) alongside verified results and scope of uncertainty. For Few-shot gains, state the exact paired comparisons between Ref and original AnomalyVFM when both use the same add-on: −0.0839 pp at k = 1 (95% CI −0.1966 to +0.0229 pp) and +0.0184 pp averaged over k = 1, 2, 4 (95% CI −0.0718 to +0.1047 pp)—neither superiority nor equivalence is established. Explicitly keep KolektorSDD transductive drop cause open for the second-term fresh benchmarks and reference robustness task.",
    })
    add({
        "id": "s34_limits_1", "kind": "three_open_columns", "sec_label": SEC5, "show_page": True,
        "title": "Live Limitations (1/2): Exposure, Seed Spread, and Map Gaps",
        "columns": [
            ("Exposure & k = 1 Drop",
             "MPDD & BTAD keep earlier dev exposure; λ = 4 dips k = 1 outside MVTec/VisA (94.59 → 94.31%).",
             "Remedy: Strictly untouched benchmarks (Real-IAD, MVTec AD 2) & adaptive weight (Fresh benchmarks)."),
            ("Training-Seed Spread",
             "Seed 12 is strongest of 3; zero-shot drops −1.15 pp on 3-seed mean; medical sets are 1-seed.",
             "Remedy: Stabilise synthetic fine-tuning & report multi-seed means (Localisation & Fresh benchmarks)."),
            ("Unproven Img Gain & Maps",
             "At k = 1, Ref trails SubspaceAD by 21.45 pp on BTAD AUPRO@30 and 6.69 pp on VisA P-AP; paired add-on CIs cross 0.",
             "Remedy: Multi-scale mid-layer map head or RADIO/SubspaceAD hybrid (Localisation & multi-view)."),
        ],
        "notes": "First three live limitations paired with exact measured impact (both unrounded k = 1 localisation gaps from Appendix A.22 and A.17: 21.45 pp BTAD AUPRO@30 and 6.69 pp VisA P-AP; 10.67 pp VisA P-AP at k = 4) and concrete Term-2 remedy.",
    })
    add({
        "id": "s35_limits_2", "kind": "clean_table", "sec_label": SEC5, "show_page": True,
        "title": "Live Limitations (2/2): Pose, Structural Blind Spots & Parity",
        "headers": ["Limitation", "Observed Impact", "Planned Term-2 Remedy"],
        "col_widths": [2.7, 5.0, 4.5],
        "rows": [
            ["Twin gap & pose", "Training uses aligned twins while real refs vary in pose (capsule −14.5 pp; bracket_white −10.8 pp, 85.2% at k = 4)", "Distinct multi-view normal pairs + trimmed refs (Localisation; Fresh benchmarks)"],
            ["Position-free & MAD", "Absent/swapped parts escape match; MAD drops transistor", "Position-aware matching + raw/MAD gate on LOCO (Structural defects)"],
            ["Medical splits & KSDD", "No brain D_train; 16/531 repeat draws; KSDD cause open", "Deduplicate draws; diagnose KSDD; gate transd. (Fresh benchmarks; Calibration)"],
            ["Parity & map keys", "AdaptCLIP/MRAD timed FP32; Subspace maps use earlier key", "FP16-matched timing; unified map key & live demo (Fresh benchmarks; Demo)"],
        ],
        "takeaway": "Completed Term-1 studies (selection, ablations, three seeds, contamination, T4 timing) are removed from the Term-2 backlog.",
        "notes": "Remaining four live limitations linked directly to the planned second-term tasks. Emphasize the twin-gap limitation explicitly: training uses aligned synthetic twins whereas real test references come from different physical parts under varied 3D pose and specular highlights.",
    })
    add({
        "id": "s36_gantt", "kind": "fig_full_caption", "sec_label": SEC5, "show_page": True,
        "title": "Second-Term Plan: 14-Week Ordered Roadmap",
        "figure": "gantt_term2_final.png",
        "caption": "Matches Thesis Fig. 5.1. Dashed arrows show dependencies; proposed team allocations & targets are future goals separate from achieved Term-1 results.",
        "notes": "Ordered 14-week roadmap moving from localisation and structural fixes through fresh benchmarks and conformal pass/fail calibration to grounded explanations and the live inspection demo.",
    })
    add({
        "id": "s37_term2_wps", "kind": "clean_table", "sec_label": SEC5, "show_page": True,
        "title": "Second-Term Planned Tasks & Proposed Success Targets",
        "headers": ["Planned Task (Weeks)", "Proposed Target / Deliverable (Not Yet Achieved)", "Proposed Owners*"],
        "col_widths": [3.1, 6.5, 2.6],
        "rows": [
            ["Localisation & multi-view (W1–W5)", "Close ≥ 50% of BTAD AUPRO & VisA P-AP gap; 3-seed report", "A. Tamer, Anwar*"],
            ["Structural defects (W3–W7)", "Spatial module on MVTec LOCO; transistor k = 1 > 94%", "Anwar, A. Tamer*"],
            ["Fresh sets & robustness (W4–W8)", "Zero-tuning Real-IAD & MVTec AD 2; KSDD fix; FP16 timing", "A. Ayman, Ezz*"],
            ["Pass/fail calibration (W6–W10)", "Conformal pass/fail threshold within ±2 pp of target α FPR", "Bassel*"],
            ["Grounded explanations (W8–W12)", "Map-grounded MLLM defect explanations evaluated on MMAD", "Anwar, Bassel*"],
            ["Inspection demo (W10–W14)", "Demo passing 6 checks (modes, overlay, gate, ≤ 250 ms, guards, errors)", "Full Team"],
        ],
        "highlight_rows": [5],
        "takeaway": "*Proposed Term-2 role allocations & acceptance criteria (distinct from the six demo acceptance checks detailed in Thesis §5.4).",
        "notes": "Clearly distinguishes the six planned second-term tasks from the six concrete inspection-demo acceptance checks detailed in Thesis Section 5.4, and keeps all targets labelled as proposed future goals.",
    })
    add({
        "id": "s38_references", "kind": "references", "sec_label": "REFERENCES", "show_page": True,
        "title": "Key References", "refs": REFERENCES,
        "notes": FULL_REFERENCES_NOTE,
    })
    add({
        "id": "s39_closing", "kind": "closing", "sec_label": "", "show_page": False,
        "title": "Thank You", "subtitle": "Questions & Discussion",
        "footer_line": f"{INSTITUTION}\n{DATE_STR}",
        "notes": "Thank the supervisor and examination committee and open the floor for questions.",
    })

    return slides


def build_and_audit(check_only: bool = False, manifest_out: Path | None = None) -> list[dict[str, Any]]:
    slides_data = build_slides()
    if check_only:
        assert len(slides_data) == 39, f"Expected 39 slides, got {len(slides_data)}"
        code_re = re.compile(r"\b(RQ[1-3]?|RQs|Q[1-3]|EXP-[A-Z0-9]+|WP[1-6]|L[1-7])\b")
        for s in slides_data:
            assert s.get("notes", "").strip(), f"Empty speaker notes on slide {s['index']} ({s['id']})"
            blob = json.dumps(s, ensure_ascii=False)
            assert not code_re.findall(blob), f"Tracking code leaked in slide {s['index']}: {code_re.findall(blob)}"
            assert "3-shot" not in blob.lower() and "good photo" not in blob.lower()
        print(f"PASS check-only: {len(slides_data)} slides validated against {THESIS_VALUES} (0 tracking codes, 39/39 notes).")
        return slides_data

    if TPL is not None and TPL.is_file():
        prs = Presentation(str(TPL))
        sldIdLst = prs.slides._sldIdLst
        for sldId in list(sldIdLst):
            prs.part.drop_rel(sldId.rId)
            sldIdLst.remove(sldId)
    else:
        prs = Presentation()
        prs.slide_width = Inches(20.0)
        prs.slide_height = Inches(11.25)
    blank = next((l for l in prs.slide_layouts if l.name.lower() == "blank" or len(l.shapes) == 0), prs.slide_layouts[-1])

    total = len(slides_data)
    for s in slides_data:
        slide = prs.slides.add_slide(blank)
        draw_bwg_chrome(Canvas(slide), s, total)
        RENDERERS[s["kind"]](Canvas(slide), s)
        slide.notes_slide.notes_text_frame.text = s.get("notes", "")

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved {OUT_PPTX} ({total} slides, {OUT_PPTX.stat().st_size/1e6:.2f} MB)")

    # Automated P24 effective-pt, P25 zero-box, zero-stock-JPEG, and clean-text audit
    with zipfile.ZipFile(OUT_PPTX) as zf:
        jpegs = [n for n in zf.namelist() if n.startswith("ppt/media/") and n.lower().endswith((".jpg", ".jpeg"))]
        assert not jpegs, f"Stock JPEG leaked: {jpegs}"

    prs2 = Presentation(str(OUT_PPTX))
    w_pt = prs2.slide_width.pt
    scale_to_eff = 960.0 / w_pt
    bad_terms = ["good photo", "pending", "teammate", "asset request", "staging", "comment p", "comment 4", "96.34", "87.98", "98.56", "98.21", "3-shot", "synced verbatim with thesis table 4.1", "validation closeout"]
    code_re = re.compile(r"\b(RQ[1-3]?|RQs|Q[1-3]|EXP-[A-Z0-9]+|WP[1-6]|L[1-7])\b")
    low_fonts = []
    word_counts = []
    for idx, sl in enumerate(prs2.slides, 1):
        sid = slides_data[idx - 1]["id"]
        kind = slides_data[idx - 1]["kind"]
        vis_words = 0
        all_txt = [sl.notes_slide.notes_text_frame.text]
        for sh in sl.shapes:
            if sh.has_text_frame:
                t = sh.text_frame.text.strip()
                all_txt.append(t)
                # Exclude bottom footer chrome (y > 6.95 in * 1.5 = 10.425 in) from essential font & word audit
                is_footer = (sh.top.inches > 10.35)
                if not is_footer:
                    vis_words += len(t.split())
                if not is_footer:
                    for p in sh.text_frame.paragraphs:
                        for r in p.runs:
                            if r.text.strip() and r.font.size is not None:
                                eff = r.font.size.pt * scale_to_eff
                                if eff < 17.95:
                                    low_fonts.append((idx, sid, round(eff, 1), r.text[:40]))
            if sh.has_table:
                for row in sh.table.rows:
                    for cell in row.cells:
                        ct = cell.text.strip()
                        all_txt.append(ct)
                        vis_words += len(ct.split())
                        for p in cell.text_frame.paragraphs:
                            for r in p.runs:
                                if r.text.strip() and r.font.size is not None:
                                    eff = r.font.size.pt * scale_to_eff
                                    if eff < 17.95:
                                        low_fonts.append((idx, sid, round(eff, 1), r.text[:40]))
        raw_joined = "\n".join(all_txt)
        joined = raw_joined.lower()
        for bt in bad_terms:
            if bt in joined:
                raise AssertionError(f"Forbidden/stale term {bt!r} found on slide {idx} ({sid})!")
        code_hits = code_re.findall(raw_joined)
        if code_hits:
            raise AssertionError(f"Tracking code(s) {code_hits} found on slide {idx} ({sid})!")
        word_counts.append((idx, sid, vis_words))

    assert not low_fonts, f"P24 violation (<18 effective pt essential text): {low_fonts[:10]}"
    print(f"PASS: 0 stock JPEGs, 0 forbidden/stale terms, 0 essential runs < 18.0 effective pt (canvas {w_pt:.0f} pt -> scale {scale_to_eff:.4f})!")
    print("Visible word counts (min / median / max):", min(x[2] for x in word_counts), sorted(x[2] for x in word_counts)[len(word_counts)//2], max(x[2] for x in word_counts))
    # Save slide manifest for Locator_Map & visual inspection
    manifest = [{"slide": s["index"], "id": s["id"], "title": s["title"], "kind": s["kind"], "visible_words": word_counts[i][2]} for i, s in enumerate(slides_data)]
    if manifest_out is not None:
        manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return slides_data


def main(argv: list[str] | None = None) -> int:
    global THESIS_VALUES, ASSETS, TPL, OUT_PPTX, KVASIR_AUPRO_DELTA
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--values", type=Path, default=THESIS_VALUES, help="Path to thesis/tables/values.tex")
    ap.add_argument("--assets-dir", type=Path, default=ASSETS, help="Directory holding the 28 slide PNG assets")
    ap.add_argument("--template", type=Path, default=None, help="Optional local path to the BWG PowerPoint template")
    ap.add_argument("--out", type=Path, default=OUT_PPTX, help="Output .pptx path")
    ap.add_argument("--kvasir-json", type=Path, default=None, help="Optional repro_414_kvasir_518_vs_256.json override")
    ap.add_argument("--manifest-out", type=Path, default=None, help="Optional output JSON manifest path")
    ap.add_argument("--check-only", action="store_true", help="Validate all 39 slides, values, and notes without writing PPTX")
    args = ap.parse_args(argv)
    THESIS_VALUES = args.values
    ASSETS = args.assets_dir
    TPL = args.template
    OUT_PPTX = args.out
    if args.kvasir_json is not None and args.kvasir_json.is_file():
        KVASIR_AUPRO_DELTA = json.loads(args.kvasir_json.read_text(encoding="utf-8"))["pooled_delta_256_minus_518"]["AUPRO@30"]
    build_and_audit(check_only=args.check_only, manifest_out=args.manifest_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
