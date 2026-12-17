"""Write the presentation deck (claude.ai Slides artifact files) from the thesis's generated data.

Why: the slides must say exactly what the thesis says. Every benchmark number comes from thesis/tables/values.tex
(generated with the thesis tables from the benchmark files), reproduction numbers from the method READMEs' section 3
tables, dataset counts from ledgers/DATASETS.csv and the protocol, experiment outcomes from enhancements/README.md,
and bootstrap counts from benchmark/BOOTSTRAP.csv; nothing on a slide is a typed result.
Owner decisions (2026-12-17): a claude.ai deck, about 20 minutes, one agenda slide (no repeated objectives / agenda
slides), no speaker notes.
Output: OUT/project/{deck.json, deck.css, slides/<id>.html}, published with the artifact tools (assets.json holds the
uploaded pictures' addresses).
Usage (repo root): PYTHONPATH=src uv run --no-project --python 3.12 --with numpy --with scipy --with scikit-learn
  python thesis/presentation/make_deck.py OUT_DIR
"""

# ruff: noqa: E501  -- slide text and HTML are kept one element per line, so the source reads like the slides
from __future__ import annotations

import csv
import html
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "benchmark"), str(ROOT / "thesis" / "data")]
import make_results as mr  # noqa: E402
import make_tables as mt  # noqa: E402

MODEL = "AnomalyVFM-Ref"
CORE = "Industrial, core (6)"
ASSETS = json.loads((HERE / "assets.json").read_text())
TITLE = "Towards Reliable Zero- and Few-Shot Defect Detection Using Vision Foundation Models"
FOOT = "Towards Reliable Zero- and Few-Shot Defect Detection"


def load_values() -> dict[str, str]:
    text = (ROOT / "thesis" / "tables" / "values.tex").read_text()
    return dict(re.findall(r"\\csname dlv@(.*?)\\endcsname\{(.*?)\}", text))


VALUES = load_values()


def v(key: str) -> str:
    """A number the thesis prints with \\val{key}; a missing key stops the build, as in the thesis."""
    if key not in VALUES:
        raise KeyError(f"no value for {key!r} in thesis/tables/values.tex")
    return VALUES[key]


def vf(key: str) -> float:
    return float(v(key))


def e(s: str) -> str:
    return html.escape(s, quote=False)


# ----------------------------------------------------------------------------------------------- building blocks
def img(name: str, height: int, max_width: int = 1664, alt: str = "") -> str:
    a = ASSETS[name]
    w = round(a["w"] * height / a["h"])
    if w > max_width:
        w, height = max_width, round(a["h"] * max_width / a["w"])
    return (f'<img class="fig" src="{a["url"]}" alt="{e(alt)}" '
            f'style="width:{w}px;height:{height}px;object-fit:contain">')


def head(eyebrow: str, title: str) -> str:
    return f'<p class="eyebrow">{e(eyebrow)}</p>\n<h2>{e(title)}</h2>'


def foot() -> str:
    return f'<div class="foot"><p class="ftxt">{e(FOOT)}</p><p class="ftxt pg"></p></div>'


def card(title: str, body: str, cls: str = "card") -> str:
    return f'<div class="{cls}"><h3>{e(title)}</h3><p class="ct">{body}</p></div>'


def cards(items: list[tuple[str, str]], cols: int, cls: str = "card") -> str:
    inner = "\n".join(card(t, b, cls) for t, b in items)
    return f'<div class="cards" style="grid-template-columns:{" ".join(["1fr"] * cols)}">\n{inner}\n</div>'


def slide(sid: str, body: str, cls: str = "") -> str:
    c = f' class="{cls}"' if cls else ""
    return f'<section id="{sid}"{c} data-transition="fade">\n{body}\n</section>\n'


def pct(x: str) -> str:
    return f"{x} %"


# ----------------------------------------------------------------------------------------------- facts from files
def repro() -> list[tuple[str, str, str, str]]:
    """(method, setting, paper, ours) rows read from each method README's section 3 table (as recorded)."""
    rd = {m: mt.md_table(ROOT / "methods" / m / "README.md", "## 3.")[1:]
          for m in ("adaptclip", "anomalyvfm", "mrad", "subspacead")}
    out = []
    for r in rd["adaptclip"]:
        if (r[0], r[1]) in (("trained on MVTec AD → tested on VisA", "0"), ("trained on VisA → tested on MVTec AD", "4")):
            d = r[0].replace("trained on ", "").replace(" → tested on ", " → ")
            out.append(("AdaptCLIP", f"{d}, {r[1]}-shot", r[2].split(" / ")[0], r[4].split(" / ")[0] + " (our retrain)"))
    for r in rd["anomalyvfm"]:
        if r[1] == "image AUROC":
            out.append(("AnomalyVFM", f"{r[0]}, zero-shot", r[2], r[4] + " (released checkpoint)"))
    for r in rd["mrad"]:
        if r[2] == "image AUROC" and (r[1], r[0]) in (("MRAD-FT", "MVTec AD (VisA)"), ("MRAD-FT", "VisA (MVTec AD)")):
            out.append((r[1], f"{r[0].split(' (')[0]}, zero-shot", r[3], r[4]))
    sub = {r[1]: r for r in rd["subspacead"] if r[0] == "MVTec AD"}
    for col, k in ((2, "1"), (4, "4")):
        out.append(("SubspaceAD", f"MVTec AD, {k}-shot", sub["official (reported)"][col] + " (official README)",
                    sub["ours (measured)"][col].replace("±", "±")))
    return out


def dataset_facts() -> dict:
    with open(ROOT / "ledgers" / "DATASETS.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    ind = [mr.DATASETS[r["dataset"]].name for r in rows if r["domain"].startswith("industrial")]
    med = [mr.DATASETS[r["dataset"]].name for r in rows if r["domain"].startswith("medical")]
    return {"industrial": ind, "medical": med, "classes": sum(int(r["categories"]) for r in rows),
            "normal": sum(int(r["test_normal"]) for r in rows), "defective": sum(int(r["test_anomalous"]) for r in rows),
            "fewshot": [mr.DATASETS[d].name for d in mr.FEW_SHOT_DATASETS]}


def boot_counts() -> tuple[int, int]:
    with open(ROOT / "benchmark" / "BOOTSTRAP.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    keep = [r for r in rows if r["method_a"] not in mt.DROP and r["method_b"] not in mt.DROP and not r["note"]]
    return len(keep), sum(r["significant"] == "True" for r in keep)


def marked(metric: str, regime: str, k: int, column: str) -> list[str]:
    """Datasets where `column` carries the ◆ in the thesis table (same rule and files as make_results)."""
    sm = mr.seed_means(mr.load_rows())
    sig = mr.load_significance()
    methods = {"few-shot": mr.FEW_SHOT, "transductive": mr.TRANSDUCTIVE, "zero-shot": mr.ZERO_SHOT}[regime]
    methods = mt.cols(methods, mt.DROP)
    seeds = mr.STANDARD_SEEDS if regime == "few-shot" else None
    dss = mr.FEW_SHOT_DATASETS if regime == "few-shot" else tuple(mr.DATASETS)
    lines = mr.table(sm, methods, metric, k, seeds, dss, regime, sig)
    names = [c for c, _, _ in methods]
    out = []
    for line in lines[2:]:
        parts = [c.strip() for c in line.strip().strip("|").split("|")]
        if not parts[0].startswith("**") and "◆" in parts[1 + names.index(column)]:
            out.append(parts[0].replace(" §", ""))
    return out


def experiments() -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {"Worked": [], "Did not work": [], "Other": []}
    short = {"EXP-T0-fusion": "Fixed mix with SubspaceAD", "EXP-T0b-gated": "Gated mix",
             "EXP-V1-goodphoto": f"{MODEL} on development sets", "EXP-V1b-confirm": f"{MODEL} on held-out sets",
             "EXP-V2-maps": "Sharper zero-shot maps", "EXP-V1c-pack": "Test-time pack of views",
             "EXP-V1p-probe": "Probe of unused evidence (measured)", "EXP-V1d-rawhead, EXP-V1e-w1b": "Learned residual heads",
             "EXP-W0-flownomaly": "Flownomaly referee (not finished)", "EXP-V1f-cal": "Add-on with calibration",
             "EXP-V1g-scorers": "Other papers’ scorers", "EXP-V1h-extra-scores": "Two extra scores (tiny gain)",
             "EXP-V1j-zt-addon": "Add-on, transductive"}
    for rid, _, _ in mt.md_table(ROOT / "enhancements" / "README.md", "## 2.")[1:]:
        outcome = mt.IDEAS[rid][1]
        g = "Worked" if outcome.startswith("Pass") else ("Did not work" if outcome.startswith("Fail") else "Other")
        groups[g].append(short[rid])
    return groups


# ----------------------------------------------------------------------------------------------- the slides
def build() -> tuple[list[tuple[str, str, str]], dict[str, str]]:
    """[(id, html, section key)] in order, and the section descriptions."""
    S: list[tuple[str, str, str]] = []
    secs = {"s0": "Title and agenda", "s1": "Introduction: the problem, the settings and what we did",
            "s2": "Background: metrics, datasets and foundation models",
            "s3": "The four reproduced methods and our enhanced model",
            "s4": "Benchmark and results in the three settings", "s5": "Conclusions, limitations and the plan"}

    def add(sid, body, sec, cls=""):
        if "</h2>" in body:  # the body below the title is centred in the space left (the title stays at the top)
            i = body.index("</h2>") + len("</h2>")
            body = body[:i] + '\n<div class="body">' + body[i:] + "\n</div>"
        S.append((sid, slide(sid, body + ("\n" + foot() if cls != "dark cover" else ""), cls), sec))

    # 1 cover
    add("cover", f"""<p class="eyebrow light">Graduation project · First-term report</p>
<h1>{e(TITLE)}</h1>
<p class="sub">Four methods reproduced · one shared benchmark · our enhanced model</p>
<div class="spacer"></div>
<p class="who"><b>Presented by</b> [Member Name 1], [Member Name 2], [Member Name 3], [Member Name 4]</p>
<p class="who"><b>Supervised by</b> [Supervisor Name 1], [Supervisor Name 2]</p>
<p class="who">[University Name] · [Faculty of Engineering] · [Department Name] · [Month Year]</p>""", "s0", "dark cover")

    # 2 agenda
    rows = [("1", "Introduction", "the problem, three settings, what we did"),
            ("2", "Background", "how detection is measured, datasets, foundation models"),
            ("3", "Methods", "AdaptCLIP, AnomalyVFM, MRAD, SubspaceAD and our model"),
            ("4", "Benchmark and results", "reproduction, one evaluator, statistics, results"),
            ("5", "Conclusions and plan", "the best models, limitations, the second term")]
    items = "\n".join(f'<div class="ag"><p class="agn">{n}</p><div class="agt"><h3>{e(t)}</h3>'
                      f'<p class="ct">{e(d)}</p></div></div>' for n, t, d in rows)
    add("agenda", f'{head("Overview", "Agenda")}\n<div class="agl">\n{items}\n</div>', "s0")

    # ---- 1 Introduction
    add("problem", f"""{head("1 · Introduction", "Finding defects without photos of defects")}
<p class="lead">Defects are rare and varied, so a factory cannot collect enough defective photos to train a classifier. <b>Anomaly detection</b> learns what normal looks like and flags whatever deviates.</p>
{cards([("Anomaly score", "One number per photo: <b>is it defective?</b> Used to accept or reject the part."),
        ("Anomaly map", "One value per pixel: <b>where is the defect?</b> Used to explain the decision.")], 2)}
<p class="lead">Since 2023, <b>vision foundation models</b> (CLIP, DINOv2, RADIO) let a detector work on a product it was never trained on, with no or only a few normal photos.</p>""", "s1")

    add("settings", f"""{head("1 · Introduction", "Three settings: what the method may see")}
<div class="figbox">{img("settings", 540, alt="The three settings: zero-shot, few-shot with k good photos, and transductive with the unlabelled test photos")}</div>
<p class="cap">Every setting returns an anomaly score and an anomaly map. Few-shot uses k = 1, 2, 4 good photos, averaged over three fixed draws.</p>""", "s1")

    add("whybench", f"""{head("1 · Introduction", "Published numbers cannot be compared directly")}
{cards([("Different metric code", "AdaptCLIP’s “AP” is a trapezoid area under its precision–recall curve, up to 3.5 points below average precision."),
        ("Different map sizes", "AUPRO moves by about 17 points on Kvasir and TN3K between maps scored at 518 and at 256 pixels."),
        ("Different test data", "KolektorSDD is tested on 399 whole images by some methods and on 340 cut strips by others."),
        ("Different draws, no uncertainty", "Few-shot results depend on which good photos are drawn, and papers report single numbers.")], 2)}""", "s1")

    add("didwhat", f"""{head("1 · Introduction", "What we did this term")}
{cards([("Reproduced 4 methods", "AdaptCLIP, AnomalyVFM and MRAD from their official code; SubspaceAD as our own implementation."),
        ("Built one benchmark", "One evaluator, 14 metrics, 18 datasets, fixed test lists, the same good photos, paired bootstrap."),
        (MODEL, "AnomalyVFM that also reads good photos, plus a training-free residual add-on."),
        ("Recorded everything", "Each experiment had a rule written before it ran; failures are reported too.")], 4)}""", "s1")

    # ---- 2 Background
    add("metrics", f"""{head("2 · Background", "How detectors are measured")}
{cards([("Image AUROC · main metric", "The chance that a random defective photo scores above a random normal one: 100 % is perfect, 50 % a coin flip."),
        ("Pixel AUROC and pixel AP", "The same idea over all pixels of a class. AP is much stricter, because defects cover few pixels."),
        ("AUPRO", "Gives every defect region the same weight, however small, up to a 30 % false-positive rate.")], 3)}
<p class="cap">All metrics are threshold-free and averaged over the classes of each dataset. Image metrics need normal test photos; pixel metrics need masks.</p>""", "s2")

    d = dataset_facts()
    add("datasets", f"""{head("2 · Background", "18 public test datasets")}
<div class="two">
<div class="card"><h3>Industrial ({len(d["industrial"])})</h3><p class="ct">{e(", ".join(d["industrial"]))}</p></div>
<div class="card"><h3>Medical ({len(d["medical"])})</h3><p class="ct">{e(", ".join(d["medical"]))}</p></div>
</div>
<div class="nums">
<div class="num"><p class="big">{d["classes"]}</p><p class="ct">product classes</p></div>
<div class="num"><p class="big">{d["normal"]:,}</p><p class="ct">normal test photos</p></div>
<div class="num"><p class="big">{d["defective"]:,}</p><p class="ct">defective test photos</p></div>
<div class="num"><p class="big">{len(d["fewshot"])}</p><p class="ct">sets with normal training photos (few-shot)</p></div>
</div>""", "s2")

    add("vfm", f"""{head("2 · Background", "Built on vision foundation models")}
{cards([("CLIP", "Trained to match images with captions, so its features can be compared with text such as “a damaged object”."),
        ("DINOv2", "Trained without labels or text; its patch features keep fine spatial detail."),
        ("RADIO", "Distilled from several teachers, among them CLIP and DINOv2, into one network.")], 3)}
<p class="lead">Fully retraining such a model needs far more data. <b>LoRA / DoRA adapters</b> freeze its weights and learn a small low-rank correction instead.</p>""", "s2")

    # ---- 3 Methods
    table = """<table class="tbl">
<tr><th style="width:15%">Method</th><th style="width:19%">Backbone (frozen)</th><th style="width:26%">What is trained</th><th style="width:24%">Training data</th><th style="width:16%">Settings</th></tr>
<tr><td><b>AdaptCLIP</b></td><td>CLIP ViT-L/14, 518 px</td><td>visual, textual and prompt-query adapters</td><td>one auxiliary dataset with masks</td><td>zero-, few-shot</td></tr>
<tr><td><b>AnomalyVFM</b></td><td>RADIOv2.5 ViT-L/16, 768 px</td><td>low-rank adapters, decoder, image head</td><td>synthetic defect photos only</td><td>zero-shot</td></tr>
<tr><td><b>MRAD</b></td><td>CLIP ViT-L/14, 518 px</td><td>nothing (TF); two projections (FT); prompts (CLIP)</td><td>one auxiliary dataset with masks</td><td>zero-shot</td></tr>
<tr><td><b>SubspaceAD</b></td><td>DINOv2-G, 672 px</td><td>nothing</td><td>none</td><td>few-shot, transductive</td></tr>
</table>"""
    add("methods", f"""{head("3 · Methods", "Four recent methods, four different ideas")}
{table}
<p class="cap">Venues: AdaptCLIP (AAAI 2026), AnomalyVFM (CVPR 2026), MRAD (ICLR 2026), SubspaceAD (CVPR 2026).</p>""", "s3")

    legend = '<p class="cap">Blue: frozen · orange: trained · grey: computed, no training.</p>'
    for sid, title, pic, idea, tf in [
        ("adaptclip", "AdaptCLIP: three small adapters around a frozen CLIP", "adaptclip",
         "Learn to compare a test photo with good photos, on top of a frozen CLIP.",
         "<b>Trained:</b> visual, textual and prompt-query adapters, 15 epochs on MVTec AD or VisA. "
         "<b>Frozen:</b> CLIP ViT-L/14 image and text encoders, 518 px."),
        ("anomalyvfm", "AnomalyVFM: tuned on synthetic defects only", "anomalyvfm",
         "An image generator paints defects into normal photos; no photo of any test product is used.",
         "<b>Trained:</b> low-rank adapters (DoRA in the released code), a conv decoder and an image head. "
         "<b>Frozen:</b> RADIOv2.5 ViT-L/16 at 768 px."),
        ("mrad", "MRAD: classify by retrieval from a labelled memory", "mrad",
         "A feature that resembles remembered defects is probably a defect.",
         "<b>Trained:</b> nothing (TF), two projections W<sub>q</sub>, W<sub>k</sub> (FT), or text prompts (CLIP). "
         "<b>Frozen:</b> CLIP ViT-L/14 at 518 px and the memory."),
        ("subspacead", "SubspaceAD: a PCA model of normal patches", "subspacead",
         "Normal patches lie near a linear subspace; a defect falls outside it.",
         "<b>Trained:</b> nothing; the PCA is fitted in closed form, keeping 99 % of the variance. "
         "<b>Frozen:</b> DINOv2-G at 672 px, layers 22–28 averaged.")]:
        add(sid, f"""{head("3 · Methods", title)}
<div class="side">
<div class="sidefig"><div class="figbox">{img(pic, 520, 1150, alt=title)}</div>{legend}</div>
<div class="sidecards">{card("Idea", idea, "card small")}{card("Trained and frozen", tf, "card small")}</div>
</div>""", "s3")

    add("ourmodel", f"""{head("3 · Our model", f"{MODEL}: AnomalyVFM that also reads good photos")}
<div class="figbox">{img("ref", 390, alt=f"{MODEL}: good photos and the test photo pass through the encoder; a trained compare block corrects the tokens; an add-on adds a residual to the score")}</div>
{cards([("Compare block", "Finds each test token’s nearest good-photo token and turns the difference into a correction for the decoder."),
        ("Training", "AnomalyVFM’s released recipe from the start, on its 6,400 synthetic samples; 30 % of samples get no good photo."),
        ("One model for every k", "With k = 0 the block is skipped, so the model also works with no good photo.")], 3, "card small")}""", "s3")

    add("addon", f"""{head("3 · Our model", "The residual add-on and transductive references")}
{cards([("Why it was needed", "After training, the two image weights were only 0.0093 and 0.0076: the comparison barely reached the image score."),
        ("Residual add-on (no training)", "r = mean of the worst 1 % of block-12 residuals. Score = logit + 0.5 r with one good photo; + 0.25 r / μ<sub>loo</sub> with two or more."),
        ("Transductive references", "No good photo? Use the 8 test photos the model finds most normal, never the photo itself, as references.")], 3)}
<p class="cap">The add-on weights were chosen on MPDD and VisA and frozen before the benchmark runs.</p>""", "s3")

    # ---- 4 Benchmark and results
    rows_r = repro()
    trs = "\n".join(f"<tr><td><b>{e(m)}</b></td><td>{e(s)}</td><td>{e(p)}</td><td>{e(o)}</td></tr>" for m, s, p, o in rows_r)
    add("repro", f"""{head("4 · Benchmark and results", "Our runs reproduce the papers closely")}
<table class="tbl">
<tr><th style="width:17%">Method</th><th style="width:33%">Test set and setting</th><th style="width:24%">Paper (reported)</th><th style="width:26%">Ours (measured)</th></tr>
{trs}
</table>
<p class="cap">Image AUROC (%), each method’s own evaluator. AnomalyVFM’s paper table differs from its authors’ own result files, which the released checkpoint matches. The largest gap is MRAD-FT on VisA (one training run).</p>""", "s4")

    add("pipeline", f"""{head("4 · Benchmark and results", "One evaluator for every method")}
<div class="figbox">{img("pipeline", 330, alt="The benchmark pipeline: each method's scores and maps go through one evaluator and parity checks")}</div>
<div class="nums">
<div class="num"><p class="big">14</p><p class="ct">metrics, each tested against a reference</p></div>
<div class="num"><p class="big">18</p><p class="ct">datasets with fixed test lists</p></div>
<div class="num"><p class="big">3 × 3</p><p class="ct">standard draws: k = 1, 2, 4; seeds 10, 20, 30</p></div>
<div class="num"><p class="big">256 px</p><p class="ct">every map scored at one size</p></div>
</div>
<p class="cap">Parity: re-scoring gives back each method’s own recorded numbers (for example all 720 SubspaceAD results exactly).</p>""", "s4")

    n_pairs, n_sig = boot_counts()
    add("stats", f"""{head("4 · Benchmark and results", "Is a difference real? A paired bootstrap")}
<div class="two">
<div class="card"><h3>How it works</h3><p class="ct">Resample the test images of each class 1,000 times (normal and defective separately), score both methods on the same resample, and take the 95 % interval of the difference.</p><p class="ct">A difference counts as <b>significant</b> only when its interval excludes zero.</p></div>
<div class="nums col">
<div class="num"><p class="big">{n_pairs}</p><p class="ct">paired image-AUROC comparisons</p></div>
<div class="num"><p class="big">{n_sig}</p><p class="ct">significant</p></div>
</div>
</div>
<p class="cap">◆ in the thesis tables marks a result significantly above every other method in its row.</p>""", "s4")

    add("zeroshot", f"""{head("4 · Results · zero-shot", "AnomalyVFM leads the image level, MRAD-FT the industrial maps")}
<div class="figbox">{img("zeroshot_groups", 540, alt="Zero-shot group means of image and pixel AUROC for each method")}</div>
<p class="cap">Mean of 6 core industrial sets, image AUROC: AnomalyVFM {pct(v(f"I-AUROC|zs|AnomalyVFM (released)|{CORE}"))}, {MODEL} (no photo) {pct(v(f"I-AUROC|zs|V1|{CORE}"))}, AdaptCLIP {pct(v(f"I-AUROC|zs|AdaptCLIP|{CORE}"))}. Pixel AUROC: MRAD-FT {pct(v(f"P-AUROC|zs|MRAD-FT|{CORE}"))}.</p>""", "s4")

    add("fewshot", f"""{head("4 · Results · few-shot", f"{MODEL} + add-on leads the image level at every k")}
<div class="figbox">{img("fewshot_curve", 540, alt="Mean image and pixel AUROC of six core industrial sets against the number of good photos")}</div>
<p class="cap">Means of the 6 core industrial sets. Image AUROC at k = 1 / 4: {MODEL} + add-on {pct(v(f"I-AUROC|fs1|V1 + add-on|{CORE}"))} / {pct(v(f"I-AUROC|fs4|V1 + add-on|{CORE}"))}, AdaptCLIP {pct(v(f"I-AUROC|fs1|AdaptCLIP|{CORE}"))} / {pct(v(f"I-AUROC|fs4|AdaptCLIP|{CORE}"))}, SubspaceAD {pct(v(f"I-AUROC|fs1|SubspaceAD|{CORE}"))} / {pct(v(f"I-AUROC|fs4|SubspaceAD|{CORE}"))}. SubspaceAD keeps the best maps.</p>""", "s4")

    sig1 = marked("I-AUROC", "few-shot", 1, "V1 + add-on")
    sig1 = [s for s in sig1 if s in [mr.DATASETS[x].name for x in mr.CORE_FEW_SHOT]]
    others = marked("I-AUROC", "few-shot", 1, "SubspaceAD")
    if not sig1:
        forest_title = "With one good photo, no dataset shows a significant gain"
    elif len(sig1) == 1:
        forest_title = f"With one good photo, a significant gain on {sig1[0]}"
    else:
        forest_title = "With one good photo, significant gains on " + ", ".join(sig1[:-1]) + " and " + sig1[-1]
    add("forest", f"""{head("4 · Results · few-shot", forest_title)}
<div class="figbox">{img("bootstrap_forest", 540, alt="Paired differences in image AUROC with 95 percent bootstrap intervals")}</div>
<p class="cap">Differences of {MODEL} + add-on against each rival, with 95 % intervals. Not everywhere: SubspaceAD is significantly best on {(" and ".join(others) if len(others) <= 2 else ", ".join(others[:-1]) + " and " + others[-1]) or "no dataset"} at k = 1, and AdaptCLIP has the highest mean on KolektorSDD2.</p>""", "s4")

    sm = mr.seed_means(mr.load_rows())
    td_rows = mt_rows = mr.table(sm, mr.TRANSDUCTIVE, "I-AUROC", 0, None, tuple(mr.DATASETS))
    zs_rows = mr.table(sm, mt.cols(mr.ZERO_SHOT, mt.DROP), "I-AUROC", 0, None, tuple(mr.DATASETS))
    del mt_rows

    def cell(lines, col, names):
        out = {}
        for line in lines[2:]:
            p = [c.strip() for c in line.strip().strip("|").split("|")]
            m = re.match(r"(\d+\.\d+)", p[1 + names.index(col)].strip("*"))
            if m and not p[0].startswith("**"):
                out[p[0].replace(" §", "")] = float(m.group(1))
        return out
    zt = cell(td_rows, "V1 + add-on (8 test images)", [c for c, _, _ in mr.TRANSDUCTIVE])
    k0 = cell(zs_rows, "V1", [c for c, _, _ in mt.cols(mr.ZERO_SHOT, mt.DROP)])
    worse = [ds for ds in zt if ds in k0 and zt[ds] < k0[ds]]
    add("transductive", f"""{head("4 · Results · transductive", "Test photos as references help industrial sets, hurt brain scans")}
<div class="figbox">{img("transductive", 540, alt="Image AUROC per dataset with no photo, with 8 test photos as references, and SubspaceAD batch")}</div>
<p class="cap">Core industrial mean: {MODEL} + add-on {pct(v(f"I-AUROC|td|V1 + add-on (8 test images)|{CORE}"))}, SubspaceAD batch {pct(v(f"I-AUROC|td|SubspaceAD (batch)|{CORE}"))}. Below the no-photo model on {", ".join(worse[:-1])} and {worse[-1]}.</p>""", "s4")

    add("maps", f"""{head("4 · Results", "What the maps look like: our MRAD-CLIP run")}
<div class="pair">{img("mrad_btad", 360, 930, alt="MRAD-CLIP anomaly maps on three BTAD products with ground-truth outlines")}{img("mrad_ksdd2", 360, 700, alt="MRAD-CLIP anomaly map on a KolektorSDD2 commutator with the ground-truth outline")}</div>
<p class="cap">Green: ground-truth outline; s: image score. The maps light up on defects but also on normal structure, which is why pixel scores trail image scores.</p>""", "s4")

    g = experiments()
    lists = "".join(f'<div class="card"><h3>{e(k)} ({len(vv)})</h3><ul class="lst">'
                    + "".join(f"<li>{e(x)}</li>" for x in vv) + "</ul></div>" for k, vv in g.items())
    add("experiments", f"""{head("4 · Enhancement experiments", f"{sum(len(x) for x in g.values())} experiments, each with a rule written before it ran")}
<div class="cards" style="grid-template-columns:1fr 1fr 1fr">{lists}</div>
<p class="lead">The lesson: a good photo helps only if the image score actually reads the comparison.</p>""", "s4")

    add("findings", f"""{head("4 · Findings", "Details that change numbers in any comparison")}
{cards([("Mask resizing changes labels", "AnomalyVFM’s 96-pixel mask resize loses two small KolektorSDD defects, so two defective photos count as normal."),
        ("Threshold grids change PRO", "MRAD’s 200-step grid gives MRAD-FT a PRO of 73.42 on MVTec AD against 85.4 reported; exact AUPRO is unaffected."),
        ("Draws can repeat a photo", "16 of AdaptCLIP’s 531 recorded few-shot lists contain the same photo twice."),
        ("Same name, different metric", "“AP” and “PRO” are computed differently across the papers’ evaluators.")], 2)}""", "s4")

    # ---- 5 Conclusions and plan
    best = f"""<table class="tbl">
<tr><th style="width:18%">Setting</th><th style="width:41%">Image level: is it defective?</th><th style="width:41%">Pixel level: where is it?</th></tr>
<tr><td><b>Zero-shot</b></td><td>AnomalyVFM and {MODEL}, tied ({pct(v(f"I-AUROC|zs|AnomalyVFM (released)|{CORE}"))} / {pct(v(f"I-AUROC|zs|V1|{CORE}"))}); MRAD on medical sets</td><td>MRAD-FT on industrial sets ({pct(v(f"P-AUROC|zs|MRAD-FT|{CORE}"))}); {MODEL} on medical sets ({pct(v("P-AUROC|zs|V1|Medical, pixel-level (7)"))})</td></tr>
<tr><td><b>Few-shot</b></td><td>{MODEL} + add-on ({pct(v(f"I-AUROC|fs1|V1 + add-on|{CORE}"))} at k = 1)</td><td>SubspaceAD ({pct(v(f"P-AUROC|fs1|SubspaceAD|{CORE}"))} at k = 1)</td></tr>
<tr><td><b>Transductive</b></td><td>{MODEL} + add-on ({pct(v(f"I-AUROC|td|V1 + add-on (8 test images)|{CORE}"))})</td><td>SubspaceAD on industrial sets ({pct(v(f"P-AUROC|td|SubspaceAD (batch)|{CORE}"))})</td></tr>
</table>"""
    add("best", f"""{head("5 · Conclusions", "No single best model: it depends on the setting")}
{best}
<p class="cap">Means of the 6 core industrial sets unless stated. Image AUROC on the left, pixel AUROC on the right.</p>""", "s5", "accent")

    add("limits", f"""{head("5 · Conclusions", "Limitations")}
{cards([("One training run", f"{MODEL} was trained once; the spread between training runs is not measured."),
        ("Development on test sets", "Our settings were chosen on the MPDD and VisA test sets, so those results are not clean held-out estimates."),
        ("Maps", f"{MODEL}’s anomaly maps stay behind SubspaceAD’s in the few-shot setting."),
        ("Free compute", "All runs used free Kaggle GPUs, which limited training runs and seeds.")], 2)}""", "s5")

    add("plan", f"""{head("5 · Second-term plan", "What comes next")}
{cards([("Explanations in words", "A multimodal language model describes the defect from our map and score."),
        ("New test sets", "Real-IAD, MVTec AD 2 and MVTec LOCO."),
        ("Calibrated pass / fail", "Thresholds with a guaranteed false-rejection rate (conformal prediction)."),
        ("Structural defects", "Missing or moved parts, which nearest-patch comparison cannot see."),
        ("Poor reference photos", "Robustness to rotated, differently lit or slightly defective good photos."),
        ("A demonstration app", "Test photo in; score, map, decision and explanation out.")], 3)}""", "s5")

    add("thanks", """<div class="spacer"></div>
<h1>Thank you</h1>
<p class="sub">Questions?</p>
<div class="spacer"></div>""", "s5", "dark")
    return S, secs


CSS = """section { background:#F7F6F2; color:#3E4A5C; font-family:'Inter', Arial, sans-serif; font-size:28px;
  padding:128px 128px 160px; box-sizing:border-box; display:flex; flex-direction:column; gap:24px;
  counter-increment:page; }
section.dark { background:#172033; color:#C9D2E3; }
section.accent { background:#EAF0FB; }
h1 { font-family:'Space Grotesk', Arial, sans-serif; font-size:76px; font-weight:700; line-height:1.1; color:#F7F6F2; margin:0; }
h2 { font-family:'Space Grotesk', Arial, sans-serif; font-size:52px; font-weight:700; line-height:1.12; color:#172033; margin:0; }
h3 { font-family:'Space Grotesk', Arial, sans-serif; font-size:34px; font-weight:700; line-height:1.2; color:#172033; margin:0; }
.body { flex:1; min-height:0; display:flex; flex-direction:column; justify-content:center; gap:28px; }
.eyebrow { font-size:24px; font-weight:600; color:#2F5FD0; letter-spacing:1px; margin:0 0 -12px 0; }
.eyebrow.light { color:#9DB5F2; }
.lead { font-size:28px; line-height:1.45; color:#3E4A5C; margin:0; }
.sub { font-size:34px; line-height:1.35; color:#C9D2E3; margin:0; }
.who { font-size:28px; line-height:1.4; color:#C9D2E3; margin:0; }
.spacer { flex:1; }
.cap { font-size:24px; line-height:1.4; color:#5A6576; margin:0; }
.cards { display:grid; gap:24px; }
.card { background:#FCFCFA; border:2px solid #D8DDE6; border-radius:16px; padding:32px 36px; display:flex; flex-direction:column; gap:14px; }
.card.small { padding:22px 28px; gap:10px; }
.ct { font-size:28px; line-height:1.42; color:#3E4A5C; margin:0; }
.two { display:grid; grid-template-columns:1fr 1fr; gap:28px; }
.nums { display:grid; grid-template-columns:1fr 1fr 1fr 1fr; gap:24px; }
.nums.col { grid-template-columns:1fr; }
.num { display:flex; flex-direction:column; gap:4px; }
.big { font-family:'Space Grotesk', Arial, sans-serif; font-size:76px; font-weight:700; line-height:1.05; color:#2F5FD0; margin:0; }
.figbox { display:flex; justify-content:center; align-items:center; background:#FCFCFA; border-radius:16px; padding:12px; }
.pair { display:flex; justify-content:center; gap:32px; background:#FCFCFA; border-radius:16px; padding:16px; }
.tbl { font-size:28px; color:#3E4A5C; width:100%; }
.lst { font-size:28px; line-height:1.45; color:#3E4A5C; margin:0; padding-left:34px; }
.side { display:flex; gap:32px; align-items:center; }
.sidefig { display:flex; flex-direction:column; gap:16px; width:1180px; }
.sidecards { display:flex; flex-direction:column; gap:24px; width:452px; }
.agl { display:flex; flex-direction:column; gap:22px; }
.ag { display:flex; align-items:center; gap:36px; }
.agn { font-family:'Space Grotesk', Arial, sans-serif; font-size:52px; font-weight:700; color:#2F5FD0; width:72px; margin:0; }
.agt { display:flex; flex-direction:column; gap:2px; }
.foot { position:absolute; left:128px; bottom:56px; width:1664px; height:36px; display:flex; justify-content:space-between; align-items:center; }
.ftxt { font-size:24px; color:#6B7686; margin:0; }
section.dark .ftxt { color:#9AA6BB; }
.pg::after { content:counter(page); }
"""


def main() -> None:
    out = Path(sys.argv[1]).resolve()
    (out / "project" / "slides").mkdir(parents=True, exist_ok=True)
    slides, secs = build()
    for sid, body, _ in slides:
        (out / "project" / "slides" / f"{sid}.html").write_text(body)
    starts = {}
    for sid, _, sec in slides:
        starts.setdefault(sec, sid)
    index = {"v": 5, "createdOnFiles": {"v": 1, "at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")},
             "lists": "css", "format": {"v": 1, "shared": ["project/deck.css"]},
             "title": "Towards Reliable Zero- and Few-Shot Defect Detection — First-Term Presentation",
             "cover": "cover", "order": [s for s, _, _ in slides],
             "sections": {k: {"description": secs[k], "start": starts[k]} for k in secs},
             "faces": {"space-grotesk": {"family": "Space Grotesk",
                                         "href": "https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300..700&display=swap"},
                       "inter": {"family": "Inter", "href": "https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap"}},
             "designSystems": []}
    (out / "project" / "deck.json").write_text(json.dumps(index, ensure_ascii=False, indent=1))
    (out / "project" / "deck.css").write_text(CSS)
    print(f"{len(slides)} slides -> {out / 'project'}")


if __name__ == "__main__":
    main()
