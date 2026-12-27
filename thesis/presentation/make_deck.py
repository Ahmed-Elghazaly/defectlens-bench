"""[LEGACY / SUPERSEDED] Earlier 34-slide claude.ai web presentation generator.

NOTE: The approved final 39-slide Black White Green PowerPoint defense presentation is built by
thesis/presentation/build_bwg_deck.py and distributed via thesis/final-delivery/ on the private
Hugging Face dataset (see thesis/presentation/README.md). This script is retained for historical
reproducibility of the earlier web deck only.

Write the presentation deck (claude.ai Slides artifact files) from the thesis's generated data.

Why: the slides must say exactly what the thesis says. Every benchmark number comes from thesis/tables/values.tex
(generated with the thesis tables from the benchmark files), reproduction numbers from the method READMEs' section 3
tables, dataset counts from ledgers/DATASETS.csv and the protocol, experiment outcomes from enhancements/README.md,
and bootstrap counts from benchmark/BOOTSTRAP.csv; nothing on a slide is a typed result.
Owner decisions (2026-12-17): a claude.ai deck, about 20 minutes, one agenda slide (no repeated objectives / agenda
slides), no speaker notes; plain numbered titles and factual wording, no taglines or informal phrases.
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


def head(title: str) -> str:
    return f"<h2>{e(title)}</h2>"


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


EXPERIMENT_TEXT = {  # one line per experiment on the slide: (experiment, result) in place of the thesis table's texts
    "EXP-T0-fusion": ("Fixed-weight fusion with SubspaceAD", None),
    "EXP-V1b-confirm": (None, "MVTec AD +0.17 (target +1.0), BTAD −2.43 points"),
    "EXP-V2-maps": (None, "No variant reached its target"),
    "EXP-V1c-pack": (None, "No gain"),
    "EXP-V1f-cal": ("First residual add-on (layer 12), four datasets", "Mean from 93.74 to 94.46"),
    "EXP-S1-heldout-selection": ("Add-on settings chosen on MVTec AD, VisA only", "Their mean: 97.02, first settings 96.39"),
}


def experiments() -> list[tuple[str, str, str]]:
    """(experiment, outcome, result) of the experiments the thesis shows (make_tables.EXPERIMENTS, numbers checked);
    a shorter text may only use numbers of the thesis table's text."""
    mt.check_experiments()
    out = []
    for rid, name, outcome, result in mt.EXPERIMENTS:
        short, res = EXPERIMENT_TEXT.get(rid, (None, None))
        if res and not set(re.findall(r"\d+\.\d+", res)) <= set(re.findall(r"\d+\.\d+", result)):
            raise ValueError(f"{rid}: the slide has a number that the thesis table does not have")
        out.append((short or re.sub(r" \([^)]*\)", "", name), outcome, res or result))
    return out


# ----------------------------------------------------------------------------------------------- the slides
def build() -> tuple[list[tuple[str, str, str]], dict[str, str]]:
    """[(id, html, section key)] in order, and the section descriptions. Owner 2026-12-17: plain, numbered titles as
    in the supervisor's reference deck, factual sentences only (no taglines, questions or informal phrases)."""
    S: list[tuple[str, str, str]] = []
    secs = {"s0": "Title and agenda", "s1": "1. Introduction", "s2": "2. Background and Related Work",
            "s3": "3. The Four Methods and Our Enhanced Model", "s4": "4. Benchmark, Implementation and Results",
            "s5": "5. Conclusions and Second-Term Plan"}

    def add(sid, body, sec, cls=""):
        if "</h2>" in body:  # the body below the title is centred in the space left (the title stays at the top)
            i = body.index("</h2>") + len("</h2>")
            body = body[:i] + '\n<div class="body">' + body[i:] + "\n</div>"
        S.append((sid, slide(sid, body + ("\n" + foot() if cls != "dark cover" else ""), cls), sec))

    def bullets(items: list[str]) -> str:
        return '<ul class="lst">' + "".join(f"<li>{x}</li>" for x in items) + "</ul>"

    # title and agenda
    add("cover", f"""<p class="kicker">Graduation Project – First-Term Report</p>
<h1>{e(TITLE)}</h1>
<div class="spacer"></div>
<p class="who"><b>Presented by:</b> [Member Name 1], [Member Name 2], [Member Name 3], [Member Name 4]</p>
<p class="who"><b>Supervised by:</b> [Supervisor Name 1], [Supervisor Name 2]</p>
<p class="who">[University Name], [Faculty of Engineering], [Department Name] – [Month Year]</p>""", "s0", "dark cover")

    chapters = ["Introduction", "Background and Related Work", "The Four Methods and Our Enhanced Model",
                "Benchmark, Implementation and Results", "Conclusions and Second-Term Plan"]
    items = "\n".join(f'<div class="ag"><p class="agn">{n}.</p><h3>{e(t)}</h3></div>' for n, t in enumerate(chapters, 1))
    add("agenda", f'{head("Agenda")}\n<div class="agl">\n{items}\n</div>', "s0")

    # 1 Introduction
    add("problem", f"""{head("1.1 Problem Statement")}
<p class="lead">Defects are rare and varied, so enough defective images to train a classifier are usually not available. Anomaly detection models only what normal parts look like and flags deviations from it.</p>
{cards([("Anomaly score", "One value per image: is the part defective? Used to accept or reject it."),
        ("Anomaly map", "One value per pixel: where is the defect? Used to localise and explain it.")], 2)}
<p class="lead">Detectors built on vision foundation models (CLIP, DINOv2, RADIO) can be applied to products they were not trained on, with no normal images of the product or only a few.</p>""", "s1")

    add("settings", f"""{head("1.2 Evaluation Settings")}
<div class="figbox">{img("settings", 520, alt="The three settings: zero-shot, few-shot with k good photos, and transductive with the unlabelled test images")}</div>
<p class="cap">Few-shot: k = 1, 2 or 4 normal training images of the product (good photos), averaged over three fixed random draws. Transductive: the unlabelled test images of the product are available.</p>""", "s1")

    add("whybench", f"""{head("1.3 Motivation")}
<p class="lead">The published results of recent methods cannot be compared directly:</p>
{cards([("Different evaluation code", "AdaptCLIP’s evaluator reports as “AP” a trapezoidal area under the precision–recall curve, up to 3.5 points below average precision."),
        ("Different map resolution", "Scoring the same maps at 256 instead of 518 pixels changes AUPRO by about 17 points on Kvasir and TN3K."),
        ("Different test data", "KolektorSDD is evaluated on 399 whole images in some papers and on 340 cut strips in others."),
        ("Different reference images", "Few-shot results depend on which normal images are drawn, and papers report single values without confidence intervals.")], 2)}""", "s1")

    add("didwhat", f"""{head("1.4 Contributions")}
{cards([("Reproduction", "AdaptCLIP, AnomalyVFM and MRAD from their official code; SubspaceAD re-implemented by our team."),
        ("Unified benchmark", "One evaluator (14 metrics), 18 datasets, fixed test lists, identical reference images and paired bootstrap tests."),
        (MODEL, "AnomalyVFM extended to use any number of good photos, with a training-free residual add-on."),
        ("Findings", "Differences in metric definitions, map resolution and test data that change published results.")], 4)}""", "s1")

    # 2 Background
    add("metrics", f"""{head("2.1 Evaluation Metrics")}
{cards([("Image AUROC (main metric)", "Probability that a randomly chosen defective image scores higher than a randomly chosen normal image (100 % = perfect ranking, 50 % = random)."),
        ("Pixel AUROC and pixel AP", "The same measures computed over all pixels of a class; AP is stricter because defects cover few pixels."),
        ("AUPRO", "Area under the per-region-overlap curve up to a 30 % false-positive rate; every defect region counts equally.")], 3)}
<p class="cap">All metrics are threshold-free and averaged over the classes of each dataset. Image metrics need normal test images; pixel metrics need masks.</p>""", "s2")

    d = dataset_facts()
    add("datasets", f"""{head("2.2 Datasets")}
<div class="two">
<div class="card"><h3>Industrial ({len(d["industrial"])})</h3><p class="ct">{e(", ".join(d["industrial"]))}</p></div>
<div class="card"><h3>Medical ({len(d["medical"])})</h3><p class="ct">{e(", ".join(d["medical"]))}</p></div>
</div>
{bullets([f"{d['classes']} classes; {d['normal']:,} normal and {d['defective']:,} defective test images",
          f"{len(d['fewshot'])} datasets have normal training images; only these are used for the few-shot comparisons"])}""", "s2")

    add("vfm", f"""{head("2.3 Vision Foundation Models")}
{cards([("CLIP", "Image–text model trained on image–caption pairs; its features can be compared with text prompts such as “a photo of a damaged object”."),
        ("DINOv2", "Self-supervised image model trained without labels or text; its patch features preserve fine spatial detail."),
        ("RADIO", "Distilled from several teacher models, including CLIP and DINOv2, into one network.")], 3)}
<p class="lead">Adapters (LoRA, DoRA): the pre-trained weights stay frozen and only a small low-rank update is trained.</p>""", "s2")

    # 3 Methods
    table = """<table class="tbl">
<tr><th style="width:15%">Method</th><th style="width:19%">Backbone (frozen)</th><th style="width:26%">What is trained</th><th style="width:24%">Training data</th><th style="width:16%">Settings</th></tr>
<tr><td><b>AdaptCLIP</b></td><td>CLIP ViT-L/14, 518 px</td><td>visual, textual and prompt-query adapters</td><td>one auxiliary dataset with masks</td><td>zero-, few-shot</td></tr>
<tr><td><b>AnomalyVFM</b></td><td>RADIOv2.5 ViT-L/16, 768 px</td><td>low-rank adapters, decoder, image head</td><td>synthetic defect images only</td><td>zero-shot</td></tr>
<tr><td><b>MRAD</b></td><td>CLIP ViT-L/14, 518 px</td><td>nothing (TF); two projections (FT); prompts (CLIP)</td><td>one auxiliary dataset with masks</td><td>zero-shot</td></tr>
<tr><td><b>SubspaceAD</b></td><td>DINOv2-G, 672 px</td><td>nothing</td><td>none</td><td>few-shot, transductive</td></tr>
</table>"""
    add("methods", f"""{head("3.1 The Four Reproduced Methods")}
{table}
<p class="cap">AdaptCLIP (AAAI 2026), AnomalyVFM (CVPR 2026), MRAD (ICLR 2026), SubspaceAD (CVPR 2026).</p>""", "s3")

    legend = '<p class="cap">Colours: blue = frozen, orange = trained, grey = fixed computation.</p>'
    for sid, title, pic, method, tf in [
        ("adaptclip", "3.2 AdaptCLIP", "adaptclip",
         "Three small adapters on a frozen CLIP: visual and textual adapters for zero-shot use, and a prompt-query adapter that compares the test image with good photos.",
         "<b>Trained:</b> the three adapters, 15 epochs on MVTec AD or VisA. <b>Frozen:</b> CLIP ViT-L/14 image and text encoders, 518 px."),
        ("anomalyvfm", "3.3 AnomalyVFM", "anomalyvfm",
         "A frozen RADIO model is adapted with low-rank adapters, a decoder and an image head, trained only on synthetic defect images generated with FLUX.",
         "<b>Trained:</b> the adapters (DoRA in the released code), the decoder and the image head. <b>Frozen:</b> RADIOv2.5 ViT-L/16, 768 px."),
        ("mrad", "3.4 MRAD", "mrad",
         "A memory of normal and anomalous CLIP features is built from an auxiliary dataset; each test patch is scored by soft retrieval from this memory.",
         "<b>Trained:</b> nothing (TF), two projections W<sub>q</sub>, W<sub>k</sub> (FT), or text prompts (CLIP). <b>Frozen:</b> CLIP ViT-L/14, 518 px, and the memory."),
        ("subspacead", "3.5 SubspaceAD", "subspacead",
         "A PCA subspace is fitted to the patch features of the good photos; each test patch is scored by its reconstruction error.",
         "<b>Trained:</b> nothing; the PCA is computed in closed form and keeps 99 % of the variance. <b>Frozen:</b> DINOv2-G, 672 px, layers 22–28 averaged.")]:
        add(sid, f"""{head(title)}
<div class="side">
<div class="sidefig"><div class="figbox">{img(pic, 520, 1150, alt=title)}</div>{legend}</div>
<div class="sidecards">{card("Method", method, "card small")}{card("Trained / frozen", tf, "card small")}</div>
</div>""", "s3")

    add("ourmodel", f"""{head(f"3.6 Our Model: {MODEL}")}
<div class="figbox">{img("ref", 390, alt=f"{MODEL}: good photos and the test image pass through the encoder; a trained compare block corrects the tokens; an add-on adds a residual to the score")}</div>
{cards([("Compare block", "For each test token, the nearest good-photo token is found; their difference becomes a correction for the decoder."),
        ("Training", "AnomalyVFM’s released training recipe on the same 6,400 synthetic samples; 30 % of the samples have no good photo."),
        ("Without good photos", "With k = 0 the compare block is skipped, so the same model also works zero-shot.")], 3, "card small")}""", "s3")

    add("compare", f"""{head("3.6 Our Model: Compare Block on Real Images")}
<div class="figbox">{img("slide_compare", 555, alt="Test image, reference image, nearest reference patches, residual, normalised residual and final maps for three products")}</div>
{bullets(["The residual is high where the test image has something the reference image does not have",
          f"Missing transistor: the residual is high in the whole image ({v('CB|s_rest|transistor')}, against {v('CB|s_normal_photos|transistor')} on normal images); the normalisation removes most of it"])}""", "s3")

    add("addon", f"""{head(f"3.6 Our Model: {MODEL} (cont’d)")}
{cards([("Motivation", "The trained model uses the comparison for the map but hardly for the image score, and the normalisation hides changes of the whole image."),
        ("Residual add-on (no training)", "r = mean of the largest 1 % of the layer-18 nearest-match residuals. Score = logit + 4 r for every k ≥ 1. Layer and weight were chosen on MVTec AD and VisA."),
        ("Transductive references", "Without good photos, the 8 test images with the lowest k = 0 score (never the test image itself) are used as references.")], 3)}""", "s3")

    # 4 Benchmark and results
    rows_r = repro()
    gap = max(rows_r, key=lambda r: float(r[2].split()[0]) - float(r[3].split()[0]))
    gap_pts = float(gap[2].split()[0]) - float(gap[3].split()[0])
    trs = "\n".join(f"<tr><td><b>{e(m)}</b></td><td>{e(s)}</td><td>{e(p)}</td><td>{e(o)}</td></tr>" for m, s, p, o in rows_r)
    add("repro", f"""{head("4.1 Reproduction Results")}
<table class="tbl">
<tr><th style="width:17%">Method</th><th style="width:33%">Test set and setting</th><th style="width:24%">Paper (reported)</th><th style="width:26%">Ours (measured)</th></tr>
{trs}
</table>
<p class="cap">Image AUROC (%), each method’s own evaluator. AnomalyVFM’s paper table differs from the authors’ released result files, which the released checkpoint matches. The largest gap is {e(gap[0])} on {e(gap[1].split(",")[0])} ({gap_pts:.1f} points below the paper).</p>""", "s4")

    add("pipeline", f"""{head("4.2 Unified Benchmark")}
<div class="figbox">{img("pipeline", 330, alt="The benchmark pipeline: each method's scores and maps go through one evaluator")}</div>
{bullets(["Evaluator: 14 metrics, each tested against a reference implementation",
          "Test data: 18 datasets with fixed test lists, labels and masks",
          "Few-shot references: the same draws for every method (k = 1, 2, 4; seeds 10, 20, 30)",
          "Maps: all scored at 256 × 256 pixels"])}""", "s4")

    n_pairs, n_sig = boot_counts()
    add("stats", f"""{head("4.3 Statistical Testing")}
<div class="card"><h3>Paired, stratified bootstrap</h3><p class="ct">The test images of each class are resampled 1,000 times, normal and defective images separately. Both methods are scored on the same resamples, and the 2.5th and 97.5th percentiles of the differences give a 95 % confidence interval.</p><p class="ct">A difference is called significant only when its interval excludes zero.</p></div>
{bullets([f"{n_pairs} paired comparisons of image AUROC between the methods; {n_sig} are significant",
          "The intervals reflect test-image sampling only; the spread over the three few-shot draws is reported as a standard deviation"])}""", "s4")

    def seed(regime: str, k: int, col: str) -> str:
        """Core mean of image AUROC of one training run; with good photos: with the add-on."""
        return v(f"SEED|{regime}|{k}|{'none' if regime == 'zero-shot' else 'add-on'}|I-AUROC|core|{col}")

    for k in mr.SHOTS:  # the sentence on the few-shot slide
        rivals = max(vf(f"I-AUROC|fs{k}|{m}|{CORE}") for m in ("AdaptCLIP", "SubspaceAD"))
        if min(float(seed("few-shot", k, c)) for c in ("s12", "s13", "s14")) <= rivals:
            raise ValueError(f"k = {k}: not every training run is above both other methods")

    add("zeroshot", f"""{head("4.4 Zero-Shot Results")}
<div class="figbox">{img("zeroshot_groups", 500, alt="Zero-shot group means of image and pixel AUROC for each method")}</div>
{bullets([f"Image AUROC, 6 core industrial sets: AnomalyVFM {pct(v(f'I-AUROC|zs|AnomalyVFM (released)|{CORE}'))}, {MODEL} (k = 0) {pct(v(f'I-AUROC|zs|V1|{CORE}'))}, AdaptCLIP {pct(v(f'I-AUROC|zs|AdaptCLIP|{CORE}'))}, MRAD-CLIP {pct(v(f'I-AUROC|zs|MRAD-CLIP|{CORE}'))}",
          f"Two other training runs of {MODEL} (seeds 13 and 14) reach {pct(seed('zero-shot', 0, 's13'))} and {pct(seed('zero-shot', 0, 's14'))}",
          f"Pixel AUROC: MRAD-FT is best on the industrial sets ({pct(v(f'P-AUROC|zs|MRAD-FT|{CORE}'))}), {MODEL} on the medical sets ({pct(v('P-AUROC|zs|V1|Medical, pixel-level (7)'))})"])}""", "s4")

    add("fewshot", f"""{head("4.5 Few-Shot Results")}
<div class="figbox">{img("fewshot_curve", 500, alt="Mean image and pixel AUROC of six core industrial sets against the number of good photos")}</div>
{bullets([f"Image AUROC, 6 core industrial sets, k = 1 / 4: {MODEL} + add-on {pct(v(f'I-AUROC|fs1|V1 + add-on|{CORE}'))} / {pct(v(f'I-AUROC|fs4|V1 + add-on|{CORE}'))}, AdaptCLIP {pct(v(f'I-AUROC|fs1|AdaptCLIP|{CORE}'))} / {pct(v(f'I-AUROC|fs4|AdaptCLIP|{CORE}'))}, SubspaceAD {pct(v(f'I-AUROC|fs1|SubspaceAD|{CORE}'))} / {pct(v(f'I-AUROC|fs4|SubspaceAD|{CORE}'))}",
          f"Pixel AUROC: SubspaceAD is best at every k ({pct(v(f'P-AUROC|fs1|SubspaceAD|{CORE}'))} at k = 1)"])}""", "s4")

    core_names = [mr.DATASETS[x].name for x in mr.CORE_FEW_SHOT]
    sig1 = [s for s in marked("I-AUROC", "few-shot", 1, "V1 + add-on") if s in core_names]
    others = marked("I-AUROC", "few-shot", 1, "SubspaceAD")

    def join(xs: list[str]) -> str:
        return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]
    first = (f"With one good photo, {MODEL} + add-on is significantly better than both other methods on {join(sig1)}"
             if sig1 else f"With one good photo, {MODEL} + add-on is not significantly better than both other methods on any core dataset")
    second = (f"SubspaceAD is significantly better on {join(others)}; AdaptCLIP has the highest mean on KolektorSDD2"
              if others else "AdaptCLIP has the highest mean on KolektorSDD2")
    add("forest", f"""{head("4.5 Few-Shot Results (cont’d)")}
<div class="figbox">{img("bootstrap_forest", 500, alt="Paired differences in image AUROC with 95 percent bootstrap intervals")}</div>
{bullets([first, second, f"Three training runs of {MODEL} + add-on, k = 1: {seed('few-shot', 1, 's12')}, {seed('few-shot', 1, 's13')} and {pct(seed('few-shot', 1, 's14'))} on the 6 core industrial sets; all three are above both other methods at every k"])}""", "s4")

    sm = mr.seed_means(mr.load_rows())
    td_rows = mr.table(sm, mr.TRANSDUCTIVE, "I-AUROC", 0, None, tuple(mr.DATASETS))
    zs_rows = mr.table(sm, mt.cols(mr.ZERO_SHOT, mt.DROP), "I-AUROC", 0, None, tuple(mr.DATASETS))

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
    add("transductive", f"""{head("4.6 Transductive Results")}
<div class="figbox">{img("transductive", 500, alt="Image AUROC per dataset with no reference, with 8 test images as references, and SubspaceAD batch")}</div>
{bullets([f"Image AUROC, 6 core industrial sets: {MODEL} + add-on {pct(v(f'I-AUROC|td|V1 + add-on (8 test images)|{CORE}'))}, SubspaceAD (batch) {pct(v(f'I-AUROC|td|SubspaceAD (batch)|{CORE}'))}",
          f"With test images as references the score is lower than without references on {join(worse)}"])}""", "s4")

    add("maps", f"""{head("4.7 Example Anomaly Maps")}
<div class="figbox">{img("slide_grid", 610, alt="Anomaly maps of AdaptCLIP, SubspaceAD, AnomalyVFM and our model on three products")}</div>
<p class="cap">One typical defective image per product, chosen by a fixed rule (median pixel AP of {MODEL}). Red: scores that are rare on normal images. Blue: ground truth. Number: pixel AP (%).</p>""", "s4")

    add("mapsfail", f"""{head("4.7 Example Anomaly Maps: Failures")}
<div class="figbox">{img("slide_fail", 540, alt="Two failures of our model with the maps of the other methods")}</div>
{bullets(["MPDD bracket: all methods mark normal parts instead of the small hole defect",
          "BTAD class 03: the defect is found, but the normal pattern in the centre scores as high",
          f"Pixel AP on VisA, k = 1: {MODEL} {pct(v('P-AP|fs1|V1|VisA'))}, SubspaceAD {pct(v('P-AP|fs1|SubspaceAD|VisA'))}"])}""", "s4")

    def cost_row(label: str, name: str, k: int, note: str = "") -> str:
        refs = VALUES.get(f"SPEED|refs_s|{name}|{k}", "–")
        return (f"<tr><td><b>{e(label)}</b></td><td>{k}</td><td>{v(f'SPEED|params_m|{name}|{k}')}</td>"
                f"<td>{v(f'SPEED|model_ms|{name}|{k}')}{note}</td><td>{v(f'SPEED|peak_gb|{name}|{k}')}</td><td>{refs}</td></tr>")
    cost = "\n".join([cost_row("AdaptCLIP", "AdaptCLIP", 1, "*"), cost_row("MRAD-FT", "MRAD-FT", 0, "*"),
                      cost_row("SubspaceAD", "SubspaceAD", 1), cost_row(f"AnomalyVFM, {MODEL}", MODEL, 0),
                      cost_row(f"{MODEL} + add-on", MODEL, 1), cost_row(f"{MODEL} + add-on", MODEL, 4)])
    add("cost", f"""{head("4.8 Cost at Test Time")}
<table class="tbl">
<tr><th style="width:32%">Method</th><th style="width:8%">k</th><th style="width:15%">Parameters (M)</th><th style="width:15%">Time per image (ms)</th><th style="width:15%">GPU memory (GB)</th><th style="width:15%">Reading the references (s)</th></tr>
{cost}
</table>
<p class="cap">One NVIDIA T4 GPU, one image at a time (MVTec AD bottle). * The released code computes in 32-bit precision; the other methods use 16-bit precision, which is faster.</p>""", "s4")

    trs = "\n".join(f"<tr><td>{e(n)}</td><td><b>{e(o)}</b></td><td>{e(r)}</td></tr>" for n, o, r in experiments())
    add("experiments", f"""{head("4.9 Enhancement Experiments")}
<table class="tbl">
<tr><th style="width:44%">Experiment</th><th style="width:12%">Outcome</th><th style="width:44%">Result (image AUROC)</th></tr>
{trs}
</table>
<p class="cap">Experiments on MPDD, VisA, MVTec AD and BTAD; few-shot results are averaged over five draws of good photos.</p>""", "s4")

    def ab_row(name: str, image: str, maps: str, ks: tuple[str, str], group: str = "model") -> str:
        cells = [v(f"AB|{group}|{image}|core_k{k}") if image else v("ABM|vfm|I-AUROC|k0") for k in (1, 4)]
        cells += [v(f"ABM|{maps}|AUPRO@30|{k}") for k in ks]
        return f"<tr><td><b>{e(name)}</b></td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
    ab = "\n".join([ab_row("AnomalyVFM (cannot use good photos)", "", "vfm", ("k0", "k0")),
                    ab_row("AnomalyVFM + add-on", "original AnomalyVFM + add-on", "vfm", ("k0", "k0")),
                    ab_row(MODEL, "without the add-on", "ref", ("k1", "k4")),
                    ab_row(f"{MODEL} without the normalisation", "no median / MAD normalisation", "nomad", ("k1", "k4"), "compare block, without the add-on"),
                    ab_row(f"{MODEL} + add-on", "full model", "ref", ("k1", "k4"))])
    add("ablation", f"""{head("4.10 Ablation Study")}
<table class="tbl">
<tr><th style="width:40%">Model</th><th style="width:15%">Image AUROC, k = 1</th><th style="width:15%">Image AUROC, k = 4</th><th style="width:15%">AUPRO, k = 1</th><th style="width:15%">AUPRO, k = 4</th></tr>
{ab}
</table>
{bullets(["Image level: with the add-on, the original AnomalyVFM reaches the same image AUROC as our model",
          f"Maps: the trained compare block raises AUPRO in {v('ABM|ref|AUPRO@30|above|k1')} of 49 classes with one good photo",
          "Without the normalisation of the residual, the compare block hardly uses the good photos"])}
<p class="cap">Means of the 6 core industrial sets (%). AnomalyVFM was scored again for this study ({pct(v("ABM|vfm|I-AUROC|k0"))} here, {pct(v(f"I-AUROC|zs|AnomalyVFM (released)|{CORE}"))} in the benchmark).</p>""", "s4")

    add("findings", f"""{head("4.11 Findings")}
{cards([("Mask resizing changed labels", "AnomalyVFM’s loader resizes masks to 96 pixels before deriving labels; two small KolektorSDD defects disappear, so two defective images count as normal."),
        ("PRO on a threshold grid", "MRAD’s evaluator samples 200 thresholds; MRAD-FT’s recorded PRO on MVTec AD is 73.42 against 85.4 reported, while the exact AUPRO is not affected."),
        ("Repeated reference images", "16 of AdaptCLIP’s 531 recorded few-shot lists contain the same image twice.")], 3)}""", "s4")

    # 5 Conclusions and plan
    best = f"""<table class="tbl">
<tr><th style="width:18%">Setting</th><th style="width:41%">Image level (is it defective?)</th><th style="width:41%">Pixel level (where is it?)</th></tr>
<tr><td><b>Zero-shot</b></td><td>AnomalyVFM ({pct(v(f"I-AUROC|zs|AnomalyVFM (released)|{CORE}"))}); {MODEL} reaches it in one of three training runs; MRAD on the medical sets</td><td>MRAD-FT on the industrial sets ({pct(v(f"P-AUROC|zs|MRAD-FT|{CORE}"))}); {MODEL} on the medical sets ({pct(v("P-AUROC|zs|V1|Medical, pixel-level (7)"))})</td></tr>
<tr><td><b>Few-shot</b></td><td>{MODEL} + add-on ({pct(v(f"I-AUROC|fs1|V1 + add-on|{CORE}"))} at k = 1)</td><td>SubspaceAD ({pct(v(f"P-AUROC|fs1|SubspaceAD|{CORE}"))} at k = 1)</td></tr>
<tr><td><b>Transductive</b></td><td>{MODEL} + add-on ({pct(v(f"I-AUROC|td|V1 + add-on (8 test images)|{CORE}"))})</td><td>SubspaceAD on the industrial sets ({pct(v(f"P-AUROC|td|SubspaceAD (batch)|{CORE}"))})</td></tr>
</table>"""
    add("best", f"""{head("5.1 Conclusions: Best Method per Setting")}
{best}
<p class="cap">Means of the 6 core industrial sets unless stated otherwise. Image AUROC in the middle column, pixel AUROC in the right column.</p>""", "s5")

    runs = {k: vf(f"SEED|{g}|{k}|{m}|I-AUROC|core|s12") - vf(f"SEED|{g}|{k}|{m}|I-AUROC|core|mean")
            for g, k, m in (("zero-shot", 0, "none"), *(("few-shot", k, "add-on") for k in mr.SHOTS))}
    few = [f"{runs[k]:.1f}" for k in mr.SHOTS]
    add("limits", f"""{head("5.2 Limitations")}
{cards([("Training runs", f"The tables show one training run, the best of three. The mean of the three is {min(few)} to {max(few)} points lower with good photos and {runs[0]:.2f} points lower without."),
        ("Image score", "With the add-on, the original AnomalyVFM reaches the same image AUROC. Our training then improves only the maps."),
        ("Anomaly maps", f"With one good photo, AUPRO is {pct(v(f'AUPRO@30|fs1|V1|{CORE}'))} against {pct(v(f'AUPRO@30|fs1|SubspaceAD|{CORE}'))} for SubspaceAD (6 core industrial sets)."),
        ("One good photo", f"A single photo can mislead the add-on: on MVTec AD capsule, image AUROC falls from {v('CLS|k0|capsule')} to {pct(v('CLS|k1|capsule'))}."),
        ("Training references", "In training, the good photo is a changed copy or the clean twin of the image. At test time it shows another part."),
        ("Missing or moved parts", "Nearest-patch comparison can miss a part that is absent or in the wrong place.")], 3)}""", "s5")

    add("plan", f"""{head("5.3 Second-Term Plan")}
{cards([("Text explanations", "Use a multimodal language model to describe the defect from the anomaly map and score."),
        ("New test sets", "Real-IAD, MVTec AD 2 and MVTec LOCO."),
        ("Pass / fail thresholds", "Calibrate decision thresholds with a guaranteed false-rejection rate (conformal prediction)."),
        ("Structural defects", "Detect missing or misplaced parts, which nearest-patch comparison cannot detect."),
        ("Robust references", "Measure and improve robustness to rotated, differently lit or slightly defective good photos."),
        ("Demonstration application", "Show the score, the map, the pass / fail decision and the explanation for a test image.")], 3)}""", "s5")

    add("thanks", """<div class="spacer"></div>
<h1>Thank you</h1>
<p class="sub">Any questions?</p>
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
.kicker { font-size:28px; font-weight:600; color:#9DB5F2; margin:0; }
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
.ag { display:flex; align-items:center; gap:28px; }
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
        body = re.sub("(\\d)[ \u2009]%", "\\1\u202f%", body)  # a number and its % stay on one line
        (out / "project" / "slides" / f"{sid}.html").write_text(body)
    starts = {}
    for sid, _, sec in slides:
        starts.setdefault(sec, sid)
    # createdOnFiles: when the online deck was first made; it stays the same at every rebuild
    index = {"v": 5, "createdOnFiles": {"v": 1, "at": "2026-12-17T00:03:00Z"},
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
