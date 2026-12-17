"""references.bib from verified records: arXiv API (authors, titles, years), Crossref (DOI records), and venues
confirmed by the arXiv comment / journal-ref fields or the literature registry (see the thesis README)."""

import json
import sys
from pathlib import Path

D = Path(sys.argv[1])
OUT = Path(sys.argv[2])
ax = {e["id"].split("v")[0]: e for e in json.loads((D / "arxiv.json").read_text())}


def cr(doi):
    m = json.loads((D / ("cr_" + doi.replace("/", "_") + ".json")).read_text())["message"]
    au = [f"{a.get('family', '')}, {a.get('given', '')}".strip(", ") for a in m.get("author", [])]
    yr = (m.get("published-print") or m.get("published-online") or m.get("issued"))["date-parts"][0][0]
    return m, au, yr


def esc(s):
    return s.replace("&", "\\&").replace("_", "\\_").replace("%", "\\%")


# the arXiv record of 2412.07679 lists one author as two entries (" Hongxu", " Yin"); it is Hongxu Yin, as in 2402.09353
SPLIT_NAMES = {"2412.07679": ([" Hongxu", " Yin"], "Hongxu Yin")}


def authors_ax(aid):
    out = []
    names = list(ax[aid]["authors"])
    if aid in SPLIT_NAMES:
        parts, whole = SPLIT_NAMES[aid]
        i = names.index(parts[0])
        assert names[i : i + len(parts)] == parts, aid
        names[i : i + len(parts)] = [whole]
    for n in names:
        parts = n.split()
        out.append(f"{parts[-1]}, {' '.join(parts[:-1])}" if len(parts) > 1 else n)
    return " and ".join(out)


# key: (arxiv id, entry type, venue fields)  -- venue only where confirmed
ARX = {
    "gao2026adaptclip": (
        "2505.09926",
        "inproceedings",
        {"booktitle": "Proceedings of the AAAI Conference on Artificial Intelligence", "year": "2026"},
    ),
    "fucka2026anomalyvfm": (
        "2601.20524",
        "inproceedings",
        {
            "booktitle": "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
            "year": "2026",
        },
    ),
    "xu2026mrad": (
        "2602.00522",
        "inproceedings",
        {"booktitle": "International Conference on Learning Representations (ICLR)", "year": "2026"},
    ),
    "lendering2026subspacead": (
        "2602.23013",
        "inproceedings",
        {
            "booktitle": "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
            "year": "2026",
        },
    ),
    "radford2021clip": ("2103.00020", "misc", {"howpublished": "arXiv preprint arXiv:2103.00020", "year": "2021"}),
    "oquab2023dinov2": ("2304.07193", "misc", {"howpublished": "arXiv preprint arXiv:2304.07193", "year": "2023"}),
    "ranzinger2024amradio": (
        "2312.06709",
        "inproceedings",
        {
            "booktitle": "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
            "pages": "12490--12500",
            "year": "2024",
        },
    ),
    "heinrich2024radiov25": ("2412.07679", "misc", {"howpublished": "arXiv preprint arXiv:2412.07679", "year": "2024"}),
    "dosovitskiy2021vit": ("2010.11929", "misc", {"howpublished": "arXiv preprint arXiv:2010.11929", "year": "2020"}),
    "roth2022patchcore": (
        "2106.08265",
        "inproceedings",
        {
            "booktitle": "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
            "year": "2022",
        },
    ),
    "defard2020padim": (
        "2011.08785",
        "inproceedings",
        {"booktitle": "1st International Workshop on Industrial Machine Learning, ICPR 2020", "year": "2020"},
    ),
    "jeong2023winclip": (
        "2303.14814",
        "inproceedings",
        {
            "booktitle": "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
            "year": "2023",
        },
    ),
    "zhou2024anomalyclip": (
        "2310.18961",
        "inproceedings",
        {"booktitle": "International Conference on Learning Representations (ICLR)", "year": "2024"},
    ),
    "chen2023aprilgan": ("2305.17382", "misc", {"howpublished": "arXiv preprint arXiv:2305.17382", "year": "2023"}),
    "li2024musc": (
        "2401.16753",
        "inproceedings",
        {"booktitle": "International Conference on Learning Representations (ICLR)", "year": "2024"},
    ),
    "damm2025anomalydino": (
        "2405.14529",
        "inproceedings",
        {
            "booktitle": "Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)",
            "year": "2025",
        },
    ),
    "zou2022spot": (
        "2207.14315",
        "inproceedings",
        {"booktitle": "European Conference on Computer Vision (ECCV)", "year": "2022"},
    ),
    "zavrtanik2021draem": (
        "2108.07610",
        "inproceedings",
        {"booktitle": "Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)", "year": "2021"},
    ),
    "bao2023bmad": ("2306.11876", "misc", {"howpublished": "arXiv preprint arXiv:2306.11876", "year": "2023"}),
    "codella2019isic": ("1902.03368", "misc", {"howpublished": "arXiv preprint arXiv:1902.03368", "year": "2019"}),
    "wang2024realiad": (
        "2403.12580",
        "inproceedings",
        {
            "booktitle": "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
            "year": "2024",
        },
    ),
    "angelopoulos2021conformal": (
        "2107.07511",
        "misc",
        {"howpublished": "arXiv preprint arXiv:2107.07511", "year": "2021"},
    ),
    "gu2024anomalygpt": (
        "2308.15366",
        "inproceedings",
        {"booktitle": "Proceedings of the AAAI Conference on Artificial Intelligence", "year": "2024"},
    ),
    "jiang2025mmad": (
        "2410.09453",
        "inproceedings",
        {"booktitle": "International Conference on Learning Representations (ICLR)", "year": "2025"},
    ),
    "hu2021lora": ("2106.09685", "misc", {"howpublished": "arXiv preprint arXiv:2106.09685", "year": "2021"}),
    "liu2024dora": (
        "2402.09353",
        "inproceedings",
        {"booktitle": "International Conference on Machine Learning (ICML)", "year": "2024"},
    ),
    "ribeiro2026flownomaly": (
        "2610.32964",
        "misc",
        {"howpublished": "arXiv preprint arXiv:2610.32964 (accepted to WACV 2027)", "year": "2026"},
    ),
}
CR = {  # Crossref-verified records
    "bergmann2019mvtec": ("10.1109/CVPR.2019.00982", "inproceedings", "booktitle"),
    "bergmann2022loco": ("10.1007/s11263-022-01578-9", "article", "journal"),
    "jezek2021mpdd": ("10.1109/ICUMT54235.2021.9631567", "inproceedings", "booktitle"),
    "mishra2021btad": ("10.1109/ISIE45552.2021.9576231", "inproceedings", "booktitle"),
    "aota2023dtd": ("10.1109/WACV56688.2023.00552", "inproceedings", "booktitle"),
    "tabernik2020ksdd": ("10.1007/s10845-019-01476-x", "article", "journal"),
    "bozic2021ksdd2": ("10.1016/j.compind.2021.103459", "article", "journal"),
    "bernal2015clinicdb": ("10.1016/j.compmedimag.2015.02.007", "article", "journal"),
    "tajbakhsh2016colondb": ("10.1109/TMI.2015.2487997", "article", "journal"),
    "gong2021tn3k": ("10.1109/ISBI48211.2021.9434087", "inproceedings", "booktitle"),
    "hicks2021endotect": ("10.1007/978-3-030-68793-9_18", "inproceedings", "booktitle"),
    "jha2020kvasirseg": ("10.1007/978-3-030-37734-2_37", "inproceedings", "booktitle"),
    "bergmann2020uninformed": ("10.1109/CVPR42600.2020.00424", "inproceedings", "booktitle"),
    "lin2017focal": ("10.1109/ICCV.2017.324", "inproceedings", "booktitle"),
    "cao2024adaclip": ("10.1007/978-3-031-72761-0_4", "inproceedings", "booktitle"),
    "heckler2026mvtecad2": ("10.1007/s11263-026-02743-0", "article", "journal"),
}
out = []
for key, (aid, typ, f) in ARX.items():
    fields = {"author": authors_ax(aid), "title": "{" + esc(ax[aid]["title"]) + "}", **f}
    if typ != "misc":
        fields["note"] = f"arXiv:{aid}"
    out.append((key, typ, fields))
for key, (doi, typ, cont) in CR.items():
    m, au, yr = cr(doi)
    fields = {
        "author": " and ".join(au),
        "title": "{" + esc(m["title"][0]) + "}",
        cont: esc(next((c for c in m.get("container-title") or [""] if c != "Lecture Notes in Computer Science"), "")),
        "year": str(yr),
        "doi": doi,
    }
    if m.get("volume"):
        fields["volume"] = m["volume"]
    if m.get("issue"):
        fields["number"] = m["issue"]
    if m.get("page") and m["page"] not in ("01-06",):
        fields["pages"] = m["page"].replace("-", "--")
    out.append((key, typ, fields))
# records without a DOI, as the method papers cite them (checked against their main.bib) and the Kaggle pages (checked)
out += [
    (
        "wieler2007dagm",
        "inproceedings",
        {
            "author": "Wieler, Matthias and Hahn, Tobias",
            "title": "{Weakly Supervised Learning for Industrial Optical Inspection}",
            "booktitle": "DAGM Symposium (dataset)",
            "year": "2007",
        },
    ),
    (
        "kaggle2018headct",
        "misc",
        {
            "title": "{Head CT -- Hemorrhage}",
            "howpublished": "Kaggle dataset, \\url{https://www.kaggle.com/datasets/felipekitamura/head-ct-hemorrhage}",
            "year": "2018",
        },
    ),
    (
        "kaggle2019brainmri",
        "misc",
        {
            "title": "{Brain MRI Images for Brain Tumor Detection}",
            "howpublished": "Kaggle dataset, \\url{https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection}",
            "year": "2019",
        },
    ),
    (
        "hamada2020br35h",
        "misc",
        {
            "author": "Hamada, Ahmed",
            "title": "{Br35H: Brain Tumor Detection 2020}",
            "howpublished": "Kaggle dataset, \\url{https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection}",
            "year": "2020",
        },
    ),
    (
        "efron1994bootstrap",
        "book",
        {
            "author": "Efron, Bradley and Tibshirani, Robert J.",
            "title": "{An Introduction to the Bootstrap}",
            "publisher": "Chapman and Hall/CRC",
            "year": "1994",
            "doi": "10.1201/9780429246593",
        },
    ),
]
lines = [
    "% references.bib: generated by make_bib.py from verified records (arXiv API, Crossref, Kaggle pages,",
    "% the method papers' own bibliographies for DAGM and Br35H). Do not edit by hand; regenerate.",
    "",
]
for key, typ, fields in out:
    lines.append(f"@{typ}{{{key},")
    lines += [f"  {k} = {{{v}}}," for k, v in fields.items()]
    lines.append("}\n")
OUT.write_text("\n".join(lines))
print(len(out), "entries ->", OUT)
