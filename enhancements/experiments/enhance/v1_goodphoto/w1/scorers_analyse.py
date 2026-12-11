"""Apply EXP-V1g-scorers' registered rule (runs on the Mac, CPU, minutes): which training-free way of scoring a test
photo against its good photos works best on top of V1, and does it beat nearest match (knn)?

Where it sits: step 2b of the owner's 2026-12-10 order ("run it before step 3"). The bake-off run (w1.py TRAIN =
'scorers') scored every test photo with 24 combinations (scorer knn / anoco / pca / lpca x layer final / b18 / mid x
bank v4 / r30), each as two image statistics (top-1% mean, max), on draws 42-44 at k = 1, 2, 4.
Inputs (nothing here reads a model):
  --scores  the bake-off run folder: w*/scores/<dataset>__<class>.npz (ids, labels, settings, combos, scores (N, S, C, 2)).
  --v1      W1b's run folder (outputs/enhance/v1e/full/v1d): V1 run v3's logit parts per photo and setting (columns
            0 + 1; equal to the pack's base, checked by w1/analyse.py); matched by photo id and setting.
A candidate = 'scorer/layer/bank/stat'. For each: alone (its score) and fused (V1 logit + lam x score, lam from
2^-12 ... 2^12 chosen on MPDD + VisA, mean over k = 1, 2, 4; the lam of one global choice over all four is reported).
Rule (registry): the winner is the candidate with the highest four-dataset fused mean over k; it replaces knn if its
paired class-cluster bootstrap 95% interval against the best knn candidate excludes 0 on all four datasets or on the
held-out pair (MVTec AD + BTAD) and no dataset falls more than 1.0 below that knn candidate at any k.
Usage: python scorers_analyse.py --scores <bake-off run> --v1 <W1b run> [--out decision.json]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


an = _load(HERE / "analyse.py", "v1g_w1_analyse")  # scores_by_class, BRACKETS, pa (mean, boot_ci, auroc)
pa = an.pa

DATASETS = ("mpdd", "visa", "mvtec_ad", "btad")
DEV, HELD = ("mpdd", "visa"), ("mvtec_ad", "btad")
KS = (1, 2, 4)
LAMS = tuple(2.0 ** e for e in range(-12, 13))  # registry amendment: scores differ in scale
STATS = ("top1", "max")
LOSS_MAX = 1.0


def auroc(scores, labels) -> float:
    """Image AUROC in percent with average ranks for ties, vectorised (= pack analyse's auroc, which loops in Python;
    a test checks they agree)."""
    import numpy as np

    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels).astype(bool)
    order = np.argsort(s, kind="mergesort")
    _, inv, counts = np.unique(s[order], return_inverse=True, return_counts=True)
    avg = np.cumsum(counts) - (counts - 1) / 2.0  # average 1-based rank of each tie group
    ranks = np.empty(len(s))
    ranks[order] = avg[inv]
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) * 100)


def load(scores_dir: Path, v1_dir: Path) -> tuple[dict, list[str]]:
    """{(dataset, class): {labels, keys [(k, draw)], v1 (N, S), cand {name: (N, S)}}} and the candidate names."""
    import numpy as np

    v1_files = an.scores_by_class(v1_dir)
    data, names = {}, None
    for (ds, cls), path in an.scores_by_class(scores_dir).items():
        z = np.load(path)
        if (ds, cls) not in v1_files:
            raise KeyError(f"{ds}/{cls}: no V1 scores in {v1_dir}")
        w = np.load(v1_files[(ds, cls)])
        if list(z["ids"]) != list(w["ids"]):
            raise ValueError(f"{ds}/{cls}: photo ids differ between the runs")
        cols = {str(s): j for j, s in enumerate(w["settings"])}
        keys = [str(s) for s in z["settings"]]
        missing = [k for k in keys if k not in cols]
        if missing:
            raise KeyError(f"{ds}/{cls}: V1 has no setting {missing}")
        parts = w["parts"].astype(np.float64)
        combos = [str(c) for c in z["combos"]]
        cand = {f"{c}/{st}": z["scores"][:, :, ci, si].astype(np.float64)
                for ci, c in enumerate(combos) for si, st in enumerate(STATS)}
        names = names or list(cand)
        data[(ds, cls)] = {"labels": z["labels"].astype(int),
                           "keys": [(int(k.split("|")[0]), k.split("|")[1]) for k in keys],
                           "v1": np.stack([parts[:, cols[k], 0] + parts[:, cols[k], 1] for k in keys], 1),
                           "cand": cand}
    if not data:
        raise ValueError(f"no scores in {scores_dir}")
    return data, names or []


def class_table(data: dict, name: str | None, lam: float | None) -> dict:
    """{(dataset, k): {class: AUROC mean over draws}}; name None = V1 alone, lam None = the candidate alone."""
    acc: dict = defaultdict(lambda: defaultdict(list))
    for (ds, cls), e in data.items():
        for j, (k, _draw) in enumerate(e["keys"]):
            if name is None:
                s = e["v1"][:, j]
            elif lam is None:
                s = e["cand"][name][:, j]
            else:
                s = e["v1"][:, j] + lam * e["cand"][name][:, j]
            acc[(ds, k)][cls].append(auroc(s, e["labels"]))
    return {key: {cls: pa.mean(v) for cls, v in per.items()} for key, per in acc.items()}


def mean_over(table: dict, datasets: tuple) -> float:
    return pa.mean(pa.mean(pa.mean(table[(ds, k)].values()) for k in KS) for ds in datasets)


def select(data: dict, name: str, datasets: tuple) -> tuple[float, dict]:
    """The lam of LAMS with the highest mean over datasets and k (ties: the smaller lam) and its table."""
    best = None
    for lam in LAMS:
        table = class_table(data, name, lam)
        value = mean_over(table, datasets)
        if best is None or value > best[0] + 1e-12:
            best = (value, lam, table)
    return best[1], best[2]


def summary(table: dict) -> dict:
    return {"datasets": {ds: {str(k): pa.mean(table[(ds, k)].values()) for k in KS} for ds in DATASETS},
            "four": mean_over(table, DATASETS), "held_out": mean_over(table, HELD), "dev": mean_over(table, DEV)}


def judge(cand: dict, base: dict) -> dict:
    """The registry rule for one fused table against the baseline's (mean over k per class, paired bootstrap)."""
    gains = {ds: {cls: pa.mean(cand[(ds, k)][cls] - base[(ds, k)][cls] for k in KS) for cls in cand[(ds, KS[0])]}
             for ds in DATASETS}
    four = pa.mean(pa.mean(g.values()) for g in gains.values())
    held = pa.mean(pa.mean(gains[ds].values()) for ds in HELD)
    ci_four, ci_held = pa.boot_ci(gains), pa.boot_ci({ds: gains[ds] for ds in HELD})
    worst = min(pa.mean(cand[(ds, k)].values()) - pa.mean(base[(ds, k)].values()) for ds in DATASETS for k in KS)
    replaces = four > 0 and (ci_four[0] > 0 or ci_held[0] > 0) and worst >= -LOSS_MAX
    return {"gain_four": four, "ci95_four": list(ci_four), "gain_held_out": held, "ci95_held_out": list(ci_held),
            "worst_dataset_k": worst, "replaces_knn": bool(replaces)}


def run(scores_dir: Path, v1_dir: Path) -> dict:
    data, names = load(scores_dir, v1_dir)
    out: dict = {"registry": "EXP-V1g-scorers", "scores": str(scores_dir), "v1": str(v1_dir),
                 "classes": len(data), "v1_alone": summary(class_table(data, None, None)), "candidates": {}}
    fused = {}
    for name in names:
        lam, table = select(data, name, DEV)
        lam_all, _ = select(data, name, DATASETS)
        fused[name] = table
        out["candidates"][name] = {"alone": summary(class_table(data, name, None)),
                                   "fused": {"lam_dev": lam, "lam_all_four": lam_all, **summary(table)},
                                   "brackets": {c: {str(k): table[("mpdd", k)][c] for k in KS}
                                                for c in an.BRACKETS if c in table.get(("mpdd", KS[0]), {})}}
    rank = sorted(names, key=lambda n: -out["candidates"][n]["fused"]["four"])
    knn = [n for n in rank if n.startswith("knn/")]
    out["ranking"] = [{"candidate": n, "fused_four": out["candidates"][n]["fused"]["four"],
                       "alone_four": out["candidates"][n]["alone"]["four"]} for n in rank]
    out["baseline"], out["winner"] = knn[0], rank[0]
    out["rule"] = judge(fused[rank[0]], fused[knn[0]]) if rank[0] != knn[0] else {"replaces_knn": False,
                                                                                   "note": "the winner is knn"}
    out["best_per_scorer"] = {s: next(n for n in rank if n.startswith(s + "/")) for s in ("knn", "anoco", "pca", "lpca")
                              if any(n.startswith(s + "/") for n in rank)}
    out["vs_knn"] = {s: judge(fused[n], fused[knn[0]]) for s, n in out["best_per_scorer"].items() if n != knn[0]}
    return out


def main(argv: list[str]) -> dict:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    p.add_argument("--scores", required=True)
    p.add_argument("--v1", required=True)
    p.add_argument("--out")
    a = p.parse_args(argv)
    out = run(Path(a.scores), Path(a.v1))
    text = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(text)
    print(json.dumps({"winner": out["winner"], "baseline": out["baseline"], "rule": out["rule"]}, indent=1))
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
