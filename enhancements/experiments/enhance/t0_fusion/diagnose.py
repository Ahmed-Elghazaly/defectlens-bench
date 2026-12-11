"""T0 diagnosis (exploratory, run on the Mac after the result): why fixed fusion fails on MPDD, and can it be fixed?

Why: the owner asked whether fusion is "completely out", whether it can be fixed, and whether there is a problem
anywhere (2026-12-08). Input: T0's per-image scores (outputs/enhance/t0/full-v3/t0/image_scores.csv, Kaggle run
defectlens-t0-fusion v3) and summary.json. Output: printed tables and diagnose.csv next to the inputs.
Labels: checks 1-2 test the pipeline (a bug would show here). Checks 3-4 use the evaluated dataset's own labels
(ceilings only, never results). Check 5 measures the calibration of the good-photo score. Check 6 tries label-free
rules designed AFTER seeing these data: anything they show must be confirmed on datasets T0 never touched.
Run: uv run --no-project --python 3.12 --with numpy --with pandas --with scipy --with scikit-learn
     python experiments/enhance/t0_fusion/diagnose.py outputs/enhance/t0/full-v3/t0
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def class_mean_auroc(df: pd.DataFrame, col: str) -> float:
    """Dataset score as T0 reports it: AUROC per (class, seed) -> mean over classes per seed -> mean over seeds."""
    per = df.groupby(["class", "seed"]).apply(lambda g: roc_auc_score(g["label"], g[col]), include_groups=False)
    return 100 * per.groupby(level="seed").mean().mean()


def std(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def main(folder: Path) -> None:
    df = pd.read_csv(folder / "image_scores.csv")
    summary = json.loads((folder / "summary.json").read_text())
    df["zf"] = logit(df["z"].to_numpy())
    df["rf"] = (df["r_pca"] - df["null_pca_img_mu"]) / df["null_pca_img_sd"]
    out = []

    print("== 1. independent recomputation (sklearn AUROC) vs T0's summary")
    for ds in ("mpdd", "visa"):
        d = df[df["dataset"] == ds].copy()
        w = summary["weights"][f"pca/{ds}"]
        d["f1"] = w[0] * d["zf"] + w[1] * d["rf"]
        d["f3"] = d.groupby(["class", "seed"])["zf"].rank() + d.groupby(["class", "seed"])["rf"].rank()
        for name, col in (("Z", "zf"), ("R_pca", "r_pca"), ("F1_pca", "f1"), ("F3_pca", "f3")):
            ours, theirs = class_mean_auroc(d, col), summary["datasets"][ds]["I-AUROC"][name]["mean"]
            print(f"  {ds:5s} {name:7s} recomputed {ours:7.3f}  T0 {theirs:7.3f}  diff {ours - theirs:+.1e}")
            out.append({"check": 1, "dataset": ds, "variant": name, "value": ours, "t0": theirs})

    print("== 2. cross-fitted weights re-fitted (fit on the other dataset)")
    for ds, other in (("mpdd", "visa"), ("visa", "mpdd")):
        o = df[df["dataset"] == other]
        lr = LogisticRegression(C=1e6, max_iter=10000).fit(o[["zf", "rf"]], o["label"])
        print(f"  {ds}: refit {np.round(lr.coef_[0], 4)}  T0 {np.round(summary['weights'][f'pca/{ds}'], 4)}")

    print("== 3. ceiling: one weight pair fitted on the evaluated dataset itself (uses its labels; not a result)")
    for ds in ("mpdd", "visa"):
        d = df[df["dataset"] == ds].copy()
        lr = LogisticRegression(C=1e6, max_iter=10000).fit(d[["zf", "rf"]], d["label"])
        d["fin"] = d[["zf", "rf"]].to_numpy() @ lr.coef_[0]
        best = max(class_mean_auroc(d, "zf"), class_mean_auroc(d, "r_pca"))
        v = class_mean_auroc(d, "fin")
        print(f"  {ds}: in-sample weights {np.round(lr.coef_[0], 3)} -> {v:.2f} (better single {best:.2f})")
        out.append({"check": 3, "dataset": ds, "variant": "in-sample weights", "value": v, "t0": best})

    print("== 4. ceiling per class: best mix a in [0,1] of standardised Z and R per class (uses labels)")
    grid = np.linspace(0, 1, 21)
    rows = []
    for (ds, cls), g in df.groupby(["dataset", "class"]):
        res = {"dataset": ds, "class": cls}
        for col, name in (("zf", "Z"), ("r_pca", "R")):
            res[name] = 100 * np.mean([roc_auc_score(h["label"], h[col]) for _, h in g.groupby("seed")])
        best = []
        for _, h in g.groupby("seed"):
            zs, rs = std(h["zf"].to_numpy()), std(h["rf"].to_numpy())
            best.append(max(roc_auc_score(h["label"], (1 - a) * zs + a * rs) for a in grid))
        res["best_mix"] = 100 * np.mean(best)
        normals = g[g["label"] == 0]
        res["normal_rf_median"] = float(normals["rf"].median())  # check 5: null calibration
        anomal = g[g["label"] == 1]
        res["anomal_rf_median"] = float(anomal["rf"].median())
        rho = [spearmanr(h["zf"], h["rf"]).statistic for _, h in g.groupby("seed")]  # check 6: label-free
        res["rho_zr_unlabelled"] = float(np.mean(rho))
        rows.append(res)
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(t.round(2).to_string(index=False))
    print("   (normal_rf_median: how many null-SDs above the reference-only null a NORMAL test photo sits; check 5)")

    print("== 6. label-free rules designed after seeing these data (exploratory; must be confirmed elsewhere)")
    for ds in ("mpdd", "visa"):
        d = df[df["dataset"] == ds].copy()
        parts = []
        for _, h in d.groupby(["class", "seed"]):
            h = h.copy()
            rho = spearmanr(h["zf"], h["rf"]).statistic  # agreement of the two scores over the unlabelled test set
            gate = max(0.0, rho)
            h["gated_rank"] = rankdata(h["zf"]) + gate * rankdata(h["rf"])
            h["test_norm"] = std(h["zf"].to_numpy()) + gate * std(h["rf"].to_numpy())
            parts.append(h)
        d = pd.concat(parts)
        for name, col in (("Z alone", "zf"), ("F3 rank average", None), ("agreement-gated rank", "gated_rank"),
                          ("agreement-gated z-sum", "test_norm")):
            if col is None:
                v = summary["datasets"][ds]["I-AUROC"]["F3_pca"]["mean"]
            else:
                v = class_mean_auroc(d, col)
            print(f"  {ds:5s} {name:22s} {v:7.2f}")
            out.append({"check": 6, "dataset": ds, "variant": name, "value": v, "t0": np.nan})
    pd.DataFrame(out).to_csv(folder / "diagnose.csv", index=False)
    t.to_csv(folder / "diagnose_per_class.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
