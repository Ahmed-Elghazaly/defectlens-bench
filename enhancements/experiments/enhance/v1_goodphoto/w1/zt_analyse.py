"""Apply EXP-V1j-zt-addon's registered rule (runs on the Mac, CPU, seconds): does the nearest-match add-on raise V1's
transductive zero-shot score (zt: the class's most normal-looking test photos serve as good photos)?

Inputs (nothing here reads a model):
  --zt    the zt run (w1.py TRAIN = 'zt'): w*/scores/<dataset>__<class>.npz with ids, labels, settings ['zt|k|'],
          feats (N, 4, 8) in w1.zt_names() order (knn residual top-1% mean and max at final, block 12, block 18, mid).
  --pack  the pack run (outputs/enhance/v1c/full-v2/v1c): V1's zt logit per photo (feat_settings 'zt|k|', p_logit +
          extra), the same photos and the same references (its zt_refs.csv was the zt run's input, SHA-256 pinned).
Fusion: V1 zt logit + lam x signal, lam from 2^-4 ... 2^4 chosen on MPDD + VisA (mean over k = 1, 2, 4, 8); primary signal
b12_top1, the others reported. Rule: promoted if the paired class-cluster bootstrap 95% interval vs V1 zt alone excludes 0
on all four datasets or on the held-out pair and no dataset falls more than 1.0 at any k (extra_scores.judge).
Usage: python zt_analyse.py --zt <zt run> --pack <pack run> [--out decision.json]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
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


ex = _load(HERE / "extra_scores.py", "v1j_extra_scores")  # table, select, judge, summary, sa (an.scores_by_class)
KS = (1, 2, 4, 8)
LAMS = tuple(2.0 ** e for e in range(-4, 5))
PRIMARY = "b12_top1"
BARS_K8 = {"mvtec_ad": 97.8, "visa": 94.1, "mpdd": 79.0, "btad": 94.8}  # ENHANCE 10.1, not re-read in the papers


def load(zt_dir: Path, pack_dir: Path) -> tuple[dict, list[str]]:
    """{(dataset, class): {labels, keys [(k, '')], v1 (N, 4), sig {name: (N, 4)}}} and the signal names."""
    import numpy as np

    pack = ex.sa.an.scores_by_class(pack_dir)
    data, names = {}, None
    for (ds, cls), path in ex.sa.an.scores_by_class(zt_dir).items():
        z = np.load(path)
        if (ds, cls) not in pack:
            raise KeyError(f"{ds}/{cls}: not in the pack run")
        p = np.load(pack[(ds, cls)])
        if [str(i) for i in z["ids"]] != [str(i) for i in p["ids"]]:
            raise ValueError(f"{ds}/{cls}: photo ids differ between the zt and pack runs")
        fn = [str(n) for n in p["feat_names"]]
        fs = [str(s) for s in p["feat_settings"]]
        zs = [str(s) for s in z["settings"]]
        cols = [fs.index(f"zt|{k}|") for k in KS]
        v1 = np.stack([p["feats"][:, c, fn.index("p_logit")].astype(np.float64)
                       + p["feats"][:, c, fn.index("extra")].astype(np.float64) for c in cols], 1)
        idx = [zs.index(f"zt|{k}|") for k in KS]
        names = [str(n) for n in z["feat_names"]]
        data[(ds, cls)] = {"labels": z["labels"].astype(int), "keys": [(k, "") for k in KS], "v1": v1,
                           "sig": {n: z["feats"][:, idx, j].astype(np.float64) for j, n in enumerate(names)}}
    if not data:
        raise ValueError(f"no scores in {zt_dir}")
    return data, names or []


def run(zt_dir: Path, pack_dir: Path) -> dict:
    data, names = load(zt_dir, pack_dir)
    zeros = {key: e["v1"] * 0 for key, e in data.items()}
    base = ex.table({key: {**e, "s1": zeros[key], "s2": zeros[key]} for key, e in data.items()}, 0.0, 0.0)
    out: dict = {"registry": "EXP-V1j-zt-addon", "v1_zt": ex.summary(base, KS), "signals": {}}
    for name in names:
        d = {key: {**e, "s1": e["sig"][name], "s2": zeros[key]} for key, e in data.items()}
        lam, _, cand = ex.select(d, KS, LAMS, (0.0,))
        out["signals"][name] = {"lam_dev": lam, **ex.summary(cand, KS), "rule": ex.judge(cand, base, KS)}
    prim = out["signals"][PRIMARY]
    out["primary"], out["promoted"] = PRIMARY, prim["rule"]["promoted"]
    out["k8_vs_reported_best"] = {ds: {"ours": prim["datasets"][ds]["8"], "v1_zt": out["v1_zt"]["datasets"][ds]["8"],
                                       "reported": bar} for ds, bar in BARS_K8.items()}
    return out


def main(argv: list[str]) -> dict:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    p.add_argument("--zt", required=True)
    p.add_argument("--pack", required=True)
    p.add_argument("--out")
    a = p.parse_args(argv)
    out = run(Path(a.zt), Path(a.pack))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"promoted": out["promoted"], "rule": out["signals"][PRIMARY]["rule"],
                      "k8": out["k8_vs_reported_best"]}, indent=1))
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
