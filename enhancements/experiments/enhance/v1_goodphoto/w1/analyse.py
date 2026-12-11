"""Apply EXP-V1d-rawhead's registered decision rule to W1's output, and EXP-V1e-w1b's (the same rule) to W1b's
(runs on the Mac, CPU, seconds; the entry is read from the runs' STATUS.json, see registry_of).

What: w1.py retrains V1 with an image head on the raw good-photo residuals and writes, per flag (rawhead, rawrel),
per-class metrics for k = 0 and every (k, draw) (metrics_image.csv, metrics_pixel.csv), the training log with the head
weights of every step (train_log.csv) and per-photo logit parts (w*/scores/<dataset>__<class>.npz). This script compares
each flag with V1 run v3 as the pack run scored it (variant 'base': V1's trained weights, the same test photos (P7 ids),
good-photo draws 42-46 and metric code), class by class on the same draws, and applies the rule written in
experiments/registry.yaml before the runs:
  promoted  the four-dataset mean (MPDD, VisA, MVTec AD, BTAD) rises over V1 at k = 1 and at k = 4, MPDD stays above
            the best reported values (84.6 at k = 1, 87.2 at k = 4) and k = 0 stays within 0.5 of V1 on every dataset;
  winner    between promoted flags, the higher four-dataset mean over k = 1 and 4.
Reported, not ruled: paired class-cluster bootstrap 95% intervals (B = 1000) of every gain; pixel metrics at draw 42
(k = 0, 1, 4) against V1's; the head weights after the last step, named by feature; transistor 'misplaced' (per-type
AUROC from the saved logits) and the MPDD brackets per class; the stop-rule check (a k = 0 dataset mean more than 1.0
from V1's); the probe's training-free reference (V1 + 1 x mid12_any, four-dataset mean 94.64 over k = 1 and 4 at a
test-chosen weight); reading checks (class AUROC recomputed from the saved logits equals the csv, for W1 and for the
pack; with --v1, the pack's base rows equal V1 run v3's own rows on MPDD and VisA).
Metric convention (V1's): per-class image AUROC in percent; a dataset value is the class mean of each class's mean over
the draws (= the class mean per draw, then the mean over the draws, as every class has the same draws); k = 0 has none.
Usage: python experiments/enhance/v1_goodphoto/w1/analyse.py --run rawhead=<dir> [--run rawrel=<dir>]
       --base <pack dir> [--v1 <V1 run v3 metrics_image.csv>] [--out decision.json] [--allow-smoke]
  <dir>       a downloaded W1 output folder (STATUS.json, metrics_image.csv, metrics_pixel.csv, train_log.csv, w*/scores)
  <pack dir>  the pack run's folder (metrics_image.csv, metrics_pixel.csv, w*/scores)
  --allow-smoke  judge a smoke run on the classes and draws it has (a pipeline check, never a decision)
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RULE_K = (1, 4)  # registry: the four-dataset mean must rise over V1 at k = 1 and at k = 4
K_ALL = (0, 1, 2, 4)  # k = 0 (head silent, V1's zero-shot path) and the evaluated numbers of good photos
MPDD_BEST = {1: 84.6, 4: 87.2}  # best reported MPDD image AUROC at 1 / 4 shots (source-reported; ENHANCE.md §10.1)
K0_TOL = 0.5  # registry: k = 0 within 0.5 of V1 on every dataset (both ways: the head is silent at k = 0)
K0_STOP = 1.0  # registry stop rule: investigate if k = 0 differs from V1 by more than 1.0
EPS = 1e-9  # float noise allowance for the 'within' tests (a 0.5 difference must not fail as 0.5000000001)
PROBE_REF = 94.64  # registry: probe's V1 + 1 x mid12_any, four-dataset mean over k = 1 and 4 (reference, not a rule)
BASE = "base"  # the pack run's name for V1 run v3 as trained; V1 run v3's own csv has no variant column
HARD_TYPES = (("mvtec_ad", "transistor", "misplaced"),)  # registry: reported per defect type
BRACKETS = ("bracket_black", "bracket_brown", "bracket_white")  # registry: the MPDD brackets, per class


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


w1 = _load(HERE / "w1.py", "v1d_w1_for_analyse")  # DATASETS, FLAGS, TAP_BLOCKS, PIXEL_*, n_features (no drift)
pa = _load(HERE.parent / "pack" / "analyse.py", "v1c_analyse_for_w1")  # auroc, boot_ci, mean (the pack's own)

Key = tuple[str, str, int, str]  # (dataset, class, k, seed); seed '' for k = 0


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def feature_names(flag: str) -> list[str]:
    """Names of the head's inputs in head_stats order: per map (final layer, then each tapped block, 1-based) its
    top-1% mean and max, and for rawrel also median and MAD."""
    maps = ["final"] + [f"block{b + 1}" for b in w1.TAP_BLOCKS]
    stats = ("top1", "max", "median", "mad") if flag == "rawrel" else ("top1", "max")
    names = [f"{m}_{s}" for m in maps for s in stats]
    if len(names) != w1.n_features(flag):  # also rejects an unknown flag (n_features raises)
        raise ValueError(f"{flag}: {len(names)} names for {w1.n_features(flag)} features")
    return names


def index(rows: list[dict], variant: str, metric: str, ks=K_ALL) -> dict[Key, float]:
    """{(dataset, class, k, seed): metric} of one variant's rows with k in ks (rows without a variant column count as
    BASE). Refuses duplicate rows, which would silently weight a class twice."""
    out: dict[Key, float] = {}
    for r in rows:
        if r.get("variant", BASE) != variant or r["dataset"] not in w1.DATASETS or int(r["k"]) not in ks:
            continue
        key = (r["dataset"], r["class"], int(r["k"]), r["seed"])
        if key in out:
            raise ValueError(f"duplicate row {key}")
        out[key] = float(r[metric])
    return out


def pair(run: dict[Key, float], base: dict[Key, float], partial: bool) -> dict[tuple[str, int], dict[str, tuple]]:
    """{(dataset, k): {class: (W1, V1)}}, each the mean over the draws both have. Full mode: the run must have exactly
    V1's keys (the rule compares the same classes and draws); partial (smoke): the keys both have."""
    want, have = set(base), set(run)
    if not partial and want != have:
        missing, extra = sorted(want - have), sorted(have - want)
        raise ValueError(f"run and V1 rows differ: missing {missing[:4]} ({len(missing)}), "
                         f"extra {extra[:4]} ({len(extra)})")
    acc: dict = defaultdict(lambda: defaultdict(list))
    for key in sorted(want & have):
        ds, cls, k, _ = key
        acc[(ds, k)][cls].append((run[key], base[key]))
    out: dict[tuple[str, int], dict[str, tuple]] = {}
    for dk, per_class in acc.items():
        if len({len(v) for v in per_class.values()}) != 1:
            raise ValueError(f"{dk}: classes have different numbers of draws")
        out[dk] = {cls: (pa.mean(a for a, _ in v), pa.mean(b for _, b in v)) for cls, v in per_class.items()}
    return out


def compare(pairs: dict[tuple[str, int], dict[str, tuple]]) -> dict[str, dict]:
    """{k: {"datasets": {ds: {w1, v1, gain, ci95}}, "four": {...} if all four datasets are there}} with paired
    class-cluster bootstrap intervals of the gains (classes resampled within each dataset)."""
    out: dict[str, dict] = {}
    for k in K_ALL:
        here = [ds for ds in w1.DATASETS if (ds, k) in pairs]
        if not here:
            continue
        gains = {ds: {c: a - b for c, (a, b) in pairs[(ds, k)].items()} for ds in here}
        entry: dict = {"datasets": {}}
        for ds in here:
            vals = pairs[(ds, k)].values()
            entry["datasets"][ds] = {"w1": pa.mean(a for a, _ in vals), "v1": pa.mean(b for _, b in vals),
                                     "gain": pa.mean(gains[ds].values()), "ci95": pa.boot_ci({ds: gains[ds]})}
        if len(here) == len(w1.DATASETS):
            d = entry["datasets"]
            entry["four"] = {"w1": pa.mean(d[ds]["w1"] for ds in here), "v1": pa.mean(d[ds]["v1"] for ds in here),
                             "gain": pa.mean(d[ds]["gain"] for ds in here), "ci95": pa.boot_ci(gains)}
        out[str(k)] = entry
    return out


def rule(by_k: dict[str, dict]) -> dict:
    """The registry's promotion rule on compare()'s output; 'complete' is False when a needed k or dataset is
    missing (then nothing is promoted)."""
    complete = all(str(k) in by_k and "four" in by_k[str(k)] for k in (0, *RULE_K))
    if not complete:
        return {"complete": False, "promoted": False}
    rises = {str(k): by_k[str(k)]["four"]["gain"] > 0 for k in RULE_K}
    mpdd = {str(k): by_k[str(k)]["datasets"]["mpdd"]["w1"] > MPDD_BEST[k] for k in RULE_K}
    k0 = {ds: abs(v["gain"]) <= K0_TOL + EPS for ds, v in by_k["0"]["datasets"].items()}
    return {"complete": True, "rises_over_v1": rises, "mpdd_above_best_reported": mpdd, "k0_within_0.5": k0,
            "promoted": all(rises.values()) and all(mpdd.values()) and all(k0.values())}


def rank_value(by_k: dict[str, dict]) -> float | None:
    """The winner criterion: W1's four-dataset mean over k = 1 and 4 (None if a k is incomplete)."""
    if not all(str(k) in by_k and "four" in by_k[str(k)] for k in RULE_K):
        return None
    return pa.mean(by_k[str(k)]["four"]["w1"] for k in RULE_K)


def per_class(pairs: dict[tuple[str, int], dict[str, tuple]]) -> dict[str, dict]:
    """{dataset: {class: {k: {w1, v1, gain}}}}: where a gain or a loss comes from."""
    out: dict[str, dict] = defaultdict(lambda: defaultdict(dict))
    for (ds, k), classes in sorted(pairs.items()):
        for cls, (a, b) in classes.items():
            out[ds][cls][str(k)] = {"w1": a, "v1": b, "gain": a - b}
    return {ds: dict(v) for ds, v in out.items()}


def pixel(run_rows: list[dict], base_rows: list[dict], flag: str, partial: bool) -> dict[str, dict]:
    """{k: {dataset: {metric: {w1, v1, gain}}}} of the pixel metrics where both were computed (draw 42 for k = 1, 4;
    k = 0 has no draw): class means over the same classes."""
    out: dict[str, dict] = defaultdict(dict)
    for m in w1.PIXEL_METRICS:
        run = index(run_rows, flag, m, w1.PIXEL_K)
        base = {key: v for key, v in index(base_rows, BASE, m, w1.PIXEL_K).items()
                if key[3] in ("", str(w1.PIXEL_DRAW))}
        for (ds, k), classes in pair(run, base, partial).items():
            vals = classes.values()
            a, b = pa.mean(x for x, _ in vals), pa.mean(y for _, y in vals)
            out[str(k)].setdefault(ds, {})[m] = {"w1": a, "v1": b, "gain": a - b}
    return dict(out)


def head_report(train_log: Path, flag: str) -> dict:
    """The head after training: weights of the last logged step (train_log.csv keeps every step), named by feature;
    the largest |weight| (registry stop rule: below 0.05 at step 100 means the head did not learn); whether every loss
    was finite; and V1's own two compare weights for scale."""
    rows = read_csv(train_log)
    last = rows[-1]
    weights = json.loads(last["head_w"])
    names = feature_names(flag)
    if len(weights) != len(names):
        raise ValueError(f"{train_log}: {len(weights)} head weights for flag {flag} ({len(names)} features)")
    return {"step": int(last["step"]), "weights": dict(zip(names, weights, strict=True)),
            "max_abs": max(abs(w) for w in weights), "all_losses_finite": all(math.isfinite(float(r["loss"]))
                                                                               for r in rows),
            "v1_img_w": json.loads(last["img_w"])}


def load_logits(path: Path) -> dict:
    """One class's per-photo image logits from a scores npz: W1's (settings 'k|draw', logit = the sum of its 3 parts)
    or the pack's (settings 'variant|k|draw'; logit of 'base' = p_logit + extra). Returns {"labels": (N,) int,
    "types": defect folder per photo ('good' / 'ok' for normal ones), "logits": {(k, seed): (N,) float64}}.
    Logits, not the saved float32 probabilities: a probability rounded to float32 can tie two photos."""
    import numpy as np

    z = np.load(path)
    labels = z["labels"].astype(int)
    types = [Path(str(i)).parts[-2] for i in z["ids"]]
    logits: dict[tuple[int, str], Any] = {}
    if "parts" in z.files:  # W1
        for j, s in enumerate(z["settings"]):
            k, seed = str(s).split("|")
            logits[(int(k), seed)] = z["parts"][:, j, :].astype(np.float64).sum(axis=1)
    else:  # the pack
        names = [str(n) for n in z["feat_names"]]
        ip, ie = names.index("p_logit"), names.index("extra")
        for j, s in enumerate(z["feat_settings"]):
            variant, k, seed = str(s).split("|")
            if variant == BASE:
                logits[(int(k), seed)] = (z["feats"][:, j, ip].astype(np.float64)
                                          + z["feats"][:, j, ie].astype(np.float64))
    return {"labels": labels, "types": types, "logits": {key: v for key, v in logits.items() if key[0] in K_ALL}}


def scores_by_class(folder: Path) -> dict[tuple[str, str], Path]:
    """{(dataset, class): npz path} of a run's w*/scores/ folders (both GPUs)."""
    out: dict[tuple[str, str], Path] = {}
    for f in sorted(folder.glob("w*/scores/*.npz")):
        ds, cls = f.stem.split("__", 1)
        if (ds, cls) in out:
            raise ValueError(f"{ds}/{cls} scored twice: {out[(ds, cls)]} and {f}")
        out[(ds, cls)] = f
    return out


def type_auroc(entry: dict, defect: str, k: int) -> float | None:
    """AUROC of the normal photos against one defect type's photos at k, averaged over the draws; None if absent."""
    import numpy as np

    labels, types = entry["labels"], np.asarray(entry["types"])
    keep = (labels == 0) | (types == defect)
    if not (types[keep] == defect).any():
        return None
    vals = [pa.auroc(s[keep], labels[keep]) for (kk, _), s in entry["logits"].items() if kk == k]
    return pa.mean(vals) if vals else None


def hard_types(run_npz: dict, base_npz: dict) -> dict[str, dict]:
    """{'<dataset>/<class>/<type>': {k: {w1, v1, gain}}} for HARD_TYPES (only the draws both runs have)."""
    out: dict[str, dict] = {}
    for ds, cls, defect in HARD_TYPES:
        if (ds, cls) not in run_npz or (ds, cls) not in base_npz:
            continue
        a, b = load_logits(run_npz[(ds, cls)]), load_logits(base_npz[(ds, cls)])
        common = set(a["logits"]) & set(b["logits"])
        a["logits"] = {key: v for key, v in a["logits"].items() if key in common}
        b["logits"] = {key: v for key, v in b["logits"].items() if key in common}
        entry = {}
        for k in K_ALL:
            va, vb = type_auroc(a, defect, k), type_auroc(b, defect, k)
            if va is not None and vb is not None:
                entry[str(k)] = {"w1": va, "v1": vb, "gain": va - vb}
        out[f"{ds}/{cls}/{defect}"] = entry
    return out


def reading_check(npz: dict[tuple[str, str], Path], csv_index: dict[Key, float]) -> dict:
    """Class AUROC recomputed from the saved logits against the csv's I-AUROC, over every class and setting both
    have: proves the npz are read the way the metrics were computed. Returns {checked, max_abs_diff}."""
    diffs = []
    for (ds, cls), path in npz.items():
        entry = load_logits(path)
        for (k, seed), s in entry["logits"].items():
            if (ds, cls, k, seed) in csv_index:
                diffs.append(abs(pa.auroc(s, entry["labels"]) - csv_index[(ds, cls, k, seed)]))
    return {"checked": len(diffs), "max_abs_diff": max(diffs) if diffs else None}


def check_status(run_dir: Path, flag: str, allow_smoke: bool) -> dict:
    """STATUS.json of a run: must be ok, of the named flag, and a full run unless smoke runs are allowed."""
    st = json.loads((run_dir / "STATUS.json").read_text())
    if not st.get("ok"):
        raise ValueError(f"{run_dir}: run not ok (phase {st.get('phase')!r}, error {st.get('error')!r})")
    if st.get("flag") != flag:
        raise ValueError(f"{run_dir}: STATUS flag is {st.get('flag')!r}, not {flag!r}")
    if st.get("mode") != "full" and not allow_smoke:
        raise ValueError(f"{run_dir}: mode {st.get('mode')!r}; pass --allow-smoke to check a smoke run")
    return {"mode": st.get("mode"), "phase": st.get("phase"), "elapsed_s": st.get("elapsed_s"),
            "bundle_commit": st.get("bundle_commit")}


def signal_auroc(run_npz: dict, flag: str) -> dict[str, dict[str, dict[str, float]]]:
    """Reported, not ruled (added after W1b, 2026-12-10): {dataset: {k: {signal: AUROC}}} for k >= 1, where the signals
    are V1's own logit (parts 0 + 1), the head's logit alone (part 2) and each head input alone (feats, raw; a larger
    residual = more anomalous); AUROC averaged over the draws, then over the classes. Why: W1b lost at k = 1 although
    the head's inputs ranked the test photos well one by one; this table separates "the inputs carry no signal" from
    "the head weighs them wrongly". Runs without per-photo features (the pack) are skipped."""
    import numpy as np

    names = feature_names(flag)
    acc: dict[tuple[str, int], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (ds, _cls), path in sorted(run_npz.items()):
        z = np.load(path)
        if "feats" not in z.files:
            continue
        if z["feats"].shape[-1] != len(names):
            raise ValueError(f"{path}: {z['feats'].shape[-1]} features, the {flag} head reads {len(names)}")
        labels = z["labels"].astype(int)
        per: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for j, setting in enumerate(z["settings"]):
            k = int(str(setting).split("|")[0])
            if k == 0:  # no good photo: no residuals, the head is silent
                continue
            parts, feats = z["parts"][:, j, :].astype(np.float64), z["feats"][:, j, :].astype(np.float64)
            per[k]["v1"].append(pa.auroc(parts[:, 0] + parts[:, 1], labels))
            per[k]["head"].append(pa.auroc(parts[:, 2], labels))
            for c, name in enumerate(names):
                per[k][name].append(pa.auroc(feats[:, c], labels))
        for k, cols in per.items():
            for name, vals in cols.items():
                acc[(ds, k)][name].append(pa.mean(vals))
    out: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for (ds, k), cols in sorted(acc.items()):
        out[ds][str(k)] = {name: pa.mean(vals) for name, vals in cols.items()}
    return dict(out)


def judge_flag(run_dir: Path, flag: str, base_dir: Path, allow_smoke: bool) -> dict:
    """Everything the registry asks for one flag (see the module header)."""
    status = check_status(run_dir, flag, allow_smoke)
    partial = status["mode"] != "full"
    run_rows, base_rows = read_csv(run_dir / "metrics_image.csv"), read_csv(base_dir / "metrics_image.csv")
    run_idx, base_idx = index(run_rows, flag, "I-AUROC"), index(base_rows, BASE, "I-AUROC")
    pairs = pair(run_idx, base_idx, partial)
    by_k = compare(pairs)
    run_npz, base_npz = scores_by_class(run_dir), scores_by_class(base_dir)
    value = rank_value(by_k)
    v1_value = (pa.mean(by_k[str(k)]["four"]["v1"] for k in RULE_K) if value is not None else None)
    out = {"status": status, "smoke": partial, "by_k": by_k, "rule": rule(by_k),
           "stop_rule_k0_over_1.0": ({ds: abs(v["gain"]) > K0_STOP for ds, v in by_k["0"]["datasets"].items()}
                                     if "0" in by_k else None),
           "k1_k4_four_dataset_mean": {"w1": value, "v1": v1_value, "probe_reference": PROBE_REF,
                                       "w1_minus_probe": None if value is None else value - PROBE_REF},
           "brackets": {cls: v for cls, v in per_class(pairs).get("mpdd", {}).items() if cls in BRACKETS},
           "hard_types": hard_types(run_npz, base_npz),
           "per_class": per_class(pairs),
           "pixel": pixel(read_csv(run_dir / "metrics_pixel.csv"), read_csv(base_dir / "metrics_pixel.csv"), flag,
                          partial),
           "head": head_report(run_dir / "train_log.csv", flag),
           "signals": signal_auroc(run_npz, flag),
           "reading_check": reading_check(run_npz, run_idx)}
    if partial:
        out["rule"]["promoted"] = False  # a smoke run checks the pipeline; it never decides
        out["rule"]["note"] = "smoke run: judged on the classes and draws it has; not a decision"
    return out


def winner(flags: dict[str, dict]) -> str | None:
    """Between promoted flags, the higher four-dataset mean over k = 1 and 4 (ties: the first in FLAGS order)."""
    promoted = [f for f in w1.FLAGS if f in flags and flags[f]["rule"]["promoted"]]
    if not promoted:
        return None
    return max(promoted, key=lambda f: (flags[f]["k1_k4_four_dataset_mean"]["w1"], -w1.FLAGS.index(f)))


def base_checks(base_dir: Path, v1_csv: Path | None) -> dict:
    """Reading checks of the baseline: the pack's saved base logits against its csv, and (with v1_csv) the pack's
    base rows against V1 run v3's own rows on the keys both have (MPDD and VisA)."""
    base_idx = index(read_csv(base_dir / "metrics_image.csv"), BASE, "I-AUROC")
    out: dict = {"pack_npz_vs_csv": reading_check(scores_by_class(base_dir), base_idx)}
    if v1_csv is not None:
        own = index(read_csv(v1_csv), BASE, "I-AUROC")
        common = set(own) & set(base_idx)
        out["pack_vs_v1_run_v3"] = {"checked": len(common),
                                    "max_abs_diff": max((abs(own[k] - base_idx[k]) for k in common), default=None)}
    return out


def registry_of(folders: list[Path]) -> str:
    """The registry entry the runs belong to, from their STATUS.json: W1b runs record the frozen V1 weights they read
    ("v1_weights"), W1 runs do not. Mixing the two in one decision is refused (they answer different entries)."""
    ids = {"EXP-V1e-w1b" if "v1_weights" in json.loads((f / "STATUS.json").read_text()) else "EXP-V1d-rawhead"
           for f in folders}
    if len(ids) != 1:
        raise SystemExit(f"runs of different registry entries in one decision: {sorted(ids)}")
    return ids.pop()


def main(argv: list[str]) -> dict:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    p.add_argument("--run", action="append", required=True, help="<flag>=<downloaded W1 output folder>")
    p.add_argument("--base", required=True, help="the pack run's folder (V1 run v3 as variant 'base')")
    p.add_argument("--v1", help="V1 run v3's metrics_image.csv, for the baseline parity check")
    p.add_argument("--out", help="write the decision json here")
    p.add_argument("--allow-smoke", action="store_true")
    a = p.parse_args(argv)
    runs = {}
    for item in a.run:
        flag, _, folder = item.partition("=")
        if flag not in w1.FLAGS or not folder:
            raise SystemExit(f"--run wants <flag>=<folder> with a flag in {w1.FLAGS}, not {item!r}")
        runs[flag] = Path(folder)
    base_dir = Path(a.base)
    flags = {flag: judge_flag(folder, flag, base_dir, a.allow_smoke) for flag, folder in runs.items()}
    out = {"registry": registry_of(list(runs.values())), "baseline": f"{base_dir} variant {BASE!r} (V1 run v3's weights)",
           "flags": flags, "winner": winner(flags), "base_checks": base_checks(base_dir, Path(a.v1) if a.v1 else None)}
    text = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(text)
    print(text)
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
