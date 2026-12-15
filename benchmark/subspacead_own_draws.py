"""SubspaceAD's own few-shot references, as its recorded runs used them: benchmark/subspacead_own_draws.json.

What: reads the model records of SubspaceAD's recorded industrial run (methods/subspacead/results/industrial_6datasets,
subspacead_ckpt/full/<feature id>/<fit id>/<dataset>/<category>/meta.json: regime R, "cfgs" = [k, seed] per PCA
model, "shots_used" = its reference images as paths inside the dataset folder, "ranks" = the PCA rank each fit chose)
and writes, per canonical dataset and class: SubspaceAD's dataset id (its rotation key starts with it), every
setting's references and recorded PCA rank.
Why: the SubspaceAD runner's parity mode (REFS = "own", kaggle/gap/subspacead_parity) re-runs exactly these settings
with SubspaceAD's own rotation key ("{dataset}/{category}/{path inside the dataset}", its _stat_key): equal PCA ranks
and image metrics show that the runner reproduces SubspaceAD's own few-shot code.
Scope: the five sets of that run with the benchmark's data (MVTec AD, VisA, MPDD, BTAD, DTD-Synthetic). Its KSDD2 is
a 512 px resized copy (another test set) and DAGM was run with another feature id (ksdd2_dagm), so both are left out.
Usage: python benchmark/subspacead_own_draws.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "methods/subspacead/results/industrial_6datasets/subspacead_ckpt/full"
CANONICAL = {"mvtec": "mvtec", "visa": "visa", "mpdd": "mpdd", "btad": "btad", "dtd": "dtd_synthetic"}
OUT = ROOT / "benchmark" / "subspacead_own_draws.json"


def collect(run: Path = RUN) -> dict:
    """{canonical dataset: {class: {"sub_ds": its id, "settings": {"<k>_<seed>": {"shots": [...], "rank": r}}}}}."""
    fits = sorted(p for p in run.glob("feat_*/fit_*") if p.is_dir())
    if len(fits) != 1:
        raise SystemExit(f"expected one regime-R fit folder in {run}, found {fits}")
    out: dict = {}
    for sub_ds, ds in CANONICAL.items():
        for meta_path in sorted((fits[0] / sub_ds).glob("*/meta.json")):
            meta = json.loads(meta_path.read_text())
            if meta.get("regime") != "R":
                raise SystemExit(f"{meta_path}: not a regime-R record")
            cfgs, shots, ranks = meta["cfgs"], meta["shots_used"], meta["ranks"]
            if not len(cfgs) == len(shots) == len(ranks):
                raise SystemExit(f"{meta_path}: cfgs, shots_used and ranks differ in length")
            settings = {}
            for (k, seed), refs, rank in zip(cfgs, shots, ranks, strict=True):
                if len(refs) != k:
                    raise SystemExit(f"{meta_path}: {k}-shot setting with {len(refs)} references")
                settings[f"{k}_{seed}"] = {"shots": list(refs), "rank": int(rank)}
            out.setdefault(ds, {})[meta_path.parent.name] = {"sub_ds": sub_ds, "fit": fits[0].name,
                                                             "settings": settings}
    return out


def main() -> None:
    data = collect()
    OUT.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    n = sum(len(c["settings"]) for d in data.values() for c in d.values())
    print(f"{OUT.relative_to(ROOT)}: {sum(len(d) for d in data.values())} classes, {n} settings")


if __name__ == "__main__":
    main()
