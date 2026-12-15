"""Kaggle CPU job: pixel-AUROC bootstrap draws of the class files that stay on Kaggle (benchmark/pixel_draws.py).

What: reads benchmark_data/pixel_draws_jobs.json from the eval-code bundle (made by bootstrap_pixel_run.py jobs: one
entry per class file behind a zero-shot / transductive P-AUROC cell of RESULTS.md, with its path at extraction time
and its SHA-256), finds every file in the attached notebook outputs (resolve: Kaggle's mount layout has changed
between runs, so a file is also looked up under its notebook's folder wherever it is mounted), accepts it only if
its SHA-256 is the row's, and runs pixel_draws.main on the canonical mask store. Output /kaggle/working/pixel_draws
(INDEX.csv + one small draws file per class), imported as benchmark/results/pixel_draws_kaggle.
CPU only, no internet.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/pixel_draws")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def resolve(path: str, mounts: dict[str, Path]) -> list[Path]:
    """Where a file recorded at `path` may be now: the path itself, then the same place under its notebook's folder
    wherever that is mounted (".../<slug>/<rest>" with mounts {slug: folder})."""
    p = Path(path)
    out = [p]
    parts = p.parts
    for i, part in enumerate(parts):
        if part in mounts:
            out.append(mounts[part].joinpath(*parts[i + 1:]))
    return out


def main() -> None:
    t0 = time.time()
    code = [p.parent for p in INPUT.rglob("MANIFEST.json") if (p.parent / "defectlens_bench").is_dir()]
    if len(code) != 1:
        raise RuntimeError(f"expected one eval-code bundle, found {code}")
    man = json.loads((code[0] / "MANIFEST.json").read_text())
    bad = [f for f, h in man["files"].items() if sha256(code[0] / f) != h]
    if bad:
        raise RuntimeError(f"eval-code bundle differs from its manifest: {bad}")
    sys.path[:0] = [str(code[0]), str(code[0] / "benchmark_data")]
    import pixel_draws

    masks = [p.parent for p in INPUT.rglob("MASKS_MANIFEST.json")]
    if len(masks) != 1:
        raise RuntimeError(f"expected one canonical-mask store, found {masks}")
    jobs = json.loads((code[0] / "benchmark_data" / "pixel_draws_jobs.json").read_text())
    slugs = {Path(j["path"]).parts[i + 1] for j in jobs for i, part in enumerate(Path(j["path"]).parts)
             if part == "nanonanite"}
    mounts = {}
    for slug in slugs:
        hits = [p for p in INPUT.glob("**/" + slug) if p.is_dir()]
        if hits:
            mounts[slug] = min(hits, key=lambda p: len(p.parts))
    found, missing = [], []
    for j in jobs:
        hit = next((c for c in resolve(j["path"], mounts) if c.is_file() and sha256(c) == j["file_sha256"]), None)
        if hit is None:
            missing.append(j["key"])
        else:
            found.append({**j, "path": str(hit)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "RESOLVED.json").write_text(json.dumps({"found": len(found), "missing": missing}, indent=1))
    print(f"{len(found)} files found by SHA-256, {len(missing)} missing", flush=True)
    jp = Path("/tmp/pixel_jobs.json")
    jp.write_text(json.dumps(found))
    pixel_draws.main(jp, OUT, masks[0])
    (OUT / "RUN.json").write_text(json.dumps({"eval_code_commit": man["commit"], "jobs": len(jobs),
                                              "found": len(found), "missing": len(missing),
                                              "wall_min": round((time.time() - t0) / 60, 1)}, indent=1))


if __name__ == "__main__":
    main()
