"""Re-score the saved maps of AnomalyVFM-Repro (run P7-gpu8-v1) and AdaptCLIP-Repro (run gpu9-v2, Phase 7) with the
shared evaluator, on a Kaggle CPU next to the files (17 GB that never leave Kaggle).

Inputs (/kaggle/input, mount paths found by manifest, never assumed):
  nanonanite/defectlens-bench-eval-code   the evaluator (MANIFEST.json: commit + SHA-256 of every file, checked)
  nanonanite/anomalyvfm-repro-gpu8        maps/{released,code}/<dataset>/<class>.npz + MAPS_MANIFEST.json
  nanonanite/adaptclip-repro-gpu9         P7/<aux>2<target>/maps/<k>shot_seed<s>/<class>.npz + MAPS_MANIFEST.json
  nanonanite/defectlens-bench-adaptclip-maps  P7maps/<aux>2<target>/maps/<k>shot_seed<s>/... (seeds 20, 30: gpu9's
                                          code on the 7 few-shot sets; v5 onwards)
  nanonanite/defectlens-bench-canonical-masks  canonical 256 px masks: pixel metrics use these, not the files' own
Every class file's SHA-256 is checked against its MAPS_MANIFEST.json before it is scored.
Outputs (/kaggle/working/rescore_p7/):
  testsets/<dataset>.csv   canonical test sets (class, normalized id, label) from AnomalyVFM's released-checkpoint
                           files: its loaders read the authors' data copies with the expected counts on all 17 sets
                           (methods/anomalyvfm/docs/REPORT.md C.4-C.5)
  per_class.csv            one row per class file (score.ROW_FIELDS), with the test-set check
  summary.csv              per dataset: class mean, then mean and sample SD over seeds
  RUN.json                 code commit, manifests used (with their SHA-256), counts, wall time
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

INPUT = Path(os.environ.get("RESCORE_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("RESCORE_OUT", "/kaggle/working/rescore_p7"))
AVFM_VARIANTS = {"released": ("released-radio", "authors' released RADIO checkpoint"),
                 "code": ("retrain-code-seed12", "our RADIO retrain with the released code's defaults, seed 12")}
TEST_SET_REFS = {"headct", "brainmri", "br35h"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def load_code() -> str:
    """Find the code bundle, check every file against its manifest, put it on sys.path; returns the git commit."""
    found = [p.parent for p in INPUT.rglob("MANIFEST.json") if (p.parent / "defectlens_bench").is_dir()]
    if len(found) != 1:
        raise SystemExit(f"expected one code bundle, found {found}")
    root = found[0]
    man = json.loads((root / "MANIFEST.json").read_text())
    bad = [f for f, h in man["files"].items() if sha256(root / f) != h]
    if bad:
        raise SystemExit(f"code bundle differs from its manifest: {bad}")
    sys.path.insert(0, str(root))
    return man["commit"]


def find_jobs() -> list[dict]:
    """One job per class file of every AnomalyVFM / AdaptCLIP P7 manifest; checks each file's SHA-256."""
    jobs = []
    for man_path in sorted(INPUT.rglob("MAPS_MANIFEST.json")):
        p = man_path.as_posix()
        man = json.loads(man_path.read_text())
        m_avfm = re.search(r"/maps/(released|code)/([^/]+)/MAPS_MANIFEST\.json$", p)
        m_acl = re.search(r"/P7(?:maps)?/([a-z0-9]+)2([a-z0-9_]+)/maps/(\d+)shot_seed(\d+)/MAPS_MANIFEST\.json$", p)
        if m_avfm:
            variant, note = AVFM_VARIANTS[m_avfm.group(1)]
            base = {"source": "anomalyvfm", "variant": variant, "dataset": man["info"].get("dataset", m_avfm.group(2)),
                    "shots": 0, "seed": "0", "note": note}
        elif m_acl:
            aux, target, shots, seed = m_acl.groups()
            note = f"our B2 checkpoint (seed 10, epoch 15) trained on {aux}"
            if target in TEST_SET_REFS and int(shots) > 0:
                note += "; references from the test set (no train split)"
            if target == "ksdd":
                note += "; KSDD as 340 strips (AdaCLIP's sdd-pre.py, its paper's protocol)"
            if "/P7maps/" in p:  # not gpu9's recorded run: its code run again to save these seeds' maps
                note += "; re-run of gpu9-v2's code to save maps (Kaggle defectlens-bench-adaptclip-maps)"
            base = {"source": "adaptclip", "variant": f"retrain-b2-seed10-aux-{aux}", "dataset": target,
                    "shots": int(shots), "seed": seed, "note": note}
        else:
            continue
        for cls, entry in sorted(man["classes"].items()):
            f = man_path.parent / entry["file"]
            jobs.append({**base, "class": cls, "path": str(f), "sha256": entry["sha256"], "manifest": p,
                         "manifest_sha256": sha256(man_path)})
    return jobs


def check_file(job: dict) -> str:
    return "" if sha256(Path(job["path"])) == job["sha256"] else job["path"]


_STORE = None


def score_job(args: tuple[dict, dict, str]) -> dict:
    job, testsets, masks_root = args
    from defectlens_bench.eval.score import MaskStore, score_file

    global _STORE
    if _STORE is None:  # one canonical-mask store per worker process (it caches the classes it has read)
        _STORE = MaskStore(Path(masks_root))
    return score_file(Path(job["path"]), source=job["source"], variant=job["variant"], dataset=job["dataset"],
                      cls=job["class"], shots=job["shots"], seed=job["seed"], note=job["note"], testsets=testsets,
                      masks=_STORE)


def main() -> None:
    t0 = time.time()
    commit = load_code()
    from defectlens_bench.eval.score import ROW_FIELDS, SUMMARY_FIELDS, aggregate, testset_rows, write_csv

    jobs = find_jobs()
    print(f"code {commit[:10]}; {len(jobs)} class files", flush=True)
    with ProcessPoolExecutor(4) as ex:
        bad = [b for b in ex.map(check_file, jobs) if b]
    if bad:
        raise SystemExit(f"{len(bad)} files differ from their manifests, e.g. {bad[:3]}")
    # canonical test sets from the released-checkpoint files (one per dataset and class)
    testsets: dict[tuple[str, str], dict[str, int]] = {}
    per_dataset: dict[str, list[dict]] = {}
    for j in jobs:
        if j["source"] == "anomalyvfm" and j["variant"] == "released-radio":
            rows = testset_rows(Path(j["path"]), j["dataset"], j["class"])
            from defectlens_bench.eval.protocol import canonical

            ds, cls = canonical(j["dataset"], j["class"])
            testsets[(ds, cls)] = {r["id"]: r["label"] for r in rows}
            per_dataset.setdefault(ds, []).extend(rows)
    for ds, rows in per_dataset.items():
        write_csv(OUT / "testsets" / f"{ds}.csv", rows, ["class", "id", "label"])
    print(f"canonical test sets: {len(per_dataset)} datasets, {len(testsets)} classes", flush=True)
    found = [p.parent for p in INPUT.rglob("MASKS_MANIFEST.json")]
    if len(found) != 1:
        raise SystemExit(f"expected one canonical-mask store, found {found}")
    with ProcessPoolExecutor(4) as ex:
        rows = list(ex.map(score_job, [(j, testsets, str(found[0])) for j in jobs], chunksize=1))
    write_csv(OUT / "per_class.csv", rows, ROW_FIELDS)
    # every scored file's raw ids: test-set checks can be redone off Kaggle if a matching rule changes
    from defectlens_bench.eval import compact

    id_rows = []
    for j in jobs:
        d = compact.load(Path(j["path"]))
        id_rows += [{"source": j["source"], "variant": j["variant"], "dataset": j["dataset"], "class": j["class"],
                     "shots": j["shots"], "seed": j["seed"], "id": i, "label": int(lab)}
                    for i, lab in zip(d["ids"].tolist(), d["labels"].tolist(), strict=True)]
    write_csv(OUT / "ids.csv", id_rows, ["source", "variant", "dataset", "class", "shots", "seed", "id", "label"])
    write_csv(OUT / "summary.csv", aggregate(rows), SUMMARY_FIELDS)
    manifests = sorted({(j["manifest"].split("/input/", 1)[-1], j["manifest_sha256"]) for j in jobs})
    (OUT / "RUN.json").write_text(json.dumps({
        "code_commit": commit, "class_files": len(jobs), "rows": len(rows),
        "non_canonical_rows": sum(r["testset"] != "canonical" for r in rows),
        "manifests": [{"path": m, "sha256": h} for m, h in manifests], "wall_seconds": round(time.time() - t0, 1),
    }, indent=1))
    print(f"done: {len(rows)} rows in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
