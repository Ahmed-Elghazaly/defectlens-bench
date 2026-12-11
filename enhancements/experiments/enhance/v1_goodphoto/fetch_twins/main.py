"""V1 data step (Kaggle, CPU only, internet on): fetch the clean twin of every defect photo in AnomalyVFM's training sample.

What and why: V1 (ENHANCE.md §7, backlog TASK-57) teaches AnomalyVFM to compare a test photo with good photos. Its
training uses each synthetic defect photo `train/bad/X.png` together with the clean photo it was inpainted from,
`train/ok/X.png` (same file name; AnomalyVFM generate_dataset.py lines 287-315 write the pair). The owner's
AnomalyVFM-Repro put the code config's 6,400 training draws on Kaggle; 355 of their 3,201 defect photos already have
the twin among those draws, the other 2,846 twins (4.72 GB compressed) are fetched here. Owner approved the
download on 2026-12-08 (question "Fetch 4.7 GB").
How: AnomalyVFM-Repro's zipfetch (tested, used by its D2 notebook) reads single files out of the released 94 GB zip
with HTTP range requests at a pinned dataset revision and checks every file's size and CRC-32 against the zip's
central directory. We import it from the owner's private code bundle after checking its SHA-256.
Output (/kaggle/working, attached later to the V1 training notebook): twins/train/ok/<X>.png, TWINS_MANIFEST.json,
STATUS.json. Licence: the dataset card declares MIT; the files stay in a private notebook output.
"""

import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
DEST = WORK / "twins"
BUNDLE_KIND = "anomalyvfm-repro-code-bundle"
# SHA-256 of the bundle files we rely on, read from the bundle's MANIFEST.json (repo commit 80cc190, 2026-12-07)
# and equal to the files read on the Mac on 2026-12-08 (AnomalyVFM-Repro HEAD 173d1ad).
PINNED = {
    "repo/src/anomalyvfm_repro/zipfetch.py": "b8763877e36f0888bdd4968ca44693ba35ca6b82fedba1f7590e6ad7ef0980b6",
    "repo/reference/synthetic_zip_index.csv": "5529720b1bedc20bd52b06e0ddd88bcb1867e9e4d3bd9fe70ad52af268195e92",
    # the code config's 6,400 training draws (AnomalyVFM-Repro replay S5, identical on the Mac and on Kaggle)
    "repo/outputs/S5-replay-mac/code_config_samples.txt":
        "fcf08793761854805416b8b6865ba02c6d104d5162ad0ccac1e726de9c0f5bad",
}
TWIN_COUNT = 2846
TWIN_LIST_SHA256 = "5717a97af19dc347044b0b54291c75a25318c7d8b4636bb31e2e6c7487b11af3"  # sorted, one per line


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file, read in 1 MiB blocks (the zip index is about 10 MB)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_bundle(root: Path) -> Path:
    """Folder holding the owner's code bundle: the only MANIFEST.json under `root` whose kind is BUNDLE_KIND."""
    hits = [p.parent for p in root.rglob("MANIFEST.json")
            if json.loads(p.read_text()).get("kind") == BUNDLE_KIND]
    if len(hits) != 1:
        raise RuntimeError(f"expected exactly one {BUNDLE_KIND} under {root}, found {len(hits)}: {hits}")
    return hits[0]


def check_bundle(bundle: Path) -> str:
    """Check every pinned file against our pin and the bundle's own manifest; return the bundle's repo commit."""
    manifest = json.loads((bundle / "MANIFEST.json").read_text())
    for rel, want in PINNED.items():
        listed = manifest["files"].get(rel)
        got = sha256_file(bundle / rel)
        if not (got == want == listed):  # all three must agree: our pin, the manifest and the bytes on disk
            raise RuntimeError(f"{rel}: sha256 {got} (manifest {listed}, pinned {want})")
    return manifest["repo_commit"]


def derive_twins(samples: list[str]) -> list[str]:
    """Clean twins ('train/ok/X.png') of the defect draws ('train/bad/X.png') that are not draws themselves.

    Input: training names as written by the replay (one 'train/<ok|bad>/<5 digits>.png' each, no duplicates).
    Output: sorted relative names. Twins already among the draws are skipped: they are on Kaggle already.
    """
    have = set(samples)
    if len(have) != len(samples):
        raise ValueError("the sample list has duplicates; the code config draws 6,400 distinct files")
    twins = {s.replace("/bad/", "/ok/") for s in samples if s.startswith("train/bad/")}
    return sorted(twins - have)


def main() -> None:
    status = {"ok": False, "phase": "start", "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    t0 = time.time()

    def save(phase: str) -> None:  # STATUS.json after every phase, so a crash still shows how far it got
        status["phase"], status["elapsed_s"] = phase, round(time.time() - t0, 1)
        (WORK / "STATUS.json").write_text(json.dumps(status, indent=1) + "\n")

    try:
        save("bundle")
        bundle = find_bundle(INPUT)
        status["bundle_commit"] = check_bundle(bundle)
        sys.path.insert(0, str(bundle / "repo" / "src"))
        from anomalyvfm_repro import (
            zipfetch,  # importable only after the path insert; hash-checked above
        )

        save("list")
        samples = (bundle / "repo/outputs/S5-replay-mac/code_config_samples.txt").read_text().split()
        twins = derive_twins(samples)
        text = "\n".join(twins) + "\n"
        list_sha = hashlib.sha256(text.encode()).hexdigest()
        if len(twins) != TWIN_COUNT or list_sha != TWIN_LIST_SHA256:
            raise RuntimeError(f"twin list differs from the Mac's: {len(twins)} names, sha256 {list_sha}")
        DEST.mkdir(parents=True, exist_ok=True)
        (WORK / "twin_list.txt").write_text(text)

        save("pull")
        index = zipfetch.load_index(bundle / "repo/reference/synthetic_zip_index.csv")
        stats = zipfetch.pull(twins, DEST, index, workers=16)  # raises, listing every failed file
        stats.pop("failed")
        stats["mb_per_s"] = round(stats["bytes"] / 1e6 / max(stats["seconds"], 1e-9), 1)
        status["pull"] = stats

        save("verify")
        bad = zipfetch.check_files(twins, DEST, index)  # re-read every file from disk: size and CRC-32
        on_disk = len(list((DEST / "train" / "ok").glob("*.png")))
        if bad or on_disk != TWIN_COUNT:
            raise RuntimeError(f"verify failed: {len(bad)} bad files, {on_disk} PNGs on disk")
        (WORK / "TWINS_MANIFEST.json").write_text(json.dumps({
            "kind": "defectlens-v1-twins", "root": "twins", "count": TWIN_COUNT, "list_sha256": list_sha,
            "zip_url": zipfetch.ZIP_URL, "bundle_commit": status["bundle_commit"], "pull": stats,
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1) + "\n")
        status["ok"] = True
        save("done")
    except Exception as e:  # recorded in STATUS.json, then re-raised so Kaggle marks the run failed
        status["error"] = f"{type(e).__name__}: {e}"
        status["traceback"] = traceback.format_exc()
        save(status["phase"])
        raise
    finally:
        print(json.dumps({k: status.get(k) for k in ("ok", "phase", "error", "elapsed_s")}), flush=True)


if __name__ == "__main__":
    main()
