"""One-off import of the team's SubspaceAD work into methods/subspacead, plus team-wide documents into docs/team
(run once on 2026-12-11; kept as the record of the mapping).

Sources (both read-only):
  1. github.com/EzzKhaled/Subspace_Anamoly at the commit given (canonical for every path it has).
  2. The team's Drive export (~/Downloads/Comparison): files whose path is not on GitHub and whose content is not
     already in this repo (e.g. the 418 per-run result files of the 6-dataset benchmark, the Kaggle-downloaded
     notebooks, link documents, Ezz Khaled's team documents).
Tracks (SubspaceAD's code lives only in notebooks):
  official             official protocol on MVTec AD and VisA, regimes R (1/2/4-shot x 5 seeds) and T (batched 0-shot)
  benchmark_6datasets  the 6-dataset benchmark (MVTec AD, VisA, MPDD, BTAD, DTD-Synthetic, KSDD2)
  all_metrics          all team metrics: the 6 old datasets and 9 new ones (+ the last 2 datasets notebook)
Afterwards the three tracks were merged into one version: see tools/consolidate_subspacead.py.
Usage: python tools/import_subspacead.py <Subspace_Anamoly clone> <commit> <Comparison folder>
"""

from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import import_git as ig  # noqa: E402

DEST = ig.ROOT / "methods" / "subspacead"
GITHUB_URL = "https://github.com/EzzKhaled/Subspace_Anamoly"
DRIVE_URL = "team Drive export (Comparison folder, local copy 2026-12-11)"
OLD = "Completing all Metrices/Old Datasets/"
NEW = "Completing all Metrices/New Datasets/"

GITHUB_RENAMES = {
    "subspacead_final.ipynb": "notebooks/official/subspacead_final.ipynb",
    "subspacead_official_visual_eval672_and_impl.ipynb":
        "notebooks/official/subspacead_official_visual_eval672_and_impl.ipynb",
    "subspace_outputs/": "results/official/",
    "Subspace_Benchmarking/README.md": "docs/benchmark_6datasets/README.md",
    "Subspace_Benchmarking/Notebook_Results/": "results/benchmark_6datasets/notebook_results/",
    "Subspace_Benchmarking/Visuals_results/": "results/benchmark_6datasets/visuals/",
    "Subspace_Benchmarking/": "notebooks/benchmark_6datasets/",
    OLD + "subspace-all-metrices-visuals-6datasets-ipynb.ipynb":
        "notebooks/all_metrics/subspace-all-metrices-visuals-6datasets.ipynb",
    NEW + "subspace-benchmaerk-new9-datasets.ipynb": "notebooks/all_metrics/subspace-benchmaerk-new9-datasets.ipynb",
    OLD: "results/all_metrics/old_6datasets/",
    NEW: "results/all_metrics/new_9datasets/",
    "docs/": "docs/",
    "README.md": "docs/history/README_github_root.md",
}

# Drive-export folder -> its path on GitHub (then GITHUB_RENAMES apply)
DRIVE_ROOTS = {"Ahmed Ayman & Ezz Khaled/SubspaceAD/": "",
               "Ezz Khaled & Ahmed Ayman/Subspace_Benchmarking/": "Subspace_Benchmarking/",
               "Ezz Khaled/Subspace Benchmarking _continue/Old Datasets/": OLD,
               "Ezz Khaled/Subspace Benchmarking _continue/New Datasets/": NEW}
DRIVE_EXTRA_RENAMES = {  # Drive-only names that need a clear place
    "subspacead-official-final.ipynb": "notebooks/official/kaggle_download/subspacead-official-final.ipynb",
    "subspacead-official-visual-eval672-and-impl.ipynb":
        "notebooks/official/kaggle_download/subspacead-official-visual-eval672-and-impl.ipynb",
    OLD + "subspace all metrices nd visuals_6datasets.ipynb":
        "notebooks/all_metrics/subspace-all-metrices-visuals-6datasets.drive.ipynb",
}
# Loose Drive files (no GitHub counterpart): source path -> destination relative to the repo root
DRIVE_LOOSE = {
    "notebooks/Rem_2_datasets.ipynb": "methods/subspacead/notebooks/all_metrics/Rem_2_datasets.ipynb",
    "notebooks/subspace-benchmaerk-new9-datasets.ipynb":
        "methods/subspacead/notebooks/all_metrics/kaggle_download/subspace-benchmaerk-new9-datasets.ipynb",
    "notebooks/subspace-all-metrices-visuals-6datasets-ipynb.ipynb":
        "methods/subspacead/notebooks/all_metrics/kaggle_download/subspace-all-metrices-visuals-6datasets.ipynb",
    "Ezz Khaled/Kaggle Sessions.txt": "methods/subspacead/docs/links/Kaggle Sessions.txt",
    "Ezz Khaled/Repo Link.txt": "methods/subspacead/docs/links/Repo Link.txt",
    "Ezz Khaled/SubspaceAD_Full_Benchmark.pptx": "methods/subspacead/docs/SubspaceAD_Full_Benchmark.pptx",
    "Ezz Khaled/Anomaly_Detection_Benchmark_Complete.xlsx": "docs/team/Anomaly_Detection_Benchmark_Complete.xlsx",
    "Ezz Khaled/Anomaly Detection Enhancements Gaps and Fixes.pptx":
        "docs/team/Anomaly Detection Enhancements Gaps and Fixes.pptx",
    "Ezz Khaled/Suggested Extentions/enhancement_ranking_table.png":
        "docs/team/suggested_extensions/enhancement_ranking_table.png",
    "Ezz Khaled/Suggested Extentions/multimodal_ranking_table.png":
        "docs/team/suggested_extensions/multimodal_ranking_table.png",
}


def known_hashes() -> set[str]:
    out = set()
    for ledger in (ig.PROVENANCE, ig.ARTIFACTS):
        if ledger.exists():
            with open(ledger, newline="") as f:
                out |= {r["sha256"] for r in csv.DictReader(f)}
    return out


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(clone: Path, commit: str, drive: Path) -> None:
    rows, subs = ig.import_repo(clone, DEST, "subspace_github", GITHUB_URL, commit, [], GITHUB_RENAMES)
    print(f"GitHub: {len(rows)} files; submodules: {[s.path for s in subs]}")
    tracked = set(ig.git(clone, "ls-tree", "-r", "--name-only", "-z", commit).decode().split("\0"))
    have = known_hashes()
    for root, gh_root in DRIVE_ROOTS.items():
        only, renames = set(), {}
        for p in sorted(x for x in (drive / root).rglob("*") if x.is_file() and x.name != ".DS_Store"):
            rel_root = p.relative_to(drive / root).as_posix()
            gh = gh_root + rel_root
            if gh in tracked or sha(p) in have:
                continue  # GitHub's copy is canonical; identical content is already in the repo
            only.add(rel_root)
            renames[rel_root] = DRIVE_EXTRA_RENAMES.get(gh) or ig.renamed(gh, GITHUB_RENAMES)
        got = ig.import_dir(drive / root, DEST, "comparison_folder", DRIVE_URL, only=only, renames=renames)
        have |= {r["sha256"] for r in got}
        print(f"Drive export {root}: {len(got)} files only there")
    for src_rel, dest_rel in DRIVE_LOOSE.items():
        p = drive / src_rel
        if sha(p) in have:
            print(f"skip (content already in the repo): {src_rel}")
            continue
        got = ig.import_dir(p.parent, ig.ROOT, "comparison_folder", DRIVE_URL, only={p.name},
                            renames={p.name: dest_rel})
        have |= {r["sha256"] for r in got}
    print("loose Drive files done")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
