"""One-off import of the team's MRAD work into methods/mrad (run once on 2026-12-11; kept as the record of the mapping).

Sources (both read-only):
  1. github.com/EzzKhaled/MRAD_Anamoly at the commit given (canonical: committed, newest; 2026-12-11 check: 79 of the
     83 files that differ from the Drive export differ only in line endings / JSON formatting, the other 4 are older
     README / link files in the Drive export).
  2. The team's Drive export (~/Downloads/Comparison): only files whose path does not exist on GitHub (checkpoints,
     memory banks, phase-2 heatmap packs, link documents). Its ref_repo_1fedf0e copy is NOT imported: it equals the
     official CROVO1026/MRAD commit 1fedf0e6 apart from Windows line endings, so it becomes a pinned submodule.
Layout (method root = the team's runnable code root, so its relative paths keep working):
  v0_initial      Ezz Khaled's first VisA->MVTec AD baseline (results/, cache/, checkpoints/, two notebooks)
  v1_paper_exact  the 6-benchmark PAPER_EXACT reproduction ("Week 11", All_benchmarks_master/)
  v2              18 datasets x 14 metrics, Phase 0-3 audits, Phase 2 improvements ("Week 12", Week12_MRAD_v2/)
Usage: python tools/import_mrad.py <MRAD_Anamoly clone> <commit> <Comparison folder>
Afterwards the generations were merged into one staged pipeline: see tools/consolidate_mrad.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import import_git as ig  # noqa: E402

DEST = ig.ROOT / "methods" / "mrad"
GITHUB_URL = "https://github.com/EzzKhaled/MRAD_Anamoly"
DRIVE_URL = "team Drive export (Comparison folder, local copy 2026-12-11)"

GITHUB_RENAMES = {
    "Week12_MRAD_v2/06_runnable_code/": "",
    "Week12_MRAD_v2/03_notebooks_and_sessions/executed_phase1/": "notebooks/v2/phase1/",
    "Week12_MRAD_v2/03_notebooks_and_sessions/executed_phase2/": "notebooks/v2/phase2/",
    "Week12_MRAD_v2/03_notebooks_and_sessions/executed_phase3/": "notebooks/v2/phase3/",
    "Week12_MRAD_v2/03_notebooks_and_sessions/sessions_links.md": "notebooks/v2/sessions_links.md",
    "Week12_MRAD_v2/04_phase1_and_phase2_outputs/": "results/v2/",
    "Week12_MRAD_v2/05_phase3_visuals_and_tables/": "results/v2/phase3/",
    "Week12_MRAD_v2/07_checkpoints_and_banks/": "results/v2/checkpoints/",
    "Week12_MRAD_v2/01_docs_and_reports/": "docs/v2/reports/",
    "Week12_MRAD_v2/02_audits_all_phases/": "docs/v2/audits/",
    "Week12_MRAD_v2/README.md": "docs/v2/README.md",
    "Week12_MRAD_v2/": "docs/v2/",  # loose files at the v2 root (Drive export only: link documents, report copy)
    "All_benchmarks_master/executed_notebooks/": "notebooks/v1_paper_exact/",
    "All_benchmarks_master/results/": "results/v1_paper_exact/",
    "All_benchmarks_master/checkpoints_metadata/": "results/v1_paper_exact/checkpoints_metadata/",
    "All_benchmarks_master/FINAL_AUDIT_REPORT.md": "docs/v1_paper_exact/FINAL_AUDIT_REPORT.md",
    "results/": "results/v0_initial/",
    "cache/": "results/v0_initial/cache/",
    "checkpoints/": "results/v0_initial/checkpoints/",
    "MRAD_runipynb.ipynb": "notebooks/v0_initial/MRAD_runipynb.ipynb",
    "MRAD_kaggle_heatmaps (1).ipynb": "notebooks/v0_initial/MRAD_kaggle_heatmaps.ipynb",
    "docs/": "docs/v1_paper_exact/",
    "huggingface_REPO.txt": "docs/v1_paper_exact/huggingface_REPO.txt",
    "README.md": "docs/history/README_github_root.md",
    ".gitignore": "docs/history/gitignore_github_root.txt",
}
GITHUB_EXCLUDE = ["Week12_MRAD_v2/03_notebooks_and_sessions/templates_KAGGLE_READY_V2/**"]  # = 06_runnable_code copy

# Drive-export folder -> its path on GitHub (then GITHUB_RENAMES apply)
DRIVE_ROOTS = {"Ahmed Ayman/": "Week12_MRAD_v2/", "Ahmed Ayman & Ezz Khaled 2/": ""}
DRIVE_EXCLUDE = ["Ahmed Ayman/06_runnable_code/ref_repo_1fedf0e/**",
                 "Ahmed Ayman/03_notebooks_and_sessions/templates_KAGGLE_READY_V2/**"]


def github_path_of(drive_rel: str) -> str | None:
    for root, gh in DRIVE_ROOTS.items():
        if drive_rel.startswith(root):
            return gh + drive_rel[len(root):]
    return None


def main(clone: Path, commit: str, drive: Path) -> None:
    rows, subs = ig.import_repo(clone, DEST, "mrad_github", GITHUB_URL, commit, GITHUB_EXCLUDE, GITHUB_RENAMES)
    print(f"GitHub: {len(rows)} files; submodules: {[s.path for s in subs]}")
    tracked = set(ig.git(clone, "ls-tree", "-r", "--name-only", "-z", commit).decode().split("\0"))
    for root in DRIVE_ROOTS:
        only, renames = set(), {}
        for p in sorted(x for x in (drive / root).rglob("*") if x.is_file() and x.name != ".DS_Store"):
            rel_drive = p.relative_to(drive).as_posix()
            gh = github_path_of(rel_drive)
            if gh in tracked or ig.excluded(rel_drive, DRIVE_EXCLUDE):
                continue  # GitHub's committed copy is canonical; excluded folders are documented above
            rel_root = rel_drive[len(root):]
            only.add(rel_root)
            renames[rel_root] = ig.renamed(gh, GITHUB_RENAMES)
        got = ig.import_dir(drive / root, DEST, "comparison_folder", DRIVE_URL, only=only, renames=renames)
        print(f"Drive export {root}: {len(got)} files only there")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
