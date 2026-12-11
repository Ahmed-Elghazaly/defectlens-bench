"""One-off consolidation of methods/mrad into one pipeline (run once on 2026-12-11; kept as the record).

Why: the import kept the team's generation names (v0_initial / v1_paper_exact / v2 phase 1-3); the owner asked for one
clean, complete version (2026-12-11). Checked by content first:
  - v1 is not replaced by v2, it is v2's first stage: v2 re-scores v1's trained models (the SHA-256 of v1's final
    MRAD-FT and MRAD-CLIP checkpoints is cited in 46 v2 files). 60 of v1's 72 headline numbers are repeated exactly
    in v2 phase 1; the 12 that differ (KSDD2 re-evaluated, up to 0.1 point) make v1 a record of its own.
  - v0 is a first run of the same experiment as v1 (VisA-trained models tested on MVTec AD, seed 111, same pinned
    upstream commit), re-run under the audited paper-exact protocol in v1; v0's models are used by nothing later
    (their hashes appear only in an inventory). v0 is removed (numbers kept in ledgers/REMOVED.csv via its files'
    provenance; bytes in git history and the team's repository).
  - Two documents are exact or older copies: the "Copy of" gaps report (same SHA-256 as the report) and the earlier
    wording of the week-12 link list (the kept one also names the Hugging Face weights repository).
Code (src = core training and testing used by every stage, src_v2 = stages 2-4, tests_v2, configs, KAGGLE_READY_V2,
audit_phase0/TABLE_FILL_MATRIX.csv read by the code) stays where it is.
Result layout (notebooks/<stage> produce results/<stage>):
  1_reproduction          train MRAD-FT / MRAD-CLIP, check against the paper on 6 industrial datasets (week 11)
  2_benchmark_18datasets  re-score stage 1's models on 18 datasets (8 industrial + 10 medical) with 14 metrics
  3_improvements          50 ablations, then the improved FT+ / CLIP+ models (checkpoints/) and their evaluation
  4_tables_figures        final tables, figures and heatmap grids
Usage: python tools/consolidate_mrad.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import import_git as ig  # noqa: E402
import reorganize as ro  # noqa: E402

M = "methods/mrad"
D1, D2 = f"{M}/docs/v1_paper_exact", f"{M}/docs/v2"

MOVES = [
    (f"{M}/notebooks/v1_paper_exact", f"{M}/notebooks/1_reproduction"),
    (f"{M}/notebooks/v2/phase1", f"{M}/notebooks/2_benchmark_18datasets"),
    (f"{M}/notebooks/v2/phase2", f"{M}/notebooks/3_improvements"),
    (f"{M}/notebooks/v2/phase3", f"{M}/notebooks/4_tables_figures"),
    (f"{M}/results/v1_paper_exact", f"{M}/results/1_reproduction"),
    (f"{M}/results/v2/phase1_baseline", f"{M}/results/2_benchmark_18datasets"),
    (f"{M}/results/v2/phase2_industrial", f"{M}/results/3_improvements"),
    (f"{M}/results/v2/checkpoints", f"{M}/results/3_improvements/checkpoints"),
    (f"{M}/results/v2/phase3", f"{M}/results/4_tables_figures"),
    (f"{D1}/MRAD Zero-Shot Anomaly Detection with Memory-Driven Retrieval.pdf", f"{M}/docs/MRAD_Paper.pdf"),
    (f"{D1}/MRAD_Final_Presentation.pptx", f"{M}/docs/reports/MRAD_Final_Presentation.pptx"),
    (f"{D2}/reports", f"{M}/docs/reports"),
    (f"{D1}/FINAL_AUDIT_REPORT.md", f"{M}/docs/audits/1_reproduction/FINAL_AUDIT_REPORT.md"),
    (f"{D2}/audits", f"{M}/docs/audits"),
    (f"{D1}/00_MRAD_Kaggle_Sessions_and_Links.docx", f"{M}/docs/links/00_MRAD_Kaggle_Sessions_and_Links.docx"),
    (f"{D1}/huggingface_REPO.txt", f"{M}/docs/links/huggingface_REPO.txt"),
    (f"{D2}/00_MRAD_v2_Week12_Sessions_and_Links.docx", f"{M}/docs/links/00_MRAD_v2_Week12_Sessions_and_Links.docx"),
    (f"{M}/notebooks/v2/sessions_links.md", f"{M}/docs/links/sessions_links.md"),
    (f"{D2}/README.md", f"{M}/docs/history/README_week12.md"),
]
REMOVALS = [
    (f"{M}/notebooks/v0_initial", "first run of the VisA -> MVTec AD experiment (seed 111, same upstream commit), "
     "re-run under the audited paper-exact protocol in stage 1; its models are used by nothing later",
     f"{M}/notebooks/1_reproduction/mrad-baseline-gpu.ipynb"),
    (f"{M}/results/v0_initial", "outputs of that first run (maps, heatmaps, checkpoints, memory banks, hardest "
     "cases, MVTec AD summary); stage 1 re-ran the same experiment", f"{M}/results/1_reproduction"),
    (f"{D2}/Copy of MRAD_v2_Week12_Gaps_and_Extensions_Report.pdf", "byte-identical copy (same SHA-256)",
     f"{M}/docs/reports/MRAD_v2_Week12_Gaps_and_Extensions_Report.pdf"),
    (f"{D2}/00_MRAD_v2_Week12_Sessions_and_Links-v2.docx", "earlier wording of the same link list; the kept "
     "version also names the Hugging Face weights repository",
     f"{M}/docs/links/00_MRAD_v2_Week12_Sessions_and_Links.docx"),
]


def main() -> None:
    print(ro.apply(ig.ROOT, ig.STAGING, MOVES, REMOVALS))


if __name__ == "__main__":
    main()
