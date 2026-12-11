# MRAD-CLIP v2 — Week 12 Graduation Project Deliverables
**Author:** Ahmed Ayman | Computer & Communication Engineering, Alexandria University  
**GitHub Repository:** https://github.com/EzzKhaled/MRAD_Anamoly  
**Builds directly on Week 11** (6-benchmark baseline & original paper PDF archived in `Week 11 > Ahmed Ayman & Ezz Khaled`).

## What Is New in Week 12 (MRAD v2)
- Expanded from `6` industrial benchmarks to **all `18/18` benchmarks** (`8` industrial + `10` medical) across **all `14` unified team metrics** (100% zero-shot).
- Completed **Phase 0–3 forensic audits**, proving the `F4 -> F2` causal root cause of the `MRAD-FT` `PRO@30` vs continuous `AUPRO@30` gap.
- Ran **50 leakage-free Wave 1 ablations** and verified **Phase 2 Industrial Improvements (`PAPER_EXACT` + Horizontal-Flip TTA, 0 extra parameters)**: `9/9` metrics improved on the `6 MATCH_PAPER` macro mean for both `MRAD-FT+` and `MRAD-CLIP+` — surpassing published Paper Table 1 on `BTAD` (4/4 metrics), `DTD-Synthetic` (4/4 metrics), and `VisA PRO@30` (`88.21%`).
- Added a **3-Page Fundamental Gaps & Ranked Extensions Research Report** (`01_docs_and_reports/MRAD_v2_Week12_Gaps_and_Extensions_Report.pdf`) covering MRAD and cross-team models.

## Folder Guide
- `01_docs_and_reports/` — Week 12 Presentation (`PPTX`/`PDF`), 3-Page Gaps & Extensions Report (`PDF`), and Final 18-Dataset Team Benchmark (`XLSX`/`PDF`/`CSV`).
- `02_audits_all_phases/` — Phase 0, Phase 1 v2, Phase 2 v2, and Phase 3 v2 audit reports (`FINAL_SUBMISSION_REPORT.md`).
- `03_notebooks_and_sessions/` — All **14 executed `.ipynb` notebooks** with saved outputs (`7` Phase 1 + `6` Phase 2 + `1` Phase 3), `KAGGLE_READY_V2` templates, and `sessions_links.md`.
- `04_phase1_and_phase2_outputs/` — Complete Phase 1 `18/18` consolidated outputs + Phase 2 Wave 1 (`50/50` screening logs/leaderboards) & Wave 2 (`8/8` industrial `final_eval` + `156` `.npz` heatmap packs) + GPU shared-backbone gate reports.
- `05_phase3_visuals_and_tables/` — Publication `220-DPI` figures (`fig01`–`fig05`), `220-DPI` True-RGB heatmap grids, master thesis tables, `RESULTS_PROVENANCE.csv`, and `ENVIRONMENT_LOCK.json`.
- `06_runnable_code/` — Self-contained runnable codebase (`src_v2/`, `tests_v2/`, `src/`, `configs/`, `ref_repo_1fedf0e/`, `KAGGLE_READY_V2/`, `requirements_v2.txt`).
- `07_checkpoints_and_banks/` — Final Phase 2 inference weights (`8 x *_final.pth`, `172.4 MB` + histories/SHA-256 metadata) and official + auxiliary memory banks (`.pt`).

## Quick Verification on a Fresh Machine

    cd 06_runnable_code
    git clone https://github.com/CROVO1026/MRAD.git ref_repo_1fedf0e
    git -C ref_repo_1fedf0e checkout 1fedf0e613343bdfa525889c800454c41b0394f7
    pip install -r requirements_v2.txt
    python -B -m pytest tests_v2 -v -p no:cacheprovider


