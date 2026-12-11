# STATE (resume point; rewrite each session, <= 60 lines)

Updated 2026-12-11 ~17:45 UTC (session 1, Mac; paused ~18:45 UTC at 87% of the 5-hour window, resets 20:10 UTC). Owner request 2026-12-11: combine all reproduction and enhancement
work into this one private repo, standardized and checked. Decisions: DECISIONS.md 2026-12-11. Rules: AGENTS.md.

## Done (all committed and pushed; `python3 tools/check_provenance.py` passes)
1. Inventory: ledgers/SOURCES.csv. Tools (75 tests: `uv run --no-project --python 3.12 --with pytest pytest tests -q`):
   import_git.py (imports with provenance; big files -> staging ../defectlens-bench-artifacts + ARTIFACTS.csv),
   check_provenance.py, fetch_artifacts.py (+ .gitignore block), reorganize.py (moves/removals keeping every ledger
   consistent; removals -> ledgers/REMOVED.csv), records: import_mrad.py, import_subspacead.py,
   consolidate_mrad.py, consolidate_subspacead.py.
2. methods/anomalyvfm (AnomalyVFM-Repro 173d1ad; 3 submodules): 278 passed + 1 skipped (network) = original 279.
   Run in folder: `MACOSX_DEPLOYMENT_TARGET=13.0 uv run --locked --python-platform aarch64-apple-darwin pytest -q`.
3. methods/adaptclip (AdaptCLIP-Repro d687114; submodule 354d9e3): 269/269 (`uv run --locked pytest -q`).
4. methods/mrad: ONE staged pipeline (owner 12-11 "one clean version"): notebooks/ + results/ 1_reproduction (train +
   paper check, 6 datasets) / 2_benchmark_18datasets (stage-1 models re-scored, 14 metrics) / 3_improvements (ablations,
   FT+/CLIP+ models in checkpoints/) / 4_tables_figures; docs/{audits,reports,links,history}; code at root (src core,
   src_v2 stages 2-4). v0 first run + 2 duplicate docs removed (508 files). Tests 34 passed + 1 skipped:
   `uv run --no-project --python 3.12 --with-requirements requirements_v2.txt python -B -m pytest tests_v2 -q`.
5. methods/subspacead: ONE version: notebooks/ + results/ industrial_6datasets / medical_9datasets / ksdd2_dagm (the
   last imported from Kaggle ezzkhaled04/rema-2ds, 145 files, existed only there). Official + 6-dataset generations
   removed after value checks (100 files; all 784 runs, 640 summary cells, 62,192 per-item rows identical).
   docs/team_README.md = the team's README. No tests (code is notebooks).
6. enhancements/: 287 passed + 3 skipped with score files fetched; docs/ENHANCE.md and READMEs with research
   references trimmed (owner 12-11).
7. GitHub private Ahmed-Elghazaly/defectlens-bench (main). HF private NanoPhotonic/defectlens-bench-artifacts: 1,351
   files verified 12-11 (path+size, 5 SHA-256 downloads); after consolidation the mirror = 907 files.

## In progress
- HF sync to the new layout (upload_folder with delete_patterns="*", background; script in the session scratchpad:
  checks mirror == ARTIFACTS.csv first). Then verify (path+size of all 907, 5 random SHA-256 downloads) and set
  ARTIFACTS 'uploaded' (313 rows are blank until then). If the scratchpad is gone: re-create from this description.

## Next (in order)
a. DONE (4eb3c33): one README per method + enhancements/ (numbers copied from named files, each checked). Also done:
   enhancement registry made valid YAML (imported file did not parse); enhancement source recorded as "owner's private
   working repository" (no link to the separate research). TODO: root README.md (what, layout table, how to run each
   suite, big files via tools/fetch_artifacts.py, ledgers, rules) + docs/README.md index.
b. ledgers/NOTEBOOKS.csv (every Kaggle/Colab notebook: account, URL, local copy, purpose) from docs/links files +
   Kaggle listings (ahmed03aymann, ezzkhaled04, nanonanite, hamadacghcvg; skip unrelated chartqa-dt-run,
   lab3-nmt-translation); datasets/DATASETS.csv matrix (MRAD DATASET_PROTOCOL_MATRIX + our eval sets).
c. Final checks: all suites, check_provenance, secret scan, .gitignore block, push.

## Open / flagged for the owner
- KSDD2 is evaluated twice for SubspaceAD on different data copies (raw release in industrial_6datasets; 512-px
  processed copy with the official split in ksdd2_dagm): 4-shot I-AP 68.75 vs 74.31. Shared evaluator must pick one.
- MRAD Google Drive "Week 11" folder not opened (stage 1 is on GitHub; weights on HF ezzkeleg/mrad-visa-to-mvtec).
- Colab notebooks: links only. Later (owner): shared evaluator (fullmetrics.py 10 metrics + MRAD unified_metrics.py
  14), then re-score every method, keeping recorded numbers.
