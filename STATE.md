# STATE (resume point; rewrite each session, <= 60 lines)

Updated 2026-12-14 (Mac). Owner 12-11: all reproduction + enhancement work in this one private repo; 12-13: one shared
evaluator, every method re-scored. Decisions: DECISIONS.md. Rules: AGENTS.md.

## Done (all committed and pushed; `python3 tools/check_provenance.py` passes)
1. Inventory: ledgers/SOURCES.csv. Tools (root tests: README.md table, 256 passed):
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
7. GitHub private Ahmed-Elghazaly/defectlens-bench (main). HF private NanoPhotonic/defectlens-bench-artifacts: all 975
   ledger files verified by SHA-256 on the Hub 12-14 (tools/upload_artifacts.py --verify-all).

## In progress (2026-12-14 ~11:00 UTC; owner: "keep going without stopping", "use both Kaggle accounts", "make it perfect")
- DONE today: evaluator 1.3.0 (float64 scores; canonical labels; Liver CT masks + training pool; truthful reasons);
  RESULTS.md (make_results.py, own rules); import_run / check_parity / upload_artifacts tools; P7 re-scored (v6:
  AdaptCLIP seeds 20/30 with maps reproduce recorded image metrics exactly); enhancement imported
  (results/enhance: parity 0.0000); Liver CT prep (benchmark/kaggle/liver_prep/run_v1; masks in the store; draws);
  SubspaceAD on the shared setup; ONLY + gap_run for gap runs; AdaptCLIP KSDD strips = variant "-340strips".
- KAGGLE 2026-12-14 ~11:55 UTC (watcher in background; hamadacghcvg read with KAGGLE_API_TOKEN=~/.kaggle-friend/access_token):
  DONE + imported: enhance (hamadacghcvg), mrad v2 (results/mrad: 318 rows; maps ~11 GB stay on Kaggle; rows match
    MRAD's own float64 score files), rescore-p7 v6. RUNNING: nanonanite subspacead v3, gap-preflight v2 (CPU; v1 steps
    1-5 passed, ksdd_meta fixed), mrad-liver v1 (GPU), mask-components v1 (CPU). hamadacghcvg subspacead: QUEUED at
    Kaggle since ~08:00 (repeat-run check of v3 if it ever runs).
  NEXT pushes (nanonanite, after preflight v2 passes; one per free GPU slot): gap/subspacead_liver, gap/enhance_liver,
    gap/anomalyvfm_liver, gap/adaptclip_gap. Import: kernels output --file-pattern small files; import_run.py; build_table;
    check_parity; make_results; upload_artifacts (never append to ARTIFACTS.csv while an upload runs); commit.
  FINDING (unverified cause): AUPRO@30 at 256 px is ~17 points above native 518 px on Kvasir / TN3K (AdaptCLIP's own
    native 47.7 / 44.0 vs 64.8 / 61.6; MRAD's own recorded values differ alike; P-AUROC unchanged). Hypothesis: many
    tiny regions in native masks; mask-components job measures it. Decide how to report after its result.
- Then: README results section, final checks (all tests, provenance, upload_artifacts --verify-all), push.
## Open / flagged for the owner
- None open. (KSDD2 two copies: settled by the protocol, README section 3. Colab notebooks: links only.)
