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
- KAGGLE (hamadacghcvg: KAGGLE_API_TOKEN=~/.kaggle-friend/access_token): imported = enhance, mrad v2, rescore-p7 v6,
  mrad_liver (recovered), subspacead v3, adaptclip_gap, subspacead_liver (all parity-checked; big maps on HF or Kaggle).
  RUNNING (friend, since 17:56 UTC): enhance-liver v2, anomalyvfm-liver v1. Stuck QUEUED: nanonanite anomalyvfm-liver v3.
  Import recipe: kernels output --file-pattern; import_run.py; build_table; check_parity; make_results; upload_artifacts
  (never append to ARTIFACTS.csv while an upload runs); commit. AUPRO resolution finding: DECISIONS 12-14, README 2.
- BOOTSTRAP: benchmark/bootstrap.py (paired, stratified, I-AUROC; 11 tests) DONE. SubspaceAD seeds 20/30 have no
  per-image scores (metrics only).
  RUNNING: nanonanite/defectlens-bench-scores-extract v1 (CPU, commit 1e99a72): ids/scores/labels of every
  Kaggle-only class file + INDEX.csv (sha256 of the original = rows' file_sha256). NEXT: download it (small), then a
  local driver benchmark/bootstrap_run.py: per (regime, dataset) pair of make_results columns, scores by row
  file_sha256 (extract / staging class files / MRAD json / enhance raw via enhance.class_rows with masks=None)
  -> benchmark/BOOTSTRAP.csv (+ RESULTS.md marks for significant differences).
- OWNER 12-14 "keep working while notebooks run". (a) DONE f797fce: RESULTS.md core/extended split (§ marks).
  (b) SIZED, owner decides: V1 run v3 = 11,248 s (~2.5 h training, 200 steps x ~45 s, SEED = 12 in train_eval/main.py)
  + full benchmark eval 4.7 h -> ~7 GPU h per extra training seed, ~14 h for 2; free ~11.7 h (nanonanite) + ~24 h
  (hamadacghcvg) until 12-19. (c) NEXT: V1 zero-shot (k0 + transductive) on the 10 non-few-shot sets: enhance main
  skips them (`if job["ds"] not in FEW_SHOT_DATASETS: continue`); plan: keep jobs without refs, run v1_class with no
  seeds / ks for them (W1 is pinned: don't edit it; w1.class_eval / calib_class take max(plan['k']) (empty fails), so use plan draws=[] + k=[1] (keys = k0 only); still check v1_class's train_dir lookup (sets without a train split) and class_rows with no few-shot keys), gap kernel via gap_run with ONLY.
  (d) bootstrap driver after scores-extract; (e) import hamadacghcvg enhance-liver + anomalyvfm-liver; owner to cancel
  stuck nanonanite anomalyvfm-liver v3.
- Then: README results section, final checks (all tests, provenance, upload_artifacts --verify-all), push.
## Open / flagged for the owner
- None open. (KSDD2 two copies: settled by the protocol, README section 3. Colab notebooks: links only.)
