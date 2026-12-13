# STATE (resume point; rewrite each session, <= 60 lines)

Updated 2026-12-11 ~17:45 UTC (session 1, Mac; unification finished ~19:40 UTC). Owner request 2026-12-11: combine all reproduction and enhancement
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

## In progress (2026-12-13, owner: "do the shared evaluator and everything next till perfect completion")
- DONE: evaluator src/defectlens_bench/eval (14 metrics, compact format, protocol + id rules, score/aggregate; 179
  root tests: parity with sklearn, adeval 1.1.0, MRAD, fullmetrics, SubspaceAD). benchmark/: README (protocol +
  results), draws.csv (standard few-shot refs), testsets/ (18 sets, counts = DATASETS.csv; make_testsets.py),
  results/p7_maps (Kaggle defectlens-bench-rescore-p7 v3 + recheck_p7.py), results/image_scores
  (score_image_scores.py), summary.csv (204 rows), STATUS.csv (build_table.py). Image metrics = recorded values.
- DONE canonical masks (benchmark/canonical_masks: 66 classes, 19,028 images; ids+labels = testsets except the
  6 pixel-only sets' placeholder loader labels (masks all have defect px); 23 tiny defects lost at 256 px: VisA
  macaroni1 11, macaroni2 9, chewinggum 2, MPDD bracket_white 1). Rescore v4 (kaggle_v4) uses them: AdaptCLIP MVTec
  P-AP 38.37 (recorded native 38.4), AUPRO@30 86.12 (86.07). summary.csv rebuilt (204 rows).
- MRAD (owner 2026-12-13: "Ask Ahmed Ayman"): owner asks him for the MVTec-trained stage-1 mrad_ft/mrad_clip
  checkpoints (team Kaggle dataset). Meanwhile run with public weights: HF Ahmed03Ayman/mrad-clip-v2 (FT+/CLIP+,
  official + aux banks) for the 8 industrial sets, HF ezzkeleg/mrad-visa-to-mvtec (VisA-trained stage 1 + VisA
  banks; mrad_export.zip = the v0 run only) for MVTec AD, TF everywhere with MVTec banks (check image parity).
  Code = repo src/src_v2/ref_repo + KAGGLE_READY_V2/mrad_v2_bundles.json; data = our verified copies; export hook =
  wrap BoundedAsyncCategoryEvaluator.submit_category (518 px maps -> compact.resize_maps; ids from scores order).
- NEXT SubspaceAD (GPU): run its notebook code with CFG SEEDS [10,20,30], sampler perms -> benchmark/draws.csv,
  compact maps from postprocess; AdaptCLIP gpu9 MAP_RUNS seeds 20/30; enhancements V1 + add-on with draws.

## Next (in order)
See "In progress" (NEXT 1, NEXT 2). Unification steps a-c are done (git history 2026-12-11).

## Open / flagged for the owner
- KSDD2 is evaluated twice for SubspaceAD on different data copies (raw release in industrial_6datasets; 512-px
  processed copy with the official split in ksdd2_dagm): 4-shot I-AP 68.75 vs 74.31. Shared evaluator must pick one.
- Colab notebooks: links only. Later (owner): shared evaluator (fullmetrics.py 10 metrics + MRAD unified_metrics.py
  14), then re-score every method, keeping recorded numbers.
