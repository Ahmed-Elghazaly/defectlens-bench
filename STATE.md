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
- DONE: evaluator src/defectlens_bench/eval (metrics 14, compact format, protocol registry, score + aggregate; 175
  root tests incl. parity with sklearn, adeval 1.1.0, MRAD, fullmetrics, SubspaceAD). Protocol benchmark/README.md,
  standard draws benchmark/draws.csv (1,239 refs from AdaptCLIP P7 lists), DECISIONS 2026-12-13.
- Kaggle: private dataset nanonanite/defectlens-bench-eval-code (code bundle, make_code_bundle.py) + kernel
  nanonanite/defectlens-bench-rescore-p7 (CPU; reads anomalyvfm-repro-gpu8 + adaptclip-repro-gpu9 outputs).
  v1 (code 94af73e): 396 class files in 285 s; image metrics = recorded P7 table exactly; pixel metrics differ
  from P7 because P7 used native maps (96 / 518 px) and the standard is 256 px compact maps (on the same 256 px
  files ours = fullmetrics within 1e-5: checked on BTAD 01 of both). v2 RUNNING (code 2fe09f2: per-dataset id rule
  incl. KSDD kos-folders, ids.csv export).
- Image-only adapter benchmark/adapters/image_scores.py: 1,722 class files (AdaptCLIP seeds 20/30, MRAD stage 1
  (TF/FT/CLIP, 18 sets) + stage 3 (FT+/CLIP+, 8 sets), SubspaceAD R own draws + T). Score after v2's testsets.
- NEXT: score image-only jobs; results to benchmark/results/{p7_maps,image_scores}/; combined table + STATUS.csv;
  then re-runs for missing pixel maps / standard draws (SubspaceAD, MRAD, AdaptCLIP seeds 20/30, enhancements).

## Next (in order)
a. DONE: one README per method + enhancements/ + root README.md + docs/README.md (numbers copied from named files,
   each checked). Enhancement registry made valid YAML; enhancement source recorded as "owner's private working
   repository" (no link to the separate research). AnomalyVFM: KSDD2 + DAGM were measured (P7-gpu8; REPORT C.4 predates).
b. DONE: ledgers/NOTEBOOKS.csv (90 notebooks, incl. friends' accounts listed via the Kaggle API) and
   ledgers/DATASETS.csv (18 datasets; MRAD "sdd" = KolektorSDD = "ksdd").
c. DONE 12-11 ~19:40 UTC: all suites (tools 75; AnomalyVFM 278 + 1 skipped; AdaptCLIP 269; MRAD 34 + 1 skipped;
   enhancements 287 + 3 skipped), provenance OK, 0 secrets in git, 0 research pointers (paper notes' sections 10-12
   and reference READMEs trimmed). Consolidation decision: DECISIONS.md 2026-12-11.
Next (owner): invite teammates (owner sends invitations); shared evaluator (fullmetrics.py 10 metrics + MRAD
unified_metrics.py 14) re-scoring every method, adding columns and keeping recorded numbers.

## Open / flagged for the owner
- KSDD2 is evaluated twice for SubspaceAD on different data copies (raw release in industrial_6datasets; 512-px
  processed copy with the official split in ksdd2_dagm): 4-shot I-AP 68.75 vs 74.31. Shared evaluator must pick one.
- MRAD Google Drive "Week 11" folder not opened (stage 1 is on GitHub; weights on HF ezzkeleg/mrad-visa-to-mvtec).
- Colab notebooks: links only. Later (owner): shared evaluator (fullmetrics.py 10 metrics + MRAD unified_metrics.py
  14), then re-score every method, keeping recorded numbers.
