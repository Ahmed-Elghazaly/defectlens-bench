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

## In progress (2026-12-14 ~07:35 local; owner: "continue everything", "do what u can while waiting")
- DONE: evaluator, protocol, canonical test sets + masks, p7 re-score (results/p7_maps, kaggle_v4), image-only re-score
  (results/image_scores), metric-neutral float16 maps. MRAD models are ALL public (DECISIONS 12-14): nothing from Ahmed.
- DONE 12-14: evaluator 1.2.0 (bundle 5b50634) = canonical labels when images are canonical; RESULTS.md (make_results.py,
  own rules; owner: "ignore team's layout"). 1.1.0 = float64 image scores (float32 made MRAD ties; DECISIONS 12-14); results/image_scores re-scored (28 MRAD values changed); our evaluator = MRAD's own recorded
  image metrics within 1e-4 (70 classes). benchmark/import_run.py (copy + row re-checks; MRAD float64 image metrics
  from mrad_outputs scores json), check_parity.py (-> PARITY.csv), build_table refuses duplicate settings
  (after p7_maps v5 re-run score_image_scores.py: AdaptCLIP 20/30 -> superseded.csv); tools/upload_artifacts.py.
- KAGGLE JOBS (each writes /kaggle/working/<name>/per_class.csv, summary.csv, RUN.json; max 2 GPU jobs at a time):
  0 nanonanite/defectlens-bench-preflight: PASSED 07:20 (129 min; benchmark/kaggle/preflight/run_v1). Queue
    (background) pushes SubspaceAD v2 then enhance when a GPU slot frees.
  1 nanonanite/defectlens-bench-subspacead (benchmark/kaggle/subspacead; v1 FAILED 0.64 h: D1 MVTec .tar.xz read as
    zip; fixed with tarfile, commit 30857c1): R-standard-draws (7 sets, k 1/2/4,
    seeds 10/20/30) + T-batch-zero-shot-rerun (17 sets); maps/ kept for seed 10 and T.
  2 nanonanite/defectlens-bench-adaptclip-maps (benchmark/kaggle/adaptclip_maps; QUEUED): gpu9 copy, maps seeds 20/30 ->
    P7maps/*/maps/<k>shot_seed<s>/; then push rescore_p7 v5 (reads P7 + P7maps; ready) -> results/p7_maps/kaggle_v5.
  3 nanonanite/defectlens-bench-mrad (benchmark/kaggle/mrad; RUNNING since 05:03): stage1 TF/FT/CLIP 17 sets, stage3
    FT+/CLIP+ 8 sets; every checkpoint SHA-checked; maps/ kept.
  4 nanonanite/defectlens-bench-enhance (benchmark/kaggle/enhance; after the preflight; ~3 GPU h): V1-k0,
    V1-standard-draws, V1+addon-standard-draws (k=1 U lam 0.5; k>=2 C_loo lam 0.25; block12_top1), V1-transductive-k8,
    V1+addon-transductive-k8 (lam 0.5 b12_top1) on the 7 few-shot sets; raw/ kept (96 px maps of k0, seed 10, zt).
    Rehearsed on the Mac with the tiny V1: 24 checks pass (zt = pack's code exactly).
  After each: `kaggle kernels output nanonanite/<k> -p DIR --file-pattern ...` (small files first; maps only if the
  total is < 5 GB, else ask the owner; Kaggle's listed sizes are wrong), import_run.py, build_table.py,
  check_parity.py, upload new artifacts + verify_hf, commit.
- NEXT JOB (after the imports; free Kaggle): fill the gaps no run covers: AdaptCLIP 0-shot on canonical KSDD (399
  whole images; its runner reads meta.json, as MRAD's did) and Liver CT for AnomalyVFM, AdaptCLIP, SubspaceAD (T), V1
  (k0, transductive). Licence OK (BMAD CC BY-NC-SA). FOUND 12-14: the Liver copy has masks for all 1,493 test images
  + 1,542 train normals -> protocol change with the job: masks (canonical), pixel metrics, draws (ledgers/DATASETS.csv).
- Then: build_table, make_results, README, final checks (all suites, provenance, upload_artifacts --verify-all), push.
## Open / flagged for the owner
- None open. (KSDD2 two copies: settled by the protocol, README section 3. Colab notebooks: links only.)
