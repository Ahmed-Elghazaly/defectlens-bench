# STATE (resume point; rewrite each session, <= 60 lines)

Updated 2026-12-11 ~17:45 UTC (session 1, Mac; unification finished ~19:40 UTC). Owner request 2026-12-11: combine all reproduction and enhancement
work into this one private repo, standardized and checked. Decisions: DECISIONS.md 2026-12-11. Rules: AGENTS.md.

## Done (all committed and pushed; `python3 tools/check_provenance.py` passes)
1. Inventory: ledgers/SOURCES.csv. Tools (root tests: README.md table, 251 passed):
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

## In progress (2026-12-14 ~07:15 local; owner: "continue everything", "do what u can while waiting")
- DONE: evaluator, protocol, canonical test sets + masks, p7 re-score (results/p7_maps, kaggle_v4), image-only re-score
  (results/image_scores), metric-neutral float16 maps. MRAD models are ALL public (DECISIONS 12-14): nothing from Ahmed.
- DONE 12-14 (e39e39c, bundle uploaded): evaluator 1.1.0 = float64 image scores (float32 made MRAD ties, I-AP <= 0.021
  off; DECISIONS 12-14); results/image_scores re-scored (28 MRAD values changed); our evaluator = MRAD's own recorded
  image metrics within 1e-4 (70 classes). benchmark/import_run.py (copy + row re-checks; MRAD float64 image metrics
  from mrad_outputs scores json), check_parity.py (-> PARITY.csv), build_table refuses duplicate settings
  (after p7_maps v5: re-run score_image_scores.py; it moves AdaptCLIP 20/30 to superseded.csv). tools/upload_artifacts.py: upload
  + verify on HF by SHA-256 + mark ledger.
- KAGGLE JOBS (each writes /kaggle/working/<name>/per_class.csv, summary.csv, RUN.json; Kaggle allows 2 GPU jobs at a
  time: scratchpad push_queue.sh now lists subspacead, enhance; run it only after the preflight passes):
  0 nanonanite/defectlens-bench-preflight (CPU, free; pushed 2026-12-14 ~05:20): setup + build_jobs on the real inputs,
    enhancement + SubspaceAD workers on a few real photos. Push SubspaceAD v2 + enhance only after it passes.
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
- Then: build_table, README results + STATUS, final checks (all suites, provenance, HF verify), push.
## Open / flagged for the owner
- KSDD2 is evaluated twice for SubspaceAD on different data copies (raw release in industrial_6datasets; 512-px
  processed copy with the official split in ksdd2_dagm): 4-shot I-AP 68.75 vs 74.31. Shared evaluator must pick one.
- Colab notebooks: links only.
