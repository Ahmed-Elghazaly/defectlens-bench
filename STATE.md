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

## Status (2026-12-15; owner: "keep going", "make it perfect"; benchmark COMPLETE apart from the items below)
- Evaluator 1.3.1 (wording fix: maps scored without masks say so). Every planned run is imported and parity-checked:
  p7_maps v6, image_scores, enhance, mrad v2, mrad_liver, subspacead v3, subspacead_liver, adaptclip_gap,
  anomalyvfm_liver, enhance_liver v2, enhance_zeroshot v1; scores_extract v1 and subspacead_scores v1 (scores only).
  summary.csv 416 rows; PARITY.csv; ARTIFACTS on HF verified by hash.
- BOOTSTRAP.csv final: 696 pairs, 543 computed, 355 significant (paired, 3 seeds shared resample; every row's scores
  give back its I-AUROC). Not computed: 144 pixel-only (undefined), 9 SubspaceAD Liver CT few-shot (its seeds 20/30
  scores lost; the re-run drew other rotation angles: DECISIONS 2026-12-15). RESULTS.md: ◆ = method beats every
  other method beyond noise (variants of one method do not block; DECISIONS 2026-12-14).
- Findings recorded: AUPRO resolution sensitivity (DECISIONS 12-14); SubspaceAD Liver CT angle sensitivity (+-1 point);
  V1 transductive is below V1 k = 0 on HeadCT / BrainMRI / Br35H (RESULTS.md transductive vs zero-shot tables).
- Kaggle: quota nanonanite 6.7 h, hamadacghcvg 19.4 h until 12-19 00:00 UTC. The SubspaceAD scores re-run ran on both
  accounts (both left the queue together: ~2.7 h each; outputs byte-identical). Download tool for big outputs:
  scratchpad/tools/kaggle_out.py (Kaggle CLI 2.2.5 re-fetches every file per call).
- OWNER 12-15 "do all of it" (audit follow-ups): ALL DONE. Re-score parity AnomalyVFM / AdaptCLIP (image exact;
  AdaptCLIP's "AP" = trapezoid AUPR); SubspaceAD parity 720/720 ranks + rows exact (results/subspacead_parity);
  MRAD-FT+ seeds 222/333 imported (results/mrad_seeds; spread up to ~10 points, DECISIONS); pixel-AUROC intervals
  (BOOTSTRAP_PIXEL.csv: 465 pairs, 362 significant; zero-shot + transductive); impossible group rows hidden.
  Quota: hamadacghcvg 3.05 h left until 12-19 00:00 UTC (measured 12-17); nanonanite ~4.0 h (estimate).
  OWNER 12-15 "yes, rerun it": DONE 12-17. subspacead_ownkey imported (540 rows = their score files; means moved <= 0.55);
  bootstrap rerun (552 comparisons; index fix + test); RESULTS, thesis tables/figures and deck regenerated.
  Open, owner's call: V1 extra training seeds (~7 GPU h each).
- OWNER 12-15: THESIS (first-term B.Sc. graduation-project thesis, LaTeX) in thesis/: thesis/README.md holds every
  owner decision, the approved outline, the progress table (resume point) and where each fact comes from.
  12-15: tables/charts generated (data/make_tables.py, make_figures.py); Ch1-3, Ch5, front matter, Appendix A drafted
  and checked; full draft 62 pages with final numbers; Overleaf zip (thesis/thesis_overleaf.zip, git-ignored).
  12-17 DECK (owner: claude.ai Slides, ~20 min, simple, no notes): https://claude.ai/artifact/V84eRmvv4P89F9EyGXvj83
  (30 slides, thesis/presentation/make_deck.py). Owner's own Ch1 edits are uncommitted (theirs to commit).
- OWNER DECIDES: 3 training seeds for V1 (each extra seed ~7 GPU h: ~2.5 h training + 4.7 h full eval).
## Open / flagged for the owner
- None open. (KSDD2 two copies: settled by the protocol, README section 3. Colab notebooks: links only.)
