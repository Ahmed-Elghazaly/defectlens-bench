# STATE (resume point; rewrite each session, <= 60 lines)

Updated 2026-12-11 (session 1, Mac). Owner request 2026-12-11: combine all reproduction and enhancement work into this
one private repo, standardized and checked. Decisions: DECISIONS.md 2026-12-11. Rules: AGENTS.md.

## Plan (steps; status)
1. Inventory every source — DONE (ledgers/SOURCES.csv).
2. Skeleton, rules, import tool with tests (tools/import_git.py, 14 tests) — DONE.
3. Import AnomalyVFM-Repro and AdaptCLIP-Repro — DONE. AdaptCLIP 269/269 pass (= the original's 269 non-hook tests);
   AnomalyVFM fast set 233 passed + 1 skipped, full suite running. Changes logged in ledgers/ADAPTATIONS.csv.
   AdaptCLIP's kaggle/data notebook source was never committed in the original (hidden by data/) -> imported from
   its working tree.
4. MRAD — DONE (GitHub fcc3847 + Drive-export-only files; upstream submodule 1fedf0e6; tests_v2 34 passed + 1 skipped:
   the skip needs a local snapshot from the original machine). SubspaceAD — NEXT.
5. Import our enhancements (experiments/enhance + tests + enhancement guide) into enhancements/.
6. Notebooks: one index (ledgers/NOTEBOOKS.csv: account, URL, version, purpose, GPU hours, local copy); local copies
   with outputs stripped; executed copies to Hugging Face.
7. Results: each method's recorded numbers kept as-is under methods/<name>/results/; one summary table that cites them.
8. Datasets: one matrix (name, version, split, counts, source, which method used which copy) from both teams' audits.
9. Big files to HF (NanoPhotonic/defectlens-bench-artifacts, private) + ledgers/ARTIFACTS.csv.
10. Push to GitHub (private Ahmed-Elghazaly/defectlens-bench); full verification pass.
Later (owner): shared evaluator (merge our 10-metric fullmetrics.py and the team's 14-metric unified_metrics.py, cross-
checked on the same inputs), then re-score every method; old numbers stay until then.

## Not done / open
- Google Drive "Week 11" folder (MRAD) not opened yet.
- Friends' Colab notebooks: only links (from their Sessions_and_Links documents).
