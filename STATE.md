# STATE (resume point; rewrite each session, <= 60 lines)

Updated 2026-12-11 (session 1, Mac; paused 11:30 UTC at 82% of the 5-hour usage window, resets 15:10 UTC). Owner request 2026-12-11: combine all reproduction and enhancement work into this
one private repo, standardized and checked. Decisions: DECISIONS.md 2026-12-11. Rules: AGENTS.md.

## Done (all committed; provenance check passes: `python3 tools/check_provenance.py`)
1. Inventory: ledgers/SOURCES.csv (+ new: HF Ahmed03Ayman/mrad-clip-v2 = MRAD v2 weights, add to SOURCES).
2. Tools (57 tests: `uv run --no-project --python 3.12 --with pytest pytest tests -q`): tools/import_git.py (git commit /
   working tree / plain folder; big files -> staging ../defectlens-bench-artifacts + ledgers/ARTIFACTS.csv; notebooks
   stay whole unless outputs make them big), tools/check_provenance.py, tools/fetch_artifacts.py (+ .gitignore block),
   tools/import_mrad.py, tools/import_subspacead.py (records of the one-off mappings).
3. methods/anomalyvfm (AnomalyVFM-Repro 173d1ad; 3 submodules at the same pins): full suite 278 passed + 1 skipped
   (network) = the original's 279 non-hook tests. Env: `MACOSX_DEPLOYMENT_TARGET=13.0 uv run --locked
   --python-platform aarch64-apple-darwin pytest -q` inside the folder.
4. methods/adaptclip (AdaptCLIP-Repro d687114; submodule 354d9e3): 269/269 = the original's non-hook tests
   (`uv run --locked pytest -q`). kaggle/data notebook source was never committed in the original -> imported.
5. methods/mrad (EzzKhaled/MRAD_Anamoly fcc3847 + Drive-only files; layout v0_initial / v1_paper_exact / v2; upstream
   CROVO1026/MRAD 1fedf0e6 as submodule = their ref_repo copy apart from CRLF): tests_v2 34 passed + 1 skipped (needs a
   snapshot from the original machine). Run: `uv run --no-project --python 3.12 --with-requirements requirements_v2.txt
   python -B -m pytest tests_v2 -q`.
6. methods/subspacead (EzzKhaled/Subspace_Anamoly 8a548eb + Drive-only files; official / benchmark_6datasets /
   all_metrics; code = notebooks, no tests). docs/team = Ezz Khaled's team documents.
7. enhancements/ (DefectLens HEAD, enhancement files only: experiments/enhance, tests/enhance, registry, guide, run
   outputs): 287 passed + 3 skipped with score files fetched (= before the move). Run inside enhancements/:
   `uv run --no-project --python 3.12 --with pytest --with pyyaml --with numpy --with torch --with torchvision
   --with scikit-learn --with scipy --with pillow --with safetensors python -B -m pytest tests/enhance -q`.
Every post-import change: ledgers/ADAPTATIONS.csv (all test / ignore / requirements fixes caused by the move).

## Next (in order)
a. DONE papers (PDFs on HF; text + LaTeX in git) and AdaptCLIP viz images.
b. DONE secret scan (git + staging text files): 0 real hits (4 'AIza' matches are inside embedded PNG data).
c. DONE GitHub: private Ahmed-Elghazaly/defectlens-bench, main pushed (50e0fc6 and later).
d. RUNNING (2026-12-11 ~13:20 local): HF private dataset NanoPhotonic/defectlens-bench-artifacts created, staging
   (~2 GB) uploading with HfApi().upload_folder (huggingface_hub 2.7 has no upload_large_folder; upload_folder
   splits commits and resumes: re-run `HfApi().upload_folder(repo_id=..., repo_type='dataset',
   folder_path='~/Downloads/defectlens-bench-artifacts')`). Then: mark ARTIFACTS.csv
   'uploaded' after listing the repo's files and sizes; verify one fetch from HF (tools/fetch_artifacts.py).
e. READMEs: root README (what, layout, how to run each suite, where big files are) + one README per method/enhancements
   from docs/templates/METHOD_README.md; docs index; notebooks index (ledgers/NOTEBOOKS.csv from the link documents);
   datasets matrix (datasets/DATASETS.csv from both teams' audits).
f. OWNER 2026-12-11 (answers): (1) include ENHANCE.md with every research reference trimmed (~12 'ledger/ROUTE/F-xxx'
   lines + ~25 'G1/TASK/DECISIONS/Codex' lines; also 1 line in enhancements_guide.md; also bring
   research/ledgers/fewshot_bars_2026-12-10.csv as enhancements/docs/ since ENHANCE cites it); record as a derived
   file (PROVENANCE transform 'research references trimmed'). (2) "keep working till you finish". (3) Friends' versions:
   owner wants ONE clean, most complete form per method, not old + new side by side. Plan: per method, check by content
   what each newer version re-uses / replaces / adds (MRAD v0_initial -> v1_paper_exact -> v2; SubspaceAD official vs
   benchmark_6datasets vs all_metrics); keep the one current pipeline (older runs that it re-uses, e.g. v1 checkpoints
   re-scored in v2, become part of it); remove what is fully superseded (still in the friends' GitHub/Drive and in our
   history; log every removal in ledgers/REMOVED.csv with the reason). Drive "Week 11" folder (MRAD) not opened.
Later (owner): shared evaluator (merge fullmetrics.py 10 metrics + MRAD unified_metrics.py 14), then re-score.

## Not done / open
- Colab notebooks: links only. Kaggle executed outputs: in the run records / HF backups, not re-downloaded here.

## 2026-12-11 ~11:45 UTC: version check DONE (facts; restructure NOT done yet; 5-hour window hit 98%)
- ENHANCE.md added trimmed (enhancements/docs/ENHANCE.md; 0 research references); enhancement READMEs/registry trimmed;
  enhancement tests still 287 passed + 3 skipped. HF upload (upload_folder, task bzse0lavy) was still running: verify with
  /private/tmp/.../scratchpad/verify_hf.py (re-create if gone: list repo tree, compare path+size per ARTIFACTS row,
  download 5 and check SHA-256, then set 'uploaded'); re-run upload_folder if incomplete (it resumes).
- MRAD (by hash and value): v2 uses v1's trained checkpoints (v1 final ckpts cited in 46 v2 files); v0's ckpts only in
  an inventory -> v0_initial = superseded earlier run -> REMOVE (log ledgers/REMOVED.csv). v2 phase1 values == v1 values
  to 4 decimals (e.g. MVTec MRAD-CLIP I-AUROC 92.3254) -> v1 evaluation tables are a subset; KEEP v1 training notebooks,
  checkpoints_metadata and analyses not in v2 (check each: efficiency, PRO diagnostics, hardest, heatmaps,
  MRAD-vs-SubspaceAD, FINAL_AUDIT_REPORT). Target layout = one pipeline: 1_reproduction (v1 training) /
  2_full_benchmark (v2 phase1) / 3_improvements (v2 phase2) / 4_tables_figures (v2 phase3); docs merged.
- SubspaceAD (by value, 0 differences): official 432 runs ⊂ benchmark_6datasets 784 runs ⊂ all_metrics/old_6datasets
  (same 784 runs, +img_aupr, pix_aupr, pix_pr_area_adeval, pro30_mrad). Complete form = all_metrics (old 6 + new 9).
  REMOVE official + benchmark_6datasets results/notebooks as superseded, EXCEPT move benchmark_6datasets'
  notebook_results/subspacead_ckpt (PCA stat cache, only there) into all_metrics/old_6datasets/; check official notebook
  code vs all_metrics notebooks before removing (all_metrics reproduces official numbers exactly).
- Then: update import records (REMOVED.csv: path, reason, superseded_by), PROVENANCE/ARTIFACTS rows of moved files,
  check_provenance, then READMEs / notebook index / dataset matrix, push.
