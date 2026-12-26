# AGENTS.md — rules for every AI (and person) working in defectlens-bench

Read natively by Codex; Claude Code loads it through `CLAUDE.md`. The resume point is `STATE.md`; decisions are in
`DECISIONS.md`. Priority: the owner's current request → this file → `STATE.md` → history.

## 1. What this repo is
One place for the team's zero/few-shot industrial anomaly-detection work: four reproduced methods (AnomalyVFM,
AdaptCLIP, MRAD, SubspaceAD), our enhancements on AnomalyVFM, their notebooks, results, papers and documents, one
dataset description and (next) one shared evaluator. Owner: Ahmed Tamer. Contributors: Ahmed Ayman, Ezz Khaled.

## 2. Truth rules
1. **No number without a run.** Every number in a README, table or slide comes from a results file in this repo (or an
   artifact listed in `ledgers/ARTIFACTS.csv`) with its run named. Paper numbers are labelled "reported (paper, table)".
2. **Recorded numbers are never edited.** Results files are kept exactly as the run produced them. New evaluations add
   new files; they never replace old ones (owner 2026-12-11: keep current numbers and code until the shared evaluator
   is run).
3. **Label evidence:** reported (paper), measured (our run), derived (computed from saved outputs; say how and the parity
   check), unverified.
4. **Say what was not done.** Skipped steps, untested code and unverified claims are written down (STATE.md, README).
5. **No test-set tuning presented as a fair result.** Anything chosen after seeing test numbers is labelled exploratory.
6. **A difference is real only beyond its noise.** Two methods differ on a dataset only when the paired bootstrap
   interval of the difference excludes 0 (`benchmark/BOOTSTRAP.csv`, B = 1000, images as clusters; DECISIONS 2026-12-14).

## 3. Layout rules
- `methods/<name>/` has the same sub-folders for every method: `src/`, `tests/`, `notebooks/`, `results/`, `docs/`,
  plus what the method needs (`patches/`, `third_party/`, `kaggle/`, `env/`, `experiments/`). Its own README follows
  `docs/templates/METHOD_README.md`.
- Each method keeps **its own pinned environment** (pyproject + uv.lock inside its folder): the upstream pins differ
  (Python 3.10 vs 3.12, torch 2.10 vs 2.7) and changing them would change the numbers.
- Upstream code is never edited: it is a git submodule pinned to the reproduced commit; changes are patch files.
- Shared code lives at the top: `eval/` (metrics), `datasets/` (dataset facts and manifests), `tools/`, `ledgers/`.
- Imported files keep their content; every imported file has a row in `ledgers/PROVENANCE.csv` (source, commit,
  SHA-256). Old project-management files of a source repo live in `methods/<name>/docs/history/` (code comments that
  cite `AGENTS.md`, `PLAN.md` or `DECISIONS.md` refer to those copies).

## 4. Big files
Git holds code, configs, notebooks without outputs, result tables and documents under 10 MB. Bigger or binary run
artifacts (score maps, checkpoints, memory banks, heatmap images, executed notebooks, parquet, decks, paper PDFs) go to
the private Hugging Face dataset repo `DefectDetectionMainOrg/defectlens-bench-artifacts`; each one has a row in
`ledgers/ARTIFACTS.csv` (repo path it belongs to, HF path, SHA-256, bytes, source). Tokens come only from environment
variables or the local Hugging Face login, never from chat or files.

## 5. Code and tests
- Python, uv, ruff. Every new piece of code ships with tests (unit, edge cases, regression; exact toy examples for
  maths). Each method's test suite runs in its own environment: `cd methods/<name> && uv run pytest -q`.
- Root tools and checks: `uv run --no-project --python 3.12 --with pytest pytest tests -q`.
- Comments say why, not what; public functions document shapes, units and ranges; no dead code.
- Never silently fall back: a missing input raises an error that names it.

## 6. Permissions
- Proceed without asking: reversible code, docs and data-description edits; local checks; commits and pushes to this
  private repo.
- Ask the owner first: anything that costs money, making anything public, inviting or messaging people, deleting
  files from Kaggle / Hugging Face / GitHub, downloads of about 5 GB or more.
- Commits carry only the owner's git identity: no AI attribution (no `Co-Authored-By`, no "Generated with").
- Source repos and folders we imported from (AnomalyVFM-Repro, AdaptCLIP-Repro, the Comparison folder, the
  friends' GitHub repos) are read-only.

## 7. Session routine
Start: read `STATE.md`, `git status`. During work: checkpoint `STATE.md` after each step. End: update `STATE.md`,
append to `DECISIONS.md` for any design choice, commit, push.
