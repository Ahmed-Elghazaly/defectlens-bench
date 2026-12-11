# <Method name> — <one line: what it is and what we did with it>

**Paper:** <title, venue, arXiv id> · **Upstream code:** <repo URL> pinned at `<commit>` (`<submodule path>`)
**Who:** <team members> · **Source of this folder:** <repo URL @ commit / Drive export> (every file: `ledgers/PROVENANCE.csv`)

## 1. What it does (plain words)
<3-6 lines: input, output, what is trained or frozen, what "zero-shot" / "few-shot" means here.>

## 2. What we ran
| Setting | Datasets | Shots | Seeds / draws | Run record (notebook, account, date) |
|---|---|---|---|---|

## 3. Headline numbers (as recorded; nothing here is re-computed)
| Dataset | Metric | Paper (reported) | Ours (measured) | Difference | Results file |
|---|---|---|---|---|---|
Recorded numbers are never edited (AGENTS.md §2). The shared evaluator will add new columns later; it will not replace
these.

## 4. Folder map
| Path | What is in it |
|---|---|
| `README.md` | this file |
| `src/` or code root | ... |
| `tests/` | ... |
| `notebooks/` | Kaggle/Colab notebooks (big executed copies on Hugging Face: `ledgers/ARTIFACTS.csv`) |
| `results/` | recorded metrics, tables, figures |
| `docs/` | reports, audits, paper, history (`docs/history/`: the source repo's own README, PLAN, STATE, DECISIONS) |

## 5. How to run
- Environment: <exact command> (this method's own pinned environment; AGENTS.md §3).
- Tests: <exact command> → expected: <N passed, M skipped (why)>.
- Big files: `python tools/fetch_artifacts.py methods/<name>/<path>` (from the repo root).

## 6. Differences from the paper / upstream, and known gaps
<numbered list; each item says what, why, and its effect on numbers if known.>

## 7. Changes made when this folder was imported
<the rows of `ledgers/ADAPTATIONS.csv` for this folder, in plain words.>
