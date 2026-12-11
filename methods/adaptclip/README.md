# AdaptCLIP-Repro

A faithful reproduction of **AdaptCLIP** ([arXiv 2505.09926](https://arxiv.org/abs/2505.09926), official code
[gaobb/AdaptCLIP](https://github.com/gaobb/AdaptCLIP)) on Kaggle GPUs: first with the authors' released
checkpoints, then by retraining them, on MVTec AD and VisA first. Private side project; not part of DefectLens.

Status: **set-up only** (2026-11-22). Nothing has been run; no measured numbers exist yet.

| Start here | |
|---|---|
| `STATE.md` | Where the work stands and what is next |
| `PLAN.md` | Phases and units with done-criteria |
| `docs/KNOWLEDGE.md` | Every fact the work depends on (paper, code, traps, data, Kaggle), labelled and dated |
| `DECISIONS.md` | Owner and technical decisions |
| `AGENTS.md`, `CLAUDE.md` | Working rules for the AI assistants |
| `reference/` | Paper reading notes, all paper numbers as CSV, GitHub issue snapshot (paper files git-ignored) |
| `ledgers/` | Runs, results and data checksums (empty until the first run) |

Licences: upstream code GPL-2.0 (kept in `third_party/` once added); MVTec AD CC BY-NC-SA 4.0 and VisA
CC BY 4.0 — data stays in private Kaggle datasets and is never committed here.
