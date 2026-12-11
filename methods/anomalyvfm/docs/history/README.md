# AnomalyVFM-Repro

A faithful reproduction of **AnomalyVFM** (CVPR 2026, [arXiv 2601.20524](https://arxiv.org/abs/2601.20524), official
code [MaticFuc/AnomalyVFM](https://github.com/MaticFuc/AnomalyVFM)) on Kaggle T4 GPUs: the released checkpoints
first, then retraining RADIO with the released code and data, then the paper's own settings. MVTec AD and VisA
first. Private side project; not part of DefectLens.

Status (2026-12-01): Phases 0-3 and Phase 4's first two parts done; 15 of the paper's 18 test sets measured.
Results: `docs/REPORT.md`. A plain-language explanation of everything: `docs/GUIDE.md`.

| Start here | |
|---|---|
| `docs/GUIDE.md` | The model, the code, what we did and every headline number, explained from the start |
| `STATE.md` | Where the work stands and what is next |
| `docs/REPORT.md` | Every measured result next to its reference (generated from the ledgers) |
| `PLAN.md` | Phases and units with done-criteria |
| `docs/KNOWLEDGE.md` | Every fact the work depends on (paper vs code, assets, data, Kaggle), labelled and dated |
| `DECISIONS.md` | Owner and technical decisions |
| `AGENTS.md`, `CLAUDE.md` | Working rules for the AI assistants |
| `reference/` | Paper note, paper numbers, issue snapshot, the synthetic dataset's zip index |
| `ledgers/` | Runs, results and checksums |

Licences: the official AnomalyVFM code has **no licence** (private use only; never published from here); RADIO is
under the NVIDIA Source Code License for RADIO; the synthetic dataset card says MIT; MVTec AD CC BY-NC-SA 4.0 and
VisA CC BY 4.0. Data and weights live in private Kaggle datasets and are never committed.
