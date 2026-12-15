# thesis — first-term graduation-project thesis (LaTeX)

**Purpose:** the team's first-term B.Sc. graduation-project thesis on our work: the four reproduced methods, the
shared benchmark, our enhancements and the second-term plan. Every number in it comes from this repository's result
files (benchmark/RESULTS.md, summary.csv, BOOTSTRAP*.csv, PARITY.csv, method and enhancement READMEs); paper
numbers are labelled "reported by".

**Build:** `cd thesis && latexmk -pdf main.tex` (pdfLaTeX + BibTeX). Overleaf: upload this folder as a zip.

## Owner decisions (2026-12-15)
| Topic | Decision |
|---|---|
| Kind | B.Sc. graduation project, first-term report, whole team as authors; no per-member section ("we") |
| Names, university, department, supervisors, year | placeholders in `config.tex` (one place), filled by the team |
| Title | "Towards Reliable Zero- and Few-Shot Defect Detection Using Vision Foundation Models" |
| Language | English only |
| Length | about 45-55 pages |
| Structure | like the reference thesis (Alexandria University, 2020, "Towards an Enhanced Software Assessment Model Using Learning Techniques"), not forced: 5 chapters, each opening with an introduction and closing with a conclusion |
| Content | 4 methods reproduced; shared benchmark; our enhancements (all experiments in one pass/fail table, main text follows the successful line); second-term plan |
| Method depth | intuition + key equations + one diagram each; what is trained vs frozen |
| Figures | the best tool per figure (TikZ diagrams, pgfplots charts from data files), many of them |
| Extras | tools-and-resources section; appendix with full 14-metric tables |
| Term-2 plan | MLLM explanations; new test sets (Real-IAD, MVTec AD 2, MVTec LOCO); demo app; pass/fail threshold calibration; structural (missing / moved part) defects; robustness to bad reference photos. The teammate's Week-13 report: only these ideas, no claims or numbers from it; its "Option C" architecture left out |

## Outline (approved 2026-12-15)
1 Introduction · 2 Background and Related Work · 3 The Four Methods and Our Enhanced Model · 4 Benchmark,
Implementation and Results · 5 Conclusions and Second-Term Plan · References (IEEE numeric) · Appendix A: full tables.

## Owner requests on how to write (2026-12-15)
- "Perfect, very clear, not very complicated, not very large"; simple and easy to understand; no paranoid or useless
  rules. "Make extremely sure everything and all info is correct and verified to the max possible."
- Ask the owner many questions (rounds of at most 4, recommended option first) whenever something is ambiguous.
- "Being simple doesn't mean omitting details or being not very accurate": clear wording, full detail and exact
  facts. Install any LaTeX package needed (owner, 2026-12-15).

## Progress (resume point; update after every step)
| Step | Status |
|---|---|
| Reference thesis read | DONE: Alexandria Univ. MSc 2020, 81 p; front matter (title, approval/supervisor sheets, acknowledgment, abstract, contents, lists of figures/tables/acronyms), Ch1 Introduction (General; Motivation and Scope; Organization), Ch2 Related Work and the Need to Extend it (surveys, summary table, need to extend, scope, conclusion), Ch3 proposed approach, Ch4 Implementation Details and Results (evaluation environment and metrics, results, summary), Ch5 Conclusions and Future Work, References, Arabic pages (we skip: English only). Each chapter starts "In chapter N-1 ... In this chapter ..." and ends with a conclusion section |
| Teammate Week-13 report (~/Downloads/DefectLens_Week13_Submission.pdf, 35 p) | READ: unverified claims and numbers; only the ideas chosen above are used (no numbers) |
| Skeleton | DONE: main.tex, config.tex (placeholders), frontmatter/title.tex |
| Bibliography | DONE: references.bib (44 entries) from data/make_bib.py: authors and titles from the arXiv API and Crossref; venues only where confirmed (arXiv comment / journal_ref, literature registry); arXiv-only where no venue is confirmed (CLIP, DINOv2, ViT, RADIOv2.5, APRIL-GAN, BMAD, ISIC, conformal). DAGM and Br35H as the method papers' own bib files cite them; HeadCT / BrainMRI by Kaggle page (checked with the Kaggle CLI; owner names not shown, so no author). The AdaptCLIP bib's Br35H URL ("braintumor-detection") does not exist: we use ahmedhamada0/brain-tumor-detection |
| Front matter (acknowledgment, abstract, acronyms) | TODO |
| Chapters 1-5, Appendix A | TODO |
| Figures (TikZ diagrams; charts as vector PDF from data/make_figures.py; our own heatmaps from MRAD / SubspaceAD runs in the staging mirror, never the papers' figures) | TODO |
| Tables (generated from benchmark files by data/make_tables.py, never typed) | TODO |
| Compile + number check | TODO |

## Facts and where they come from (use these, nothing from memory)
- Datasets (sizes, masks, licences): ledgers/DATASETS.csv.
- Reproduction vs paper: methods/{anomalyvfm,adaptclip,mrad,subspacead}/README.md section 3 (paper numbers are
  "reported"; ours "measured").
- Benchmark results: benchmark/RESULTS.md (generated), summary.csv, STATUS.csv, PARITY.csv, BOOTSTRAP.csv,
  BOOTSTRAP_PIXEL.csv; protocol and evaluator: benchmark/README.md, src/defectlens_bench/eval/; decisions and
  findings: DECISIONS.md (2026-12-14 / 12-15: bootstrap, ◆ rule, AUPRO resolution, SubspaceAD key + parity 720/720,
  MRAD-FT+ seed spread, pixel bootstrap).
- Enhancements: enhancements/README.md (experiment table with verdicts; V1, add-on, transductive).
- Tools and resources: Kaggle T4 x2 free GPUs on two accounts, private HF store, ledgers/NOTEBOOKS.csv,
  ledgers/ARTIFACTS.csv.

## Build notes
- This Mac has BasicTeX: pgfplots, cleveref, acronym, multirow, makecell, threeparttable, tocloft, placeins and
  IEEEtran.bst are missing (installing is a global install: not done). So: TikZ for diagrams, matplotlib vector PDFs
  for charts, plain LaTeX tables, a hand-made acronym table, bibliography style ieeetr.
- Packages: the owner said to install any needed; tlmgr needs sudo, so the owner runs: sudo tlmgr update --self &&
  sudo tlmgr install pgfplots multirow acronym bigfoot xstring cleveref tocloft threeparttable makecell placeins
  ieeetran tikz-cd. After that, pgfplots / cleveref / acronym / IEEEtran may be used (check with kpsewhich first).
- In flight (benchmark): hamadacghcvg/defectlens-bench-subspacead-ownkey v1 (SubspaceAD standard draws with its own
  rotation key). When it lands: import, check_parity, bootstrap_run, make_results, then regenerate the thesis tables
  and figures (data/make_tables.py, data/make_figures.py) so the thesis shows the final SubspaceAD numbers.
