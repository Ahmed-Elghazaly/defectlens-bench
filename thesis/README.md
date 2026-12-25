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
| Our model's name | "AnomalyVFM-Ref" (the repository's V1; "+ add-on" for the residual add-on); one sentence says the repo calls it V1 (owner, 2026-12-15) |
| Appendix A | the 5 metrics of RESULTS.md (I-AUROC, I-AP, P-AUROC, P-AP, AUPRO@30) for every method and setting; the other 9 metrics named, pointing to summary.csv (owner, 2026-12-15) |
| MRAD FT+ / CLIP+ | left out (one line at most; not in the tables; so the training-seed-spread finding is not a section) (owner, 2026-12-15) |
| Tuned numbers | main text uses only the frozen, shared-evaluator benchmark numbers; development results only in the experiments table, labelled (owner, 2026-12-15) |
| Length | keep the 62-page draft (chapters ~34 pages; appendix tables are reference material) (owner, 2026-12-15) |
| Extra front pages | none: no approval or supervisors sheet (supervisors are on the title page) (owner, 2026-12-15) |
| Overleaf | deliver an Overleaf-ready zip of the thesis folder (pdfLaTeX) once the numbers are final (owner, 2026-12-15) |
| Removals (owner, 2026-12-17) | complex and unfinished experiments and workflow details removed; the experiments table keeps 7 rows (data/make_tables.py EXPERIMENTS); every mention of choosing settings on test sets removed from the thesis and the slides (the owner first chose to keep a one-sentence caveat, then asked to remove it) |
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
| Tables | DONE: data/make_tables.py (reuses benchmark/make_results.py: same cells and ◆ rule) -> tables/ (44 files: bench_* per metric and regime, appendix_tables.tex, datasets, repro_*, experiments, bootstrap_counts) |
| Charts | DONE: data/make_figures.py -> figures/ (fewshot_curve, zeroshot_groups, bootstrap_forest, transductive; palette validated with the dataviz validator) |
| Bibliography additions | DONE: LoRA, DoRA (ICML 2024 per arXiv comment), focal loss (Crossref), Flownomaly (arXiv; "accepted to WACV 2027" per its comment): 48 entries |
| Front matter (acknowledgment, abstract, acronyms) | DONE (abstract numbers via \\val) |
| Ch1 Introduction, Ch2 Background, Ch3 Methods + AnomalyVFM-Ref, Ch5 Conclusions + plan, Appendix A | DRAFTED and fact-checked against the papers' LaTeX and repo files (2026-12-15). Corrections made while checking: SubspaceAD = our notebook re-implementation (not official code); MRAD uses its VisA-trained model for the other sets; AnomalyVFM-Ref retrained AnomalyVFM's recipe from the start (not from the released weights); zero-shot map leader = MRAD-FT by P-AUROC and AUPRO but AnomalyVFM by P-AP |
| Ch4 Benchmark, Implementation and Results | DRAFTED 2026-12-15 (repro, benchmark, statistics, results in 3 settings, qualitative MRAD-CLIP maps, experiments table, findings, tools); checked: zero-shot AnomalyVFM vs Ref differ <1 point (significant on VisA, HeadCT, Br35H, Liver CT); AdaptCLIP parity within 1e-5; +0.46 = v1j b12_top1 gain_four vs transductive Ref without add-on. DONE since: no overfull lines; every page checked visually; data/check_numbers.py lists typed numbers and their sources (all reviewed by hand: correct). Regenerated with every later import; sections on cost, ablation and training runs added 2026-12-26 |
| Diagrams | DONE: diagrams/{settings, adaptclip, anomalyvfm, mrad, subspacead, ref, pipeline}.tex (pipeline not yet placed: Ch4) |
| Photo figures | DONE 2026-12-25: data/make_photo_figures.py + photo_layout.py (map comparison, failures, k = 0/1/4, compare block, transductive references); they replaced the MRAD-CLIP overviews |
| Supervisor's review (2026-12-25/26) | DONE for the runs: add-on settings from MVTec AD + VisA only, add-on on the original AnomalyVFM, ablations, three training seeds, cost table, per-class tables, contamination count, map comparison, shorter abstract, limitations rewritten. The friend's newer version (59 other comments) is not in this repository |
| Compile + number check | DONE 2026-12-26: 70 pages, no undefined reference or overfull line; data/check_numbers.py finds every typed number; Overleaf zip = main.tex, config.tex, references.bib, frontmatter/, chapters/, tables/, diagrams/ and the figures/ files the text uses |

## Presentation (owner, 2026-12-17)
- Format: a claude.ai Slides deck (owner's choice over .pptx / Beamer), about 20 minutes (34 slides since 2026-12-26), one agenda
  slide (no repeated objectives / agenda slides, unlike the reference deck), no speaker notes. Structure studied from
  the reference deck in Downloads (title, objectives, agenda, numbered sections, thank-you, references).
- Deck: https://claude.ai/artifact/V84eRmvv4P89F9EyGXvj83 (private to the owner until shared).
- Built by presentation/make_deck.py from tables/values.tex, the method READMEs, ledgers/DATASETS.csv,
  enhancements/README.md and benchmark/BOOTSTRAP.csv (no typed results); pictures in presentation/assets.json:
  diagrams rendered from diagrams/*.tex by data/render_diagrams.py (shared styles in diagrams/styles.tex), charts
  from data/make_figures.py with FIG_STYLE=slides (sans-serif, larger text), MRAD-CLIP maps from figures/.
- Rebuild after any change: make_tables.py, then the slide charts and diagrams (upload the changed pictures and update
  assets.json), then make_deck.py OUT and publish OUT/project to the deck.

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
- Packages: the owner installed (2026-12-15, tlmgr pointed at the frozen TL2025 archive
  https://ftp.math.utah.edu/pub/tex/historic/systems/texlive/2025/tlnet-final) pgfplots, multirow, acronym, bigfoot,
  xstring, cleveref, tocloft, threeparttable, makecell, placeins, ieeetran, tikz-cd (all found by kpsewhich).
- Numbers in prose: `\val{metric|regime|column|row}` (regime zs, fs1, fs2, fs4, td; benchmark column names such as
  "V1 + add-on"; row = dataset or group name), `\valsd{...}`, `\ci{fs1|a|b|dataset-id}`; tables/values.tex is
  generated with the tables, and a missing key stops the build. Fonts:
  (tex-gyre, rsfs and txfonts installed in user mode 2026-12-15, ~/Library/texmf, from the frozen TL2025 archive: `tlmgr --usermode --repository <archive> install ...`; the thesis uses newtxtext/newtxmath).
- Regenerate after any benchmark change: `PYTHONPATH=src uv run --no-project --python 3.12 --with numpy --with scipy
  --with scikit-learn [--with matplotlib] python thesis/data/make_tables.py` (and make_figures.py), from the repo root.
- Until the SubspaceAD own-key run is imported, SubspaceAD's few-shot cells carry † (make_results prefers the own-key
  variant, which does not exist yet, so the old variant counts as the fallback); the import removes it.
- In flight (benchmark): hamadacghcvg/defectlens-bench-subspacead-ownkey v1 (SubspaceAD standard draws with its own
  rotation key). When it lands: import, check_parity, bootstrap_run, make_results, then regenerate the thesis tables
  and figures (data/make_tables.py, data/make_figures.py) so the thesis shows the final SubspaceAD numbers.
