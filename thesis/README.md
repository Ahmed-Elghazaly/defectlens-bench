# thesis — first-term graduation-project thesis and defense presentation

**Purpose:** the team's approved first-term B.Sc. graduation-project thesis (**83 pages**, LaTeX/pdfLaTeX) and
Black White Green defense presentation (**39 slides**, PowerPoint + PDF with speaker notes). Every experimental number
comes from this repository's verified benchmark files (`benchmark/RESULTS.md`, `summary.csv`, `BOOTSTRAP*.csv`,
`PARITY.csv`, `ABLATION*.csv`, `SEEDS.csv`, `SPEED.csv`, method and enhancement READMEs); literature numbers are
explicitly labelled as reported by the original papers.

## Final Thesis and Presentation

The ready-made binary deliverables live in the **private** Hugging Face dataset
[`DefectDetectionMainOrg/defectlens-bench-artifacts`](https://huggingface.co/datasets/DefectDetectionMainOrg/defectlens-bench-artifacts/tree/main/thesis/final-delivery)
under `thesis/final-delivery/` and are registered in `ledgers/ARTIFACTS.csv` (not committed to Git).

### Direct authenticated download links

Sign in to Hugging Face with an authorized `DefectDetectionMainOrg` member account before opening these stable links:

| Deliverable | Description | Authenticated Hugging Face link |
|---|---|---|
| Final Thesis PDF | Approved 83-page compiled thesis | [DefectLens_Thesis_Revised.pdf](https://huggingface.co/datasets/DefectDetectionMainOrg/defectlens-bench-artifacts/resolve/main/thesis/final-delivery/DefectLens_Thesis_Revised.pdf) |
| Overleaf-ready LaTeX Source ZIP | Self-contained 85-file source + figure PDFs | [DefectLens_Thesis_Source.zip](https://huggingface.co/datasets/DefectDetectionMainOrg/defectlens-bench-artifacts/resolve/main/thesis/final-delivery/DefectLens_Thesis_Source.zip) |
| Editable PowerPoint Presentation | Approved 39-slide Black White Green deck + speaker notes | [DefectLens_Black_White_Green.pptx](https://huggingface.co/datasets/DefectDetectionMainOrg/defectlens-bench-artifacts/resolve/main/thesis/final-delivery/DefectLens_Black_White_Green.pptx) |
| Presentation PDF | PowerPoint-exported 39-slide defense PDF | [DefectLens_Black_White_Green.pdf](https://huggingface.co/datasets/DefectDetectionMainOrg/defectlens-bench-artifacts/resolve/main/thesis/final-delivery/DefectLens_Black_White_Green.pdf) |
| SHA-256 Checksum Manifest | Checksums for the four deliverables above | [SHA256SUMS.txt](https://huggingface.co/datasets/DefectDetectionMainOrg/defectlens-bench-artifacts/resolve/main/thesis/final-delivery/SHA256SUMS.txt) |

Browse folder: `https://huggingface.co/datasets/DefectDetectionMainOrg/defectlens-bench-artifacts/tree/main/thesis/final-delivery`

> **Publication note:** If `uploaded` is still blank for the `thesis/final-delivery/` rows in `ledgers/ARTIFACTS.csv`,
> a `WRITE`/`ADMIN` member of `DefectDetectionMainOrg` publishes the staged files in three additive commits via
> `python tools/publish_final_delivery_hf.py --staging-dir <staging-root>`.

### Downloading the ready-made deliverables (Windows PowerShell)

1. **Retrieve the final branch:**
   ```powershell
   git fetch origin thesis/final-delivery
   git checkout -b thesis/final-delivery origin/thesis/final-delivery
   ```
2. **Authenticate with Hugging Face** (requires `DefectDetectionMainOrg` read access):
   ```powershell
   python -m pip install -U huggingface_hub
   hf auth login
   ```
   (Alternatively, set `$env:HF_TOKEN = "<your-read-token>"` for the current PowerShell session.)
3. **Download via browser** by opening the five links above while signed in to Hugging Face, **or** **download via the
   repository retrieval script** (fetches only the five `thesis/final-delivery/` files and verifies SHA-256 hashes
   automatically without downloading the rest of the benchmark artifacts):
   ```powershell
   python tools/fetch_artifacts.py thesis/final-delivery/
   ```
4. **Verify downloaded file integrity against `SHA256SUMS.txt`:**
   ```powershell
   Get-Content thesis\final-delivery\SHA256SUMS.txt | ForEach-Object {
       $parts = $_ -split '\s+', 2
       $expected = $parts[0].ToLower()
       $file = Join-Path "thesis\final-delivery" $parts[1].Trim()
       $actual = (Get-FileHash -Algorithm SHA256 $file).Hash.ToLower()
       if ($actual -eq $expected) { "OK   $($parts[1].Trim())" } else { "FAIL $($parts[1].Trim())" }
   }
   ```
5. **Open and edit the final PowerPoint:** open `thesis\final-delivery\DefectLens_Black_White_Green.pptx` directly in
   Microsoft PowerPoint (all 39 slides and speaker notes are embedded). After edits, export to PDF safely without
   closing other open PowerPoint windows via:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File thesis\presentation\export_pdf.ps1
   ```

### Rebuilding from source (separate from ready-made downloads)

- **Overleaf (easiest):** download `DefectLens_Thesis_Source.zip` above, create a new Overleaf project via **Upload
  Project**, set **Compiler = pdfLaTeX** and **Main document = `main.tex`**, and click **Recompile** (produces the
  exact 83-page PDF).
- **Local LaTeX build from this Git branch:** compiled figure PDFs (`thesis/figures/*.pdf`, including benchmark photos
  and anomaly maps) are excluded from public Git by `.gitignore` and bundled inside `DefectLens_Thesis_Source.zip`.
  After downloading `thesis/final-delivery/`, compile cleanly in an isolated build directory with:
  ```powershell
  python thesis/data/build_final_thesis.py --figures-zip thesis/final-delivery/DefectLens_Thesis_Source.zip --out thesis/final-delivery/rebuilt_thesis.pdf
  ```
  Or manually unpack `figures/*.pdf` into `thesis/figures/` and run:
  ```powershell
  cd thesis
  pdflatex -interaction=nonstopmode main.tex
  bibtex main
  pdflatex -interaction=nonstopmode main.tex
  pdflatex -interaction=nonstopmode main.tex
  ```
- **Regenerating final thesis vector charts from `benchmark/` CSVs:**
  ```powershell
  $env:PYTHONPATH = "src"
  python thesis/data/make_final_charts.py --out thesis/figures
  ```
- **Safeguard on legacy generators:** `thesis/data/make_tables.py` and `thesis/data/make_figures.py` require an
  explicit `--overwrite-approved` flag before overwriting the approved final `thesis/tables/` and `thesis/figures/`
  files.
- **Rebuilding the 39-slide Black White Green presentation from source:** see
  [`thesis/presentation/README.md`](presentation/README.md). Quick structure check (no binary assets needed):
  ```powershell
  python thesis/presentation/build_bwg_deck.py --check-only
  ```

## Repository Layout (`thesis/`)

| Path | Contents |
|---|---|
| `main.tex`, `config.tex`, `references.bib` | Master LaTeX document, shared styling/typography, verified IEEE bibliography |
| `frontmatter/` | Title page, acknowledgements, abstract, list of acronyms (`\val{...}` driven) |
| `chapters/` | Chapters 1–5 (`ch1_introduction.tex` .. `ch5_conclusions.tex`) and `appA_tables.tex` |
| `tables/` | Verified numerical tables (`values.tex`, `bench_*.tex`, `app_perclass_*.tex`, `repro_*.tex`, `experiments.tex`, `ablation*.tex`, `speed.tex`) |
| `diagrams/` | TikZ architecture diagrams, pipeline diagram, and second-term Gantt chart (`gantt_term2.tex`) |
| `04_Evidence/` | Supplementary 9-metric dataset (`supplementary_9_metrics.csv`, 471 rows / 4,548 filled cells) and data dictionary |
| `data/` | `build_final_thesis.py`, `make_final_charts.py`, `check_numbers.py`, `photo_layout.py`, safeguarded legacy generators (`make_tables.py`, `make_figures.py`, `make_photo_figures.py`) |
| `presentation/` | Final 39-slide Black White Green PowerPoint generator (`build_bwg_deck.py`, `build_bwg_charts.py`, `bwg_manifest.json`, `export_pdf.ps1`) and legacy web deck (`make_deck.py`, `assets.json`) |

## Facts and Data Sources

- **Datasets (sizes, masks, licences):** `ledgers/DATASETS.csv`.
- **Reproduction vs paper:** `methods/{anomalyvfm,adaptclip,mrad,subspacead}/README.md` section 3 (paper numbers are
  labelled "reported"; ours "measured").
- **Benchmark results:** `benchmark/RESULTS.md`, `summary.csv`, `STATUS.csv`, `PARITY.csv`, `BOOTSTRAP.csv`,
  `BOOTSTRAP_PIXEL.csv`, `ABLATION*.csv`, `SEEDS.csv`, `SPEED.csv`; evaluator in `src/defectlens_bench/eval/`.
- **Enhancements & decisions:** `enhancements/README.md`, `enhancements/experiments/registry.yaml`, `DECISIONS.md`.
- **Tools and resources:** Kaggle T4 x2 GPUs, private Hugging Face dataset `DefectDetectionMainOrg/defectlens-bench-artifacts`,
  `ledgers/NOTEBOOKS.csv`, `ledgers/ARTIFACTS.csv`.

## Historical Notes (Milestones)

- **2026-12-15 to 2026-12-17:** Initial 62-page LaTeX draft and 34-slide `claude.ai` web deck (`presentation/make_deck.py`,
  preserved as legacy reference).
- **2026-12-25 to 2026-12-26 (`runs/ablation-seeds`):** Added EXP-S1 (development-only add-on re-selection on MVTec AD +
  VisA), EXP-A1 (original AnomalyVFM + add-on control), EXP-A2 (CompareBlock ablations), EXP-A3 (3 training seeds),
  runtime profiling (`SPEED.csv`), per-class tables, transductive contamination analysis, and real-image map comparisons
  (70-page draft).
- **2026-12-27 (`thesis/final-delivery`):** Completed full supervisor review integration, editorial verification,
  supplementary 9-metric evidence table, final 83-page compiled thesis (`0` warnings, `0` overfull lines), Overleaf-ready
  source ZIP, and 39-slide Black White Green PowerPoint + PDF presentation with speaker notes.
