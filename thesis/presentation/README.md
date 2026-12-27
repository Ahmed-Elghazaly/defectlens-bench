# First-Term Defense Presentation (Black White Green — 39 Slides)

The approved final first-term defense deck is a **39-slide Black White Green PowerPoint presentation**
(`DefectLens_Black_White_Green.pptx` and its PowerPoint-exported `DefectLens_Black_White_Green.pdf`), with
speaker notes on every slide and minimum essential font size `18.0` effective pt.

## Downloading the Ready-Made Presentation

The approved binary `.pptx` and `.pdf` deliverables live in the private Hugging Face dataset
`DefectDetectionMainOrg/defectlens-bench-artifacts` under `thesis/final-delivery/` (registered in
`ledgers/ARTIFACTS.csv`):

```powershell
python tools/fetch_artifacts.py thesis/final-delivery/
```

This retrieves `DefectLens_Black_White_Green.pptx`, `DefectLens_Black_White_Green.pdf`, the thesis PDF,
the Overleaf source ZIP, and `SHA256SUMS.txt` without downloading the rest of the benchmark artifacts.

## Rebuilding from Source (`build_bwg_deck.py`)

- **Structure & text validation (no binary assets required):**
  ```powershell
  python thesis/presentation/build_bwg_deck.py --check-only
  ```
- **Regenerating the five matplotlib charts directly from `benchmark/` CSVs:**
  ```powershell
  $env:PYTHONPATH = "src"
  python thesis/presentation/build_bwg_charts.py --out thesis/presentation/assets
  ```
- **Photo/map slide PNGs (`28` total assets):** Real-image figures (MVTec AD, VisA, MPDD, BTAD, medical
  datasets, and anomaly maps) are excluded from the public GitHub repository to avoid redistributing
  third-party benchmark datasets. To rebuild the `.pptx` locally from source, render the required PDF figures
  extracted from `thesis/final-delivery/DefectLens_Thesis_Source.zip` (or regenerate maps from private HF
  artifacts via `thesis/data/make_photo_figures.py`) into `--assets-dir`, then run:
  ```powershell
  python thesis/presentation/build_bwg_deck.py --assets-dir thesis/presentation/assets --out thesis/final-delivery/DefectLens_Black_White_Green.pptx
  ```
- **Optional template note:** The original build cloned its widescreen `20.0 x 11.25 in` slide master from the
  team's local `Black White and Green Minimalist Thesis Defense Presentation.pptx` template, which is **not**
  redistributed in GitHub due to third-party template licensing. `build_bwg_deck.py` draws the full Black White
  Green visual chrome programmatically and builds cleanly without `--template` (or accepts `--template <path>`
  if you have a local copy).
- **Safe Windows PDF export (never closes pre-existing PowerPoint sessions):**
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File thesis/presentation/export_pdf.ps1
  ```

## Legacy Web Deck (`make_deck.py`)

`make_deck.py` and `assets.json` are preserved for historical reproducibility of the earlier 34-slide
`claude.ai` web deck from December 2026 (`runs/ablation-seeds`). They do **not** generate the approved
39-slide Black White Green PowerPoint presentation.
