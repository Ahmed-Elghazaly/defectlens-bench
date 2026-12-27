# defectlens-bench

One private repository for the team's zero-shot and few-shot industrial anomaly-detection work: four reproduced
methods, our enhancements, their notebooks, results, papers and documents. Every file traces to where it came from;
big files live in a private Hugging Face dataset; recorded numbers are never edited. One shared evaluator
([`benchmark`](benchmark/README.md)) re-scores every method on the same 18 test sets with the same masks, labels and
few-shot draws (new rows; recorded numbers kept and compared in `benchmark/PARITY.csv`).

## What is inside
| Folder | Method | Kind | What was done | Who |
|---|---|---|---|---|
| [`methods/anomalyvfm`](methods/anomalyvfm/README.md) | AnomalyVFM (CVPR 2026) | zero-shot, trained on synthetic defects | released checkpoints reproduced exactly; retrained (code and paper settings); 17 test sets | Ahmed Tamer |
| [`methods/adaptclip`](methods/adaptclip/README.md) | AdaptCLIP | zero/few-shot, adapted CLIP | released checkpoints within 0.2 point of the paper; retrained; 17 test sets | Ahmed Tamer |
| [`methods/mrad`](methods/mrad/README.md) | MRAD (ICLR 2026) | zero-shot, memory retrieval | 4 stages: reproduction (6 sets), 18-set benchmark with 14 metrics, improved FT+ / CLIP+, final tables | Ahmed Ayman, Ezz Khaled |
| [`methods/subspacead`](methods/subspacead/README.md) | SubspaceAD (CVPR 2026) | training-free few-shot (PCA) | official numbers matched at 4-shot and 0-shot; 6 industrial + 9 medical sets + KSDD2/DAGM | Ezz Khaled, Ahmed Ayman |
| [`enhancements`](enhancements/README.md) | our changes on AnomalyVFM | few-shot and transductive | 14 pre-registered experiments; promoted: good-photo add-on, transductive references | Ahmed Tamer |
| [`benchmark`](benchmark/README.md) | all of the above | one protocol, one evaluator | 14 metrics on 18 sets, zero-shot / few-shot (standard draws, 3 seeds) / transductive tables (`RESULTS.md`), parity with recorded runs, paired bootstrap intervals (`BOOTSTRAP.csv`) | Ahmed Tamer |
| [`thesis`](thesis/README.md) | final first-term thesis & slides | 83-page LaTeX thesis + 39-slide BWG PowerPoint | complete supervisor-revised thesis source, verified tables/diagrams, supplementary 9-metric table, and Black White Green presentation builder | Whole team |

Each folder's README has the same seven sections: what it does, what ran, headline numbers (with their source file),
folder map, how to run, differences and gaps, changes made at import.

## Final Thesis and Presentation

The approved first-term graduation thesis (**83 pages**) and Black White Green defense presentation (**39 slides** with
speaker notes) live in the **private** Hugging Face dataset
[`DefectDetectionMainOrg/defectlens-bench-artifacts`](https://huggingface.co/datasets/DefectDetectionMainOrg/defectlens-bench-artifacts/tree/main/thesis/final-delivery)
under `thesis/final-delivery/` (registered in `ledgers/ARTIFACTS.csv`).

### Direct authenticated download links

Sign in to Hugging Face as an authorized `DefectDetectionMainOrg` member before opening these stable links:

- **Final Thesis PDF (83 pages):** [DefectLens_Thesis_Revised.pdf](https://huggingface.co/datasets/DefectDetectionMainOrg/defectlens-bench-artifacts/resolve/main/thesis/final-delivery/DefectLens_Thesis_Revised.pdf)
- **Overleaf-ready LaTeX Source ZIP:** [DefectLens_Thesis_Source.zip](https://huggingface.co/datasets/DefectDetectionMainOrg/defectlens-bench-artifacts/resolve/main/thesis/final-delivery/DefectLens_Thesis_Source.zip)
- **Editable PowerPoint Presentation (39 slides, Black White Green):** [DefectLens_Black_White_Green.pptx](https://huggingface.co/datasets/DefectDetectionMainOrg/defectlens-bench-artifacts/resolve/main/thesis/final-delivery/DefectLens_Black_White_Green.pptx)
- **Presentation PDF (39 slides):** [DefectLens_Black_White_Green.pdf](https://huggingface.co/datasets/DefectDetectionMainOrg/defectlens-bench-artifacts/resolve/main/thesis/final-delivery/DefectLens_Black_White_Green.pdf)
- **SHA-256 Checksum Manifest:** [SHA256SUMS.txt](https://huggingface.co/datasets/DefectDetectionMainOrg/defectlens-bench-artifacts/resolve/main/thesis/final-delivery/SHA256SUMS.txt)

### Quick download and verification (Windows PowerShell)

```powershell
# 1. Retrieve the final branch
git fetch origin thesis/final-delivery
git checkout -b thesis/final-delivery origin/thesis/final-delivery

# 2. Authenticate with Hugging Face (member of DefectDetectionMainOrg)
python -m pip install -U huggingface_hub
hf auth login

# 3. Download ONLY the final deliverables (verifies SHA-256 automatically)
python tools/fetch_artifacts.py thesis/final-delivery/

# 4. Verify SHA-256 against SHA256SUMS.txt
Get-Content thesis\final-delivery\SHA256SUMS.txt | ForEach-Object {
    $h, $f = $_ -split '\s+', 2
    $a = (Get-FileHash -Algorithm SHA256 (Join-Path "thesis\final-delivery" $f.Trim())).Hash.ToLower()
    if ($a -eq $h.ToLower()) { "OK   $($f.Trim())" } else { "FAIL $($f.Trim())" }
}
```

- **Ready-made deliverables vs. rebuilding from source:** The commands above download the ready-made PDFs, Overleaf
  ZIP, and editable PowerPoint (`thesis\final-delivery\DefectLens_Black_White_Green.pptx`). To upload to Overleaf,
  submit `DefectLens_Thesis_Source.zip` directly (`pdfLaTeX`, main file `main.tex`). For local LaTeX compilation or
  rebuilding the presentation from source, see [`thesis/README.md`](thesis/README.md) and
  [`thesis/presentation/README.md`](thesis/presentation/README.md).
- **Publication note:** If `uploaded` is still blank for `thesis/final-delivery/` in `ledgers/ARTIFACTS.csv`, an
  authorized `WRITE`/`ADMIN` member of `DefectDetectionMainOrg` publishes the staged files in three additive commits
  with `python tools/publish_final_delivery_hf.py --staging-dir <staging-root>`.

## Layout
| Path | What is in it |
|---|---|
| `methods/<name>/` | one method, laid out as its original repository (so its own paths and tests work); `docs/history/` keeps that repository's own README, plans and logs |
| `enhancements/` | enhancement code, Kaggle notebook sources, tests, run outputs, design and results log |
| `benchmark/` | the shared evaluator's protocol data (test sets, few-shot draws), Kaggle runners, imported runs (`results/`), the generated tables (`RESULTS.md`, `summary.csv`, `STATUS.csv`, `PARITY.csv`, `BOOTSTRAP.csv`) |
| `thesis/` | final first-term LaTeX thesis source, verified tables/diagrams, supplementary 9-metric table, and 39-slide Black White Green presentation builder (`thesis/presentation/`) |
| `src/defectlens_bench/` | the evaluator itself (metrics, compact class files, scoring, protocol) |
| `docs/team/` | team-wide documents: the team benchmark sheet and the enhancements deck (both on Hugging Face), suggested-extension tables |
| `docs/templates/` | the README template every method follows |
| `ledgers/` | `SOURCES.csv` (every source: repos, Kaggle accounts, Drive, Hugging Face), `PROVENANCE.csv` (one row per file in git: source, commit, path, SHA-256), `ARTIFACTS.csv` (one row per big file on Hugging Face), `ADAPTATIONS.csv` (every change after import, with the reason), `REMOVED.csv` (every superseded file removed in the clean-up, with the reason and what replaces it), `NOTEBOOKS.csv` (all 117 notebooks, Kaggle, Colab and one local: account, link, what it ran, local copy), `DATASETS.csv` (the 18 test datasets: size, licence, which method evaluated each and how) |
| `tools/` | import, provenance check, big-file fetch, reorganise; the one-off import and clean-up scripts are kept as records |
| `tests/tools/` | tests of the tools |
| `AGENTS.md`, `CLAUDE.md` | working rules (truth rules, layout, big files, permissions) |
| `STATE.md`, `DECISIONS.md` | where the work stands; decisions with their reasons |

## Big files
Weights, arrays, archives, office files, PDFs, large images and executed notebooks (over 2 MB because of their outputs)
are in the private Hugging Face dataset `DefectDetectionMainOrg/defectlens-bench-artifacts` at the same path as in this repo;
git keeps a code-only copy of each such notebook (`*.stripped.ipynb`). Fetch them (needs read access and
`huggingface_hub`), checked by SHA-256 on arrival:

```bash
python3 tools/fetch_artifacts.py methods/mrad/results/3_improvements/checkpoints
```

`python3 tools/fetch_artifacts.py --all` fetches everything (about 11.0 GB, 3,014 files).

## How to run each part
Each method keeps its own pinned environment ([uv](https://docs.astral.sh/uv/)); run inside its folder:

| Part | Command | Expected |
|---|---|---|
| AnomalyVFM | `MACOSX_DEPLOYMENT_TARGET=13.0 uv run --locked --python-platform aarch64-apple-darwin pytest -q` (Linux: `uv run --locked pytest -q`) | 278 passed, 1 skipped (network) |
| AdaptCLIP | `uv run --locked pytest -q` | 269 passed |
| MRAD | `uv run --no-project --python 3.12 --with-requirements requirements_v2.txt python -B -m pytest tests_v2 -q -p no:cacheprovider` | 34 passed, 1 skipped |
| SubspaceAD | notebooks only (run on Kaggle) | – |
| enhancements | see `enhancements/README.md` §5 | 287 passed, 3 skipped (score files fetched) |
| tools, evaluator, benchmark (repo root) | `uv run --no-project --python 3.12 --with pytest --with numpy --with scipy --with scikit-learn --with ADEval==1.1.0 --with torch --with pandas --with huggingface_hub pytest tests -q` | 348 passed |
| provenance (repo root) | `python3 tools/check_provenance.py` | `provenance OK` |

Clone with the pinned upstream code: `git clone --recurse-submodules <this repo>` (or `git submodule update --init`).
GPU work runs on Kaggle and Colab; each method's README links its notebooks.

## Results
The comparison lives in generated files only (numbers are never copied here, so they cannot go stale):
[`benchmark/RESULTS.md`](benchmark/RESULTS.md) (zero-shot, few-shot and transductive tables per metric; ◆ marks a
row's best I-AUROC when its method beats every other method on the same test set beyond sampling noise), `benchmark/BOOTSTRAP.csv` (the paired
intervals behind ◆), `benchmark/PARITY.csv` (re-runs against each method's recorded numbers) and
`benchmark/summary.csv` (every variant and all 14 metrics). How they are made: [`benchmark/README.md`](benchmark/README.md).

## Rules in one paragraph
Numbers come only from results files here, and recorded numbers are never edited (a re-score adds columns). Imported
files stay byte-identical unless the change is logged in `ledgers/ADAPTATIONS.csv` (`tools/check_provenance.py`
enforces it). Big files go to Hugging Face, never to git. The repository and the Hugging Face store are private;
anything that costs money, publishes, or invites people is the owner's decision. Details: `AGENTS.md`.
