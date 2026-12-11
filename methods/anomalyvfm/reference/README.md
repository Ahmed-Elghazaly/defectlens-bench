# reference/ — read-only source material (2026-11-29)

| File | What it is | Provenance |
|---|---|---|
| `anomalyvfm-2026_note.md` | Full structured reading note of the paper: method, protocol, every table, gaps, release audit | DefectLens `research/literature/notes/anomalyvfm-2026.md` (read 2026-10-15/16). Its §§10–12 are DefectLens-specific: ignore |
| `paper_numbers.csv` | All 737 numbers printed in the paper (all methods, datasets, metrics) | Exported from DefectLens `research/ledgers/reported_results.csv` (checked against the paper's LaTeX) |
| `anomalyvfm_issues_2026-11-29.txt` | The official repo's 3 GitHub issues with bodies (comments: only #1 has them, by the author) | `gh api`, 2026-11-29 |
| `synthetic_zip_index.csv` | Every entry of the released synthetic `dataset.zip` (84,615): name, local-header offset, sizes, method, CRC-32 | Parsed from the zip's central directory, read over HTTP 2026-11-29 (raw bytes' SHA-256 in `ledgers/DATA.csv`) |
| `paper/` (git-ignored) | arXiv v2 PDF, its text and the LaTeX source | Local reading copies only, never committed |
| `spot-diff/prepare_data.py` | spot-diff's VisA re-organiser, byte-identical (SHA-256 `bb87854a…89e6f`, Apache-2.0 header inside); run unchanged by `anomalyvfm_repro.visa` | `amazon-science/spot-diff` @ `2a692ab575001cbde74d402d897a7286086c6199` `utils/prepare_data.py`, fetched 2026-11-29 |
| `spot-diff/1cls.csv` | VisA "1cls" split (10,821 rows; test 962 normal + 1,200 anomaly), byte-identical (SHA-256 `a48557e6…332995`, same as AdaptCLIP's Kaggle copy, K§3.3) | same commit, `split_csv/1cls.csv`, fetched 2026-11-29 |
