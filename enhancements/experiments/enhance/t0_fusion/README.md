# T0: zero-shot + few-shot fusion test (exploratory)

Purpose: the first free test of `research/synthesis/ENHANCE.md` (E1, section 5 T0; backlog TASK-54). Does adding the
evidence of AnomalyVFM (zero-shot) and SubspaceAD (one good photo) beat both on MPDD and VisA?

- `main.py`: the whole Kaggle script (one file, as Kaggle script kernels require). Its header says what it does.
  `MODE = "smoke"` runs one class per dataset and one seed (path check); `MODE = "full"` is the T0 run.
- `kernel-metadata.json`: private Kaggle kernel `nanonanite/defectlens-t0-fusion` on a T4, internet on.
- Tests: `tests/enhance/test_t0_fusion.py` (unit tests plus a CPU rehearsal with a tiny random backbone).

Inputs (all private, attached read-only; each file hash-checked by the script):
| Input | Source | What T0 uses |
|---|---|---|
| `nanonanite/anomalyvfm-repro-gpu8` (kernel output) | AnomalyVFM-Repro run P7-gpu8-v1, released RADIO checkpoint | `maps/released/{mpdd,visa}/<class>.npz`: image scores, 256x256 maps, masks |
| `nanonanite/adaptclip-repro-data` (kernel output) | AdaptCLIP-Repro data run D1 | VisA archive and spot-diff `1cls.csv` split |
| `nanonanite/adaptclip-repro-data2` (kernel output) | AdaptCLIP-Repro data run data2-v1 | MPDD archive |
| `nanonanite/anomalyvfm-repro-code` (dataset) | AnomalyVFM-Repro code bundle | shared evaluator `fullmetrics.py` (SHA-256 pinned) and spot-diff's VisA script |
| `facebook/dinov2-with-registers-giant` @ 8d0d49f | Hugging Face, downloaded in the run | SubspaceAD's backbone |

Run (from the repository root, with the owner's existing Kaggle login; the token is never printed):
```bash
uvx --python 3.12 --with six kaggle kernels push -p experiments/enhance/t0_fusion
```
```bash
uvx --python 3.12 --with six kaggle kernels status nanonanite/defectlens-t0-fusion
```
```bash
uvx --python 3.12 --with six kaggle kernels output nanonanite/defectlens-t0-fusion -p outputs/enhance/t0 --file-pattern "t0/(?!patch/).*"
```

Outputs (`/kaggle/working/t0/`): `STATUS.json`, `summary.json` (dataset means, correlations, prediction, kill-rule
verdict), `metrics_image.csv`, `metrics_pixel.csv`, `correlations.csv`, `image_scores.csv`, `references.csv`,
`patch/` (48x48 few-shot patch scores per draw, kept on Kaggle for T1).

Licences: AnomalyVFM's code and weights state no licence (private research evaluation only; nothing here contains or
redistributes them); DINOv2 Apache-2.0; SubspaceAD Apache-2.0 (recipe re-implemented, pinned commit ef56d5c); MPDD
CC BY-NC-SA 4.0; VisA CC BY 4.0.
