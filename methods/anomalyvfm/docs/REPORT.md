# REPORT — AnomalyVFM reproduction results

Purpose: the results of this reproduction, each number from a recorded run (ledgers/RUNS.csv → ledgers/RESULTS.csv)
next to its reference. Sections A and B are written by `uv run python -m anomalyvfm_repro.report` from
ledgers/RESULTS.csv: do not edit them by hand. Setting: official code at 4da96b4 with our patches (patches/; each
number-neutral or a named change, DECISIONS.md), Kaggle Tesla T4, torch 2.10.0+cu128, Python 3.10.22, test.py's
evaluation (fp16, mean kernel 5; K§2.1). Not the authors' hardware.

Labels: ours = measured (run id given; how each run was made is in ledgers/RUNS.csv); authors' results files =
reported by the authors' results files (third_party/AnomalyVFM/results/); paper = reported by the paper (arXiv
2601.20524v2). Values in percent; Δ = ours − reference.

## A. The authors' released checkpoints (Step A)

Rule fixed before the runs (experiments/registry.yaml, A1-released): "matches" if every dataset-mean metric is within 0.2 points of the authors' results files (results/<backbone>/industrial/<dataset>/result.csv). On the Phase 4 datasets the same rule checks our copy of the data (P4-data-check). Cells: our class mean (Δ).

| Backbone | Dataset | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 | Largest class gap | Rule | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RADIO | MVTec AD | 96.45 (+0.00) | 95.20 (-0.02) | 97.97 (+0.00) | 92.04 (+0.00) | 49.23 (+0.00) | 49.85 (+0.00) | 87.60 (+0.00) | zipper I-F1 -0.36 | matches | A1-gpu1-v2-radio |
| RADIO | VisA | 92.89 (+0.00) | 88.87 (+0.00) | 94.88 (-0.01) | 95.75 (+0.00) | 31.96 (+0.00) | 26.71 (+0.00) | 90.46 (+0.00) | pcb1 I-AUROC +0.05 | matches | A1-gpu1-v2-radio |
| RADIO | BTAD | 93.62 (-0.02) | 91.65 (+0.00) | 96.06 (+0.00) | 89.46 (+0.00) | 39.64 (+0.00) | 34.09 (+0.00) | 62.16 (+0.01) | 02 I-AUROC -0.06 | matches | P4-gpu4-v1-released |
| RADIO | MPDD | 85.73 (-0.02) | 87.12 (+0.02) | 90.26 (+0.02) | 96.83 (+0.00) | 37.49 (-0.02) | 35.69 (-0.01) | 90.21 (+0.00) | bracket_brown I-AP +0.16 | matches | P4-gpu4-v1-released |
| RADIO | KSDD | 96.54 (-0.01) | 76.40 (+0.00) | 83.74 (-0.03) | 98.41 (+0.00) | 4.79 (+0.00) | 1.81 (+0.00) | 92.93 (+0.00) | electrical commutators I-AP -0.03 | matches | P4-gpu4-v1-released |
| RADIO | DTD-Synthetic | 99.59 (+0.00) | 99.27 (+0.00) | 99.82 (+0.00) | 99.49 (+0.00) | 71.00 (-0.01) | 77.92 (+0.00) | 98.16 (+0.00) | Woven_001 P-F1 -0.02 | matches | P4-gpu4-v1-released |
| RADIO | HeadCT | 94.03 (+0.02) | 88.89 (+0.00) | 93.07 (+0.03) | – | – | – | – | head_ct I-AP +0.03 | matches | M-gpu5-v1-released |
| RADIO | BrainMRI | 93.38 (-0.02) | 91.08 (+0.00) | 94.37 (-0.02) | – | – | – | – | brain I-AP -0.02 | matches | M-gpu5-v1-released |
| RADIO | Br35H | 95.12 (+0.00) | 89.41 (-0.03) | 93.17 (+0.00) | – | – | – | – | brain I-F1 -0.03 | matches | M-gpu5-v1-released |
| RADIO | ISIC | – | – | – | 90.49 (+0.00) | 75.66 (+0.00) | 82.70 (+0.00) | 88.76 (+0.00) | skin P-F1 +0.00 | matches | M-gpu5-v1-released |
| RADIO | ClinicDB | – | – | – | 91.65 (+0.00) | 59.67 (+0.00) | 59.07 (+0.00) | 84.50 (+0.00) | polyp P-F1 +0.00 | matches | M-gpu6-v1-released |
| RADIO | ColonDB | – | – | – | 83.89 (+0.00) | 46.09 (+0.00) | 41.28 (+0.00) | 80.71 (+0.00) | polyp P-F1 +0.00 | matches | M-gpu5-v1-released |
| RADIO | Kvasir | – | – | – | 88.24 (+0.00) | 60.91 (+0.00) | 57.74 (+0.00) | 78.90 (+0.00) | polyp P-F1 +0.00 | matches | M-gpu6-v1-released |
| RADIO | Endo | – | – | – | 90.61 (+0.00) | 62.85 (+0.00) | 60.12 (+0.00) | 80.74 (+0.00) | polyp P-F1 +0.00 | matches | M-gpu5-v1-released |
| RADIO | TN3K | – | – | – | 88.15 (+0.00) | 53.59 (+0.00) | 53.83 (+0.00) | 80.05 (+0.00) | tn3k P-F1 +0.00 | matches | M-gpu5-v1-released |
| DINOv2 | MVTec AD | 87.36 (+0.00) | 91.67 (+0.02) | 93.67 (+0.00) | 91.58 (+0.00) | 47.31 (-0.01) | 47.55 (+0.00) | 84.52 (+0.00) | screw I-F1 +0.36 | matches | A1-gpu1-v2-dinov2 |
| DINOv2 | VisA | 89.29 (-0.01) | 85.44 (-0.06) | 91.73 (+0.00) | 94.47 (+0.00) | 31.41 (-0.01) | 26.42 (+0.00) | 84.48 (+0.00) | pcb3 I-F1 -0.63 | matches | A1-gpu1-v2-dinov2 |
| CLIP | MVTec AD | 88.93 (-0.01) | 90.93 (+0.00) | 95.24 (-0.01) | 91.12 (+0.00) | 44.01 (-0.01) | 42.47 (+0.00) | 84.60 (+0.00) | toothbrush I-AUROC -0.14 | matches | A1-gpu1-v2-clip |
| CLIP | VisA | 88.77 (+0.00) | 85.32 (+0.00) | 90.35 (-0.01) | 94.47 (+0.00) | 30.40 (-0.01) | 24.75 (+0.00) | 86.67 (+0.00) | macaroni1 P-F1 -0.07 | matches | A1-gpu1-v2-clip |
| SigLIP2 | MVTec AD | 95.83 (+0.00) | 94.93 (+0.04) | 97.68 (+0.00) | 93.15 (+0.00) | 50.53 (-0.01) | 51.23 (+0.00) | 86.43 (+0.00) | capsule I-F1 +0.41 | matches | A1-gpu1-v2-siglip2 |
| SigLIP2 | VisA | 89.84 (+0.01) | 86.18 (-0.01) | 92.94 (+0.01) | 94.36 (+0.00) | 28.69 (-0.01) | 23.37 (+0.00) | 84.00 (-0.01) | pcb3 I-F1 -0.31 | matches | A1-gpu1-v2-siglip2 |

Replaced rows:
- ClinicDB: run `M-gpu5-v1-released` is replaced by `M-gpu6-v1-released` (the whole set; the replaced rows used PraNet's test subset and stay in ledgers/RESULTS.csv; REPORT C.5).
- Kvasir: run `M-gpu5-v1-released` is replaced by `M-gpu6-v1-released` (the whole set; the replaced rows used PraNet's test subset and stay in ledgers/RESULTS.csv; REPORT C.5).

Checkpoints:
- RADIO, A1-gpu1-v2-radio: `drive:anomalyvfm_radio.pkl sha256 d4f735e2a92b8aca6e53b0559073092ed7d50b57baf97b2d0de63e70f17ecf9a (unchanged official test.py)`
- RADIO, P4-gpu4-v1-released: `drive:anomalyvfm_radio.pkl sha256 d4f735e2a92b8aca6e53b0559073092ed7d50b57baf97b2d0de63e70f17ecf9a; patched test.py, --image-size 768; fp16; defaults`
- RADIO, M-gpu5-v1-released: `drive:anomalyvfm_radio.pkl sha256 d4f735e2a92b8aca6e53b0559073092ed7d50b57baf97b2d0de63e70f17ecf9a; patched test.py, --image-size 768; fp16; defaults`
- RADIO, M-gpu6-v1-released: `drive:anomalyvfm_radio.pkl sha256 d4f735e2a92b8aca6e53b0559073092ed7d50b57baf97b2d0de63e70f17ecf9a; patched test.py, --image-size 768; fp16; defaults`
- DINOv2, A1-gpu1-v2-dinov2: `drive:anomalyvfm_dinov2.pkl sha256 1bb95013f8a77c3fe5f75f2a89808d86dcc0ae76a4953ab9a368a8f5a0980d34 reconciled (48 frozen duplicates dropped) -> sha256 4b178dba922abdd9fc3185f6a1baf99fdf507683184529897fb3404b8f701522`
- CLIP, A1-gpu1-v2-clip: `hf:MaticFuc/anomalyvfm_clip@557839cc model.safetensors sha256 fb275a935a95a8a9a4f7f570499ce3293227b8c26816cc883b47e66b9a8a3e75`
- SigLIP2, A1-gpu1-v2-siglip2: `hf:MaticFuc/anomalyvfm_siglip2@60e2eb33 model.safetensors sha256 c2bec4960057acde36ab40616c037c314654a052e0d4ee4ea1334a8a3317cce3`

## B. RADIO retrained by us (Step B)

No pass rule (experiments/registry.yaml, B3-eval: a measurement). One training run per config, seed 12, on Kaggle T4s (ledgers/RUNS.csv says how each run was made: split over two T4s by patch 0009 if the B1 gate passed, DECISIONS 2026-11-30). The band is for orientation only: one training run on other hardware is not expected to equal the authors' run. Gaps get hypotheses (section C), never retuning.

### B.1 Code config (the released code's defaults)

Settings: the README command, `--model radio --image-size 768 --train-steps 200 --seed 12`, with train.py's defaults (DoRA rank 64, 1 up layer, L1 on the clipped map, batch 32 = 4 × 8, AdamW lr 1e-4, weight decay 1e-2), on the exact 6,400 samples that command draws (sampler replay, K§2.2). References: the authors' results files and our run of the released checkpoint (A1).

Runs `B3-gpu2-v1-code` (MVTec AD, VisA), `P4-gpu4-v1-code` (BTAD, MPDD, KSDD, DTD-Synthetic), `M-gpu5-v1-code` (HeadCT, BrainMRI, Br35H, ISIC, ColonDB, Endo, TN3K), `M-gpu6-v1-code` (ClinicDB, Kvasir); model `ours B2-gpu2-v1-code model.pkl sha256 dc00b1b946f0e1275349db204e32cdba6a6e0e5d99cc8f5fb76c7009d1c25180 (Kaggle nanonanite/anomalyvfm-repro-gpu2 v1 output B2/code); test.py defaults (DoRA 64, 1 up layer), 768, fp16, kernel 5`.

Dataset means, MVTec AD (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | 96.46 | 95.21 | 97.97 | 92.01 | 49.15 | 49.74 | 87.53 |
| authors' results files (reported) | 96.45 (+0.01) | 95.22 (-0.02) | 97.97 (-0.01) | 92.04 (-0.03) | 49.23 (-0.08) | 49.85 (-0.11) | 87.59 (-0.06) |
| released checkpoint, our run A1-gpu1-v2-radio (measured) | 96.45 (+0.01) | 95.20 (+0.01) | 97.97 (-0.01) | 92.04 (-0.03) | 49.23 (-0.08) | 49.85 (-0.11) | 87.60 (-0.07) |

Per class, MVTec AD, against the authors' results files (ours / theirs (Δ), one decimal; * as above):

| Class | I-AUROC | I-F1 | P-AUROC | P-F1 |
| --- | --- | --- | --- | --- |
| bottle | 98.3 / 98.4 (-0.1) | 97.6 / 97.6 (+0.0) | 94.8 / 94.9 (-0.1) | 69.7 / 69.9 (-0.2) |
| cable | 92.0 / 92.0 (+0.0) | 88.0 / 88.3 (-0.2) | 87.6 / 87.6 (+0.0) | 18.8 / 18.8 (+0.0) |
| capsule | 96.4 / 96.5 (-0.1) | 95.2 / 95.2 (+0.0) | 97.9 / 97.9 (+0.0) | 42.2 / 42.0 (+0.2) |
| carpet | 99.8 / 99.8 (+0.0) | 98.9 / 98.9 (+0.0) | 99.7 / 99.7 (+0.0) | 75.6 / 75.7 (-0.1) |
| grid | 99.9 / 99.9 (+0.0) | 99.1 / 99.1 (+0.0) | 98.9 / 98.9 (+0.0) | 43.5 / 43.6 (-0.1) |
| hazelnut | 99.2 / 99.2 (+0.1) | 97.1 / 97.1 (+0.0) | 96.7 / 96.7 (+0.0) | 55.9 / 55.9 (+0.0) |
| leather | 100.0 / 100.0 (+0.0) | 99.5 / 99.5 (+0.0) | 99.6 / 99.6 (+0.0) | 57.6 / 57.8 (-0.2) |
| metal_nut | 98.1 / 98.1 (+0.0) | 97.3 / 97.3 (+0.0) | 66.1 / 66.2 (-0.1) | 28.7 / 28.8 (-0.1) |
| pill | 95.5 / 95.4 (+0.1) | 95.6 / 95.6 (+0.0) | 87.5 / 87.6 (+0.0) | 38.5 / 38.6 (-0.1) |
| screw | 98.0 / 98.0 (+0.0) | 95.9 / 95.9 (+0.0) | 99.4 / 99.4 (+0.0) | 48.4 / 48.5 (-0.2) |
| tile | 99.5 / 99.4 (+0.1) | 98.8 / 98.8 (+0.0) | 96.2 / 96.2 (+0.0) | 74.6 / 74.5 (+0.1) |
| toothbrush | 91.9 / 91.9 (+0.0) | 93.1 / 93.1 (+0.0) | 92.7 / 92.7 (+0.0) | 36.3 / 36.3 (+0.0) |
| transistor | 79.3 / 79.1 (+0.2) | 74.3 / 74.3 (+0.0) | 68.8 / 68.8 (+0.0) | 15.4 / 15.4 (+0.0) |
| wood | 100.0 / 100.0 (+0.0) | 100.0 / 100.0 (+0.0) | 96.1 / 96.2 (+0.0) | 70.4 / 70.4 (+0.0) |
| zipper | 98.9 / 98.9 (+0.0) | 97.5 / 97.5 (+0.0) | 98.3 / 98.3 (+0.0) | 61.8 / 62.3 (-0.5) |

Dataset means, VisA (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | 92.86 | 88.84 | 94.86 | 95.74 | 31.88 | 26.65 | 90.40 |
| authors' results files (reported) | 92.89 (-0.04) | 88.87 (-0.04) | 94.89 (-0.03) | 95.75 (-0.02) | 31.97 (-0.09) | 26.71 (-0.06) | 90.45 (-0.05) |
| released checkpoint, our run A1-gpu1-v2-radio (measured) | 92.89 (-0.04) | 88.87 (-0.04) | 94.88 (-0.02) | 95.75 (-0.02) | 31.96 (-0.08) | 26.71 (-0.06) | 90.46 (-0.05) |

Per class, VisA, against the authors' results files (ours / theirs (Δ), one decimal; * as above):

| Class | I-AUROC | I-F1 | P-AUROC | P-F1 |
| --- | --- | --- | --- | --- |
| candle | 98.6 / 98.5 (+0.0) | 94.0 / 94.0 (+0.0) | 99.3 / 99.3 (+0.0) | 43.4 / 43.4 (+0.0) |
| capsules | 96.4 / 96.7 (-0.2) | 92.5 / 92.5 (+0.0) | 97.8 / 97.8 (+0.0) | 46.9 / 47.1 (-0.1) |
| cashew | 91.3 / 91.3 (+0.0) | 88.0 / 88.0 (+0.0) | 89.5 / 89.5 (+0.0) | 15.1 / 15.0 (+0.0) |
| chewinggum | 98.8 / 98.8 (+0.0) | 98.0 / 98.0 (+0.0) | 99.3 / 99.3 (+0.0) | 78.6 / 78.7 (-0.1) |
| fryum | 94.5 / 94.6 (-0.1) | 93.4 / 93.4 (+0.0) | 92.3 / 92.4 (+0.0) | 32.2 / 32.3 (-0.1) |
| macaroni1 | 95.8 / 95.9 (+0.0) | 89.1 / 89.1 (+0.0) | 99.4 / 99.4 (+0.0) | 28.5 / 28.4 (+0.1) |
| macaroni2 | 85.8 / 85.9 (+0.0) | 78.5 / 78.5 (+0.0) | 97.8 / 97.9 (+0.0) | 10.8 / 11.2 (-0.4) |
| pcb1 | 85.5 / 85.6 (+0.0) | 81.2 / 81.2 (+0.0) | 92.2 / 92.2 (+0.0) | 13.4 / 13.6 (-0.2) |
| pcb2 | 83.4 / 83.4 (+0.0) | 76.4 / 76.4 (+0.0) | 97.4 / 97.5 (+0.0) | 33.7 / 33.7 (+0.0) |
| pcb3 | 87.2 / 87.2 (+0.0) | 81.6 / 82.0 (-0.5) | 92.0 / 92.0 (-0.1) | 11.6 / 11.7 (-0.1) |
| pcb4 | 98.0 / 98.0 (+0.0) | 95.5 / 95.5 (+0.0) | 98.0 / 98.0 (+0.0) | 49.9 / 50.0 (-0.1) |
| pipe_fryum | 98.9 / 98.9 (+0.0) | 98.0 / 98.0 (+0.0) | 93.8 / 93.8 (+0.0) | 18.6 / 18.7 (-0.1) |

Dataset means, BTAD (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | 93.61 | 91.51 | 95.97 | 89.37 | 39.43 | 33.92 | 61.94 |
| authors' results files (reported) | 93.64 (-0.04) | 91.65 (-0.14) | 96.05 (-0.09) | 89.46 (-0.09) | 39.65 (-0.22) | 34.09 (-0.17) | 62.15 (-0.21) |
| released checkpoint, our run P4-gpu4-v1-released (measured) | 93.62 (-0.02) | 91.65 (-0.14) | 96.06 (-0.09) | 89.46 (-0.09) | 39.64 (-0.22) | 34.09 (-0.17) | 62.16 (-0.22) |

Per class, BTAD, against the authors' results files (ours / theirs (Δ), one decimal; * as above):

| Class | I-AUROC | I-F1 | P-AUROC | P-F1 |
| --- | --- | --- | --- | --- |
| 01 | 97.2 / 97.2 (+0.0) | 95.9 / 95.9 (+0.0) | 78.4 / 78.6 (-0.2) | 28.5 / 29.1 (-0.5) |
| 02 | 85.1 / 85.1 (-0.1) | 94.1 / 94.1 (+0.0) | 92.5 / 92.6 (-0.1) | 59.9 / 60.0 (-0.1) |
| 03 | 98.6 / 98.6 (-0.1) | 84.5 / 84.9 (-0.4) | 97.2 / 97.2 (+0.0) | 29.9 / 29.9 (+0.0) |

Dataset means, MPDD (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | 85.79 | 87.73 | 90.30 | 96.80 | 37.37 | 35.60 | 90.11 |
| authors' results files (reported) | 85.75 (+0.04) | 87.10 (+0.63) | 90.24 (+0.06) | 96.83 (-0.03) | 37.51 (-0.14) | 35.70 (-0.10) | 90.21 (-0.10) |
| released checkpoint, our run P4-gpu4-v1-released (measured) | 85.73 (+0.07) | 87.12 (+0.61) | 90.26 (+0.04) | 96.83 (-0.03) | 37.49 (-0.12) | 35.69 (-0.09) | 90.21 (-0.10) |

Per class, MPDD, against the authors' results files (ours / theirs (Δ), one decimal; * as above):

| Class | I-AUROC | I-F1 | P-AUROC | P-F1 |
| --- | --- | --- | --- | --- |
| bracket_black | 87.7 / 87.9 (-0.2) | 88.0 / 88.0 (+0.0) | 98.1 / 98.1 (+0.0) | 15.2 / 15.2 (-0.1) |
| bracket_brown | 49.6 / 49.4 (+0.2) | 79.7 / 79.7 (+0.0) | 95.7 / 95.8 (+0.0) | 15.4 / 15.4 (+0.0) |
| bracket_white | 87.8 / 88.0 (-0.2) | 79.4 / 79.4 (+0.0) | 97.9 / 98.0 (+0.0) | 23.6 / 24.0 (-0.4) |
| connector | 96.9 / 96.7 (+0.2) | 88.0 / 84.8 (+3.2)* | 98.4 / 98.4 (+0.0) | 43.7 / 43.7 (+0.0) |
| metal_plate | 92.7 / 92.5 (+0.2) | 91.3 / 90.6 (+0.7) | 91.0 / 91.1 (-0.1) | 54.5 / 54.7 (-0.2) |
| tubes | 100.0 / 100.0 (+0.0) | 100.0 / 100.0 (+0.0) | 99.6 / 99.6 (+0.0) | 71.9 / 72.0 (+0.0) |

Dataset means, KSDD (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | 96.55 | 76.40 | 83.78 | 98.39 | 4.74 | 1.79 | 92.84 |
| authors' results files (reported) | 96.55 (+0.01) | 76.40 (+0.00) | 83.77 (+0.01) | 98.41 (-0.02) | 4.79 (-0.05) | 1.81 (-0.03) | 92.93 (-0.08) |
| released checkpoint, our run P4-gpu4-v1-released (measured) | 96.54 (+0.01) | 76.40 (+0.00) | 83.74 (+0.04) | 98.41 (-0.02) | 4.79 (-0.05) | 1.81 (-0.03) | 92.93 (-0.08) |

Dataset means, DTD-Synthetic (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | 99.59 | 99.27 | 99.82 | 99.49 | 70.99 | 77.93 | 98.16 |
| authors' results files (reported) | 99.59 (+0.00) | 99.27 (+0.00) | 99.82 (+0.00) | 99.49 (+0.00) | 71.01 (-0.02) | 77.93 (+0.00) | 98.16 (-0.01) |
| released checkpoint, our run P4-gpu4-v1-released (measured) | 99.59 (+0.00) | 99.27 (+0.00) | 99.82 (+0.00) | 99.49 (+0.00) | 71.00 (-0.01) | 77.92 (+0.00) | 98.16 (-0.01) |

Per class, DTD-Synthetic, against the authors' results files (ours / theirs (Δ), one decimal; * as above):

| Class | I-AUROC | I-F1 | P-AUROC | P-F1 |
| --- | --- | --- | --- | --- |
| Blotchy_099 | 99.8 / 99.8 (+0.0) | 99.4 / 99.4 (+0.0) | 99.6 / 99.6 (+0.0) | 69.6 / 69.5 (+0.1) |
| Fibrous_183 | 100.0 / 100.0 (+0.0) | 100.0 / 100.0 (+0.0) | 99.7 / 99.7 (+0.0) | 75.5 / 75.5 (+0.0) |
| Marbled_078 | 100.0 / 100.0 (+0.0) | 100.0 / 100.0 (+0.0) | 99.7 / 99.7 (+0.0) | 74.5 / 74.5 (+0.0) |
| Matted_069 | 99.2 / 99.2 (+0.0) | 98.1 / 98.1 (+0.0) | 99.7 / 99.7 (+0.0) | 67.5 / 67.4 (+0.1) |
| Mesh_114 | 97.6 / 97.5 (+0.0) | 95.0 / 95.0 (+0.0) | 99.1 / 99.1 (+0.0) | 65.7 / 65.8 (-0.2) |
| Perforated_037 | 100.0 / 100.0 (+0.0) | 100.0 / 100.0 (+0.0) | 99.7 / 99.7 (+0.0) | 71.8 / 71.9 (-0.1) |
| Stratified_154 | 100.0 / 100.0 (+0.0) | 100.0 / 100.0 (+0.0) | 99.7 / 99.7 (+0.0) | 74.8 / 74.8 (-0.1) |
| Woven_001 | 100.0 / 100.0 (+0.0) | 100.0 / 100.0 (+0.0) | 99.9 / 99.9 (+0.0) | 73.6 / 73.7 (-0.1) |
| Woven_068 | 100.0 / 100.0 (+0.0) | 100.0 / 100.0 (+0.0) | 99.6 / 99.6 (+0.0) | 67.0 / 66.8 (+0.2) |
| Woven_104 | 100.0 / 100.0 (+0.0) | 100.0 / 100.0 (+0.0) | 99.6 / 99.6 (+0.0) | 69.2 / 69.4 (-0.1) |
| Woven_125 | 100.0 / 100.0 (+0.0) | 100.0 / 100.0 (+0.0) | 99.7 / 99.7 (+0.0) | 75.4 / 75.4 (+0.0) |
| Woven_127 | 98.6 / 98.6 (+0.0) | 98.7 / 98.7 (+0.0) | 97.9 / 97.9 (+0.0) | 67.4 / 67.5 (-0.1) |

Dataset means, HeadCT (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | 94.05 | 88.89 | 93.11 | – | – | – | – |
| authors' results files (reported) | 94.01 (+0.04) | 88.89 (+0.00) | 93.05 (+0.07) | – | – | – | – |
| released checkpoint, our run M-gpu5-v1-released (measured) | 94.03 (+0.02) | 88.89 (+0.00) | 93.07 (+0.04) | – | – | – | – |

Dataset means, BrainMRI (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | 93.43 | 91.08 | 94.40 | – | – | – | – |
| authors' results files (reported) | 93.39 (+0.04) | 91.08 (+0.00) | 94.39 (+0.01) | – | – | – | – |
| released checkpoint, our run M-gpu5-v1-released (measured) | 93.38 (+0.05) | 91.08 (+0.00) | 94.37 (+0.03) | – | – | – | – |

Dataset means, Br35H (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | 95.15 | 89.58 | 93.17 | – | – | – | – |
| authors' results files (reported) | 95.12 (+0.02) | 89.44 (+0.14) | 93.17 (+0.00) | – | – | – | – |
| released checkpoint, our run M-gpu5-v1-released (measured) | 95.12 (+0.02) | 89.41 (+0.17) | 93.17 (+0.01) | – | – | – | – |

Dataset means, ISIC (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | – | – | – | 90.48 | 75.62 | 82.68 | 88.73 |
| authors' results files (reported) | – | – | – | 90.49 (-0.02) | 75.66 (-0.04) | 82.70 (-0.02) | 88.76 (-0.03) |
| released checkpoint, our run M-gpu5-v1-released (measured) | – | – | – | 90.49 (-0.02) | 75.66 (-0.04) | 82.70 (-0.02) | 88.76 (-0.03) |

Dataset means, ClinicDB (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | – | – | – | 91.68 | 59.83 | 59.28 | 84.57 |
| authors' results files (reported) | – | – | – | 91.65 (+0.03) | 59.67 (+0.15) | 59.07 (+0.21) | 84.50 (+0.07) |
| released checkpoint, our run M-gpu6-v1-released (measured) | – | – | – | 91.65 (+0.03) | 59.67 (+0.16) | 59.07 (+0.22) | 84.50 (+0.07) |

Dataset means, ColonDB (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | – | – | – | 83.92 | 46.23 | 41.50 | 80.79 |
| authors' results files (reported) | – | – | – | 83.89 (+0.03) | 46.09 (+0.14) | 41.28 (+0.22) | 80.71 (+0.08) |
| released checkpoint, our run M-gpu5-v1-released (measured) | – | – | – | 83.89 (+0.03) | 46.09 (+0.14) | 41.28 (+0.22) | 80.71 (+0.08) |

Dataset means, Kvasir (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | – | – | – | 88.24 | 60.89 | 57.80 | 78.91 |
| authors' results files (reported) | – | – | – | 88.23 (+0.00) | 60.91 (-0.02) | 57.74 (+0.06) | 78.90 (+0.00) |
| released checkpoint, our run M-gpu6-v1-released (measured) | – | – | – | 88.24 (+0.00) | 60.91 (-0.02) | 57.74 (+0.06) | 78.90 (+0.00) |

Dataset means, Endo (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | – | – | – | 90.60 | 62.85 | 60.15 | 80.74 |
| authors' results files (reported) | – | – | – | 90.61 (-0.01) | 62.86 (-0.01) | 60.12 (+0.03) | 80.74 (+0.01) |
| released checkpoint, our run M-gpu5-v1-released (measured) | – | – | – | 90.61 (-0.01) | 62.85 (-0.01) | 60.12 (+0.03) | 80.74 (+0.01) |

Dataset means, TN3K (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | – | – | – | 88.11 | 53.55 | 53.78 | 80.00 |
| authors' results files (reported) | – | – | – | 88.15 (-0.03) | 53.59 (-0.04) | 53.83 (-0.05) | 80.05 (-0.05) |
| released checkpoint, our run M-gpu5-v1-released (measured) | – | – | – | 88.15 (-0.03) | 53.59 (-0.04) | 53.83 (-0.05) | 80.05 (-0.05) |

Replaced rows:
- ClinicDB: run `M-gpu5-v1-code` is replaced by `M-gpu6-v1-code` (the whole set; the replaced rows used PraNet's test subset and stay in ledgers/RESULTS.csv; REPORT C.5).
- Kvasir: run `M-gpu5-v1-code` is replaced by `M-gpu6-v1-code` (the whole set; the replaced rows used PraNet's test subset and stay in ledgers/RESULTS.csv; REPORT C.5).

### B.2 Paper config (the paper's stated settings)

Settings: as the code config except LoRA rank 64, 2 up layers, L1 without the clip and 500 steps (K§1.2), on the exact 16,000 samples this config draws. The data are the released ones: the paper's 10,000 training images are not among the released files (K§1.2). Evaluated with the model flags it was trained with (GPU session 3; session 2's attempt used test.py's defaults and could not load it); with 2 up layers test.py scores the masks at 192 × 192 instead of 96 × 96 (test.py:414, as train.py:187). References: the paper's Table 2 and the authors' results files.

Runs `B3-gpu3-v1-paper` (MVTec AD, VisA), `P4-gpu4-v1-paper` (BTAD, MPDD, KSDD, DTD-Synthetic), `M-gpu5-v1-paper` (HeadCT, BrainMRI, Br35H, ISIC, ColonDB, Endo, TN3K), `M-gpu6-v1-paper` (ClinicDB, Kvasir); model `ours B2-gpu2-v1-paper model.pkl sha256 dab730a4396cad603d3cde744c1fccf36bb3befe793a17a4b116f44cf01e9151 (Kaggle nanonanite/anomalyvfm-repro-gpu2 v1 output B2/paper); test.py --peft-type lora --num-up-layers 2, 768, fp16, kernel 5`.

Dataset means, MVTec AD (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | 93.82 | 94.13 | 97.24 | 87.67 | 33.62 | 23.65 | 82.82 |
| paper, Table 2 (reported) | 94.9 (-1.08)* | 94.1 (+0.03) | – | 92.7 (-5.03)* | 45.2 (-11.58)* | – | – |
| authors' results files (reported) | 96.45 (-2.63)* | 95.22 (-1.09)* | 97.97 (-0.74) | 92.04 (-4.37)* | 49.23 (-15.61)* | 49.85 (-26.20)* | 87.59 (-4.77)* |

Per class, MVTec AD, against the authors' results files (ours / theirs (Δ), one decimal; * as above):

| Class | I-AUROC | I-F1 | P-AUROC | P-F1 |
| --- | --- | --- | --- | --- |
| bottle | 95.1 / 98.4 (-3.3)* | 94.2 / 97.6 (-3.4)* | 92.7 / 94.9 (-2.2)* | 66.4 / 69.9 (-3.6)* |
| cable | 86.1 / 92.0 (-5.9)* | 83.7 / 88.3 (-4.5)* | 80.1 / 87.6 (-7.4)* | 17.0 / 18.8 (-1.8)* |
| capsule | 96.4 / 96.5 (+0.0) | 96.4 / 95.2 (+1.1)* | 92.0 / 97.9 (-5.9)* | 13.1 / 42.0 (-28.9)* |
| carpet | 98.4 / 99.8 (-1.5)* | 98.3 / 98.9 (-0.5) | 98.5 / 99.7 (-1.1)* | 53.0 / 75.7 (-22.6)* |
| grid | 99.9 / 99.9 (+0.0) | 99.1 / 99.1 (+0.0) | 98.3 / 98.9 (-0.7) | 29.0 / 43.6 (-14.6)* |
| hazelnut | 98.9 / 99.2 (-0.3) | 97.1 / 97.1 (+0.0) | 90.4 / 96.7 (-6.3)* | 25.4 / 55.9 (-30.5)* |
| leather | 100.0 / 100.0 (+0.0) | 99.5 / 99.5 (+0.0) | 97.8 / 99.6 (-1.8)* | 23.8 / 57.8 (-34.0)* |
| metal_nut | 81.7 / 98.1 (-16.4)* | 89.4 / 97.3 (-7.9)* | 59.2 / 66.2 (-7.1)* | 29.8 / 28.8 (+1.0)* |
| pill | 93.7 / 95.4 (-1.7)* | 96.1 / 95.6 (+0.5) | 77.2 / 87.6 (-10.3)* | 28.4 / 38.6 (-10.1)* |
| screw | 96.7 / 98.0 (-1.3)* | 95.5 / 95.9 (-0.4) | 96.5 / 99.4 (-2.9)* | 10.5 / 48.5 (-38.0)* |
| tile | 98.3 / 99.4 (-1.1)* | 97.6 / 98.8 (-1.2)* | 92.6 / 96.2 (-3.6)* | 64.3 / 74.5 (-10.2)* |
| toothbrush | 89.4 / 91.9 (-2.5)* | 93.1 / 93.1 (+0.0) | 87.7 / 92.7 (-5.0)* | 14.4 / 36.3 (-22.0)* |
| transistor | 77.0 / 79.1 (-2.1)* | 76.7 / 74.3 (+2.4)* | 61.9 / 68.8 (-6.8)* | 18.9 / 15.4 (+3.5)* |
| wood | 98.6 / 100.0 (-1.4)* | 98.4 / 100.0 (-1.6)* | 91.4 / 96.2 (-4.7)* | 49.0 / 70.4 (-21.3)* |
| zipper | 96.9 / 98.9 (-2.0)* | 96.7 / 97.5 (-0.8) | 98.8 / 98.3 (+0.5) | 61.3 / 62.3 (-0.9) |

Dataset means, VisA (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | 93.16 | 89.73 | 94.55 | 92.35 | 14.88 | 8.17 | 84.43 |
| paper, Table 2 (reported) | 93.6 (-0.44) | 90.1 (-0.37) | – | 96.2 (-3.85)* | 31.2 (-16.32)* | – | – |
| authors' results files (reported) | 92.89 (+0.26) | 88.87 (+0.85) | 94.89 (-0.34) | 95.75 (-3.40)* | 31.97 (-17.08)* | 26.71 (-18.54)* | 90.45 (-6.02)* |

Per class, VisA, against the authors' results files (ours / theirs (Δ), one decimal; * as above):

| Class | I-AUROC | I-F1 | P-AUROC | P-F1 |
| --- | --- | --- | --- | --- |
| candle | 97.6 / 98.5 (-0.9) | 94.2 / 94.0 (+0.2) | 97.1 / 99.3 (-2.2)* | 5.6 / 43.4 (-37.8)* |
| capsules | 98.2 / 96.7 (+1.5)* | 94.8 / 92.5 (+2.4)* | 98.8 / 97.8 (+0.9) | 43.3 / 47.1 (-3.8)* |
| cashew | 90.5 / 91.3 (-0.8) | 88.2 / 88.0 (+0.2) | 80.4 / 89.5 (-9.1)* | 9.1 / 15.0 (-6.0)* |
| chewinggum | 98.8 / 98.8 (+0.0) | 98.0 / 98.0 (+0.0) | 99.1 / 99.3 (-0.2) | 40.3 / 78.7 (-38.4)* |
| fryum | 96.6 / 94.6 (+2.1)* | 93.5 / 93.4 (+0.1) | 91.5 / 92.4 (-0.9) | 27.6 / 32.3 (-4.7)* |
| macaroni1 | 97.8 / 95.9 (+1.9)* | 92.8 / 89.1 (+3.7)* | 96.5 / 99.4 (-2.9)* | 1.1 / 28.4 (-27.3)* |
| macaroni2 | 85.2 / 85.9 (-0.7) | 79.0 / 78.5 (+0.6) | 95.5 / 97.9 (-2.3)* | 1.1 / 11.2 (-10.0)* |
| pcb1 | 92.1 / 85.6 (+6.6)* | 86.6 / 81.2 (+5.4)* | 88.5 / 92.2 (-3.7)* | 5.4 / 13.6 (-8.2)* |
| pcb2 | 74.8 / 83.4 (-8.6)* | 71.9 / 76.4 (-4.6)* | 92.4 / 97.5 (-5.0)* | 7.5 / 33.7 (-26.2)* |
| pcb3 | 88.2 / 87.2 (+1.0) | 83.3 / 82.0 (+1.3)* | 91.4 / 92.0 (-0.6) | 15.8 / 11.7 (+4.1)* |
| pcb4 | 99.1 / 98.0 (+1.0)* | 96.0 / 95.5 (+0.5) | 90.8 / 98.0 (-7.2)* | 10.9 / 50.0 (-39.1)* |
| pipe_fryum | 99.1 / 98.9 (+0.2) | 98.5 / 98.0 (+0.5) | 86.2 / 93.8 (-7.5)* | 10.9 / 18.7 (-7.7)* |

Dataset means, BTAD (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | 92.98 | 92.28 | 97.12 | 88.95 | 36.73 | 27.88 | 71.83 |
| paper, Table 2 (reported) | 96.0 (-3.02)* | 91.0 (+1.28)* | – | 92.3 (-3.35)* | 49.7 (-12.97)* | – | – |
| authors' results files (reported) | 93.64 (-0.66) | 91.65 (+0.63) | 96.05 (+1.07)* | 89.46 (-0.51) | 39.65 (-2.91)* | 34.09 (-6.21)* | 62.15 (+9.68)* |

Per class, BTAD, against the authors' results files (ours / theirs (Δ), one decimal; * as above):

| Class | I-AUROC | I-F1 | P-AUROC | P-F1 |
| --- | --- | --- | --- | --- |
| 01 | 94.6 / 97.2 (-2.6)* | 94.7 / 95.9 (-1.2)* | 88.0 / 78.6 (+9.4)* | 56.5 / 29.1 (+27.5)* |
| 02 | 85.0 / 85.1 (-0.1) | 93.5 / 94.1 (-0.6) | 85.4 / 92.6 (-7.2)* | 48.9 / 60.0 (-11.1)* |
| 03 | 99.4 / 98.6 (+0.7) | 88.6 / 84.9 (+3.7)* | 93.5 / 97.2 (-3.7)* | 4.7 / 29.9 (-25.1)* |

Dataset means, MPDD (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | 84.07 | 87.77 | 86.02 | 94.09 | 19.12 | 10.57 | 83.75 |
| paper, Table 2 (reported) | 85.5 (-1.43)* | 87.8 (-0.03) | – | 97.0 (-2.91)* | 38.1 (-18.98)* | – | – |
| authors' results files (reported) | 85.75 (-1.68)* | 87.10 (+0.67) | 90.24 (-4.22)* | 96.83 (-2.74)* | 37.51 (-18.39)* | 35.70 (-25.12)* | 90.21 (-6.46)* |

Per class, MPDD, against the authors' results files (ours / theirs (Δ), one decimal; * as above):

| Class | I-AUROC | I-F1 | P-AUROC | P-F1 |
| --- | --- | --- | --- | --- |
| bracket_black | 88.0 / 87.9 (+0.0) | 85.1 / 88.0 (-2.9)* | 95.6 / 98.1 (-2.5)* | 5.2 / 15.2 (-10.0)* |
| bracket_brown | 39.0 / 49.4 (-10.4)* | 80.3 / 79.7 (+0.6) | 96.5 / 95.8 (+0.8) | 16.5 / 15.4 (+1.2)* |
| bracket_white | 93.4 / 88.0 (+5.4)* | 87.5 / 79.4 (+8.1)* | 98.0 / 98.0 (+0.1) | 3.4 / 24.0 (-20.7)* |
| connector | 89.6 / 96.7 (-7.0)* | 80.0 / 84.8 (-4.8)* | 96.1 / 98.4 (-2.3)* | 22.8 / 43.7 (-21.0)* |
| metal_plate | 94.4 / 92.5 (+1.9)* | 93.7 / 90.6 (+3.1)* | 83.5 / 91.1 (-7.7)* | 52.2 / 54.7 (-2.5)* |
| tubes | 100.0 / 100.0 (+0.0) | 100.0 / 100.0 (+0.0) | 94.9 / 99.6 (-4.8)* | 14.6 / 72.0 (-57.3)* |

Dataset means, KSDD (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | 86.39 | 53.61 | 48.80 | 90.60 | 2.79 | 0.87 | 61.62 |
| paper, Table 2 (reported) | 92.5 (-6.11)* | 69.7 (-16.09)* | – | 99.0 (-8.40)* | 10.1 (-7.31)* | – | – |
| authors' results files (reported) | 96.55 (-10.16)* | 76.40 (-22.80)* | 83.77 (-34.97)* | 98.41 (-7.81)* | 4.79 (-1.99)* | 1.81 (-0.95) | 92.93 (-31.31)* |

Dataset means, DTD-Synthetic (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | 98.82 | 98.58 | 99.65 | 97.63 | 38.15 | 27.49 | 93.16 |
| paper, Table 2 (reported) | 99.4 (-0.58) | 99.0 (-0.42) | – | 99.4 (-1.77)* | 66.5 (-28.35)* | – | – |
| authors' results files (reported) | 99.59 (-0.77) | 99.27 (-0.69) | 99.82 (-0.18) | 99.49 (-1.86)* | 71.01 (-32.86)* | 77.93 (-50.43)* | 98.16 (-5.00)* |

Per class, DTD-Synthetic, against the authors' results files (ours / theirs (Δ), one decimal; * as above):

| Class | I-AUROC | I-F1 | P-AUROC | P-F1 |
| --- | --- | --- | --- | --- |
| Blotchy_099 | 97.7 / 99.8 (-2.1)* | 96.9 / 99.4 (-2.4)* | 97.2 / 99.6 (-2.4)* | 36.0 / 69.5 (-33.5)* |
| Fibrous_183 | 100.0 / 100.0 (+0.0) | 100.0 / 100.0 (+0.0) | 97.6 / 99.7 (-2.2)* | 35.4 / 75.5 (-40.1)* |
| Marbled_078 | 98.0 / 100.0 (-2.0)* | 97.0 / 100.0 (-3.0)* | 96.6 / 99.7 (-3.1)* | 27.7 / 74.5 (-46.8)* |
| Matted_069 | 92.5 / 99.2 (-6.6)* | 94.0 / 98.1 (-4.1)* | 96.9 / 99.7 (-2.8)* | 24.0 / 67.4 (-43.3)* |
| Mesh_114 | 99.3 / 97.5 (+1.8)* | 97.5 / 95.0 (+2.5)* | 99.0 / 99.1 (-0.1) | 46.7 / 65.8 (-19.1)* |
| Perforated_037 | 100.0 / 100.0 (+0.0) | 100.0 / 100.0 (+0.0) | 99.0 / 99.7 (-0.7) | 49.1 / 71.9 (-22.8)* |
| Stratified_154 | 100.0 / 100.0 (+0.0) | 100.0 / 100.0 (+0.0) | 98.5 / 99.7 (-1.2)* | 42.2 / 74.8 (-32.6)* |
| Woven_001 | 100.0 / 100.0 (+0.0) | 100.0 / 100.0 (+0.0) | 99.4 / 99.9 (-0.4) | 47.6 / 73.7 (-26.0)* |
| Woven_068 | 100.0 / 100.0 (+0.0) | 100.0 / 100.0 (+0.0) | 94.6 / 99.6 (-5.1)* | 14.9 / 66.8 (-51.9)* |
| Woven_104 | 99.7 / 100.0 (-0.3) | 98.8 / 100.0 (-1.2)* | 97.8 / 99.6 (-1.8)* | 33.9 / 69.4 (-35.5)* |
| Woven_125 | 100.0 / 100.0 (+0.0) | 100.0 / 100.0 (+0.0) | 98.5 / 99.7 (-1.2)* | 46.2 / 75.4 (-29.2)* |
| Woven_127 | 98.6 / 98.6 (+0.0) | 98.7 / 98.7 (+0.0) | 96.6 / 97.9 (-1.3)* | 54.0 / 67.5 (-13.6)* |

Dataset means, HeadCT (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | 90.16 | 87.44 | 85.25 | – | – | – | – |
| paper, Table 3 (reported) | 94.8 (-4.64)* | 90.5 (-3.06)* | – | – | – | – | – |
| authors' results files (reported) | 94.01 (-3.85)* | 88.89 (-1.45)* | 93.05 (-7.80)* | – | – | – | – |

Dataset means, BrainMRI (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | 91.82 | 88.68 | 91.64 | – | – | – | – |
| paper, Table 3 (reported) | 92.9 (-1.08)* | 92.5 (-3.82)* | – | – | – | – | – |
| authors' results files (reported) | 93.39 (-1.57)* | 91.08 (-2.40)* | 94.39 (-2.75)* | – | – | – | – |

Dataset means, Br35H (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | 93.14 | 86.23 | 89.88 | – | – | – | – |
| paper, Table 3 (reported) | 94.4 (-1.26)* | 90.2 (-3.97)* | – | – | – | – | – |
| authors' results files (reported) | 95.12 (-1.98)* | 89.44 (-3.22)* | 93.17 (-3.29)* | – | – | – | – |

Dataset means, ISIC (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | – | – | – | 84.27 | 73.12 | 67.47 | 80.68 |
| paper, Table 3 (reported) | – | – | – | 90.8 (-6.53)* | 74.4 (-1.28)* | – | – |
| authors' results files (reported) | – | – | – | 90.49 (-6.22)* | 75.66 (-2.54)* | 82.70 (-15.24)* | 88.76 (-8.08)* |

Dataset means, ClinicDB (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | – | – | – | 86.86 | 50.56 | 37.70 | 76.64 |
| paper, Table 3 (reported) | – | – | – | 92.0 (-5.14)* | 57.6 (-7.04)* | – | – |
| authors' results files (reported) | – | – | – | 91.65 (-4.79)* | 59.67 (-9.12)* | 59.07 (-21.37)* | 84.50 (-7.86)* |

Dataset means, ColonDB (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | – | – | – | 77.95 | 37.30 | 25.93 | 76.07 |
| paper, Table 3 (reported) | – | – | – | 85.6 (-7.65)* | 42.8 (-5.50)* | – | – |
| authors' results files (reported) | – | – | – | 83.89 (-5.94)* | 46.09 (-8.79)* | 41.28 (-15.35)* | 80.71 (-4.64)* |

Dataset means, Kvasir (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | – | – | – | 79.29 | 51.39 | 38.43 | 66.31 |
| paper, Table 3 (reported) | – | – | – | 90.6 (-11.31)* | 63.2 (-11.81)* | – | – |
| authors' results files (reported) | – | – | – | 88.23 (-8.95)* | 60.91 (-9.52)* | 57.74 (-19.31)* | 78.90 (-12.60)* |

Dataset means, Endo (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | – | – | – | 82.14 | 52.29 | 39.09 | 66.67 |
| paper, Table 3 (reported) | – | – | – | 92.2 (-10.06)* | 64.4 (-12.11)* | – | – |
| authors' results files (reported) | – | – | – | 90.61 (-8.47)* | 62.86 (-10.56)* | 60.12 (-21.03)* | 80.74 (-14.07)* |

Dataset means, TN3K (reference rows: value (Δ); * = Δ beyond the 1.0-point band, orientation only):

|  | I-AUROC | I-F1 | I-AP | P-AUROC | P-F1 | P-AP | AUPRO-0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ours (measured) | – | – | – | 78.67 | 45.30 | 32.83 | 69.88 |
| paper, Table 3 (reported) | – | – | – | 89.0 (-10.33)* | 55.6 (-10.30)* | – | – |
| authors' results files (reported) | – | – | – | 88.15 (-9.48)* | 53.59 (-8.29)* | 53.83 (-21.00)* | 80.05 (-10.18)* |

Replaced rows:
- ClinicDB: run `M-gpu5-v1-paper` is replaced by `M-gpu6-v1-paper` (the whole set; the replaced rows used PraNet's test subset and stay in ledgers/RESULTS.csv; REPORT C.5).
- Kvasir: run `M-gpu5-v1-paper` is replaced by `M-gpu6-v1-paper` (the whole set; the replaced rows used PraNet's test subset and stay in ledgers/RESULTS.csv; REPORT C.5).

<!-- Everything below this line is hand-written and kept when the file is regenerated. -->
## C. What the gaps may mean (hand-written; hypotheses, not findings)

### C.1 Code config: reproduced
Our retrained code-config model (B.1) equals the authors' released RADIO checkpoint within 0.11 points on every
dataset mean (all 7 metrics, MVTec AD and VisA) and within 0.6 points on every class and metric (largest: zipper
pixel AP −0.55). The released checkpoint can
therefore be rebuilt from the released code, the released data and seed 12. The small differences match the GPU's
own arithmetic noise: two plain one-T4 runs of the same 4 steps already differ by up to 4.95e-6 in the weights
(B1-gpu2-v1-gate), and the authors trained on an A100. The evaluation is deterministic: re-running B.1's evaluation
in another session on another machine gave byte-identical files (B3-gpu3-v1-repeat, the Phase 3 determinism check).

### C.2 Paper config: image level close to Table 2, pixel level far below
Measured (B3-gpu3-v1-paper) vs Table 2: image AUROC −1.08 (MVTec AD) and −0.44 (VisA), image F1-max +0.03 and
−0.37, but pixel AUROC −5.03 and −3.85 and pixel F1-max −11.58 and −16.32. Pixel F1-max falls most on screw 10.5,
capsule 13.1, macaroni1 1.1, candle 5.6 and pcb4 10.9 (released model: 48.5, 42.0, 28.4, 43.4, 50.0). The anomaly score (from RADIO's summary tokens) trained well; the anomaly map did not.
Possible causes, most likely first in our judgement (none is tested yet):
1. **The unclipped confidence-weighted loss.** The mask loss is `L_base * C - 0.1 * log C` with `C = 1 + exp(c)`
   (paper Section 3, "Confidence-weighted loss"; train.py:226-234). For a pixel with base loss L the
   loss-minimising C is 0.1 / L. Training targets are exactly 0 or 1 (aux_dataset.py:33), so with the code's clip,
   `sigmoid(mask).clip(0.1, 0.9)`, the L1 term is ≥ 0.1 on every pixel, L ≥ 0.1 and the best C is its floor 1: the
   confidence weighting is in effect switched off [verified arithmetic]. Without the clip, easy background pixels
   reach L ≈ 0 and C can grow without limit there, and the loss can fall without bound: measured, the paper run's
   mask loss went from 0.006 (steps 0-49) to −0.366 (steps 450-499), not monotonically, while the code run's
   levelled at 0.108 (B2-gpu2-v1-*). The authors' own code comment says the clip makes training much more stable
   and should be kept, and the README calls the released configuration "more stable". A test would change only this
   flag: the paper config with the clip (about 7 GPU-h [estimate]).
2. **Different training data.** The paper trained on 10,000 images (FLUX + DINOv2 filter) that are not among the released files;
   we used the released set (FLUX.1-krea-dev + DINOv3 filter, K§1.2), whose masks are reported to be partly
   misaligned (issue #2). Misaligned masks hurt pixel-level learning more than image-level learning, and the clip
   may make the code config tolerate them. This cannot be tested without the paper's data.
3. **Scoring resolution.** With 2 up layers test.py scores the maps at 192 × 192 instead of 96 × 96; the fixed 5-pixel
   mean filter then smooths a quarter of the area, and pixel F1-max is threshold-based. The paper states neither
   its smoothing nor its scoring resolution. Re-scoring at 96 × 96 would change the evaluation after seeing the
   results, so it could only be a labelled diagnostic, never a reported number.
4. **One run.** The authors also trained each model once (K§2.2); the seed-to-seed spread is unknown. Gaps of 11-16
   points in pixel F1-max seem too large to be seed noise alone [estimate, unmeasured].
5. **Table 2 may not come from exactly these settings.** Unverified; the released checkpoint (a later, "more stable"
   configuration per the README) beats Table 2 on MVTec AD (image AUROC 96.45 vs 94.9).

### C.3 Bottom line
The released code is reproducible exactly. The paper's Table 2 is not reproduced by the paper's stated settings on
the released data: image-level detection comes close, localisation does not. Possible next runs are the owner's
choice (PLAN Phase 4): the paper config with the clip (isolates cause 1), a second seed of the paper config
(measures cause 4), and the other industrial datasets. The four datasets added in Phase 4 show the same pattern (C.4).

### C.4 Four more industrial datasets (Phase 4: BTAD, MPDD, KSDD, DTD-Synthetic)
- **Our data copies are the authors'.** Before any evaluation the official loaders read every test image with the
  expected normal / defective counts (P4-gpu4-v1-data-check), and the released RADIO checkpoint then matches the
  authors' results files on all four (largest dataset-mean difference 0.03 points; P4-gpu4-v1-released).
- **Code config: reproduced again.** Our model equals the released checkpoint within 0.22 points on every dataset
  mean except MPDD image F1-max (+0.61; class connector +3.15). F1-max is a threshold metric over few images
  (44 for connector), so one image changing side moves it by points [inference, not checked image by image].
- **Paper config: the same shortfall.** Pixel F1-max vs Table 2: −12.97 (BTAD), −18.98 (MPDD), −7.31 (KSDD),
  −28.35 (DTD-Synthetic). Image level is close on MPDD and DTD-Synthetic but not on BTAD (image AUROC −3.02) and
  KSDD (image AUROC −6.11, image F1-max −16.09). The causes listed in C.2 apply unchanged.
- **KSDD labels depend on the mask size.** KSDD's loader calls an image defective when its mask, after test.py's
  resize, still has a pixel above 0.5. At 96 × 96 (1 up layer: the released and the code-config model) 2 of the 52
  defective images count as normal; at 192 × 192 (the paper-config model) all 52 count [measured, data check].
  So the paper-config model's KSDD numbers use slightly different labels; the authors' KSDD numbers for the
  released model come from the 96 × 96 labels too (our run with them matches theirs).
- The paper's 9-dataset average still cannot be formed: KSDD2, DAGM and Real-IAD are not measured.

### C.5 The nine medical sets (Phase 4, medical part; GPU sessions 5 and 6)
- **All nine data copies are the authors'.** The official loaders read every image with the counts we registered,
  and the released RADIO checkpoint matches the authors' results files on all nine sets (largest dataset-mean
  difference 0.03 points; M-gpu5-v1-released, M-gpu6-v1-released).
- **ClinicDB and Kvasir needed a second session.** Session 5 used PraNet's TestDataset, whose ClinicDB and Kvasir
  folders hold only PraNet's test splits (62 and 100 images); there the released checkpoint differed from the
  authors' files (ClinicDB pixel F1-max −6.11, Kvasir AUPRO −3.56). The benchmark the paper follows uses the whole
  sets, ClinicDB 612 and Kvasir 1,000 images (AnomalyCLIP arXiv 2310.18961v8 and AdaCLIP arXiv 2407.15795
  appendix tables). Session 6 used the copy AnomalyCLIP's README links (figshare "Polyp DataSet", DataSet.zip,
  583,433,585 B, MD5 = figshare's; downloaded by the owner in a browser because figshare blocks scripts), and the
  released checkpoint then matches on both (largest difference 0.003 points). So the subsets were the whole cause
  [measured]. PraNet's 62 + 100 test images are byte-for-byte in the figshare file (same size and CRC-32); its masks
  are stored differently (no mask has the same bytes; pixels not compared), which did not change ColonDB's match.
  Session 5's ClinicDB and Kvasir rows stay in ledgers/RESULTS.csv and are replaced in the tables above.
- **Code config: reproduced on all nine.** Our model equals the released checkpoint within 0.22 points on every set
  and metric (largest: ColonDB and ClinicDB pixel AP +0.22; M-gpu5-v1-code, M-gpu6-v1-code).
- **The released model vs Table 3** (not a pass rule; Table 3 prints one decimal). Image sets: image AUROC −0.77
  (HeadCT), +0.48 (BrainMRI), +0.72 (Br35H); image F1-max −1.61, −1.42, −0.79. Pixel sets: pixel AUROC −0.31 (ISIC),
  −0.35 (ClinicDB), −1.71 (ColonDB), −2.36 (Kvasir), −1.59 (Endo), −0.85 (TN3K); pixel F1-max +1.26, +2.07, +3.29,
  −2.29, −1.55, −2.01. Averages: Medical-I3 image AUROC 94.17 vs 94.0, image F1-max 89.79 vs 91.1; Medical-P6 pixel
  AUROC 88.84 vs 90.0, pixel F1-max 59.80 vs 59.7. As for Table 2, the authors' own released model differs from the
  printed table by up to 3.29 points on a set (ColonDB pixel F1-max) and 1.31 on an average; their results files give
  the same averages (Medical-I3 94.17, 89.80; Medical-P6 88.84, 59.80).
- **Paper config: the same pattern as on the industrial sets.** Image level somewhat below: Medical-I3 image AUROC
  91.71 (−2.29 vs Table 3), image F1-max 87.45 (−3.65). Pixel level far below: Medical-P6 pixel AUROC 81.53 (−8.47),
  pixel F1-max 51.66 (−8.04); per set, pixel AUROC −6.53 (ISIC), −5.14 (ClinicDB), −7.65 (ColonDB), −11.31 (Kvasir),
  −10.06 (Endo), −10.33 (TN3K) and pixel F1-max −1.28, −7.04, −5.50, −11.81, −12.11, −10.30 (M-gpu5-v1-paper,
  M-gpu6-v1-paper). The causes listed in C.2 apply unchanged; the medical sets add no new explanation.
