# MRAD Reproducibility Manifest — `paper_exact_lr5e-4_bce_seed111`

- **Generated (UTC):** `2026-11-30T04:29:11+00:00`
- **Pinned Repo Commit:** `1fedf0e613343bdfa525889c800454c41b0394f7` (dirty: `True`)
- **CLIP ViT-L/14@336px SHA-256:** `3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02`
- **Runtime / PyTorch:** `kaggle` / `2.11.0+cu130` (CUDA: `13.0`)

## Configuration
```json
{
  "AUX": "visa",
  "TARGET": "mvtec",
  "SEED": 111,
  "PAPER_EXACT": true,
  "LR": 0.0005,
  "CLS_LOSS": "bce",
  "TEST_K": 0.5,
  "BATCH_SIZE": 8,
  "IMAGE_SIZE": 518,
  "FT_EPOCHS": 1,
  "CLIP_EPOCHS": 5,
  "NUM_WORKERS": 2,
  "HEAT_STRIDE": 12,
  "FULL_DUMP_CATEGORIES": [
    "carpet",
    "grid",
    "capsule",
    "zipper"
  ],
  "COMPUTE_PIXEL_AUPRO": true,
  "CLIP_EPOCHS_TO_TEST": [
    "final"
  ],
  "USE_AMP": false
}
```

## Evaluation Summary
| Run | Dataset | Memory | P-AUROC | PRO | I-AUROC | I-AP | Total Time (s) |
|---|---|---|---:|---:|---:|---:|---:|
| MRAD-TF | mvtec | visa | 86.7444 | 63.4914 | 78.999 | 90.0111 | 2560.676 |
| MRAD-FT | mvtec | visa | 92.4719 | 73.4204 | 92.4234 | 96.6866 | 2600.745 |
| MRAD-CLIP | mvtec | visa | 92.0384 | 84.2982 | 92.3254 | 96.5672 | 2622.695 |

## Warnings
- MRAD-FT PRO: ours=73.42 vs paper=85.4 (delta=-11.98)
- MRAD-CLIP PRO: ours=84.30 vs paper=86.8 (delta=-2.50)
- MRAD-CLIP I-AUROC: ours=92.33 vs paper=94.0 (delta=-1.67)
