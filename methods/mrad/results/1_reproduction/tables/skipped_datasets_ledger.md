| Dataset | Decision | Reason |
| --- | --- | --- |
| MVTec AD 2 | SKIPPED | ~30 GB download exceeds Kaggle T4 storage budget, and private test labels/masks (test_private, test_private_mixed) are hidden/server-evaluated only. |
| Real-IAD | SKIPPED | Gated Hugging Face dataset (~53 GB at 1024px / ~507 GB raw; 114,585 test images across 5 camera views) infeasible under Kaggle 30h T4 quota and requires multi-view object grouping. |
| Real-IAD D3 | SKIPPED | Gated Hugging Face dataset (~278 GB full / ~20.2 GB 2D extraction) with documented paper-vs-manifest count discrepancy (8,450 vs 10,874 resolvable RGB). |
| MVTec 3D-AD (RGB) | SKIPPED | ~13 GB full RGB+3D archive with no standalone RGB-only distribution; multi-modal 3D benchmark outside pure-RGB ZSAD scope under T4 disk limits. |
| MIAD | SKIPPED | 105,000 synthetic outdoor images (35,000 test) exceeds Kaggle T4 evaluation quota (~18h+ for full PRO at 518x518). |
| 3CAD | SKIPPED | Unresolved upstream dataset license AND documented exact-duplicate leakage crossing upstream train/test and cross-category boundaries (datasets_researched_complete.md). |
| WFDD | SKIPPED | Documented severe upstream split contamination (146 of 444 test images are SHA-256 byte-identical to train images). |
| CableInspect-AD | SKIPPED | ~13 GB download; uses cable/position-aware cross-validation rather than a single standard zero-shot train/test split due to strong consecutive-frame spatial correlation. |
| DAGM 2007 | DEFERRED | Weak elliptical region ground truth (not pixel-precise contours) and non-canonical competition license; prioritized pixel-precise industrial datasets (MPDD, BTAD, DTD-Synthetic, KSDD2) instead. |
