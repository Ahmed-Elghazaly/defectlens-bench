# Paper vs. Old (Run B) vs. New (Phase 1 `src_v2`) Reproduction Tables

## Table E.1 — 14 Official Paper Main Benchmarks (`MATCH_PAPER`, Paper-Comparable)

| Dataset | Aux→Target | Head | Metric | Paper (`0.1%`) | Old Run B | New Phase 1 (`4 dec` / `0.1%`) | Δ(New−Paper) | Δ(New−Old) | Status |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| MVTec-AD | VisA -> MVTec-AD | MRAD-TF | P-AUROC | 86.7 | 86.7444 | 86.7444 / 86.7 | 0.0444 | 0.0 | VERIFIED MATCH (at 0.1% paper rounding) |
| MVTec-AD | VisA -> MVTec-AD | MRAD-TF | PRO | 63.5 | 63.4914 | 63.4914 / 63.5 | -0.0086 | 0.0 | VERIFIED MATCH (at 0.1% paper rounding) |
| MVTec-AD | VisA -> MVTec-AD | MRAD-TF | I-AUROC | 79.0 | 78.9990 | 78.999 / 79.0 | -0.001 | 0.0 | VERIFIED MATCH (at 0.1% paper rounding) |
| MVTec-AD | VisA -> MVTec-AD | MRAD-TF | I-AP | 90.0 | 90.0111 | 90.0111 / 90.0 | 0.0111 | 0.0 | VERIFIED MATCH (at 0.1% paper rounding) |
| MVTec-AD | VisA -> MVTec-AD | MRAD-FT | P-AUROC | 92.2 | 92.4719 | 92.4719 / 92.5 | 0.2719 | 0.0 | APPROXIMATE MATCH (<=0.5%) |
| MVTec-AD | VisA -> MVTec-AD | MRAD-FT | PRO | 85.4 | 73.4204 | 73.4204 / 73.4 | -11.9796 | 0.0 | VERIFIED DIFFERENCE |
| MVTec-AD | VisA -> MVTec-AD | MRAD-FT | I-AUROC | 92.3 | 92.4234 | 92.4234 / 92.4 | 0.1234 | 0.0 | APPROXIMATE MATCH (<=0.5%) |
| MVTec-AD | VisA -> MVTec-AD | MRAD-FT | I-AP | 96.6 | 96.6866 | 96.6866 / 96.7 | 0.0866 | 0.0 | APPROXIMATE MATCH (<=0.5%) |
| MVTec-AD | VisA -> MVTec-AD | MRAD-CLIP | P-AUROC | 93.0 | 92.0384 | 92.0384 / 92.0 | -0.9616 | 0.0 | VERIFIED DIFFERENCE |
| MVTec-AD | VisA -> MVTec-AD | MRAD-CLIP | PRO | 86.8 | 84.2982 | 84.2982 / 84.3 | -2.5018 | 0.0 | VERIFIED DIFFERENCE |
| MVTec-AD | VisA -> MVTec-AD | MRAD-CLIP | I-AUROC | 94.0 | 92.3254 | 92.3254 / 92.3 | -1.6746 | 0.0 | VERIFIED DIFFERENCE |
| MVTec-AD | VisA -> MVTec-AD | MRAD-CLIP | I-AP | 97.4 | 96.5672 | 96.5672 / 96.6 | -0.8328 | 0.0 | VERIFIED DIFFERENCE |
| VisA | MVTec-AD -> VisA | MRAD-TF | P-AUROC | 91.0 | NOT_IN_RUN_B | 90.9996 / 91.0 | -0.0004 | n/a | VERIFIED MATCH (at 0.1% paper rounding) |
| VisA | MVTec-AD -> VisA | MRAD-TF | PRO | 71.0 | NOT_IN_RUN_B | 70.9873 / 71.0 | -0.0127 | n/a | VERIFIED MATCH (at 0.1% paper rounding) |
| VisA | MVTec-AD -> VisA | MRAD-TF | I-AUROC | 75.0 | NOT_IN_RUN_B | 73.1221 / 73.1 | -1.8779 | n/a | VERIFIED DIFFERENCE |
| VisA | MVTec-AD -> VisA | MRAD-TF | I-AP | 79.1 | NOT_IN_RUN_B | 77.9263 / 77.9 | -1.1737 | n/a | VERIFIED DIFFERENCE |
| VisA | MVTec-AD -> VisA | MRAD-FT | P-AUROC | 95.9 | NOT_IN_RUN_B | 95.8758 / 95.9 | -0.0242 | n/a | VERIFIED MATCH (at 0.1% paper rounding) |
| VisA | MVTec-AD -> VisA | MRAD-FT | PRO | 89.1 | NOT_IN_RUN_B | 85.5872 / 85.6 | -3.5128 | n/a | VERIFIED DIFFERENCE |
| VisA | MVTec-AD -> VisA | MRAD-FT | I-AUROC | 85.5 | NOT_IN_RUN_B | 82.1735 / 82.2 | -3.3265 | n/a | VERIFIED DIFFERENCE |
| VisA | MVTec-AD -> VisA | MRAD-FT | I-AP | 87.8 | NOT_IN_RUN_B | 85.1727 / 85.2 | -2.6273 | n/a | VERIFIED DIFFERENCE |
| VisA | MVTec-AD -> VisA | MRAD-CLIP | P-AUROC | 95.9 | NOT_IN_RUN_B | 95.5687 / 95.6 | -0.3313 | n/a | APPROXIMATE MATCH (<=0.5%) |
| VisA | MVTec-AD -> VisA | MRAD-CLIP | PRO | 88.0 | NOT_IN_RUN_B | 87.693 / 87.7 | -0.307 | n/a | APPROXIMATE MATCH (<=0.5%) |
| VisA | MVTec-AD -> VisA | MRAD-CLIP | I-AUROC | 85.7 | NOT_IN_RUN_B | 84.846 / 84.8 | -0.854 | n/a | VERIFIED DIFFERENCE |
| VisA | MVTec-AD -> VisA | MRAD-CLIP | I-AP | 88.3 | NOT_IN_RUN_B | 86.9187 / 86.9 | -1.3813 | n/a | VERIFIED DIFFERENCE |
| BTAD | VisA -> BTAD | MRAD-TF | P-AUROC | 80.5 | 80.4849 | 80.4849 / 80.5 | -0.0151 | 0.0 | VERIFIED MATCH (at 0.1% paper rounding) |
| BTAD | VisA -> BTAD | MRAD-TF | PRO | 36.3 | 36.3251 | 36.3251 / 36.3 | 0.0251 | 0.0 | VERIFIED MATCH (at 0.1% paper rounding) |
| BTAD | VisA -> BTAD | MRAD-TF | I-AUROC | 86.3 | 86.3005 | 86.3005 / 86.3 | 0.0005 | 0.0 | VERIFIED MATCH (at 0.1% paper rounding) |
| BTAD | VisA -> BTAD | MRAD-TF | I-AP | 90.3 | 90.3410 | 90.341 / 90.3 | 0.041 | 0.0 | VERIFIED MATCH (at 0.1% paper rounding) |
| BTAD | VisA -> BTAD | MRAD-FT | P-AUROC | 94.7 | 95.8916 | 95.8916 / 95.9 | 1.1916 | 0.0 | VERIFIED DIFFERENCE |
| BTAD | VisA -> BTAD | MRAD-FT | PRO | 74.3 | 55.5907 | 55.5907 / 55.6 | -18.7093 | 0.0 | VERIFIED DIFFERENCE |
| BTAD | VisA -> BTAD | MRAD-FT | I-AUROC | 94.5 | 92.6573 | 92.6573 / 92.7 | -1.8427 | 0.0 | VERIFIED DIFFERENCE |
| BTAD | VisA -> BTAD | MRAD-FT | I-AP | 97.7 | 96.1701 | 96.1701 / 96.2 | -1.5299 | 0.0 | VERIFIED DIFFERENCE |
| BTAD | VisA -> BTAD | MRAD-CLIP | P-AUROC | 95.4 | 95.1123 | 95.1123 / 95.1 | -0.2877 | 0.0 | APPROXIMATE MATCH (<=0.5%) |
| BTAD | VisA -> BTAD | MRAD-CLIP | PRO | 72.8 | 71.2411 | 71.2411 / 71.2 | -1.5589 | 0.0 | VERIFIED DIFFERENCE |
| BTAD | VisA -> BTAD | MRAD-CLIP | I-AUROC | 92.8 | 92.2186 | 92.2186 / 92.2 | -0.5814 | 0.0 | VERIFIED DIFFERENCE |
| BTAD | VisA -> BTAD | MRAD-CLIP | I-AP | 94.2 | 94.6510 | 94.651 / 94.7 | 0.451 | 0.0 | APPROXIMATE MATCH (<=0.5%) |
| MPDD | VisA -> MPDD | MRAD-TF | P-AUROC | 92.7 | 92.6878 | 92.6878 / 92.7 | -0.0122 | 0.0 | VERIFIED MATCH (at 0.1% paper rounding) |
| MPDD | VisA -> MPDD | MRAD-TF | PRO | 76.2 | 76.2261 | 76.2261 / 76.2 | 0.0261 | 0.0 | VERIFIED MATCH (at 0.1% paper rounding) |
| MPDD | VisA -> MPDD | MRAD-TF | I-AUROC | 67.9 | 67.8848 | 67.8848 / 67.9 | -0.0152 | 0.0 | VERIFIED MATCH (at 0.1% paper rounding) |
| MPDD | VisA -> MPDD | MRAD-TF | I-AP | 73.8 | 73.7769 | 73.7769 / 73.8 | -0.0231 | 0.0 | VERIFIED MATCH (at 0.1% paper rounding) |
| MPDD | VisA -> MPDD | MRAD-FT | P-AUROC | 97.4 | 97.8073 | 97.8073 / 97.8 | 0.4073 | 0.0 | APPROXIMATE MATCH (<=0.5%) |
| MPDD | VisA -> MPDD | MRAD-FT | PRO | 90.6 | 63.0197 | 63.0197 / 63.0 | -27.5803 | 0.0 | VERIFIED DIFFERENCE |
| MPDD | VisA -> MPDD | MRAD-FT | I-AUROC | 79.9 | 80.4277 | 80.4277 / 80.4 | 0.5277 | 0.0 | APPROXIMATE MATCH (<=0.5%) |
| MPDD | VisA -> MPDD | MRAD-FT | I-AP | 80.6 | 82.9264 | 82.9264 / 82.9 | 2.3264 | 0.0 | VERIFIED DIFFERENCE |
| MPDD | VisA -> MPDD | MRAD-CLIP | P-AUROC | 97.9 | 97.5473 | 97.5473 / 97.5 | -0.3527 | 0.0 | APPROXIMATE MATCH (<=0.5%) |
| MPDD | VisA -> MPDD | MRAD-CLIP | PRO | 90.6 | 89.7618 | 89.7618 / 89.8 | -0.8382 | 0.0 | VERIFIED DIFFERENCE |
| MPDD | VisA -> MPDD | MRAD-CLIP | I-AUROC | 81.8 | 79.8948 | 79.8948 / 79.9 | -1.9052 | 0.0 | VERIFIED DIFFERENCE |
| MPDD | VisA -> MPDD | MRAD-CLIP | I-AP | 83.4 | 81.4148 | 81.4148 / 81.4 | -1.9852 | 0.0 | VERIFIED DIFFERENCE |
| DTD-Synthetic | VisA -> DTD-Synthetic | MRAD-TF | P-AUROC | 90.7 | 90.7322 | 90.7326 / 90.7 | 0.0326 | 0.0004 | VERIFIED MATCH (at 0.1% paper rounding) |
| DTD-Synthetic | VisA -> DTD-Synthetic | MRAD-TF | PRO | 73.8 | 73.7906 | 73.8086 / 73.8 | 0.0086 | 0.018 | VERIFIED MATCH (at 0.1% paper rounding) |
| DTD-Synthetic | VisA -> DTD-Synthetic | MRAD-TF | I-AUROC | 79.1 | 79.1053 | 79.1066 / 79.1 | 0.0066 | 0.0013 | VERIFIED MATCH (at 0.1% paper rounding) |
| DTD-Synthetic | VisA -> DTD-Synthetic | MRAD-TF | I-AP | 89.6 | 89.5810 | 89.5854 / 89.6 | -0.0146 | 0.0044 | VERIFIED MATCH (at 0.1% paper rounding) |
| DTD-Synthetic | VisA -> DTD-Synthetic | MRAD-FT | P-AUROC | 97.2 | 97.9337 | 97.9341 / 97.9 | 0.7341 | 0.0004 | VERIFIED DIFFERENCE |
| DTD-Synthetic | VisA -> DTD-Synthetic | MRAD-FT | PRO | 90.8 | 70.6548 | 70.6525 / 70.7 | -20.1475 | -0.0023 | VERIFIED DIFFERENCE |
| DTD-Synthetic | VisA -> DTD-Synthetic | MRAD-FT | I-AUROC | 94.1 | 94.5344 | 94.534 / 94.5 | 0.434 | -0.0004 | APPROXIMATE MATCH (<=0.5%) |
| DTD-Synthetic | VisA -> DTD-Synthetic | MRAD-FT | I-AP | 97.8 | 97.6744 | 97.6735 / 97.7 | -0.1265 | -0.0009 | APPROXIMATE MATCH (<=0.5%) |
| DTD-Synthetic | VisA -> DTD-Synthetic | MRAD-CLIP | P-AUROC | 98.1 | 98.4131 | 98.4133 / 98.4 | 0.3133 | 0.0002 | APPROXIMATE MATCH (<=0.5%) |
| DTD-Synthetic | VisA -> DTD-Synthetic | MRAD-CLIP | PRO | 89.8 | 89.3766 | 89.3789 / 89.4 | -0.4211 | 0.0023 | APPROXIMATE MATCH (<=0.5%) |
| DTD-Synthetic | VisA -> DTD-Synthetic | MRAD-CLIP | I-AUROC | 96.0 | 95.7999 | 95.7976 / 95.8 | -0.2024 | -0.0023 | APPROXIMATE MATCH (<=0.5%) |
| DTD-Synthetic | VisA -> DTD-Synthetic | MRAD-CLIP | I-AP | 98.4 | 98.2636 | 98.2638 / 98.3 | -0.1362 | 0.0002 | APPROXIMATE MATCH (<=0.5%) |
| KSDD2 | VisA -> KSDD2 | MRAD-TF | P-AUROC | 94.9 | 94.8658 | 94.8168 / 94.8 | -0.0832 | -0.049 | APPROXIMATE MATCH (<=0.5%) |
| KSDD2 | VisA -> KSDD2 | MRAD-TF | PRO | 87.1 | 87.1330 | 87.1586 / 87.2 | 0.0586 | 0.0256 | APPROXIMATE MATCH (<=0.5%) |
| KSDD2 | VisA -> KSDD2 | MRAD-TF | I-AUROC | 90.4 | 90.4037 | 90.3244 / 90.3 | -0.0756 | -0.0793 | APPROXIMATE MATCH (<=0.5%) |
| KSDD2 | VisA -> KSDD2 | MRAD-TF | I-AP | 82.6 | 82.6449 | 82.7001 / 82.7 | 0.1001 | 0.0552 | APPROXIMATE MATCH (<=0.5%) |
| KSDD2 | VisA -> KSDD2 | MRAD-FT | P-AUROC | 98.8 | 99.1902 | 99.1846 / 99.2 | 0.3846 | -0.0056 | APPROXIMATE MATCH (<=0.5%) |
| KSDD2 | VisA -> KSDD2 | MRAD-FT | PRO | 89.8 | 68.9108 | 68.8117 / 68.8 | -20.9883 | -0.0991 | VERIFIED DIFFERENCE |
| KSDD2 | VisA -> KSDD2 | MRAD-FT | I-AUROC | 92.9 | 93.0079 | 92.9947 / 93.0 | 0.0947 | -0.0132 | APPROXIMATE MATCH (<=0.5%) |
| KSDD2 | VisA -> KSDD2 | MRAD-FT | I-AP | 86.6 | 86.1646 | 86.2151 / 86.2 | -0.3849 | 0.0505 | APPROXIMATE MATCH (<=0.5%) |
| KSDD2 | VisA -> KSDD2 | MRAD-CLIP | P-AUROC | 98.9 | 97.9329 | 97.9103 / 97.9 | -0.9897 | -0.0226 | VERIFIED DIFFERENCE |
| KSDD2 | VisA -> KSDD2 | MRAD-CLIP | PRO | 95.6 | 93.0424 | 92.9744 / 93.0 | -2.6256 | -0.068 | VERIFIED DIFFERENCE |
| KSDD2 | VisA -> KSDD2 | MRAD-CLIP | I-AUROC | 95.1 | 92.3154 | 92.2392 / 92.2 | -2.8608 | -0.0762 | VERIFIED DIFFERENCE |
| KSDD2 | VisA -> KSDD2 | MRAD-CLIP | I-AP | 88.9 | 85.6015 | 85.5379 / 85.5 | -3.3621 | -0.0636 | VERIFIED DIFFERENCE |
| HeadCT | VisA -> HeadCT | MRAD-TF | P-AUROC | N/R | NOT_IN_RUN_B | n/a (image-only dataset: no pixel GT masks) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| HeadCT | VisA -> HeadCT | MRAD-TF | PRO | N/R | NOT_IN_RUN_B | n/a (image-only dataset: no pixel GT masks) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| HeadCT | VisA -> HeadCT | MRAD-TF | I-AUROC | 69.3 | NOT_IN_RUN_B | 69.2 / 69.2 | -0.1 | n/a | APPROXIMATE MATCH (<=0.5%) |
| HeadCT | VisA -> HeadCT | MRAD-TF | I-AP | 73.6 | NOT_IN_RUN_B | 73.569 / 73.6 | -0.031 | n/a | VERIFIED MATCH (at 0.1% paper rounding) |
| HeadCT | VisA -> HeadCT | MRAD-FT | P-AUROC | N/R | NOT_IN_RUN_B | n/a (image-only dataset: no pixel GT masks) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| HeadCT | VisA -> HeadCT | MRAD-FT | PRO | N/R | NOT_IN_RUN_B | n/a (image-only dataset: no pixel GT masks) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| HeadCT | VisA -> HeadCT | MRAD-FT | I-AUROC | 96.2 | NOT_IN_RUN_B | 96.99 / 97.0 | 0.79 | n/a | VERIFIED DIFFERENCE |
| HeadCT | VisA -> HeadCT | MRAD-FT | I-AP | 96.9 | NOT_IN_RUN_B | 97.1785 / 97.2 | 0.2785 | n/a | APPROXIMATE MATCH (<=0.5%) |
| HeadCT | VisA -> HeadCT | MRAD-CLIP | P-AUROC | N/R | NOT_IN_RUN_B | n/a (image-only dataset: no pixel GT masks) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| HeadCT | VisA -> HeadCT | MRAD-CLIP | PRO | N/R | NOT_IN_RUN_B | n/a (image-only dataset: no pixel GT masks) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| HeadCT | VisA -> HeadCT | MRAD-CLIP | I-AUROC | 97.1 | NOT_IN_RUN_B | 96.65 / 96.7 | -0.45 | n/a | APPROXIMATE MATCH (<=0.5%) |
| HeadCT | VisA -> HeadCT | MRAD-CLIP | I-AP | 97.6 | NOT_IN_RUN_B | 96.9932 / 97.0 | -0.6068 | n/a | VERIFIED DIFFERENCE |
| BrainMRI | VisA -> BrainMRI | MRAD-TF | P-AUROC | N/R | NOT_IN_RUN_B | n/a (image-only dataset: no pixel GT masks) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| BrainMRI | VisA -> BrainMRI | MRAD-TF | PRO | N/R | NOT_IN_RUN_B | n/a (image-only dataset: no pixel GT masks) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| BrainMRI | VisA -> BrainMRI | MRAD-TF | I-AUROC | 94.1 | NOT_IN_RUN_B | 94.075 / 94.1 | -0.025 | n/a | VERIFIED MATCH (at 0.1% paper rounding) |
| BrainMRI | VisA -> BrainMRI | MRAD-TF | I-AP | 96.8 | NOT_IN_RUN_B | 96.8165 / 96.8 | 0.0165 | n/a | VERIFIED MATCH (at 0.1% paper rounding) |
| BrainMRI | VisA -> BrainMRI | MRAD-FT | P-AUROC | N/R | NOT_IN_RUN_B | n/a (image-only dataset: no pixel GT masks) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| BrainMRI | VisA -> BrainMRI | MRAD-FT | PRO | N/R | NOT_IN_RUN_B | n/a (image-only dataset: no pixel GT masks) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| BrainMRI | VisA -> BrainMRI | MRAD-FT | I-AUROC | 96.9 | NOT_IN_RUN_B | 96.9783 / 97.0 | 0.0783 | n/a | APPROXIMATE MATCH (<=0.5%) |
| BrainMRI | VisA -> BrainMRI | MRAD-FT | I-AP | 97.0 | NOT_IN_RUN_B | 97.7627 / 97.8 | 0.7627 | n/a | VERIFIED DIFFERENCE |
| BrainMRI | VisA -> BrainMRI | MRAD-CLIP | P-AUROC | N/R | NOT_IN_RUN_B | n/a (image-only dataset: no pixel GT masks) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| BrainMRI | VisA -> BrainMRI | MRAD-CLIP | PRO | N/R | NOT_IN_RUN_B | n/a (image-only dataset: no pixel GT masks) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| BrainMRI | VisA -> BrainMRI | MRAD-CLIP | I-AUROC | 97.0 | NOT_IN_RUN_B | 97.2548 / 97.3 | 0.2548 | n/a | APPROXIMATE MATCH (<=0.5%) |
| BrainMRI | VisA -> BrainMRI | MRAD-CLIP | I-AP | 97.4 | NOT_IN_RUN_B | 97.5403 / 97.5 | 0.1403 | n/a | APPROXIMATE MATCH (<=0.5%) |
| Br35H | VisA -> Br35H | MRAD-TF | P-AUROC | N/R | NOT_IN_RUN_B | n/a (image-only dataset: no pixel GT masks) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| Br35H | VisA -> Br35H | MRAD-TF | PRO | N/R | NOT_IN_RUN_B | n/a (image-only dataset: no pixel GT masks) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| Br35H | VisA -> Br35H | MRAD-TF | I-AUROC | 91.0 | NOT_IN_RUN_B | 91.0396 / 91.0 | 0.0396 | n/a | VERIFIED MATCH (at 0.1% paper rounding) |
| Br35H | VisA -> Br35H | MRAD-TF | I-AP | 92.1 | NOT_IN_RUN_B | 92.1492 / 92.1 | 0.0492 | n/a | VERIFIED MATCH (at 0.1% paper rounding) |
| Br35H | VisA -> Br35H | MRAD-FT | P-AUROC | N/R | NOT_IN_RUN_B | n/a (image-only dataset: no pixel GT masks) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| Br35H | VisA -> Br35H | MRAD-FT | PRO | N/R | NOT_IN_RUN_B | n/a (image-only dataset: no pixel GT masks) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| Br35H | VisA -> Br35H | MRAD-FT | I-AUROC | 97.7 | NOT_IN_RUN_B | 98.0041 / 98.0 | 0.3041 | n/a | APPROXIMATE MATCH (<=0.5%) |
| Br35H | VisA -> Br35H | MRAD-FT | I-AP | 96.5 | NOT_IN_RUN_B | 97.9909 / 98.0 | 1.4909 | n/a | VERIFIED DIFFERENCE |
| Br35H | VisA -> Br35H | MRAD-CLIP | P-AUROC | N/R | NOT_IN_RUN_B | n/a (image-only dataset: no pixel GT masks) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| Br35H | VisA -> Br35H | MRAD-CLIP | PRO | N/R | NOT_IN_RUN_B | n/a (image-only dataset: no pixel GT masks) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| Br35H | VisA -> Br35H | MRAD-CLIP | I-AUROC | 97.9 | NOT_IN_RUN_B | 98.0902 / 98.1 | 0.1902 | n/a | APPROXIMATE MATCH (<=0.5%) |
| Br35H | VisA -> Br35H | MRAD-CLIP | I-AP | 97.6 | NOT_IN_RUN_B | 97.7337 / 97.7 | 0.1337 | n/a | APPROXIMATE MATCH (<=0.5%) |
| ISIC | VisA -> ISIC | MRAD-TF | P-AUROC | 84.4 | NOT_IN_RUN_B | 84.4125 / 84.4 | 0.0125 | n/a | VERIFIED MATCH (at 0.1% paper rounding) |
| ISIC | VisA -> ISIC | MRAD-TF | PRO | 72.1 | NOT_IN_RUN_B | 72.1446 / 72.1 | 0.0446 | n/a | VERIFIED MATCH (at 0.1% paper rounding) |
| ISIC | VisA -> ISIC | MRAD-TF | I-AUROC | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| ISIC | VisA -> ISIC | MRAD-TF | I-AP | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| ISIC | VisA -> ISIC | MRAD-FT | P-AUROC | 90.9 | NOT_IN_RUN_B | 92.572 / 92.6 | 1.672 | n/a | VERIFIED DIFFERENCE |
| ISIC | VisA -> ISIC | MRAD-FT | PRO | 83.6 | NOT_IN_RUN_B | 84.5372 / 84.5 | 0.9372 | n/a | VERIFIED DIFFERENCE |
| ISIC | VisA -> ISIC | MRAD-FT | I-AUROC | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| ISIC | VisA -> ISIC | MRAD-FT | I-AP | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| ISIC | VisA -> ISIC | MRAD-CLIP | P-AUROC | 91.3 | NOT_IN_RUN_B | 92.081 / 92.1 | 0.781 | n/a | VERIFIED DIFFERENCE |
| ISIC | VisA -> ISIC | MRAD-CLIP | PRO | 83.4 | NOT_IN_RUN_B | 84.2773 / 84.3 | 0.8773 | n/a | VERIFIED DIFFERENCE |
| ISIC | VisA -> ISIC | MRAD-CLIP | I-AUROC | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| ISIC | VisA -> ISIC | MRAD-CLIP | I-AP | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| CVC-ColonDB | VisA -> CVC-ColonDB | MRAD-TF | P-AUROC | 77.6 | NOT_IN_RUN_B | 77.5621 / 77.6 | -0.0379 | n/a | VERIFIED MATCH (at 0.1% paper rounding) |
| CVC-ColonDB | VisA -> CVC-ColonDB | MRAD-TF | PRO | 59.6 | NOT_IN_RUN_B | 59.6275 / 59.6 | 0.0275 | n/a | VERIFIED MATCH (at 0.1% paper rounding) |
| CVC-ColonDB | VisA -> CVC-ColonDB | MRAD-TF | I-AUROC | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| CVC-ColonDB | VisA -> CVC-ColonDB | MRAD-TF | I-AP | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| CVC-ColonDB | VisA -> CVC-ColonDB | MRAD-FT | P-AUROC | 82.8 | NOT_IN_RUN_B | 85.4406 / 85.4 | 2.6406 | n/a | VERIFIED DIFFERENCE |
| CVC-ColonDB | VisA -> CVC-ColonDB | MRAD-FT | PRO | 72.9 | NOT_IN_RUN_B | 76.4106 / 76.4 | 3.5106 | n/a | VERIFIED DIFFERENCE |
| CVC-ColonDB | VisA -> CVC-ColonDB | MRAD-FT | I-AUROC | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| CVC-ColonDB | VisA -> CVC-ColonDB | MRAD-FT | I-AP | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| CVC-ColonDB | VisA -> CVC-ColonDB | MRAD-CLIP | P-AUROC | 84.7 | NOT_IN_RUN_B | 84.479 / 84.5 | -0.221 | n/a | APPROXIMATE MATCH (<=0.5%) |
| CVC-ColonDB | VisA -> CVC-ColonDB | MRAD-CLIP | PRO | 73.9 | NOT_IN_RUN_B | 74.7938 / 74.8 | 0.8938 | n/a | VERIFIED DIFFERENCE |
| CVC-ColonDB | VisA -> CVC-ColonDB | MRAD-CLIP | I-AUROC | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| CVC-ColonDB | VisA -> CVC-ColonDB | MRAD-CLIP | I-AP | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| CVC-ClinicDB | VisA -> CVC-ClinicDB | MRAD-TF | P-AUROC | 81.6 | NOT_IN_RUN_B | 81.6146 / 81.6 | 0.0146 | n/a | VERIFIED MATCH (at 0.1% paper rounding) |
| CVC-ClinicDB | VisA -> CVC-ClinicDB | MRAD-TF | PRO | 59.0 | NOT_IN_RUN_B | 59.0199 / 59.0 | 0.0199 | n/a | VERIFIED MATCH (at 0.1% paper rounding) |
| CVC-ClinicDB | VisA -> CVC-ClinicDB | MRAD-TF | I-AUROC | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| CVC-ClinicDB | VisA -> CVC-ClinicDB | MRAD-TF | I-AP | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| CVC-ClinicDB | VisA -> CVC-ClinicDB | MRAD-FT | P-AUROC | 85.9 | NOT_IN_RUN_B | 87.4051 / 87.4 | 1.5051 | n/a | VERIFIED DIFFERENCE |
| CVC-ClinicDB | VisA -> CVC-ClinicDB | MRAD-FT | PRO | 72.2 | NOT_IN_RUN_B | 74.277 / 74.3 | 2.077 | n/a | VERIFIED DIFFERENCE |
| CVC-ClinicDB | VisA -> CVC-ClinicDB | MRAD-FT | I-AUROC | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| CVC-ClinicDB | VisA -> CVC-ClinicDB | MRAD-FT | I-AP | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| CVC-ClinicDB | VisA -> CVC-ClinicDB | MRAD-CLIP | P-AUROC | 87.3 | NOT_IN_RUN_B | 88.2054 / 88.2 | 0.9054 | n/a | VERIFIED DIFFERENCE |
| CVC-ClinicDB | VisA -> CVC-ClinicDB | MRAD-CLIP | PRO | 73.9 | NOT_IN_RUN_B | 74.6848 / 74.7 | 0.7848 | n/a | VERIFIED DIFFERENCE |
| CVC-ClinicDB | VisA -> CVC-ClinicDB | MRAD-CLIP | I-AUROC | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| CVC-ClinicDB | VisA -> CVC-ClinicDB | MRAD-CLIP | I-AP | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| Kvasir | VisA -> Kvasir | MRAD-TF | P-AUROC | 77.1 | NOT_IN_RUN_B | 77.1118 / 77.1 | 0.0118 | n/a | VERIFIED MATCH (at 0.1% paper rounding) |
| Kvasir | VisA -> Kvasir | MRAD-TF | PRO | 52.3 | NOT_IN_RUN_B | 52.1797 / 52.2 | -0.1203 | n/a | APPROXIMATE MATCH (<=0.5%) |
| Kvasir | VisA -> Kvasir | MRAD-TF | I-AUROC | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| Kvasir | VisA -> Kvasir | MRAD-TF | I-AP | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| Kvasir | VisA -> Kvasir | MRAD-FT | P-AUROC | 83.9 | NOT_IN_RUN_B | 85.7981 / 85.8 | 1.8981 | n/a | VERIFIED DIFFERENCE |
| Kvasir | VisA -> Kvasir | MRAD-FT | PRO | 52.7 | NOT_IN_RUN_B | 53.8115 / 53.8 | 1.1115 | n/a | VERIFIED DIFFERENCE |
| Kvasir | VisA -> Kvasir | MRAD-FT | I-AUROC | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| Kvasir | VisA -> Kvasir | MRAD-FT | I-AP | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| Kvasir | VisA -> Kvasir | MRAD-CLIP | P-AUROC | 84.3 | NOT_IN_RUN_B | 85.346 / 85.3 | 1.046 | n/a | VERIFIED DIFFERENCE |
| Kvasir | VisA -> Kvasir | MRAD-CLIP | PRO | 52.7 | NOT_IN_RUN_B | 54.1714 / 54.2 | 1.4714 | n/a | VERIFIED DIFFERENCE |
| Kvasir | VisA -> Kvasir | MRAD-CLIP | I-AUROC | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| Kvasir | VisA -> Kvasir | MRAD-CLIP | I-AP | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| Endo | VisA -> Endo | MRAD-TF | P-AUROC | 82.7 | NOT_IN_RUN_B | 82.7255 / 82.7 | 0.0255 | n/a | VERIFIED MATCH (at 0.1% paper rounding) |
| Endo | VisA -> Endo | MRAD-TF | PRO | 60.0 | NOT_IN_RUN_B | 60.0055 / 60.0 | 0.0055 | n/a | VERIFIED MATCH (at 0.1% paper rounding) |
| Endo | VisA -> Endo | MRAD-TF | I-AUROC | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| Endo | VisA -> Endo | MRAD-TF | I-AP | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| Endo | VisA -> Endo | MRAD-FT | P-AUROC | 87.3 | NOT_IN_RUN_B | 88.6488 / 88.6 | 1.3488 | n/a | VERIFIED DIFFERENCE |
| Endo | VisA -> Endo | MRAD-FT | PRO | 70.0 | NOT_IN_RUN_B | 73.2608 / 73.3 | 3.2608 | n/a | VERIFIED DIFFERENCE |
| Endo | VisA -> Endo | MRAD-FT | I-AUROC | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| Endo | VisA -> Endo | MRAD-FT | I-AP | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| Endo | VisA -> Endo | MRAD-CLIP | P-AUROC | 88.3 | NOT_IN_RUN_B | 89.16 / 89.2 | 0.86 | n/a | VERIFIED DIFFERENCE |
| Endo | VisA -> Endo | MRAD-CLIP | PRO | 71.6 | NOT_IN_RUN_B | 72.2952 / 72.3 | 0.6952 | n/a | VERIFIED DIFFERENCE |
| Endo | VisA -> Endo | MRAD-CLIP | I-AUROC | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |
| Endo | VisA -> Endo | MRAD-CLIP | I-AP | N/R | NOT_IN_RUN_B | n/a (pixel-only dataset: 0 normal test images, single image class) | n/a | n/a | NOT APPLICABLE (N/R or undefined) |

## Table E.2 — 2 Official Paper Main Benchmarks with `DIFFERS_FROM_PAPER` (`team split, not paper-comparable`)

> SDD observed `347/52 = 399` vs Paper Table 3 `181/74 = 255`; DAGM observed `6,996/1,054 = 8,050` (full DAGM 2007) vs Paper Table 3 `2,000/2,000 = 4,000`. Direct deltas against Paper are intentionally withheld (`n/a (split differs)`).

| Dataset | Split Status | Head | Metric | Paper Context (`0.1%`) | New Phase 1 (`4 dec`) | Note |
|---|---|---|---|---:|---:|---|
| SDD | DIFFERS_FROM_PAPER (Δ_norm=+166, Δ_anom=-22, Δ_total=+144; got=(347,52), paper=(181,74)) | MRAD-TF | P-AUROC | 85.0 | 90.6224 | team split, not paper-comparable |
| SDD | DIFFERS_FROM_PAPER (Δ_norm=+166, Δ_anom=-22, Δ_total=+144; got=(347,52), paper=(181,74)) | MRAD-TF | PRO | 63.0 | 48.5766 | team split, not paper-comparable |
| SDD | DIFFERS_FROM_PAPER (Δ_norm=+166, Δ_anom=-22, Δ_total=+144; got=(347,52), paper=(181,74)) | MRAD-TF | I-AUROC | 80.0 | 92.5793 | team split, not paper-comparable |
| SDD | DIFFERS_FROM_PAPER (Δ_norm=+166, Δ_anom=-22, Δ_total=+144; got=(347,52), paper=(181,74)) | MRAD-TF | I-AP | 66.3 | 72.5806 | team split, not paper-comparable |
| SDD | DIFFERS_FROM_PAPER (Δ_norm=+166, Δ_anom=-22, Δ_total=+144; got=(347,52), paper=(181,74)) | MRAD-FT | P-AUROC | 91.0 | 96.8515 | team split, not paper-comparable |
| SDD | DIFFERS_FROM_PAPER (Δ_norm=+166, Δ_anom=-22, Δ_total=+144; got=(347,52), paper=(181,74)) | MRAD-FT | PRO | 71.2 | 48.2712 | team split, not paper-comparable |
| SDD | DIFFERS_FROM_PAPER (Δ_norm=+166, Δ_anom=-22, Δ_total=+144; got=(347,52), paper=(181,74)) | MRAD-FT | I-AUROC | 83.8 | 95.7216 | team split, not paper-comparable |
| SDD | DIFFERS_FROM_PAPER (Δ_norm=+166, Δ_anom=-22, Δ_total=+144; got=(347,52), paper=(181,74)) | MRAD-FT | I-AP | 75.8 | 76.5252 | team split, not paper-comparable |
| SDD | DIFFERS_FROM_PAPER (Δ_norm=+166, Δ_anom=-22, Δ_total=+144; got=(347,52), paper=(181,74)) | MRAD-CLIP | P-AUROC | 93.0 | 94.4831 | team split, not paper-comparable |
| SDD | DIFFERS_FROM_PAPER (Δ_norm=+166, Δ_anom=-22, Δ_total=+144; got=(347,52), paper=(181,74)) | MRAD-CLIP | PRO | 72.0 | 64.6275 | team split, not paper-comparable |
| SDD | DIFFERS_FROM_PAPER (Δ_norm=+166, Δ_anom=-22, Δ_total=+144; got=(347,52), paper=(181,74)) | MRAD-CLIP | I-AUROC | 83.9 | 92.0583 | team split, not paper-comparable |
| SDD | DIFFERS_FROM_PAPER (Δ_norm=+166, Δ_anom=-22, Δ_total=+144; got=(347,52), paper=(181,74)) | MRAD-CLIP | I-AP | 76.2 | 67.4748 | team split, not paper-comparable |
| DAGM | DIFFERS_FROM_PAPER (Δ_norm=+4996, Δ_anom=-946, Δ_total=+4050; got=(6996,1054), paper=(2000,2000)) | MRAD-TF | P-AUROC | 86.9 | 86.6823 | team split, not paper-comparable |
| DAGM | DIFFERS_FROM_PAPER (Δ_norm=+4996, Δ_anom=-946, Δ_total=+4050; got=(6996,1054), paper=(2000,2000)) | MRAD-TF | PRO | 66.1 | 64.8608 | team split, not paper-comparable |
| DAGM | DIFFERS_FROM_PAPER (Δ_norm=+4996, Δ_anom=-946, Δ_total=+4050; got=(6996,1054), paper=(2000,2000)) | MRAD-TF | I-AUROC | 78.7 | 78.3789 | team split, not paper-comparable |
| DAGM | DIFFERS_FROM_PAPER (Δ_norm=+4996, Δ_anom=-946, Δ_total=+4050; got=(6996,1054), paper=(2000,2000)) | MRAD-TF | I-AP | 80.6 | 57.8225 | team split, not paper-comparable |
| DAGM | DIFFERS_FROM_PAPER (Δ_norm=+4996, Δ_anom=-946, Δ_total=+4050; got=(6996,1054), paper=(2000,2000)) | MRAD-FT | P-AUROC | 96.1 | 97.7135 | team split, not paper-comparable |
| DAGM | DIFFERS_FROM_PAPER (Δ_norm=+4996, Δ_anom=-946, Δ_total=+4050; got=(6996,1054), paper=(2000,2000)) | MRAD-FT | PRO | 74.9 | 57.247 | team split, not paper-comparable |
| DAGM | DIFFERS_FROM_PAPER (Δ_norm=+4996, Δ_anom=-946, Δ_total=+4050; got=(6996,1054), paper=(2000,2000)) | MRAD-FT | I-AUROC | 98.0 | 98.0944 | team split, not paper-comparable |
| DAGM | DIFFERS_FROM_PAPER (Δ_norm=+4996, Δ_anom=-946, Δ_total=+4050; got=(6996,1054), paper=(2000,2000)) | MRAD-FT | I-AP | 98.1 | 94.1118 | team split, not paper-comparable |
| DAGM | DIFFERS_FROM_PAPER (Δ_norm=+4996, Δ_anom=-946, Δ_total=+4050; got=(6996,1054), paper=(2000,2000)) | MRAD-CLIP | P-AUROC | 97.4 | 96.7261 | team split, not paper-comparable |
| DAGM | DIFFERS_FROM_PAPER (Δ_norm=+4996, Δ_anom=-946, Δ_total=+4050; got=(6996,1054), paper=(2000,2000)) | MRAD-CLIP | PRO | 90.3 | 90.9734 | team split, not paper-comparable |
| DAGM | DIFFERS_FROM_PAPER (Δ_norm=+4996, Δ_anom=-946, Δ_total=+4050; got=(6996,1054), paper=(2000,2000)) | MRAD-CLIP | I-AUROC | 98.4 | 98.4666 | team split, not paper-comparable |
| DAGM | DIFFERS_FROM_PAPER (Δ_norm=+4996, Δ_anom=-946, Δ_total=+4050; got=(6996,1054), paper=(2000,2000)) | MRAD-CLIP | I-AP | 98.6 | 94.6898 | team split, not paper-comparable |

## Table E.3 — Official Appendix C.6 Benchmark (`Liver CT`: `833/660 = 1,493` CT slices, image-only)

| Dataset | Split Status | Head | Metric | Paper App. C.6 (`0.1%`) | New Phase 1 (`4 dec` / `0.1%`) | Δ(New−Paper) |
|---|---|---|---|---:|---:|---:|
| Liver CT | MATCH_PAPER | MRAD-TF | I-AUROC | 66.3 | 60.011 / 60.0 | -6.289 |
| Liver CT | MATCH_PAPER | MRAD-TF | I-AP | 62.1 | 51.8948 / 51.9 | -10.2052 |
| Liver CT | MATCH_PAPER | MRAD-FT | I-AUROC | 67.0 | 64.8265 / 64.8 | -2.1735 |
| Liver CT | MATCH_PAPER | MRAD-FT | I-AP | 60.2 | 57.4864 / 57.5 | -2.7136 |
| Liver CT | MATCH_PAPER | MRAD-CLIP | I-AUROC | 67.5 | 64.8001 / 64.8 | -2.6999 |
| Liver CT | MATCH_PAPER | MRAD-CLIP | I-AP | 60.9 | 57.0132 / 57.0 | -3.8868 |

## Table E.4 — Exploratory Benchmark (`TN3K`: `0/614 = 614` ultrasound masks, `N/R` in MRAD paper)

| Dataset | Head | P-AUROC | P-F1-max | P-AP | P-AUPR | AUPRO@30 | PRO@30 (200-grid) | AUPRO@5 | Paper Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| TN3K | MRAD-TF | 69.0606 | 31.6049 | 21.7614 | 21.7614 | 38.001 | 37.3337 | 6.7505 | N/R (Exploratory Team PDF) |
| TN3K | MRAD-FT | 81.4295 | 47.29 | 45.8136 | 45.8136 | 55.8694 | 40.6497 | 21.3155 | N/R (Exploratory Team PDF) |
| TN3K | MRAD-CLIP | 80.1488 | 45.545 | 44.2023 | 44.2023 | 52.676 | 51.4096 | 20.3758 | N/R (Exploratory Team PDF) |
