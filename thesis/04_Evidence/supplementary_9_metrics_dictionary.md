# Supplementary metrics for Appendix A

The main tables report I-AUROC, I-AP, P-AUROC, P-AP and AUPRO@30. The CSV supplies the other nine metrics and their available sample standard deviations. Together the two sources cover the 14 metrics computed by the evaluator.

## Coverage

The 471 rows come from the complete benchmark summary. Of these, 455 carry the `canonical` test-set label and 16 use different test sets. The latter document historical runs. Restrict direct comparisons to matching protocols, variants, test sets and draws. A canonical test set alone does not establish that a row was selected for a main table.

The file contains 3,153 reported metric values and 1,395 standard deviations, or 4,548 populated numeric cells across the 18 metric and SD columns. Metadata is excluded from these counts. Empty metric cells indicate unavailable or undefined results. A recorded zero is an observed value.

| Metric | Values | SDs | Definition |
| --- | ---: | ---: | --- |
| `I-AUPR` | 387 | 180 | Area under the image precision–recall curve using trapezoidal integration. |
| `I-F1max` | 387 | 180 | Highest F1 score across image decision thresholds. |
| `I-TPR@1%FPR` | 387 | 180 | Highest image true-positive rate at a false-positive rate of at most 1%. |
| `I-TPR@5%FPR` | 387 | 180 | Highest image true-positive rate at a false-positive rate of at most 5%. |
| `P-AUPR` | 321 | 135 | Area under the pixel precision–recall curve using trapezoidal integration. |
| `P-F1max` | 321 | 135 | Highest F1 score across pixel decision thresholds. |
| `P-PRarea-adeval` | 321 | 135 | Pixel precision–recall area using the adeval 1.1.0 grid of 1,001 thresholds. This differs from average precision. |
| `AUPRO@5` | 321 | 135 | Average per-region overlap integrated up to 5% pixel false-positive rate and divided by 0.05. Regions use 8-connectivity. |
| `PRO@30-MRADgrid` | 321 | 135 | MRAD’s overlap score on a 200-step threshold grid. Keep false-positive rates below 0.30, rescale their range to [0, 1] and integrate by trapezoids. This differs from exact AUPRO@30. |
| **Total** | **3,153** | **1,395** | |

## Reading a row

- `source`, `variant`, `dataset` and `shots` identify the method family, configuration, dataset and stored shot field. Read the variant to distinguish the zero-shot and transductive settings. Some transductive records also store zero in `shots`.
- `seeds` lists the run identifiers recorded in the summary. `n_seeds` counts all of them. `n_seeds_image` and `n_seeds_pixel` count those with any available result at the corresponding level. These identifiers need not be training seeds.
- `n_classes` counts class records per seed. A metric may use fewer classes when undefined. `testset` records test-set agreement and `evaluator_version` preserves all reported evaluator versions for the row.
- For each metric, average the defined class scores per seed and then average the resulting seed means. Metric values are percentages. The `_sd` column gives the sample standard deviation of available seed means in percentage points, using a divisor of n − 1. It is blank with fewer than two defined seed means. For the standard few-shot protocol it measures variability across reference draws.

## Source and reproducibility

[DefectLens benchmark summary](https://github.com/Ahmed-Elghazaly/defectlens-bench/blob/216ed53a8069673850cc89fcc9ad4dd6cbac2384/benchmark/summary.csv) at revision `216ed53a8069673850cc89fcc9ad4dd6cbac2384`. The CSV preserves source values, blanks and row order at the published six-decimal precision. Definitions follow [metrics.py](https://github.com/Ahmed-Elghazaly/defectlens-bench/blob/216ed53a8069673850cc89fcc9ad4dd6cbac2384/src/defectlens_bench/eval/metrics.py) and aggregation follows [score.py](https://github.com/Ahmed-Elghazaly/defectlens-bench/blob/216ed53a8069673850cc89fcc9ad4dd6cbac2384/src/defectlens_bench/eval/score.py).

Source summary SHA-256 (original bytes) `37443622835b51cdcb00e47e1d691aa3c259a8dd3063c7de4dc08233563bceae`  
Supplement SHA-256 (UTF-8, CRLF) `2c9abf544068f0a318cf631e8c9d9fca5e9543b3d853abe9ea56c340d4601190`
