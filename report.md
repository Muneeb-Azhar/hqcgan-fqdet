# HQCGAN re-run: results

Primary endpoint (declared before running): AUC, `shared_others` protocol, HQCGAN vs matched.

## Model size and cost

| Arm | D params | D head params | s / epoch (mean) |
| --- | --- | --- | --- |
| bottleneck | 1,052,505 | 393,241 | 42.4 |
| classical | 724,801 | 65,537 | 42.2 |
| hqcgan | 1,052,517 | 393,253 | 47.2 |
| matched | 1,052,547 | 393,283 | 42.3 |

## Protocol: own

| Arm | Seeds | AUC mean ± SD [95% CI] | Acc mean ± SD [95% CI] |
| --- | --- | --- | --- |
| classical | 10 | 0.9218 ± 0.0362 [0.8959, 0.9478] | 0.7830 ± 0.0985 [0.7125, 0.8535] |
| bottleneck | 10 | 0.9779 ± 0.0120 [0.9693, 0.9864] | 0.9152 ± 0.0317 [0.8926, 0.9379] |
| matched | 10 | 0.9431 ± 0.0592 [0.9008, 0.9855] | 0.8686 ± 0.0552 [0.8291, 0.9081] |
| hqcgan | 10 | 0.9872 ± 0.0102 [0.9798, 0.9945] | 0.9515 ± 0.0336 [0.9275, 0.9756] |

| AUC: A vs B | Mean diff [95% bootstrap CI] | A wins / pairs | Wilcoxon p (Holm) | Within ±0.01 |
| --- | --- | --- | --- | --- |
| hqcgan vs matched | +0.0440 [+0.0183, +0.0858] | 10/10 | 0.0078 | no |
| hqcgan vs bottleneck | +0.0093 [+0.0014, +0.0173] | 8/10 | 0.0645 | no |
| hqcgan vs classical | +0.0653 [+0.0499, +0.0819] | 10/10 | 0.0078 | no |
| bottleneck vs classical | +0.0560 [+0.0364, +0.0789] | 10/10 | 0.0078 | no |

## Protocol: shared_all

| Arm | Seeds | AUC mean ± SD [95% CI] | Acc mean ± SD [95% CI] |
| --- | --- | --- | --- |
| classical | 10 | 0.8647 ± 0.0740 [0.8118, 0.9177] | 0.7506 ± 0.0654 [0.7038, 0.7974] |
| bottleneck | 10 | 0.9282 ± 0.0169 [0.9161, 0.9403] | 0.8424 ± 0.0307 [0.8205, 0.8644] |
| matched | 10 | 0.9272 ± 0.0604 [0.8840, 0.9704] | 0.8522 ± 0.0605 [0.8089, 0.8955] |
| hqcgan | 10 | 0.7856 ± 0.0903 [0.7210, 0.8501] | 0.6604 ± 0.0915 [0.5950, 0.7259] |

| AUC: A vs B | Mean diff [95% bootstrap CI] | A wins / pairs | Wilcoxon p (Holm) | Within ±0.01 |
| --- | --- | --- | --- | --- |
| hqcgan vs matched | -0.1416 [-0.2105, -0.0756] | 1/10 | 0.0117 | no |
| hqcgan vs bottleneck | -0.1426 [-0.1973, -0.0923] | 0/10 | 0.0078 | no |
| hqcgan vs classical | -0.0792 [-0.1451, -0.0204] | 3/10 | 0.0273 | no |
| bottleneck vs classical | +0.0635 [+0.0265, +0.1211] | 10/10 | 0.0078 | no |

## Protocol: shared_others

| Arm | Seeds | AUC mean ± SD [95% CI] | Acc mean ± SD [95% CI] |
| --- | --- | --- | --- |
| classical | 10 | 0.8633 ± 0.0752 [0.8095, 0.9171] | 0.7517 ± 0.0653 [0.7050, 0.7984] |
| bottleneck | 10 | 0.9269 ± 0.0175 [0.9144, 0.9394] | 0.8407 ± 0.0311 [0.8185, 0.8630] |
| matched | 10 | 0.9268 ± 0.0604 [0.8836, 0.9700] | 0.8518 ± 0.0602 [0.8087, 0.8949] |
| hqcgan | 10 | 0.7804 ± 0.0925 [0.7142, 0.8466] | 0.6569 ± 0.0925 [0.5907, 0.7231] |

| AUC: A vs B | Mean diff [95% bootstrap CI] | A wins / pairs | Wilcoxon p (Holm) | Within ±0.01 |
| --- | --- | --- | --- | --- |
| hqcgan vs matched | -0.1464 [-0.2166, -0.0792] | 1/10 | 0.0117 | no |
| hqcgan vs bottleneck | -0.1465 [-0.2023, -0.0950] | 0/10 | 0.0078 | no |
| hqcgan vs classical | -0.0829 [-0.1505, -0.0230] | 3/10 | 0.0273 | no |
| bottleneck vs classical | +0.0635 [+0.0259, +0.1221] | 10/10 | 0.0078 | no |

## Protocol: external

| Arm | Seeds | AUC mean ± SD [95% CI] | Acc mean ± SD [95% CI] |
| --- | --- | --- | --- |
| classical | 10 | 0.4403 ± 0.0248 [0.4225, 0.4580] | 0.4725 ± 0.0100 [0.4653, 0.4796] |
| bottleneck | 10 | 0.4401 ± 0.0248 [0.4223, 0.4579] | 0.4824 ± 0.0111 [0.4745, 0.4904] |
| matched | 10 | 0.4324 ± 0.0315 [0.4099, 0.4550] | 0.4705 ± 0.0158 [0.4592, 0.4818] |
| hqcgan | 10 | 0.4504 ± 0.0283 [0.4302, 0.4707] | 0.4870 ± 0.0087 [0.4808, 0.4932] |

| AUC: A vs B | Mean diff [95% bootstrap CI] | A wins / pairs | Wilcoxon p (Holm) | Within ±0.01 |
| --- | --- | --- | --- | --- |
| hqcgan vs matched | +0.0180 [-0.0009, +0.0412] | 8/10 | 0.6406 | no |
| hqcgan vs bottleneck | +0.0103 [-0.0115, +0.0297] | 6/10 | 0.8262 | no |
| hqcgan vs classical | +0.0102 [-0.0146, +0.0354] | 7/10 | 1.0000 | no |
| bottleneck vs classical | -0.0002 [-0.0212, +0.0218] | 6/10 | 1.0000 | no |

Note: with 10 seeds the smallest possible two-sided Wilcoxon p is about 0.002; with 3 seeds it is 0.25,
so a 3-seed pilot can show direction and spread but cannot reach significance.