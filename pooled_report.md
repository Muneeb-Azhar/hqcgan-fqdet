# Pooled-generator training (leave-one-generator-family-out)

Complete seeds per arm: {'bottleneck': 10, 'classical': 10, 'hqcgan': 10, 'matched': 10}

| Arm | Adversarial, unseen families | Pooled, same test families | Pooled, all 4 held-out | Adversarial, external | Pooled, external |
| --- | --- | --- | --- | --- | --- |
| classical | 0.859 ± 0.074 | 0.537 ± 0.011 | 0.561 ± 0.010 | 0.440 ± 0.025 | 0.463 ± 0.003 |
| bottleneck | 0.934 ± 0.017 | 0.564 ± 0.009 | 0.551 ± 0.008 | 0.440 ± 0.025 | 0.454 ± 0.009 |
| matched | 0.933 ± 0.057 | 0.548 ± 0.018 | 0.553 ± 0.014 | 0.432 ± 0.031 | 0.454 ± 0.011 |
| hqcgan | 0.748 ± 0.097 | 0.581 ± 0.014 | 0.570 ± 0.011 | 0.450 ± 0.028 | 0.458 ± 0.005 |

## Paired tests (AUC)

| Block | A vs B | Mean diff [95% CI] | A wins | Wilcoxon p (Holm) |
| --- | --- | --- | --- | --- |
| A_pooled_vs_adversarial_unseen | classical pooled vs classical adversarial | -0.321 [-0.356, -0.269] | 0/10 | 0.0078 |
| A_pooled_vs_adversarial_unseen | bottleneck pooled vs bottleneck adversarial | -0.369 [-0.378, -0.359] | 0/10 | 0.0078 |
| A_pooled_vs_adversarial_unseen | matched pooled vs matched adversarial | -0.385 [-0.417, -0.343] | 0/10 | 0.0078 |
| A_pooled_vs_adversarial_unseen | hqcgan pooled vs hqcgan adversarial | -0.167 [-0.223, -0.108] | 1/10 | 0.0078 |
| A_pooled_vs_adversarial_external | classical pooled vs classical adversarial | +0.022 [+0.007, +0.038] | 7/10 | 0.2578 |
| A_pooled_vs_adversarial_external | bottleneck pooled vs bottleneck adversarial | +0.014 [+0.001, +0.025] | 8/10 | 0.2578 |
| A_pooled_vs_adversarial_external | matched pooled vs matched adversarial | +0.022 [+0.005, +0.039] | 7/10 | 0.2578 |
| A_pooled_vs_adversarial_external | hqcgan pooled vs hqcgan adversarial | +0.008 [-0.010, +0.024] | 6/10 | 0.4922 |
| B_pooled_unseen | hqcgan vs matched | +0.017 [+0.003, +0.030] | 8/10 | 0.0977 |
| B_pooled_unseen | hqcgan vs bottleneck | +0.019 [+0.009, +0.029] | 9/10 | 0.0410 |
| B_pooled_unseen | hqcgan vs classical | +0.009 [-0.001, +0.020] | 8/10 | 0.1309 |
| B_pooled_external | hqcgan vs matched | +0.004 [-0.002, +0.009] | 8/10 | 0.3867 |
| B_pooled_external | hqcgan vs bottleneck | +0.004 [-0.001, +0.009] | 7/10 | 0.3867 |
| B_pooled_external | hqcgan vs classical | -0.005 [-0.007, -0.002] | 1/10 | 0.0293 |

## Pooled detectors: mean AUC by held-out family

| Arm | classical | bottleneck | matched | hqcgan |
| --- | --- | --- | --- | --- |
| classical | 0.631 | 0.514 | 0.588 | 0.511 |
| bottleneck | 0.619 | 0.509 | 0.570 | 0.504 |
| matched | 0.609 | 0.513 | 0.570 | 0.522 |
| hqcgan | 0.612 | 0.562 | 0.569 | 0.537 |