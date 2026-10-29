# V1, V2 and random-edit candidates ranked by G = sqrt(Sa) * sqrt(Sb) (cheap tools and the regressor only)

| quantity | V1 (VAE, de novo) | V2 (ESM2 edits, saved run) | Random edits (saved run) |
|---|--:|--:|--:|
| candidates | 1000 | 1000 | 1000 |
| distinct sources (seeds): top 20 / all | n/a (de novo, no seed) | 7 / 100 | 11 / 100 |
| distinct nearest-TRAIN peptides: top 20 / all | 20 / 612 | 7 / 109 | 11 / 104 |
| pmic_pred, top 20: mean / median | -0.177 / -0.240 | 0.693 / 0.454 | 0.421 / 0.385 |
| pmic_pred, all 1,000: mean / median | -1.044 / -0.985 | -0.270 / -0.330 | -0.307 / -0.340 |
| Sa, Sb: mean over all 1,000 | 0.052 / 0.553 | 0.211 / 0.641 | 0.199 / 0.626 |
| tox_flag (ToxinPred 3 >= 0.38): top 20 | 11 of 20 (0.550) | 6 of 20 (0.300) | 8 of 20 (0.400) |
| tox_flag: all 1,000 | 289 of 1000 (0.289) | 350 of 1000 (0.350) | 334 of 1000 (0.334) |
| nearest-TRAIN identity, top 20: min / median / max | 0.211 / 0.440 / 0.865 | 0.882 / 0.944 / 0.962 | 0.909 / 0.944 / 0.960 |
| nearest-TRAIN identity, all 1,000: min / q25 / median / q75 / max | 0.133 / 0.250 / 0.333 / 0.440 / 0.958 | 0.867 / 0.933 / 0.944 / 0.958 / 0.977 | 0.867 / 0.933 / 0.944 / 0.958 / 0.977 |
| share of all 1,000 with nearest-TRAIN identity <0.4 | 0.639 | 0.000 | 0.000 |
| share of all 1,000 with nearest-TRAIN identity 0.4-0.6 | 0.287 | 0.000 | 0.000 |
| share of all 1,000 with nearest-TRAIN identity 0.6-0.8 | 0.053 | 0.000 | 0.000 |
| share of all 1,000 with nearest-TRAIN identity >=0.8 | 0.021 | 1.000 | 1.000 |

## Where the candidates lie on the scale on which the regressor's reliability was measured (TEST file, same bins)

| nearest-TRAIN identity | TEST peptides | regressor R2 | RMSE | V1 share | V2 share | random share |
|---|--:|--:|--:|--:|--:|--:|
| <0.4 | 95 | 0.320 | 0.809 | 0.639 | 0.000 | 0.000 |
| 0.4-0.6 | 44 | 0.350 | 0.862 | 0.287 | 0.000 | 0.000 |
| 0.6-0.8 | 65 | 0.548 | 0.613 | 0.053 | 0.000 | 0.000 |
| >=0.8 | 191 | 0.621 | 0.617 | 0.021 | 1.000 | 1.000 |

All 395 TEST peptides: R2 0.514, RMSE 0.697.

Selection (Sa, and so G) and evaluation (pmic_pred) use the SAME regressor. No review step, no structure step and no independent predictor was used, so these rankings and means are not evidence about activity, and no claim of V1 vs V2 vs random is supported.
