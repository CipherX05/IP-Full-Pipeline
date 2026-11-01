TEST file: 395 peptides, 385 scored by APEX, 10 flagged ({'ok': 385, 'too_short': 10}). Flagged peptides are in no metric below.

| set | n | predictor | Spearman (95% interval) | Pearson | R2 (no recalibration) | RMSE | mean error (pred - true) |
|---|--:|---|--:|--:|--:|--:|--:|
| all scored | 385 | APEX PRIMARY | 0.015 (-0.09 to 0.12) | 0.030 | -1.094 | 1.401 | -0.994 |
| all scored | 385 | APEX E. coli (secondary) | 0.073 (-0.03 to 0.18) | 0.062 | -1.439 | 1.511 | -1.140 |
| all scored | 385 | our regressor | 0.671 (0.60 to 0.73) | 0.691 | 0.474 | 0.702 | 0.023 |
| length 8-15 | 132 | APEX PRIMARY | 0.384 (0.22 to 0.54) | 0.388 | -0.309 | 1.097 | -0.639 |
| length 8-15 | 132 | APEX E. coli (secondary) | 0.410 (0.24 to 0.56) | 0.407 | -0.508 | 1.178 | -0.783 |
| length 8-15 | 132 | our regressor | 0.710 (0.59 to 0.80) | 0.753 | 0.550 | 0.643 | 0.098 |
| length 16-30 | 173 | APEX PRIMARY | 0.135 (-0.02 to 0.28) | 0.023 | -1.072 | 1.312 | -0.925 |
| length 16-30 | 173 | APEX E. coli (secondary) | 0.205 (0.05 to 0.35) | 0.080 | -1.403 | 1.413 | -1.060 |
| length 16-30 | 173 | our regressor | 0.575 (0.46 to 0.68) | 0.622 | 0.383 | 0.716 | 0.050 |
| length 31-50 | 80 | APEX PRIMARY | -0.157 (-0.37 to 0.07) | -0.209 | -4.430 | 1.931 | -1.730 |
| length 31-50 | 80 | APEX E. coli (secondary) | -0.146 (-0.36 to 0.08) | -0.208 | -5.384 | 2.094 | -1.903 |
| length 31-50 | 80 | our regressor | 0.538 (0.36 to 0.68) | 0.459 | 0.158 | 0.761 | -0.161 |

Our regressor on all 395 TEST peptides (recorded): R2 0.5143, PCC 0.7197, RMSE 0.6970.
