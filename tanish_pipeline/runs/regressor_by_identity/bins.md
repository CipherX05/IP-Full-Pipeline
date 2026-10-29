TEST file, n = 395. R2 = 1 - SSE / SST with the label mean inside the bin.

| nearest-TRAIN identity | n | R2 | PCC | RMSE | MAE | mean error (pred - true) | label sd | note |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| <0.4 | 95 | 0.320 | 0.571 | 0.809 | 0.586 | 0.073 | 0.986 |  |
| 0.4-0.6 | 44 | 0.350 | 0.605 | 0.862 | 0.610 | 0.061 | 1.081 |  |
| 0.6-0.8 | 65 | 0.548 | 0.748 | 0.613 | 0.486 | -0.015 | 0.919 |  |
| >=0.8 | 191 | 0.621 | 0.789 | 0.617 | 0.365 | 0.010 | 1.004 |  |
| all | 395 | 0.514 | 0.720 | 0.697 | 0.465 | 0.027 | 1.001 |  |

Overall row equals the recorded test scores (R2 0.5143, PCC 0.7197, RMSE 0.697): True.
