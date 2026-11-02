# Per-loop summaries

| version | loop | cand. | pmic_pred all mean | kept mean | mean r kept | nn-TRAIN < 0.6 (all 1,000) | flag all / shortlist / kept | distinct seeds (roots) / nearest-TRAIN in kept | Gemini failed / calls | Qwen failed | seconds (cheap / ESMFold / review / round) |
|---|--:|--:|--:|--:|--:|--:|---|---|--:|--:|---|
| v1 | 1 | 1000 | -1.08 | -0.38 | 0.235 | 91.8% | 0.30 / 0.33 / 8 of 20 | n/a / 19 | 23 / 40 (57%) **MARKED** | 0 / 20 | 37 / 319 / 1943 / 2300 |
| v1 | 2 | 1000 | -0.92 | 0.10 | 0.307 | 80.2% | 0.34 / 0.50 / 12 of 20 | n/a / 13 | 40 / 40 (100%) **MARKED** | 0 / 20 | 36 / 319 / 1697 / 2053 |
| v1 | 3 | 1000 | -0.64 | 0.38 | 0.257 | 69.9% | 0.47 / 0.61 / 14 of 20 | n/a / 12 | 40 / 40 (100%) **MARKED** | 0 / 20 | 44 / 420 / 2415 / 2879 |
| v2 | 1 | 1000 | -0.27 | 0.53 | 0.489 | 0.0% | 0.35 / 0.41 / 7 of 20 | 10 (10) / 10 | 40 / 40 (100%) **MARKED** | 0 / 20 | 80 / 474 / 2206 / 2760 |
| v2 | 2 | 1000 | -0.61 | 0.81 | 0.545 | 0.0% | 0.34 / 0.33 / 3 of 20 | 5 (1) / 1 | 40 / 40 (100%) **MARKED** | 0 / 20 | 81 / 472 / 1836 / 2389 |
| v2 | 3 | 1000 | -0.74 | 0.91 | 0.642 | 0.0% | 0.29 / 0.15 / 1 of 20 | 11 (1) / 1 | 40 / 40 (100%) **MARKED** | 0 / 20 | 77 / 418 / 1849 / 2344 |


## V1: the 20 kept computational candidates after loop 3

| # | sequence | lineage | len | charge | pmic_pred | Sa | Sb | tox ML | tox hybrid | flag | nn-TRAIN | pLDDT | Sc (repeats) | r | APEX |
|--:|---|---|--:|--:|--:|--:|--:|--:|--:|---|--:|--:|---|--:|--:|
| 1 | GFGCNGPWSEDDLRCHNRCKSIKGYKGGYCAKGGFVCKCYN | de novo | 41 | +4 | 0.92 | 0.65 | 0.71 | 0.81 | 0.81 | True | 0.90 | 0.82 | 0.00 (+0.00, +0.00) | 0.319 | -2.20 |
| 2 | GFGCNGPWNEDDLRCHNHCKSIKGYKGGYCAKGGFVCKCYR | de novo | 41 | +4 | 0.83 | 0.59 | 0.75 | 0.82 | 0.82 | True | 0.95 | 0.76 | 0.00 (+0.00, +0.00) | 0.314 | -2.19 |
| 3 | GFGCNGPWNEDDLRCHNHCKSIKGYKGGYCAKGGFACKCY | de novo | 40 | +3 | 0.60 | 0.48 | 0.76 | 0.80 | 0.80 | True | 0.97 | 0.73 | 0.00 (+0.00, +0.00) | 0.283 | -2.19 |
| 4 | GFGCPFNQGQSCHAHCSSIGRRGGYCDGFLKRTCACYNR | de novo | 39 | +4 | 0.44 | 0.39 | 0.88 | 0.77 | 0.27 | False | 0.74 | 0.75 | 0.00 (+0.00, +0.00) | 0.276 | -2.24 |
| 5 | GFGCPFNEDQCHRQGHCLRIRRYCGGGGKGNVACVCYR | de novo | 38 | +4 | 0.39 | 0.37 | 0.88 | 0.77 | 0.77 | True | 0.50 | 0.46 | 0.00 (+0.00, +0.00) | 0.267 | -2.21 |
| 6 | GFGCNGPWNEDDLRCHNHCKSIKGYKGGYCAKGGFVCKCYS | de novo | 41 | +3 | 0.57 | 0.45 | 0.71 | 0.82 | 0.82 | True | 0.95 | 0.75 | 0.00 (+0.00, +0.00) | 0.266 | -2.20 |
| 7 | GFFGCPFNQGGCHRHCQSIRRRGGYCDGFLRTKCFCY | de novo | 37 | +5 | 0.33 | 0.33 | 0.92 | 0.79 | 0.28 | False | 0.78 | 0.81 | 0.00 (+0.00, +0.00) | 0.261 | -2.22 |
| 8 | GFGCPFNQGQCHQHCRSISRSGGYCDGFLKTRCVCYR | de novo | 37 | +4 | 0.30 | 0.33 | 0.89 | 0.78 | 0.78 | True | 0.89 | 0.84 | 0.00 (+0.00, +0.00) | 0.253 | -2.23 |
| 9 | FFGCNGPWNMDDLRCHNHCKSIGKGYKGGYCAKGGFVCKCY | de novo | 41 | +4 | 0.57 | 0.45 | 0.64 | 0.80 | 0.80 | True | 0.90 | 0.76 | 0.00 (+0.00, +0.00) | 0.253 | -2.20 |
| 10 | CVRVNRCRGFCRNLRTACVRYR | de novo | 22 | +7 | 0.23 | 0.39 | 0.73 | 0.78 | 0.78 | True | 0.27 | 0.46 | 0.00 (+0.00, +0.00) | 0.250 | -2.07 |
| 11 | GFGCNGPWGEDDLRRQCHRHCKSIKGKKGGYCAKGGFACKCY | de novo | 42 | +6 | 0.39 | 0.35 | 0.80 | 0.81 | 0.81 | True | 0.81 | 0.73 | 0.00 (+0.00, +0.00) | 0.249 | -2.17 |
| 12 | GFGCPGNQGQCHAHCSSIRRRGGYCAGFLKTGCVCYR | de novo | 37 | +5 | 0.17 | 0.27 | 0.99 | 0.81 | 0.32 | False | 0.86 | 0.82 | 0.00 (+0.00, +0.00) | 0.244 | -2.22 |
| 13 | GFGCPFNQGQCHQHCRSISRSRGGYCDGFLKTRCVCY | de novo | 37 | +4 | 0.24 | 0.30 | 0.90 | 0.78 | 0.78 | True | 0.84 | 0.78 | 0.00 (+0.00, +0.00) | 0.243 | -2.22 |
| 14 | GAGCPFNQGQCHQHCLSIRRRGGYCAGFLKTRCVCYR | de novo | 37 | +6 | 0.27 | 0.31 | 0.84 | 0.76 | 0.26 | False | 0.92 | 0.80 | 0.00 (+0.00, +0.00) | 0.240 | -2.21 |
| 15 | GAGCPFNQGRCHHQSCKRIRRVRGYCDGFAKTCCAVCYG | de novo | 39 | +6 | 0.24 | 0.29 | 0.90 | 0.80 | 0.80 | True | 0.64 | 0.59 | 0.00 (+0.00, +0.00) | 0.239 | -2.21 |
| 16 | ACVRGCYCFRGFPRCCRKR | de novo | 19 | +6 | -0.06 | 0.28 | 0.91 | 0.90 | 0.90 | True | 0.37 | 0.50 | 0.00 (+0.00, +0.00) | 0.237 | -2.14 |
| 17 | GFNCPFNQGQCHSHCQSIGRRGGYCGGSLKTCTCYRN | de novo | 37 | +4 | 0.30 | 0.33 | 0.77 | 0.68 | 0.18 | False | 0.78 | 0.77 | 0.00 (+0.00, +0.00) | 0.237 | -2.23 |
| 18 | GFGCNGPWNEDDLRCHNHCKSIKKYKGGYCAKGGFVCKCY | de novo | 40 | +4 | 0.33 | 0.32 | 0.78 | 0.83 | 0.83 | True | 0.97 | 0.75 | 0.00 (+0.00, +0.00) | 0.237 | -2.18 |
| 19 | GFGCPFNQGQCHKHCQSIRRRGGFCDGFLRTRCVCYR | de novo | 37 | +6 | 0.20 | 0.27 | 0.93 | 0.82 | 0.32 | False | 0.92 | 0.81 | 0.00 (+0.00, +0.00) | 0.236 | -2.21 |
| 20 | GFGCNGPWNEDDLQQRCHRHCRSIKGYRGGYCAKGGFVCKCY | de novo | 42 | +4 | 0.35 | 0.32 | 0.77 | 0.81 | 0.81 | True | 0.86 | 0.72 | 0.00 (+0.00, +0.00) | 0.234 | -2.19 |

## V2: the 20 kept computational candidates after loop 3

| # | sequence | seed → edits (root seed edits) | len | charge | pmic_pred | Sa | Sb | tox ML | tox hybrid | flag | nn-TRAIN | pLDDT | Sc (repeats) | r | APEX |
|--:|---|---|--:|--:|--:|--:|--:|--:|--:|---|--:|--:|---|--:|--:|
| 1 | SFIKSSLKLIKSLVLIK | SSIKSSLKLIKSLVLIK → S2F (SFIKRSLKLIKSLVLIK: R5S) | 17 | +4 | 1.08 | 0.86 | 0.80 | 0.67 | 0.17 | False | 0.94 | 0.81 | 0.56 (+0.56, +0.57) | 0.689 | -1.37 |
| 2 | SFIKLSLKLIKSLLLIK | SFIKLSLKLIKSLNLIK → N14L (SFIKRSLKLIKSLVLIK: R5L;V14L) | 17 | +4 | 1.03 | 0.84 | 0.82 | 0.77 | 0.27 | False | 0.88 | 0.84 | 0.56 (+0.54, +0.58) | 0.688 | -1.35 |
| 3 | SKILKSLKLIKSLVLIK | SKIKKSLKLIKSLVLIK → K4L (SFIKRSLKLIKSLVLIK: F2K;K4L;R5K) | 17 | +5 | 1.16 | 0.88 | 0.77 | 0.78 | 0.28 | False | 0.82 | 0.82 | 0.57 (+0.61, +0.54) | 0.687 | -1.26 |
| 4 | SLIKSLLKLIKSLVLIK | SLIKSSLKLIKSLVLIK → S6L (SFIKRSLKLIKSLVLIK: F2L;R5S;S6L) | 17 | +4 | 0.94 | 0.82 | 0.86 | 0.79 | 0.28 | False | 0.82 | 0.80 | 0.47 (+0.43, +0.51) | 0.659 | -1.32 |
| 5 | SKIKLSLLLIKSLVLIK | SKIKLSLKLIKSLVLIK → K8L (SFIKRSLKLIKSLVLIK: F2K;R5L;K8L) | 17 | +4 | 0.97 | 0.83 | 0.75 | 0.69 | 0.18 | False | 0.82 | 0.81 | 0.56 (+0.56, +0.57) | 0.655 | -1.34 |
| 6 | SKIKISLLLIKSLVLIK | SKIKISLKLIKSLVLIK → K8L (SFIKRSLKLIKSLVLIK: F2K;R5I;K8L) | 17 | +4 | 0.95 | 0.82 | 0.75 | 0.73 | 0.23 | False | 0.82 | 0.79 | 0.57 (+0.61, +0.54) | 0.654 | -1.34 |
| 7 | SFIKLSLKLIKSLILIK | SFIKLSLKLIKSLNLIK → N14I (SFIKRSLKLIKSLVLIK: R5L;V14I) | 17 | +4 | 1.02 | 0.84 | 0.82 | 0.76 | 0.26 | False | 0.88 | 0.83 | 0.47 (+0.43, +0.51) | 0.652 | -1.36 |
| 8 | SKIKSSLKLIKSLVLIK | SSIKSSLKLIKSLVLIK → S2K (SFIKRSLKLIKSLVLIK: F2K;R5S) | 17 | +5 | 0.89 | 0.80 | 0.77 | 0.70 | 0.20 | False | 0.88 | 0.81 | 0.56 (+0.54, +0.58) | 0.651 | -1.38 |
| 9 | SLIKLSLKLIKSLILIK | SLIKLSLKLIKSLVLIK → V14I (SFIKRSLKLIKSLVLIK: F2L;R5L;V14I) | 17 | +4 | 0.83 | 0.78 | 0.87 | 0.80 | 0.30 | False | 0.82 | 0.84 | 0.47 (+0.43, +0.51) | 0.646 | -1.28 |
| 10 | SLIKSFLKLIKSLVLIK | SLIKSSLKLIKSLVLIK → S6F (SFIKRSLKLIKSLVLIK: F2L;R5S;S6F) | 17 | +4 | 1.28 | 0.91 | 0.87 | 0.72 | 0.23 | False | 0.82 | 0.81 | 0.35 (+0.39, +0.32) | 0.640 | -1.35 |
| 11 | SLIKLSLKLIKSLNLIK | SLIKRSLKLIKSLNLIK → R5L (SFIKRSLKLIKSLVLIK: F2L;R5L;V14N) | 17 | +4 | 0.65 | 0.70 | 0.84 | 0.77 | 0.27 | False | 0.82 | 0.83 | 0.56 (+0.56, +0.57) | 0.636 | -1.34 |
| 12 | SKIKKSLKLIKSLILIK | SKIKRSLKLIKSLILIK → R5K (SFIKRSLKLIKSLVLIK: F2K;R5K;V14I) | 17 | +6 | 0.78 | 0.75 | 0.77 | 0.80 | 0.29 | False | 0.82 | 0.82 | 0.56 (+0.54, +0.58) | 0.631 | -1.33 |
| 13 | SFIKLSLKLIKSLKLIK | SFIKLSLKLIKSLNLIK → N14K (SFIKRSLKLIKSLVLIK: R5L;V14K) | 17 | +5 | 0.61 | 0.67 | 0.85 | 0.81 | 0.32 | False | 0.88 | 0.83 | 0.57 (+0.61, +0.54) | 0.631 | -1.32 |
| 14 | SSIIKSLKLIKSLVLIK | SSIKKSLKLIKSLVLIK → K4I (SFIKRSLKLIKSLVLIK: F2S;K4I;R5K) | 17 | +4 | 0.75 | 0.75 | 0.75 | 0.63 | 0.13 | False | 0.82 | 0.82 | 0.57 (+0.61, +0.54) | 0.624 | -1.44 |
| 15 | SKIKISLILIKSLVLIK | SKIKISLKLIKSLVLIK → K8I (SFIKRSLKLIKSLVLIK: F2K;R5I;K8I) | 17 | +4 | 0.97 | 0.83 | 0.67 | 0.62 | 0.12 | False | 0.82 | 0.78 | 0.57 (+0.61, +0.54) | 0.621 | -1.34 |
| 16 | SLIKSILKLIKSLVLIK | SLIKSSLKLIKSLVLIK → S6I (SFIKRSLKLIKSLVLIK: F2L;R5S;S6I) | 17 | +4 | 0.97 | 0.83 | 0.87 | 0.70 | 0.20 | False | 0.82 | 0.79 | 0.37 (+0.50, +0.24) | 0.620 | -1.30 |
| 17 | SFIIKSLKLIKSLNLIK | SFIKKSLKLIKSLNLIK → K4I (SFIKRSLKLIKSLVLIK: K4I;R5K;V14N) | 17 | +4 | 0.89 | 0.80 | 0.76 | 0.63 | 0.63 | True | 0.82 | 0.82 | 0.49 (+0.57, +0.40) | 0.619 | -1.42 |
| 18 | SSILKSLKLIKSLVLIK | SSIKKSLKLIKSLVLIK → K4L (SFIKRSLKLIKSLVLIK: F2S;K4L;R5K) | 17 | +4 | 0.74 | 0.74 | 0.74 | 0.71 | 0.21 | False | 0.82 | 0.82 | 0.56 (+0.56, +0.57) | 0.616 | -1.44 |
| 19 | SKIIKSLKLIKSLVLIK | SKIKKSLKLIKSLVLIK → K4I (SFIKRSLKLIKSLVLIK: F2K;K4I;R5K) | 17 | +5 | 1.20 | 0.89 | 0.79 | 0.69 | 0.20 | False | 0.82 | 0.82 | 0.37 (+0.50, +0.24) | 0.613 | -1.25 |
| 20 | SLIKLSLKLIKSLSLIK | SLIKLSLKLIKSLVLIK → V14S (SFIKRSLKLIKSLVLIK: F2L;R5L;V14S) | 17 | +4 | 0.54 | 0.64 | 0.85 | 0.78 | 0.28 | False | 0.82 | 0.82 | 0.56 (+0.54, +0.58) | 0.612 | -1.25 |

## Combined: the kept candidates of the last loop of both versions, tox_flag False first, then by r

| # | version | rank in version | sequence | len | charge | flag | tox hybrid | r | pmic_pred | nn-TRAIN | pLDDT | APEX |
|--:|---|--:|---|--:|--:|---|--:|--:|--:|--:|--:|--:|
| 1 | v2 | 1 | SFIKSSLKLIKSLVLIK | 17 | +4 | False | 0.17 | 0.689 | 1.08 | 0.94 | 0.81 | -1.37 |
| 2 | v2 | 2 | SFIKLSLKLIKSLLLIK | 17 | +4 | False | 0.27 | 0.688 | 1.03 | 0.88 | 0.84 | -1.35 |
| 3 | v2 | 3 | SKILKSLKLIKSLVLIK | 17 | +5 | False | 0.28 | 0.687 | 1.16 | 0.82 | 0.82 | -1.26 |
| 4 | v2 | 4 | SLIKSLLKLIKSLVLIK | 17 | +4 | False | 0.28 | 0.659 | 0.94 | 0.82 | 0.80 | -1.32 |
| 5 | v2 | 5 | SKIKLSLLLIKSLVLIK | 17 | +4 | False | 0.18 | 0.655 | 0.97 | 0.82 | 0.81 | -1.34 |
| 6 | v2 | 6 | SKIKISLLLIKSLVLIK | 17 | +4 | False | 0.23 | 0.654 | 0.95 | 0.82 | 0.79 | -1.34 |
| 7 | v2 | 7 | SFIKLSLKLIKSLILIK | 17 | +4 | False | 0.26 | 0.652 | 1.02 | 0.88 | 0.83 | -1.36 |
| 8 | v2 | 8 | SKIKSSLKLIKSLVLIK | 17 | +5 | False | 0.20 | 0.651 | 0.89 | 0.88 | 0.81 | -1.38 |
| 9 | v2 | 9 | SLIKLSLKLIKSLILIK | 17 | +4 | False | 0.30 | 0.646 | 0.83 | 0.82 | 0.84 | -1.28 |
| 10 | v2 | 10 | SLIKSFLKLIKSLVLIK | 17 | +4 | False | 0.23 | 0.640 | 1.28 | 0.82 | 0.81 | -1.35 |
| 11 | v2 | 11 | SLIKLSLKLIKSLNLIK | 17 | +4 | False | 0.27 | 0.636 | 0.65 | 0.82 | 0.83 | -1.34 |
| 12 | v2 | 12 | SKIKKSLKLIKSLILIK | 17 | +6 | False | 0.29 | 0.631 | 0.78 | 0.82 | 0.82 | -1.33 |
| 13 | v2 | 13 | SFIKLSLKLIKSLKLIK | 17 | +5 | False | 0.32 | 0.631 | 0.61 | 0.88 | 0.83 | -1.32 |
| 14 | v2 | 14 | SSIIKSLKLIKSLVLIK | 17 | +4 | False | 0.13 | 0.624 | 0.75 | 0.82 | 0.82 | -1.44 |
| 15 | v2 | 15 | SKIKISLILIKSLVLIK | 17 | +4 | False | 0.12 | 0.621 | 0.97 | 0.82 | 0.78 | -1.34 |
| 16 | v2 | 16 | SLIKSILKLIKSLVLIK | 17 | +4 | False | 0.20 | 0.620 | 0.97 | 0.82 | 0.79 | -1.30 |
| 17 | v2 | 18 | SSILKSLKLIKSLVLIK | 17 | +4 | False | 0.21 | 0.616 | 0.74 | 0.82 | 0.82 | -1.44 |
| 18 | v2 | 19 | SKIIKSLKLIKSLVLIK | 17 | +5 | False | 0.20 | 0.613 | 1.20 | 0.82 | 0.82 | -1.25 |
| 19 | v2 | 20 | SLIKLSLKLIKSLSLIK | 17 | +4 | False | 0.28 | 0.612 | 0.54 | 0.82 | 0.82 | -1.25 |
| 20 | v1 | 4 | GFGCPFNQGQSCHAHCSSIGRRGGYCDGFLKRTCACYNR | 39 | +4 | False | 0.27 | 0.276 | 0.44 | 0.74 | 0.75 | -2.24 |
| 21 | v1 | 7 | GFFGCPFNQGGCHRHCQSIRRRGGYCDGFLRTKCFCY | 37 | +5 | False | 0.28 | 0.261 | 0.33 | 0.78 | 0.81 | -2.22 |
| 22 | v1 | 12 | GFGCPGNQGQCHAHCSSIRRRGGYCAGFLKTGCVCYR | 37 | +5 | False | 0.32 | 0.244 | 0.17 | 0.86 | 0.82 | -2.22 |
| 23 | v1 | 14 | GAGCPFNQGQCHQHCLSIRRRGGYCAGFLKTRCVCYR | 37 | +6 | False | 0.26 | 0.240 | 0.27 | 0.92 | 0.80 | -2.21 |
| 24 | v1 | 17 | GFNCPFNQGQCHSHCQSIGRRGGYCGGSLKTCTCYRN | 37 | +4 | False | 0.18 | 0.237 | 0.30 | 0.78 | 0.77 | -2.23 |
| 25 | v1 | 19 | GFGCPFNQGQCHKHCQSIRRRGGFCDGFLRTRCVCYR | 37 | +6 | False | 0.32 | 0.236 | 0.20 | 0.92 | 0.81 | -2.21 |
| 26 | v2 | 17 | SFIIKSLKLIKSLNLIK | 17 | +4 | True | 0.63 | 0.619 | 0.89 | 0.82 | 0.82 | -1.42 |
| 27 | v1 | 1 | GFGCNGPWSEDDLRCHNRCKSIKGYKGGYCAKGGFVCKCYN | 41 | +4 | True | 0.81 | 0.319 | 0.92 | 0.90 | 0.82 | -2.20 |
| 28 | v1 | 2 | GFGCNGPWNEDDLRCHNHCKSIKGYKGGYCAKGGFVCKCYR | 41 | +4 | True | 0.82 | 0.314 | 0.83 | 0.95 | 0.76 | -2.19 |
| 29 | v1 | 3 | GFGCNGPWNEDDLRCHNHCKSIKGYKGGYCAKGGFACKCY | 40 | +3 | True | 0.80 | 0.283 | 0.60 | 0.97 | 0.73 | -2.19 |
| 30 | v1 | 5 | GFGCPFNEDQCHRQGHCLRIRRYCGGGGKGNVACVCYR | 38 | +4 | True | 0.77 | 0.267 | 0.39 | 0.50 | 0.46 | -2.21 |
| 31 | v1 | 6 | GFGCNGPWNEDDLRCHNHCKSIKGYKGGYCAKGGFVCKCYS | 41 | +3 | True | 0.82 | 0.266 | 0.57 | 0.95 | 0.75 | -2.20 |
| 32 | v1 | 8 | GFGCPFNQGQCHQHCRSISRSGGYCDGFLKTRCVCYR | 37 | +4 | True | 0.78 | 0.253 | 0.30 | 0.89 | 0.84 | -2.23 |
| 33 | v1 | 9 | FFGCNGPWNMDDLRCHNHCKSIGKGYKGGYCAKGGFVCKCY | 41 | +4 | True | 0.80 | 0.253 | 0.57 | 0.90 | 0.76 | -2.20 |
| 34 | v1 | 10 | CVRVNRCRGFCRNLRTACVRYR | 22 | +7 | True | 0.78 | 0.250 | 0.23 | 0.27 | 0.46 | -2.07 |
| 35 | v1 | 11 | GFGCNGPWGEDDLRRQCHRHCKSIKGKKGGYCAKGGFACKCY | 42 | +6 | True | 0.81 | 0.249 | 0.39 | 0.81 | 0.73 | -2.17 |
| 36 | v1 | 13 | GFGCPFNQGQCHQHCRSISRSRGGYCDGFLKTRCVCY | 37 | +4 | True | 0.78 | 0.243 | 0.24 | 0.84 | 0.78 | -2.22 |
| 37 | v1 | 15 | GAGCPFNQGRCHHQSCKRIRRVRGYCDGFAKTCCAVCYG | 39 | +6 | True | 0.80 | 0.239 | 0.24 | 0.64 | 0.59 | -2.21 |
| 38 | v1 | 16 | ACVRGCYCFRGFPRCCRKR | 19 | +6 | True | 0.90 | 0.237 | -0.06 | 0.37 | 0.50 | -2.14 |
| 39 | v1 | 18 | GFGCNGPWNEDDLRCHNHCKSIKKYKGGYCAKGGFVCKCY | 40 | +4 | True | 0.83 | 0.237 | 0.33 | 0.97 | 0.75 | -2.18 |
| 40 | v1 | 20 | GFGCNGPWNEDDLQQRCHRHCRSIKGYRGGYCAKGGFVCKCY | 42 | +4 | True | 0.81 | 0.234 | 0.35 | 0.86 | 0.72 | -2.19 |
