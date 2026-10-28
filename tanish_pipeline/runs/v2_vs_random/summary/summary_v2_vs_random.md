# V2 versus random-edit baseline: one loop each

All peptides are computational candidates (nothing synthesised or tested). **Selection and evaluation use the same regressor** (Sa comes from it, and `pmic_pred` is its output), so these numbers do not support a claim that V2 beats random; an independent predictor is a later step.

## V2 arm

**Candidates generated:** 1000 (897 single, 103 double mutants) from 100 seeds; shortlist 100; kept 20.

### Top 20 (Stage-0 rank r; positions 0-based, `pos:wt>mut`)

| rank | sequence | seed | edits | pmic_pred | Sa | Sb | tox_hybrid | tox_flag | nn_identity | Sc | r |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | SFIKRSLVLIKSLKLIK | SFIKRSLKLIKSLVLIK | 7:K>V;13:V>K | 2.000 | 0.981 | 0.733 | 0.155 | False | 0.882 | 0.292 | 0.577 |
| 2 | SFIKRSLKLIKSLILIK | SFIKRSLKLIKSLVLIK | 13:V>I | 1.351 | 0.918 | 0.762 | 0.170 | False | 0.941 | 0.292 | 0.569 |
| 3 | SLIKRSLKLIKSLVLIK | SFIKRSLKLIKSLVLIK | 1:F>L | 1.371 | 0.923 | 0.832 | 0.200 | False | 0.941 | 0.212 | 0.549 |
| 4 | SKIKRSLKLIKSLVLIK | SFIKRSLKLIKSLVLIK | 1:F>K | 1.277 | 0.906 | 0.584 | 0.165 | False | 0.941 | 0.367 | 0.529 |
| 5 | GRNRPVPIPKPRPPHPRL | GRNRPVYIPKPRPPHPRL | 6:Y>P | 0.276 | 0.475 | 0.851 | 0.000 | False | 0.944 | 0.455 | 0.494 |
| 6 | SFIKRSLKLIKSLNLIK | SFIKRSLKLIKSLVLIK | 13:V>N | 1.029 | 0.842 | 0.653 | 0.640 | True | 0.941 | 0.267 | 0.492 |
| 7 | KWKLLKKVLKVLTTG | KWKLFKKVLKVLTTG | 4:F>L | 0.165 | 0.454 | 0.851 | 0.720 | True | 0.933 | 0.455 | 0.483 |
| 8 | GLMSVLGHAVGNVLGGLFKG | GLMSVLGHAVGNVLGGLFKS | 19:S>G | 0.158 | 0.427 | 0.970 | 0.000 | False | 0.950 | 0.367 | 0.468 |
| 9 | GRNRPVYIPKPRPPPPRL | GRNRPVYIPKPRPPHPRL | 14:H>P | 0.380 | 0.532 | 0.812 | 0.030 | False | 0.944 | 0.343 | 0.468 |
| 10 | SSIKRSLKLIKSLVLIK | SFIKRSLKLIKSLVLIK | 1:F>S | 1.123 | 0.873 | 0.624 | 0.120 | False | 0.941 | 0.214 | 0.463 |
| 11 | SFIKRSLKLIKSLKLIK | SFIKRSLKLIKSLVLIK | 13:V>K | 0.821 | 0.767 | 0.634 | 0.735 | True | 0.941 | 0.267 | 0.463 |
| 12 | GRPNPVPNKPTPHPRPIRV | GRPNPVNNKPTPHPRPIRV | 6:N>P | 0.373 | 0.526 | 0.762 | 0.490 | True | 0.947 | 0.367 | 0.461 |
| 13 | GLWQKIKDKATELVSGIVEGVK | GLWQKIKDKASELVSGIVEGVK | 10:S>T | 0.328 | 0.470 | 0.861 | 0.000 | False | 0.955 | 0.343 | 0.453 |
| 14 | GRPNPVNNKPTPRPRPIRV | GRPNPVNNKPTPHPRPIRV | 12:H>R | 0.352 | 0.509 | 0.644 | 0.440 | True | 0.947 | 0.458 | 0.445 |
| 15 | HRHGGPIFDTRPSPFNPNQPRPGPIY | HRHQGPIFDTRPSPFNPNQPRPGPIY | 3:Q>G | 0.527 | 0.533 | 0.733 | 0.915 | True | 0.962 | 0.343 | 0.445 |
| 16 | KWKLIKKIGIGAVLKVLT | KWKLFKKIGIGAVLKVLT | 4:F>I | 0.134 | 0.404 | 0.792 | 0.190 | False | 0.944 | 0.458 | 0.440 |
| 17 | RFGRFLRKIRRMRGK | RFGRFLRKIRRMRLK | 13:L>G | 0.290 | 0.496 | 0.634 | 0.000 | False | 0.933 | 0.458 | 0.436 |
| 18 | GRPNPVNRKPTPHPRPIRV | GRPNPVNNKPTPHPRPIRV | 7:N>R | 0.334 | 0.496 | 0.723 | 0.505 | True | 0.947 | 0.367 | 0.436 |
| 19 | GLWQKIKDKAGELVSGIVEGVK | GLWQKIKDKASELVSGIVEGVK | 10:S>G | 0.226 | 0.417 | 0.752 | 0.000 | False | 0.955 | 0.455 | 0.435 |
| 20 | KVHGSLARAGR | KVHGSLARAGK | 10:K>R | -0.035 | 0.445 | 0.693 | 0.000 | False | 0.909 | 0.458 | 0.432 |

**pmic_pred** (the loop's own regressor): top 20 mean 0.624, median 0.363; all 1000 candidates mean -0.270, median -0.330; shortlist mean 0.316.

**tox_flag (ToxinPred 3 hybrid >= 0.38):** top 20: 7 of 20 with a value = 0.35; shortlist 0.41; all candidates 0.35.

**nn_identity** (our identity, ampdesign.similarity: global alignment, match 1 / mismatch 0 / gap -1, divided by the longer length; to the nearest of the 1,580 TRAIN peptides; every candidate is 1-2 substitutions from a TRAIN seed, so it is high by construction):

| set | n | min | q25 | median | mean | q75 | max |
|---|---|---|---|---|---|---|---|
| top20 | 20 | 0.882 | 0.941 | 0.943 | 0.940 | 0.947 | 0.962 |
| shortlist | 100 | 0.882 | 0.941 | 0.947 | 0.947 | 0.960 | 0.973 |
| all_candidates | 1000 | 0.867 | 0.933 | 0.944 | 0.942 | 0.958 | 0.977 |

**Top 20 by seed** (10 different seeds of 100):

| seed | n_in_top20 | seed_pMIC | length | n_Cys |
|---|---|---|---|---|
| SFIKRSLKLIKSLVLIK | 7 | 2.000 | 17 | 0 |
| GRPNPVNNKPTPHPRPIRV | 3 | 0.630 | 19 | 0 |
| GRNRPVYIPKPRPPHPRL | 2 | 0.600 | 18 | 0 |
| GLWQKIKDKASELVSGIVEGVK | 2 | 0.770 | 22 | 0 |
| GLMSVLGHAVGNVLGGLFKS | 1 | 0.390 | 20 | 0 |
| HRHQGPIFDTRPSPFNPNQPRPGPIY | 1 | 0.780 | 26 | 0 |
| KVHGSLARAGK | 1 | 0.720 | 11 | 0 |
| KWKLFKKIGIGAVLKVLT | 1 | 0.400 | 18 | 0 |
| KWKLFKKVLKVLTTG | 1 | 0.400 | 15 | 0 |
| RFGRFLRKIRRMRLK | 1 | 0.610 | 15 | 0 |

### Sc per review batch (each batch reviewed twice; Sc = mean of the two)

| batch | size | Sc | Sc_rep1 | Sc_rep2 | sd (2 repeats) | abs_diff | min_responders | penalty_applied | llm_failed | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 10 | 0.212 | 0.346 | 0.079 | 0.189 | 0.267 | 2 | False | False | 205.100 |
| 1 | 10 | 0.214 | 0.340 | 0.088 | 0.178 | 0.252 | 2 | False | False | 180.700 |
| 2 | 10 | 0.179 | 0.166 | 0.192 | 0.018 | 0.026 | 2 | False | True | 225.800 |
| 3 | 10 | 0.367 | 0.314 | 0.420 | 0.075 | 0.106 | 1 | False | True | 171.100 |
| 4 | 10 | 0.343 | 0.369 | 0.316 | 0.037 | 0.053 | 1 | False | True | 171.500 |
| 5 | 10 | 0.267 | 0.394 | 0.139 | 0.180 | 0.255 | 1 | False | True | 171.700 |
| 6 | 10 | 0.458 | 0.415 | 0.500 | 0.060 | 0.085 | 1 | False | True | 171.500 |
| 7 | 10 | 0.351 | 0.389 | 0.312 | 0.054 | 0.077 | 1 | False | True | 171.700 |
| 8 | 10 | 0.292 | 0.414 | 0.170 | 0.173 | 0.244 | 1 | False | True | 173.500 |
| 9 | 10 | 0.455 | 0.519 | 0.391 | 0.091 | 0.128 | 1 | False | True | 176.400 |

Mean |difference| between the two repeats of a batch: 0.149 (max 0.267); the spread of Sc across the 10 batches is sd 0.098. Sc is shared by the 10 peptides of a batch.

**Failed calls:** LLM: 8 of 10 batches had a failed reviewer or Area Chair call in either repeat ({'batches_with_failed_reviewer': 7, 'batches_with_failed_area_chair': 8}); tools on 1000 candidates / 100 shortlisted: Macrel 0, ToxinPred 3 0, structure 0, Foldseek 100 (Foldseek is not installed here, so the reviewers got 'foldseek_similarity: not available').

### Time per stage (seconds)

| stage | seconds |
|---|---|
| load regressor (Pfeature featurizer + joblib) | 0.1 |
| load generator (ESM2 650M on CPU) | 7.4 |
| Foldseek template structures (ESMFold, 10 peptides) | 89.2 |
| seeds + candidate generation (seed filters and ranking, ESM2 log-odds of every seed, edits) | 193.1 |
| cheap tools on all candidates (ProtParam, ToxinPred 3, Macrel, regressor) | 35.2 |
| structure tools on the shortlist (ESMFold, Foldseek attempt) | 271.6 |
| LLM review (10 batches x 2 repeats) | 1819.6 |
| scoring and writing | 0.0 |
| round total | 2126.4 |

Log: loop 1: 897 single + 103 double mutants = 1000 computational candidates (target 1000; dropped as known 3, as duplicate 0); ESM2 scoring 1.9 s per seed; seed selection 0.8 s, candidate generation 192.2 s

Tool timings inside the cheap stage (s): Biopython 0.1, ToxinPred3 31.8, Macrel 1.8, MIC_Predict 0.1; structure stage: esmfold 271.6.

## Random arm

**Candidates generated:** 1000 (897 single, 103 double mutants) from 100 seeds; shortlist 100; kept 20.

### Top 20 (Stage-0 rank r; positions 0-based, `pos:wt>mut`)

| rank | sequence | seed | edits | pmic_pred | Sa | Sb | tox_hybrid | tox_flag | nn_identity | Sc | r |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | SFIKVSLKLIKSLVLIK | SFIKRSLKLIKSLVLIK | 4:R>V | 1.100 | 0.867 | 0.832 | 0.125 | False | 0.941 | 0.435 | 0.650 |
| 2 | SFIKRSLKLIKSLVWIK | SFIKRSLKLIKSLVLIK | 14:L>W | 1.131 | 0.868 | 0.752 | 0.115 | False | 0.941 | 0.329 | 0.569 |
| 3 | GRNRPVYPPKPRPPHPRL | GRNRPVYIPKPRPPHPRL | 7:I>P | 0.432 | 0.559 | 0.871 | 0.000 | False | 0.944 | 0.490 | 0.554 |
| 4 | FFGWLIRGALHAGKAIHGLIHRRRH | FFGWLIRGAIHAGKAIHGLIHRRRH | 9:I>L | 0.374 | 0.447 | 0.950 | 0.735 | True | 0.960 | 0.485 | 0.516 |
| 5 | GFGSLFKFLAKKAVKTVAKQAAKQGAKYVANKHMQ | GFGSLFKFLAKKVAKTVAKQAAKQGAKYVANKHMQ | 12:V>A;13:A>V | 0.510 | 0.460 | 0.901 | 0.350 | False | 0.943 | 0.490 | 0.512 |
| 6 | GRQRPVYIPKPRPPHPRL | GRNRPVYIPKPRPPHPRL | 2:N>Q | 0.447 | 0.564 | 0.891 | 0.150 | False | 0.944 | 0.329 | 0.499 |
| 7 | GLWQKIKDKASELVSGIVELVK | GLWQKIKDKASELVSGIVEGVK | 19:G>L | 0.357 | 0.482 | 0.812 | 0.000 | False | 0.955 | 0.490 | 0.497 |
| 8 | FFGWLIRGLIHAGKAIHGLIHRRRH | FFGWLIRGAIHAGKAIHGLIHRRRH | 8:A>L | 0.267 | 0.384 | 0.960 | 0.795 | True | 0.960 | 0.485 | 0.481 |
| 9 | GRNRPVYIPKPRPPHPHL | GRNRPVYIPKPRPPHPRL | 16:R>H | 0.256 | 0.458 | 0.832 | 0.625 | True | 0.944 | 0.428 | 0.470 |
| 10 | RFGRFVRKIRRMRLK | RFGRFLRKIRRMRLK | 5:L>V | 0.390 | 0.549 | 0.683 | 0.000 | False | 0.933 | 0.435 | 0.469 |
| 11 | GLWTKIKDKASELVSGIVEGVK | GLWQKIKDKASELVSGIVEGVK | 3:Q>T | 0.273 | 0.443 | 0.782 | 0.000 | False | 0.955 | 0.490 | 0.468 |
| 12 | GFGSLFKFLAKKVAKTVAKQAAKQVAKYTANKHMQ | GFGSLFKFLAKKVAKTVAKQAAKQGAKYVANKHMQ | 24:G>V;28:V>T | 0.431 | 0.413 | 0.842 | 0.180 | False | 0.943 | 0.485 | 0.467 |
| 13 | GLMAVLGHAVGNVLGGLFKS | GLMSVLGHAVGNVLGGLFKS | 3:S>A | 0.043 | 0.363 | 0.891 | 0.000 | False | 0.950 | 0.490 | 0.451 |
| 14 | APFLKKVIRKILDSGNKKN | APFLKKVIQKILDSGNKKN | 8:Q>R | 0.632 | 0.664 | 0.525 | 0.525 | True | 0.947 | 0.428 | 0.450 |
| 15 | GRPNPVNNKPTPHPLPIRV | GRPNPVNNKPTPHPRPIRV | 14:R>L | 0.336 | 0.507 | 0.624 | 0.415 | True | 0.947 | 0.485 | 0.445 |
| 16 | GLWQKIKTKASELVSGIVEGVK | GLWQKIKDKASELVSGIVEGVK | 7:D>T | 0.210 | 0.406 | 0.762 | 0.000 | False | 0.955 | 0.490 | 0.442 |
| 17 | KWKIFKKIERVGQNIRDGIIKAGPAVAVVGQATNIAKG | KWKFFKKIERVGQNIRDGIIKAGPAVAVVGQATNIAKG | 3:F>I | 0.360 | 0.360 | 0.861 | 0.025 | False | 0.974 | 0.485 | 0.441 |
| 18 | KWKFFKKIERKGQNIRDGIIKAGPAVAVVGQATNIAKG | KWKFFKKIERVGQNIRDGIIKAGPAVAVVGQATNIAKG | 10:V>K | 0.344 | 0.348 | 0.881 | 0.000 | False | 0.974 | 0.490 | 0.440 |
| 19 | KWKLFKKVLKVFTTG | KWKLFKKVLKVLTTG | 11:L>F | 0.150 | 0.436 | 0.941 | 0.610 | True | 0.933 | 0.295 | 0.437 |
| 20 | APFLKKVIQKIADSGNKKN | APFLKKVIQKILDSGNKKN | 11:L>A | 0.719 | 0.714 | 0.436 | 0.455 | True | 0.947 | 0.468 | 0.437 |

**pmic_pred** (the loop's own regressor): top 20 mean 0.438, median 0.367; all 1000 candidates mean -0.307, median -0.340; shortlist mean 0.232.

**tox_flag (ToxinPred 3 hybrid >= 0.38):** top 20: 7 of 20 with a value = 0.35; shortlist 0.37; all candidates 0.33.

**nn_identity** (our identity, ampdesign.similarity: global alignment, match 1 / mismatch 0 / gap -1, divided by the longer length; to the nearest of the 1,580 TRAIN peptides; every candidate is 1-2 substitutions from a TRAIN seed, so it is high by construction):

| set | n | min | q25 | median | mean | q75 | max |
|---|---|---|---|---|---|---|---|
| top20 | 20 | 0.933 | 0.943 | 0.947 | 0.950 | 0.955 | 0.974 |
| shortlist | 100 | 0.909 | 0.941 | 0.947 | 0.949 | 0.960 | 0.974 |
| all_candidates | 1000 | 0.867 | 0.933 | 0.944 | 0.942 | 0.958 | 0.977 |

**Top 20 by seed** (11 different seeds of 100):

| seed | n_in_top20 | seed_pMIC | length | n_Cys |
|---|---|---|---|---|
| GLWQKIKDKASELVSGIVEGVK | 3 | 0.770 | 22 | 0 |
| GRNRPVYIPKPRPPHPRL | 3 | 0.600 | 18 | 0 |
| APFLKKVIQKILDSGNKKN | 2 | 1.190 | 19 | 0 |
| GFGSLFKFLAKKVAKTVAKQAAKQGAKYVANKHMQ | 2 | 0.510 | 35 | 0 |
| FFGWLIRGAIHAGKAIHGLIHRRRH | 2 | 0.600 | 25 | 0 |
| SFIKRSLKLIKSLVLIK | 2 | 2.000 | 17 | 0 |
| KWKFFKKIERVGQNIRDGIIKAGPAVAVVGQATNIAKG | 2 | 0.440 | 38 | 0 |
| GRPNPVNNKPTPHPRPIRV | 1 | 0.630 | 19 | 0 |
| GLMSVLGHAVGNVLGGLFKS | 1 | 0.390 | 20 | 0 |
| KWKLFKKVLKVLTTG | 1 | 0.400 | 15 | 0 |
| RFGRFLRKIRRMRLK | 1 | 0.610 | 15 | 0 |

### Sc per review batch (each batch reviewed twice; Sc = mean of the two)

| batch | size | Sc | Sc_rep1 | Sc_rep2 | sd (2 repeats) | abs_diff | min_responders | penalty_applied | llm_failed | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 10 | 0.435 | 0.294 | 0.576 | 0.199 | 0.282 | 1 | False | True | 192.700 |
| 1 | 10 | 0.155 | 0.175 | 0.135 | 0.028 | 0.040 | 1 | False | True | 185.100 |
| 2 | 10 | 0.428 | 0.309 | 0.547 | 0.168 | 0.238 | 1 | False | True | 174.700 |
| 3 | 10 | 0.485 | 0.470 | 0.500 | 0.021 | 0.030 | 1 | False | True | 178.500 |
| 4 | 10 | 0.295 | 0.425 | 0.165 | 0.184 | 0.260 | 1 | False | True | 176.300 |
| 5 | 10 | 0.490 | 0.508 | 0.473 | 0.025 | 0.035 | 1 | False | True | 175.800 |
| 6 | 10 | 0.472 | 0.379 | 0.565 | 0.132 | 0.186 | 1 | False | True | 173.900 |
| 7 | 10 | 0.468 | 0.412 | 0.523 | 0.078 | 0.111 | 1 | False | True | 176.100 |
| 8 | 10 | 0.329 | 0.240 | 0.417 | 0.125 | 0.177 | 1 | False | True | 174.000 |
| 9 | 10 | 0.232 | 0.330 | 0.133 | 0.139 | 0.197 | 1 | False | True | 173.800 |

Mean |difference| between the two repeats of a batch: 0.156 (max 0.282); the spread of Sc across the 10 batches is sd 0.119. Sc is shared by the 10 peptides of a batch.

**Failed calls:** LLM: 10 of 10 batches had a failed reviewer or Area Chair call in either repeat ({'batches_with_failed_reviewer': 10, 'batches_with_failed_area_chair': 10}); tools on 1000 candidates / 100 shortlisted: Macrel 0, ToxinPred 3 0, structure 0, Foldseek 100 (Foldseek is not installed here, so the reviewers got 'foldseek_similarity: not available').

### Time per stage (seconds)

| stage | seconds |
|---|---|
| load regressor (Pfeature featurizer + joblib) | 0.1 |
| load generator (ESM2 650M on CPU) | 8.8 |
| Foldseek template structures (ESMFold, 10 peptides) | 106.6 |
| seeds + candidate generation (seed filters and ranking, ESM2 log-odds of every seed, edits) | 180.0 |
| cheap tools on all candidates (ProtParam, ToxinPred 3, Macrel, regressor) | 33.0 |
| structure tools on the shortlist (ESMFold, Foldseek attempt) | 308.7 |
| LLM review (10 batches x 2 repeats) | 1781.6 |
| scoring and writing | 0.1 |
| round total | 2123.3 |

Log: loop 1: 897 single + 103 double mutants = 1000 computational candidates (target 1000; dropped as known 0, as duplicate 15); ESM2 scoring 1.8 s per seed; seed selection 0.9 s, candidate generation 179.1 s

Tool timings inside the cheap stage (s): Biopython 0.1, ToxinPred3 29.6, Macrel 1.6, MIC_Predict 0.0; structure stage: esmfold 308.6.

## Side by side

| quantity | V2 | Random |
|---|---|---|
| candidates | 1000 | 1000 |
| singles / doubles | 897 / 103 | 897 / 103 |
| pmic_pred, top 20 mean | 0.624 | 0.438 |
| pmic_pred, top 20 median | 0.363 | 0.367 |
| pmic_pred, all mean | -0.270 | -0.307 |
| pmic_pred, all median | -0.330 | -0.340 |
| Sa, all mean | 0.211 | 0.199 |
| Sb, all mean | 0.641 | 0.626 |
| ToxinPred 3 hybrid, all mean | 0.300 | 0.280 |
| tox_flag fraction, top 20 | 0.350 | 0.350 |
| tox_flag fraction, all candidates | 0.350 | 0.334 |
| nn_identity, top 20 median | 0.943 | 0.947 |
| nn_identity, all median | 0.944 | 0.944 |
| esm_logodds, all mean (singles) | 1.551 | -1.360 |
| esm_logodds, all mean (doubles) | 8.337 | -5.199 |
| esm_logodds, top 20 mean | 1.454 | -0.898 |
| seeds represented in the top 20 | 10 | 11 |
| mean |Sc repeat difference| | 0.149 | 0.156 |

## Variance of pmic_pred: between seed families versus within a seed family

### V2 candidates

1000 candidates in 100 seed families (family size min 8, median 9, max 24). Total variance of pmic_pred: sd 0.337.

| part | share of total SS | sd |
|---|---|---|
| between seed families | 0.7158 | 0.2928 |
| within a seed family | 0.2842 | 0.1895 |

(sd of the 100 family means; pooled within-family sd.) Mean within-family range of pmic_pred (max - min): 0.460.

Change of pmic_pred relative to the regressor's prediction for the seed itself (candidate - seed; seeds are TRAIN peptides, so their predictions are in-sample):

| edits | n | mean | mean_abs | sd | q05 | q95 |
|---|---|---|---|---|---|---|
| single | 897 | -0.366 | 0.367 | 0.265 | -0.855 | -0.061 |
| double | 103 | -0.566 | 0.566 | 0.333 | -1.162 | -0.084 |
| all | 1000 | -0.387 | 0.387 | 0.279 | -0.922 | -0.061 |

Within a seed family, Spearman correlation between pmic_pred and esm_logodds (both with the family mean removed): -0.268. Distinct pmic_pred values: 989 of 1000.

### Random candidates

1000 candidates in 100 seed families (family size min 8, median 9, max 24). Total variance of pmic_pred: sd 0.355.

| part | share of total SS | sd |
|---|---|---|
| between seed families | 0.5118 | 0.2587 |
| within a seed family | 0.4882 | 0.2615 |

(sd of the 100 family means; pooled within-family sd.) Mean within-family range of pmic_pred (max - min): 0.636.

Change of pmic_pred relative to the regressor's prediction for the seed itself (candidate - seed; seeds are TRAIN peptides, so their predictions are in-sample):

| edits | n | mean | mean_abs | sd | q05 | q95 |
|---|---|---|---|---|---|---|
| single | 897 | -0.400 | 0.401 | 0.315 | -0.928 | -0.076 |
| double | 103 | -0.629 | 0.629 | 0.542 | -1.763 | -0.068 |
| all | 1000 | -0.424 | 0.424 | 0.352 | -1.051 | -0.073 |

Within a seed family, Spearman correlation between pmic_pred and esm_logodds (both with the family mean removed): 0.069. Distinct pmic_pred values: 993 of 1000.


---
Generated by scripts/summarize_v2_vs_random.py from the two runs' own output files. No setting was changed after the results were seen.
