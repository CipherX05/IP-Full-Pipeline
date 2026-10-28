# V2 versus random-edit baseline: one loop each

All peptides are computational candidates (nothing synthesised or tested). **Selection and evaluation use the same regressor** (Sa comes from it, and `pmic_pred` is its output), so these numbers do not support a claim that V2 beats random; an independent predictor is a later step.

## V2 arm

**Candidates generated:** 30 (27 single, 3 double mutants) from 3 seeds; shortlist 10; kept 5.

### Top 20 (Stage-0 rank r; positions 0-based, `pos:wt>mut`)

| rank | sequence | seed | edits | pmic_pred | Sa | Sb | tox_hybrid | tox_flag | nn_identity | Sc | r |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | SLIKRSLKLIKSLVLIK | SFIKRSLKLIKSLVLIK | 1:F>L | 1.371 | 0.923 | 0.832 | 0.200 | False | 0.941 | 0.380 | 0.644 |
| 2 | SFIKRSLVLIKSLKLIK | SFIKRSLKLIKSLVLIK | 7:K>V;13:V>K | 2.000 | 0.981 | 0.733 | 0.155 | False | 0.882 | 0.380 | 0.623 |
| 3 | SFIKRSLKLIKSLILIK | SFIKRSLKLIKSLVLIK | 13:V>I | 1.351 | 0.918 | 0.762 | 0.170 | False | 0.941 | 0.380 | 0.615 |
| 4 | SFIKRSLILIKSLKLIK | SFIKRSLKLIKSLVLIK | 7:K>I;13:V>K | 1.351 | 0.918 | 0.683 | 0.170 | False | 0.882 | 0.380 | 0.582 |
| 5 | SFIKRSLKLIKSLNLIK | SFIKRSLKLIKSLVLIK | 13:V>N | 1.029 | 0.842 | 0.653 | 0.640 | True | 0.941 | 0.380 | 0.545 |

**pmic_pred** (the loop's own regressor): top 20 mean 1.420, median 1.351; all 30 candidates mean 0.616, median 0.554; shortlist mean 1.154.

**tox_flag (ToxinPred 3 hybrid >= 0.38):** top 20: 1 of 5 with a value = 0.20; shortlist 0.40; all candidates 0.60.

**nn_identity** (our identity, ampdesign.similarity: global alignment, match 1 / mismatch 0 / gap -1, divided by the longer length; to the nearest of the 1,580 TRAIN peptides; every candidate is 1-2 substitutions from a TRAIN seed, so it is high by construction):

| set | n | min | q25 | median | mean | q75 | max |
|---|---|---|---|---|---|---|---|
| top20 | 5 | 0.882 | 0.882 | 0.941 | 0.918 | 0.941 | 0.941 |
| shortlist | 10 | 0.882 | 0.897 | 0.941 | 0.926 | 0.941 | 0.962 |
| all_candidates | 30 | 0.882 | 0.941 | 0.947 | 0.943 | 0.962 | 0.962 |

**Top 20 by seed** (1 different seeds of 3):

| seed | n_in_top20 | seed_pMIC | length | n_Cys |
|---|---|---|---|---|
| SFIKRSLKLIKSLVLIK | 5 | 2.000 | 17 | 0 |

### Sc per review batch (each batch reviewed twice; Sc = mean of the two)

| batch | size | Sc | Sc_rep1 | Sc_rep2 | sd (2 repeats) | abs_diff | min_responders | penalty_applied | llm_failed | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 10 | 0.380 | 0.316 | 0.444 | 0.091 | 0.128 | 2 | False | False | 169.400 |

Mean |difference| between the two repeats of a batch: 0.128 (max 0.128); the spread of Sc across the 1 batches is sd nan. Sc is shared by the 10 peptides of a batch.

**Failed calls:** LLM: 0 of 1 batches had a failed reviewer or Area Chair call in either repeat ({'batches_with_failed_reviewer': 0, 'batches_with_failed_area_chair': 0}); tools on 30 candidates / 10 shortlisted: Macrel 0, ToxinPred 3 0, structure 0, Foldseek 10 (Foldseek is not installed here, so the reviewers got 'foldseek_similarity: not available').

### Time per stage (seconds)

| stage | seconds |
|---|---|
| load regressor (Pfeature featurizer + joblib) | 0.1 |
| load generator (ESM2 650M on CPU) | 7.2 |
| Foldseek template structures (ESMFold, 10 peptides) | 59.7 |
| seeds + candidate generation (seed filters and ranking, ESM2 log-odds of every seed, edits) | 11.3 |
| cheap tools on all candidates (ProtParam, ToxinPred 3, Macrel, regressor) | 15.9 |
| structure tools on the shortlist (ESMFold, Foldseek attempt) | 27.3 |
| LLM review (1 batches x 2 repeats) | 169.5 |
| scoring and writing | 0.0 |
| round total | 212.7 |

Log: loop 1: 27 single + 3 double mutants = 30 computational candidates (target 30; dropped as known 0, as duplicate 0); ESM2 scoring 3.5 s per seed; seed selection 0.9 s, candidate generation 10.4 s

Tool timings inside the cheap stage (s): Biopython 0.0, ToxinPred3 13.5, Macrel 1.9, MIC_Predict 0.0; structure stage: esmfold 27.3.

## Random arm

**Candidates generated:** 30 (27 single, 3 double mutants) from 3 seeds; shortlist 10; kept 5.

### Top 20 (Stage-0 rank r; positions 0-based, `pos:wt>mut`)

| rank | sequence | seed | edits | pmic_pred | Sa | Sb | tox_hybrid | tox_flag | nn_identity | Sc | r |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | SFIKVSLKLIKSLVLIK | SFIKRSLKLIKSLVLIK | 4:R>V | 1.100 | 0.867 | 0.832 | 0.125 | False | 0.941 | 0.365 | 0.617 |
| 2 | SFIKRSLKLIKSLVWIK | SFIKRSLKLIKSLVLIK | 14:L>W | 1.131 | 0.868 | 0.752 | 0.115 | False | 0.941 | 0.365 | 0.587 |
| 3 | SIIKRSNKLIKSLVLIK | SFIKRSLKLIKSLVLIK | 1:F>I;6:L>N | 0.595 | 0.668 | 0.624 | 0.000 | False | 0.882 | 0.365 | 0.469 |
| 4 | SFIKRSLKLIKSLVDIK | SFIKRSLKLIKSLVLIK | 14:L>D | 0.608 | 0.671 | 0.535 | 0.030 | False | 0.941 | 0.365 | 0.435 |
| 5 | APFLKKVIRKILDSGNKKN | APFLKKVIQKILDSGNKKN | 8:Q>R | 0.632 | 0.664 | 0.525 | 0.525 | True | 0.947 | 0.365 | 0.429 |

**pmic_pred** (the loop's own regressor): top 20 mean 0.813, median 0.632; all 30 candidates mean 0.307, median 0.367; shortlist mean 0.635.

**tox_flag (ToxinPred 3 hybrid >= 0.38):** top 20: 1 of 5 with a value = 0.20; shortlist 0.40; all candidates 0.53.

**nn_identity** (our identity, ampdesign.similarity: global alignment, match 1 / mismatch 0 / gap -1, divided by the longer length; to the nearest of the 1,580 TRAIN peptides; every candidate is 1-2 substitutions from a TRAIN seed, so it is high by construction):

| set | n | min | q25 | median | mean | q75 | max |
|---|---|---|---|---|---|---|---|
| top20 | 5 | 0.882 | 0.941 | 0.941 | 0.931 | 0.941 | 0.947 |
| shortlist | 10 | 0.882 | 0.941 | 0.941 | 0.939 | 0.947 | 0.962 |
| all_candidates | 30 | 0.882 | 0.941 | 0.947 | 0.943 | 0.962 | 0.962 |

**Top 20 by seed** (2 different seeds of 3):

| seed | n_in_top20 | seed_pMIC | length | n_Cys |
|---|---|---|---|---|
| SFIKRSLKLIKSLVLIK | 4 | 2.000 | 17 | 0 |
| APFLKKVIQKILDSGNKKN | 1 | 1.190 | 19 | 0 |

### Sc per review batch (each batch reviewed twice; Sc = mean of the two)

| batch | size | Sc | Sc_rep1 | Sc_rep2 | sd (2 repeats) | abs_diff | min_responders | penalty_applied | llm_failed | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 10 | 0.365 | 0.479 | 0.252 | 0.161 | 0.227 | 2 | False | False | 265.500 |

Mean |difference| between the two repeats of a batch: 0.227 (max 0.227); the spread of Sc across the 1 batches is sd nan. Sc is shared by the 10 peptides of a batch.

**Failed calls:** LLM: 0 of 1 batches had a failed reviewer or Area Chair call in either repeat ({'batches_with_failed_reviewer': 0, 'batches_with_failed_area_chair': 0}); tools on 30 candidates / 10 shortlisted: Macrel 0, ToxinPred 3 0, structure 0, Foldseek 10 (Foldseek is not installed here, so the reviewers got 'foldseek_similarity: not available').

### Time per stage (seconds)

| stage | seconds |
|---|---|
| load regressor (Pfeature featurizer + joblib) | 0.1 |
| load generator (ESM2 650M on CPU) | 7.8 |
| Foldseek template structures (ESMFold, 10 peptides) | 88.4 |
| seeds + candidate generation (seed filters and ranking, ESM2 log-odds of every seed, edits) | 11.7 |
| cheap tools on all candidates (ProtParam, ToxinPred 3, Macrel, regressor) | 10.6 |
| structure tools on the shortlist (ESMFold, Foldseek attempt) | 50.5 |
| LLM review (1 batches x 2 repeats) | 265.6 |
| scoring and writing | 0.0 |
| round total | 326.7 |

Log: loop 1: 27 single + 3 double mutants = 30 computational candidates (target 30; dropped as known 0, as duplicate 0); ESM2 scoring 3.6 s per seed; seed selection 0.9 s, candidate generation 10.8 s

Tool timings inside the cheap stage (s): Biopython 0.0, ToxinPred3 8.5, Macrel 1.6, MIC_Predict 0.0; structure stage: esmfold 50.5.

## Side by side

| quantity | V2 | Random |
|---|---|---|
| candidates | 30 | 30 |
| singles / doubles | 27 / 3 | 27 / 3 |
| pmic_pred, top 20 mean | 1.420 | 0.813 |
| pmic_pred, top 20 median | 1.351 | 0.632 |
| pmic_pred, all mean | 0.616 | 0.307 |
| pmic_pred, all median | 0.554 | 0.367 |
| Sa, all mean | 0.599 | 0.468 |
| Sb, all mean | 0.636 | 0.594 |
| ToxinPred 3 hybrid, all mean | 0.479 | 0.398 |
| tox_flag fraction, top 20 | 0.200 | 0.200 |
| tox_flag fraction, all candidates | 0.600 | 0.533 |
| nn_identity, top 20 median | 0.941 | 0.941 |
| nn_identity, all median | 0.947 | 0.947 |
| esm_logodds, all mean (singles) | 1.434 | -0.749 |
| esm_logodds, all mean (doubles) | 5.722 | -1.559 |
| esm_logodds, top 20 mean | 3.193 | -1.020 |
| seeds represented in the top 20 | 1 | 2 |
| mean |Sc repeat difference| | 0.128 | 0.227 |

## Variance of pmic_pred: between seed families versus within a seed family

### V2 candidates

30 candidates in 3 seed families (family size min 9, median 9, max 12). Total variance of pmic_pred: sd 0.493.

| part | share of total SS | sd |
|---|---|---|
| between seed families | 0.2576 | 0.2900 |
| within a seed family | 0.7424 | 0.4403 |

(sd of the 3 family means; pooled within-family sd.) Mean within-family range of pmic_pred (max - min): 1.103.

Change of pmic_pred relative to the regressor's prediction for the seed itself (candidate - seed; seeds are TRAIN peptides, so their predictions are in-sample):

| edits | n | mean | mean_abs | sd | q05 | q95 |
|---|---|---|---|---|---|---|
| single | 27 | -0.787 | 0.787 | 0.516 | -1.940 | -0.229 |
| double | 3 | -0.664 | 0.664 | 0.671 | -1.272 | -0.065 |
| all | 30 | -0.775 | 0.775 | 0.520 | -1.939 | -0.204 |

Within a seed family, Spearman correlation between pmic_pred and esm_logodds (both with the family mean removed): 0.093. Distinct pmic_pred values: 29 of 30.

### Random candidates

30 candidates in 3 seed families (family size min 9, median 9, max 12). Total variance of pmic_pred: sd 0.401.

| part | share of total SS | sd |
|---|---|---|
| between seed families | 0.0264 | 0.0800 |
| within a seed family | 0.9736 | 0.4104 |

(sd of the 3 family means; pooled within-family sd.) Mean within-family range of pmic_pred (max - min): 1.059.

Change of pmic_pred relative to the regressor's prediction for the seed itself (candidate - seed; seeds are TRAIN peptides, so their predictions are in-sample):

| edits | n | mean | mean_abs | sd | q05 | q95 |
|---|---|---|---|---|---|---|
| single | 27 | -0.997 | 0.997 | 0.652 | -2.105 | -0.373 |
| double | 3 | -1.875 | 1.875 | 0.449 | -2.262 | -1.456 |
| all | 30 | -1.084 | 1.084 | 0.684 | -2.222 | -0.373 |

Within a seed family, Spearman correlation between pmic_pred and esm_logodds (both with the family mean removed): 0.069. Distinct pmic_pred values: 30 of 30.


---
Generated by scripts/summarize_v2_vs_random.py from the two runs' own output files. No setting was changed after the results were seen.
