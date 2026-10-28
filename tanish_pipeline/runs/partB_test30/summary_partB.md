# Part B: sanity check on 30 held-out TEST peptides (n = 30: a sanity check only)

**Setup.** 30 peptides drawn from the TEST file (395): sorted by true pMIC, cut into 30 equal-count quantile bins, one random peptide per bin (`numpy.random.RandomState(42)`; bins and picks in `test30_drawn.csv`). None is in TRAIN (exact match). The regressor is the PAAC + Length + SOC Extra Trees (100 trees) fit on the 1,580 TRAIN rows only (checked: each tree saw 1,580 rows); random 80/20 split. Two independent runs of `scripts/run_macamp_round.py` with the project defaults (`config_partB.yaml` = `config.yaml` with data / regressor / out_dir set): Qwen (qwen3.5:9b, Ollama, thinking off) and Gemini as reviewers, Gemini as Area Chair, rescoring on, batch shuffle seed 42, batches of 10, Foldseek not installed (similarity not available for every peptide). Both runs use the same batch members, so differences between the runs come from LLM sampling only. The 10 Foldseek templates are the 10 most potent TRAIN peptides.

Table columns: `Sa` = Hill score of the converted MIC, `Sb` = Macrel P(AMP), `tox_ml` / `tox_hybrid` = ToxinPred 3 ML and hybrid score, `tox_flag` = hybrid >= 0.38; `r` = Stage-0 score, `rank` = rank by r among the 30 (1 = best). ToxinPred 3 ML score from a second call of the same command; its hybrid score equals the pipeline's `toxicity` (largest difference 0.0e+00). Hybrid = ML + motif term (-0.5 for a non-toxin motif hit), clipped at 0.

Same batch members in both runs: **True**. Tool outputs (pmic_pred, toxicity) agree between the runs. Nearest-TRAIN identity of the 30: median 0.83, max 0.97, 16 with identity >= 0.8 (a random split puts related peptides on both sides).

## Spearman correlations

| | all 30 | excluding true pMIC < -3 |
|---|---|---|
| true pMIC vs regressor pmic_pred | +0.706  (95% bootstrap interval +0.40 to +0.88) | +0.674  (95% bootstrap interval +0.37 to +0.87) |
| true pMIC vs r, run 1 | +0.515  (95% bootstrap interval +0.12 to +0.82) | +0.464  (95% bootstrap interval +0.04 to +0.80) |
| true pMIC vs r, run 2 | +0.386  (95% bootstrap interval -0.03 to +0.70) | +0.325  (95% bootstrap interval -0.10 to +0.68) |
| rank run 1 vs rank run 2 | +0.855  (95% bootstrap interval +0.67 to +0.95) | +0.842  (95% bootstrap interval +0.62 to +0.95) |

n = 30 and 29. For reference only (not asked): true pMIC vs G = sqrt(Sa)*sqrt(Sb), i.e. the ranking without the LLM step, all 30: +0.410  (95% bootstrap interval -0.01 to +0.73).
Reference: Spearman of true pMIC vs pmic_pred on the whole TEST file (n = 395): +0.687.

## Sc per review batch

| batch | Sc run 1 | Sc run 2 | difference | g run 1 | g run 2 | components run 1 (EFF/Safe/DevStruct/Orig) | components run 2 | min responders (run1/run2) |
|---|---|---|---|---|---|---|---|---|
| 0 | -0.040 | +0.121 | +0.161 | 0.440 | 0.560 | +0.04/-0.42/+0.19/+0.04 | +0.61/-0.09/-0.15/+0.12 | 2/2 |
| 1 | +0.142 | +0.325 | +0.183 | 0.576 | 0.702 | +0.09/+0.39/+0.40/-0.31 | +0.47/+0.18/+0.57/+0.07 | 2/2 |
| 2 | +0.517 | +0.044 | -0.473 | 0.807 | 0.503 | +0.75/+0.76/+0.35/+0.20 | +0.37/+0.06/-0.07/-0.18 | 2/2 |

Mean |difference| 0.272, largest 0.473 (Sc runs from -1 to +1; the gate g = sigmoid(6((Sc+1)/2 - 0.52)) turns that into a factor on r).

## Failed calls

- run1: LLM failures {'batches_with_failed_reviewer': 0, 'batches_with_failed_area_chair': 0} (reviewers failed per batch [[], [], []], Area Chair failed per batch [False, False, False]); tools failed {'macrel': 0, 'toxinpred3': 0, 'structure': 0, 'foldseek': 30}; similarity not available for 30; 436.6 s.
- run2: LLM failures {'batches_with_failed_reviewer': 0, 'batches_with_failed_area_chair': 0} (reviewers failed per batch [[], [], []], Area Chair failed per batch [False, False, False]); tools failed {'macrel': 0, 'toxinpred3': 0, 'structure': 0, 'foldseek': 30}; similarity not available for 30; 567.0 s.

## Sb sanity check (scripts/check_sb.py, done before these results were read)

TRAIN has only 75 peptides with pMIC >= 0.5 (not ~100); all 75 were used. Each was shuffled once (residue order, seed 42; none unchanged). Mean Sb **0.704** original vs **0.559** shuffled; AUC original vs shuffled **0.711** (95% bootstrap interval 0.63 to 0.79; over 10 other shuffles 0.69 to 0.74); the original scored higher in 81% of the pairs; Sb >= 0.5 for 88% vs 68%. A shuffle keeps the composition, so this measures how much of Sb depends on residue order, not whether Sb separates AMPs from non-AMPs. For context only: the same 75 vs the 75 least potent TRAIN peptides (pMIC <= -2.7, mean Sb 0.308): AUC 0.887 (0.82 to 0.94). The sample contains 5 peptides of the suspect Cys-rich family (CTTC motif).


## How far to trust this

n = 30 pairs: a Spearman has a standard error of roughly 0.2 and the intervals above are wide, so differences of a few tenths between the numbers are not distinguishable. Stratifying by true pMIC spreads the labels evenly, which changes the correlation compared with the whole TEST file (compare the reference line). Only one peptide has true pMIC < -3, so the 'excluding' column changes one pair. Two runs show the LLM noise of Sc on one set of 30 peptides, not its distribution. The peptides are from a random split: related peptides are on both sides, so this does not say how the pipeline behaves on dissimilar sequences. No conclusion beyond that is supported.
