# tanish_pipeline

Agent-guided antimicrobial peptide design on the MAC-AMP structure, without reinforcement learning.
Prototype. One loop each of V2 and a random-edit baseline has been run (28 Oct 2026, 1,000 computational candidates each, `runs/v2_vs_random/`); nothing has
been tested in a lab, no second loop has run, and Gemini's quota ran out during the runs. See `../CLAUDE.md` for decisions, open items and what is verified.

pMIC = negative log MIC, HIGHER = MORE POTENT (the paper's label is the opposite sign).

## Loop
generate (V1 VAE de novo, or V2 ESM2 seed-guided) -> drop known peptides -> regressor + cheap tools on all
-> pre-rank, shortlist -> structure (+ Foldseek) + LLM review on the shortlist -> scoring function -> keep 20 -> winners feed the next loop.

V2 takes `esm2.n_seeds` (100) seeds per loop (last loop's winners first, then TRAIN seeds by the seed rule after the seed filters, each seed
once per run): up to 9 single mutants per seed, then double mutants if fewer than `n_candidates` remain. See "V2 generator" below.
All generated sequences are **computational candidates**: nothing has been synthesised or tested.

## Setup
- **Python 3.11** (developed and tested on 3.11.9, Windows 11). `pip install -r requirements.txt` is enough for the tests, V1 (`train_vae.py`), `train_regressor.py` with the
  default `composition` featurizer, and everything that does not use an external tool. `requirements-lock.txt` has the exact versions of a run in which the full test suite passed.
- **The dataset is not in the repository.** The FINAL dataset (given 15 Nov 2026) is the folder `pMIC_split_Model_Datasets` next to this one:
  `Extracellular_Natural_TRAIN.csv` (3,068 rows) and `_TEST.csv` (767 rows), columns `Sequence,pMIC`, lengths 5-50, pMIC -1.89 to 3.00, no duplicates,
  no non-canonical residues, no TRAIN/TEST overlap, split exactly 80/20. `config.yaml`, `configs/pmic_split_paac_soc_etr.yaml` and
  `scripts/run_three_loops.py` point at it by absolute path; change those three if the folder moves. It REPLACED the earlier 1,580 / 395 split, which is
  not a subset of it (411 peptides gone, 2,271 new, 331 shared labels moved by more than 0.05) and whose suspect sub -3 labels are gone.
  **Models fitted on the old split must not be used with this one:** 256 of the 767 new TEST peptides (33.4%) were in the old TRAIN set. The regressor was
  retrained (`models/pmic_split_paac_soc_etr.joblib`); the V1 VAE checkpoints under `runs/` were NOT, so V1 needs retraining before it is run again.
  `python scripts/make_split.py --all data/all.csv --out data` makes a split from one file. The per-run configs under `runs/` keep the absolute paths of the
  run they belong to (the old split): they are records, not templates.
- **Optional external tools** (set as environment variables, never in a file; a missing tool is reported by the script, it does not break the others):

| Tool | What it is used for | Setup |
|---|---|---|
| Macrel | Sb (AMP probability) in the MAC-AMP round: `run_macamp_round.py`, `run_loop.py --macamp`, `check_real_tools.py`, `check_sb.py`; one test | Its model only loads with scikit-learn 1.2.2: make a separate venv with `macrel` and scikit-learn 1.2.2 and set `AMPTOOLS_PYTHON` to its `python.exe` |
| ToxinPred 3 | `toxicity` / `tox_flag` in the same scripts | The `toxinpred3` command (here in the same tools venv, `TOXINPRED3_CMD`); its hybrid model needs **Perl** on the PATH (`AMP_TOOLS_PATH` adds a folder to the PATH; on Windows this project used a small shim to WSL's perl) |
| Foldseek | structural similarity of the shortlist to the template structures | No Windows build: install it in WSL and set `FOLDSEEK_WSL=1`, `FOLDSEEK_EXE` (path inside WSL) and, if it is not Ubuntu, `FOLDSEEK_WSL_DISTRO`. Without it the similarity is reported as "not available" and the reviewers are told so |
| ESMFold | pLDDT and the template structures in the MAC-AMP round | `facebook/esmfold_v1` is downloaded on first use (about 8 GB; the language model runs in fp16 so it fits an 8 GB GPU) |
| ESM2 650M | V2 and the random baseline (`generate_v2_candidates.py`, `run_loop.py --version v2` / `random`) | `facebook/esm2_t33_650M_UR50D` is downloaded on first use (about 2.6 GB; CPU is enough, frozen) |
| Ollama | the Qwen reviewer | install Ollama and `ollama pull qwen3.5:9b` (about 6.6 GB); the server is expected at `http://localhost:11434` (`OLLAMA_HOST` to change it) |
| Gemini | the second reviewer and the Area Chair | put the key in the **user-level environment variable `GEMINI_API_KEY`** (or `GOOGLE_API_KEY`); it is read at call time and never written to a file or a config. The `google-genai` SDK comes with `requirements.txt`. Quotas matter: the key used here ran out of quota during the V2-vs-random runs (HTTP 429), see CLAUDE.md |

- **Pfeature** is needed only for the PAAC + Length + SOC regressor (`featurizer: custom`, `pfeature_features:make_paac_length_soc`, `configs/repro_paac_soc_etr.yaml`): set
  `PFEATURE_PARENT` to the folder that contains the Pfeature package (see "Your own features"). It is not in the repository. With the default `composition` featurizer it is not needed; one test is skipped without it.
- **Tests** (`python -m pytest tests`): the full suite needs no data. Two tests skip unless the optional tools are present: the Pfeature test (`PFEATURE_PARENT`) and the real-Macrel test (`AMPTOOLS_PYTHON`);
  two more download the `esmfold_v1` tokenizer (a few KB) and skip when offline.
- **Windows and line endings:** with Git for Windows' default `core.autocrlf=true`, a clone turns text files into CRLF. The root `.gitattributes` pins the prompt files that the tests compare with the
  upstream MAC-AMP copies to LF, so those tests pass with the default git settings.

## Steps
```
pip install -r requirements.txt
# train.csv / test.csv (columns: sequence, pMIC) under data/, then edit config.yaml
# only if you do not have the project's two files:  python scripts/make_split.py --all data/all.csv --out data
python scripts/train_regressor.py --config config.yaml      # reports CV/test R2, PCC, gap <= 0.02? ; stores the featurizer with the model
python scripts/train_vae.py --config config.yaml            # V1: epoch search on a held-out 10% of TRAIN, then retrain on ALL of TRAIN
python scripts/vae_diagnostics.py --config config.yaml      # V1: 1,000 samples vs TRAIN (memorisation, identity, length, composition, charge, posterior collapse)
python scripts/generate_v2_candidates.py --config config.yaml --out-dir runs/v2_candidates --n-seeds 5   # V2 alone: seeds -> candidates.csv, no scoring
# (scripts/finetune_esm2.py exists but is NOT used: ESM2 stays frozen)
python scripts/run_loop.py --config config.yaml --version v1 --no-llm   # first run without LLMs
python scripts/run_loop.py --config config.yaml --version v2
python scripts/run_loop.py --config config.yaml --version v2 --macamp      # steps 3-6 done by the MAC-AMP port (real tools + Qwen/Gemini reviewers)
python scripts/run_loop.py --config config.yaml --version random --macamp --match-candidates runs/<run>/v2/loop1_candidates.csv   # baseline, n_loops 1
python -m pytest tests
```
Outputs go to `runs/<run>/<version>/`: `loopN_top20.csv`, `loopN_shortlist.csv` (all scores, nearest-training identity),
`summary.csv`, `run_meta.json` (settings, tools used, every warning), reviewer notes and agent-written scorer code if enabled.
If a tool column such as `amp_prob` is empty (tool off or missing), the loop says so and the scorer ignores that term.

## V2 generator (seed-guided, frozen ESM2 log-odds)
`ampdesign/generators/esm_lm.py`, settings under `esm2:` in `config.yaml` (all site-rule and seed-filter values are placeholders, not decided by Tanish).
ESM2 (`esm2_t33_650M_UR50D`) is frozen: no parameter is trained or fine-tuned, it is only called under `torch.no_grad()`; CPU is enough.
- **Score:** masked marginal, `log p(a | seed with i masked) - log p(wt_i | seed with i masked)`, one batch of L masked copies per seed.
- **Site rule:** never edit position 0 (positions are 0-based); never substitute to Met or Cys (`exclude_met`, `exclude_cys`); never edit a position
  where the seed has a Cys (`protect_wt_cys`, so a Cys is neither added nor removed; added 28 Oct 2026 after the 5-seed test showed Cys removals); per seed
  take the 3 positions with the largest best-gain (no minimum gain: a negative best-gain is still chosen) and at each the 3 allowed substitutions with the
  largest log-odds: up to 9 single mutants. Length unchanged, the 20 canonical amino acids only.
- **Top-up:** after dropping duplicates, anything in TRAIN and anything seen earlier in the run, if fewer than `n_candidates` remain, double mutants
  (two of the seed's chosen singles at different sites; best summed log-odds first, not re-scored) are added until the target or none are left.
- **Same composition (added 28 Oct 2026, `drop_same_composition: true`):** a candidate whose amino-acid composition equals its seed's is dropped. Only a swap can do this
  (a double mutant whose two residues exchange places); the composition-based regressor cannot tell it from the seed and returns the seed's own value. The next
  double fills its place, so the budget is still met. The random baseline redraws it. `rule_violations` checks it too.
- **Seeds:** rule `diverse_potent` (existing), `n_seeds: 100`, then three placeholder filters on the TRAIN seeds, applied in this order: `seed_min_net_charge: 1`
  (K + R - D - E), `seed_max_cys_fraction: 0.15`, `seed_max_cys_count: 1` (each null = off; a missing `seed_max_cys_count` means 1); peptides with
  non-canonical residues are always dropped. The loop logs how many peptides each filter removed (in order, and how many fail each filter on its own)
  and the length distribution (min / median / max) of the eligible seeds and of the chosen seeds.
  Loop 2+: the previous loop's 20 winners are the first seeds (not filtered), then TRAIN seeds fill up to `n_seeds`.
- **Output:** `candidates.csv` (`loopN_candidates.csv` in a loop) with `sequence, seed, positions, wt, mut, esm_logodds, n_mut`; for a double,
  positions / wt / mut are `7;12` / `A;K` / `L;R` and `esm_logodds` is the sum of the two single log-odds. `esm_lm.rule_violations` re-checks a table
  against the rules independently of the generator.

## V1 generator (de novo sequence VAE)
`ampdesign/generators/vae.py` (model, training, sampling), `vae_diagnostics.py` (statistics), `scripts/train_vae.py`, `scripts/vae_diagnostics.py`; settings under `vae:` in
`config.yaml`. The outputs are computational candidates: nothing has been synthesised or tested. No LLM is involved in V1 itself.
- **Model:** unconditional; embedding + bidirectional GRU encoder -> latent of 32 dimensions -> GRU decoder (the latent is the initial state and is also fed at every step).
  KL annealing: beta rises linearly to `beta_max` over `anneal_epochs`.
- **Data:** the TRAIN file only (1,580 peptides, lengths 5-50, canonical residues; the script stops, it never drops rows). The pMIC label is not used. The test file is never read.
- **Epoch count:** 10% of TRAIN is held out ONLY to choose the number of epochs (the epoch after the annealing with the lowest held-out loss `rec + beta_max * KL`, both with
  z = the posterior mean); then the model is trained again from scratch on ALL of TRAIN for that many epochs, because the generator uses the entire training set.
  `vae.epochs: <integer>` skips the search.
- **Sampling:** (a) z from the standard normal prior; (b) loop 2+: the previous winners are encoded and `z = mu(winner) + sigma * N(0, I)` is decoded (`noise` = sigma;
  `near_fraction` of the draws). Filters: length 5-50, canonical residues, no duplicates, nothing in TRAIN or already seen. The V2 edit rules (position 0, Met, Cys) do not apply.
  `generator.last_stats` counts every draw and what removed it; the loop logs it.
- **Diagnostics** (`vae_diagnostics.py`, 1,000 samples vs TRAIN): exact TRAIN copies (memorisation), uniqueness, validity, nearest-TRAIN identity (our identity), length,
  amino-acid composition (total variation), net charge, and posterior collapse (reconstruction accuracy and KL per epoch, active latent units, token accuracy with the
  posterior mean vs a random prior z). The collapse thresholds are placeholders.
- **First real run (28 Oct 2026, `runs/v1_vae/`):** epoch search chose 46 epochs (held-out loss rises afterwards), 338 s on CPU; of 1,000 prior draws 0 of 980 valid ones were
  exact TRAIN copies and all were unique; nearest-TRAIN identity median 0.33 (random peptides with TRAIN's composition 0.25, natural held-out peptides 0.67); length, composition and
  net charge are close to TRAIN; KL only 1.8 nats per sequence and perturbed decodes around a source are barely related to it (a weak latent). Nothing was tuned afterwards.
- **Latent sweep (29 Oct 2026, `scripts/vae_sweep.py`, `runs/v1_sweep/`):** beta_max {0.1, 0.3, 1.0} x word_dropout {0.0, 0.3} on TRAIN only (the 10% held out for the epoch search is also the evaluation set;
  no test file, no LLM). Per configuration: the epoch by held-out loss, then identity of the decode of mu (sigma 0 and 0.5) to its own source vs another source on the held-out peptides, token accuracy,
  and 1,000 prior samples (% valid, nearest-TRAIN identity, length KS, composition total variation, net-charge KS). Selection rule, fixed before the run: among configurations with >= 90% valid,
  composition TV <= 0.05 and length KS <= 0.10, the largest (own - other identity at sigma 0.5); none qualifies = change nothing. Selected: beta_max 1.0, word dropout 0.3, epoch 98
  (`runs/v1_sweep/selected/`, retrained on all of TRAIN). Word dropout: decoder input tokens (not the start token, not padding) are replaced
  by an unknown token during training; that token exists only in models trained with it.
- **Default V1 model (29 Oct 2026):** `config.yaml` now points at the selected model, `runs/v1_sweep/selected/vae.pt` (beta_max 1.0, word_dropout 0.3, 98 epochs). The first V1 model
  is `runs/v1_vae/vae.pt` (beta_max 1.0, word_dropout 0.0, 46 epochs; its path is kept in a comment in `config.yaml`). Loading the default checkpoint through the config was checked;
  no loop has been run with it. Do not run `train_vae.py` on this config without changing `path` first: it would overwrite the files in that folder.
- **Rule and result of the sweep (rule written before the run):** only (beta_max 1.0, word dropout 0.0) and (1.0, 0.3) met the limits (>= 90% valid, composition TV <= 0.05, length KS <= 0.10); (1.0, 0.3) had the larger
  own-minus-other identity (+0.054 vs +0.018). The four lower-beta configurations all missed the LENGTH limit (KS 0.108 to 0.201); three also missed the composition limit. The two nearest misses are small
  (0.3 / 0.0: length by 0.008; 0.3 / 0.3: composition by 0.0003, but its length KS is 0.131 too, so it would not have qualified either). They use the latent more, but their prior samples do not match TRAIN's lengths.
- **The latent of the default model is weak.** A decode of mu(source) + 0.5 * noise has identity 0.073 to its own source on the 158 held-out peptides and 0.095 around 100 TRAIN peptides (which the final model has seen);
  only 6% of those decodes reach identity >= 0.5 to their source. Inference (no loop 2 has been run): the loop 2+ feedback around the winners therefore behaves almost like prior sampling with a weak composition bias.
  Aggregate-posterior sampling (z drawn from the encoder's posteriors over TRAIN instead of N(0, I)) is an untested option: not implemented, not run.
- **How reliable is the regressor far from TRAIN?** `scripts/regressor_by_identity.py` bins the 395 TEST peptides by nearest-TRAIN identity (<0.4: R2 0.32, 0.4-0.6: 0.35, 0.6-0.8: 0.55, >=0.8: 0.62).
  `scripts/score_v1_cheap.py` puts V1 (cheap tools + regressor only) next to the saved V2 and random runs. Same regressor for selection and evaluation: no V1 / V2 / random claim.
- **Placeholders:** everything in `vae:` except `latent` 32, `holdout` 0.10 and `min_len` / `max_len` 5 / 50: `hidden` 128, `emb` 32, `batch_size` 64, `lr` 1e-3, `clip` 1.0,
  `beta_max` 1.0, `anneal_epochs` 20, `max_epochs` 100, `seed` 42, `temperature` 1.0, `noise` 0.5, `near_fraction` 0.5, `active_unit_threshold` 0.01, `device` cpu, `word_dropout` 0.3 (the value chosen by the sweep rule among 0.0 / 0.3; 0.0 = off, the first V1 run).

## Random-edit baseline for V2
`RandomEditGenerator` in the same file, run with `scripts/run_loop.py --version random --match-candidates <V2 loop1_candidates.csv>` (one loop only).
It exists so that V2's candidates can be compared with candidates that are made the same way except for the choice of edits.
- **Same as V2:** the seeds (it refuses to run if a seed of the V2 table is missing), the candidate budget, and the mix: for every seed exactly as many single
  and as many double mutants as V2 made for that seed. The same rules: no edit at position 0 or at a seed's Cys, no substitution to Met or Cys, length
  unchanged, canonical residues only, no duplicates, nothing in TRAIN, nothing equal to a seed, and never the seed's amino-acid composition (a swap is redrawn).
- **Different:** each site is drawn uniformly among the allowed positions and the new residue uniformly among the 18 allowed amino acids (20 minus Met and Cys)
  other than the residue already there; a double is two different sites drawn without replacement. Seeded RNG (`esm2.random_baseline_seed: 42`, a
  placeholder), mixed with the seed sequence so a seed's draws do not depend on the other seeds. A draw that is a duplicate / known / a seed is redrawn.
- **esm_logodds** is filled with the same frozen ESM2 and the same formula as V2 (a double = sum of the two single log-odds in the wild-type context) so the
  two sets can be compared; the log-odds never influence what is drawn. Nothing is trained.
- `run_loop.py --macamp` replaces steps 3-6 of the loop with the MAC-AMP port (`macamp_round`: Macrel, ToxinPred 3, regressor -> Sa, ESMFold, reviewers, Stage-0
  score r); `scripts/summarize_v2_vs_random.py` summarises one V2 and one random run (top-20 tables, Sc per batch, stage timings, and how much of the variance of
  `pmic_pred` lies between seed families and within them).
- Selection (Sa, the shortlist, r) and evaluation (`pmic_pred`) use the SAME regressor, so such a comparison does not show that V2 is better than random.

## Your own features (Pfeature, Ankh, ESM3)
Write a module the project can import (put it in this folder), e.g. `my_features.py`:
```python
def make_featurizer():
    def featurize(seqs):          # list[str] -> 2-D numpy array, the same code you used for your scores
        ...
    return featurize
```
and set in `config.yaml`: `regressor: {featurizer: custom, custom: "my_features:make_featurizer", estimator: ETR}`.
`train_regressor.py` stores the featurizer name with the model and `run_loop.py` refuses to run if the config says something else.

Your Pfeature descriptors are already wrapped in `pfeature_features.py` (settings copied from `tool.ipynb`). Point it at your
Pfeature copy and run the check that reproduces the recorded Extra Trees row (PAAC + Length + SOC, CV 0.5164, test 0.5143):
```
$env:PFEATURE_PARENT = "C:\Users\tanis\OneDrive\Documents\Summer Sem 3\IP\tool"     # the folder that contains the Pfeature package
python scripts/train_regressor.py --config configs/repro_paac_soc_etr.yaml
```
Column order changes Extra Trees' result a little (about 0.005 CV, 0.01 test), so keep the order given in the factory.
Ankh and ESM3 extraction is not built in on purpose: it was never run here.

## Independent check of the finalists
Set `loop.finalist_check: "module:function"` where the function takes `list[str]` and returns predicted pMIC (higher = more potent)
from a predictor that is not the loop's regressor (the paper used APEX 1.1). It runs on the finalists only; `indep_pred` and
the Spearman correlation with the regressor are written to the outputs. It is never used to select.

## APEX as an independent predictor (sanity measure; run 2 Nov 2026)
APEX (Wan et al., Nat Biomed Eng 2024; https://gitlab.com/machine-biology-group-public/apex) predicts the MIC of a peptide for 34 bacterial strains. **Its code and weights are not in this repo** (Penn Software
APEX licence: non-profit research use, no distribution to commercial third parties; `.gitignore` blocks them): a shallow clone lives in `C:\Users\tanis\tools\apex` and runs in its own venv (`C:\Users\tanis\tools\venv_apex`,
Python 3.11, torch 2.6.0+cu124, `torch.load(weights_only=False)` loaded all 40 pickles on the first attempt). `apex:` in `config.yaml` holds the settings, fixed before the run.
- `scripts/run_apex.py --input FILE.csv --seq-col COL --out OUT.csv` (run with the venv's Python) writes, for every input row in order, `apex_flag`, `pmic_<strain>` (34 columns; pMIC = -log10 MIC in uM = network output - 6,
  the 40 MICs averaged in uM as in APEX's own `predict.py`), `apex_primary` (PRIMARY: mean of the 34) and `apex_ecoli` (SECONDARY: mean of the 4 strains named "E. coli"). Sequences shorter than 8, longer than 50 or with a letter
  outside the 20 amino acids get NaN and a flag; nothing is truncated or dropped. It reproduces the authors' own `predict.py` output (largest relative MIC difference 3.3e-7 on the clone's example peptides).
- `scripts/summarize_apex.py` makes the validation on the TEST file (395) next to the saved regressor, and the per-arm statistics for the saved V1, V2 and random candidates (all 1,000 and the top 20 by G, shares flagged,
  delta to the seed for V2 and random). `scripts/overlap_check.py` counts exact matches and identity >= 0.8 between our sets and other predictors' training CSVs (counts only).
- **Result (RAN, details in `runs/apex_validation/`, `runs/apex_candidates/`, `runs/overlap_check/`, and CLAUDE.md):** on the 385 TEST peptides APEX scored, APEX PRIMARY has Spearman 0.015 with the true pMIC (our regressor 0.671 on the same
  peptides, random split); its values are compressed (sd 0.22 against 0.97) and about one log unit less potent than the labels. APEX is therefore a weak checker for this data set. It was **not** used to select anything; the candidates were
  selected with our regressor. APEX's training data include DBAASP (one of our 14 sources); no sanity measure here supports a claim that V1, V2 or random works.

## The final dataset and the regressor on it (15 Nov 2026)
The regressor was retrained with the RECORDED recipe unchanged (Pfeature PAAC + Length + SOC, Extra Trees 100 trees, random 80/20, pooled 5-fold CV, test scored once):
`python scripts/train_regressor.py --config configs/pmic_split_paac_soc_etr.yaml` (needs `PFEATURE_PARENT`). Result on 3,068 / 767: **CV R2 0.3945 (PCC 0.6315, RMSE 0.4782) and
test R2 0.4637 (PCC 0.6810, RMSE 0.4554), gap 0.0692 - so it does NOT qualify** under the project rule |train - test| R2 <= 0.02 (on the old split the same recipe gave
0.5164 / 0.5143, gap 0.0021). Test R2 above CV R2, and a lower RMSE with a lower R2, are what the narrower label range does: the old set's -6.85 tail inflated the variance the
model was scored against. Nothing was re-tuned after seeing this, and the feature-combination search behind the recipe has not been repeated on the new data: which regressor
feeds the loop is open again. `configs/repro_paac_soc_etr.yaml` is kept unchanged so the historical row on the old split can still be reproduced.
**All the compositional features (Saloni, 17 Nov 2026).** "use all the features not just PAAC and SOC (compositional features, except TPC and ALLCOMP)" is implemented as `pfeature_features:make_all_composition`: tool.ipynb's `base_features` verbatim and in his order - aac, apaac, ctd, dpc, paac, pcp, qos, rri, sep, spc, ser, length, atc, btc, pri, ddr, ctc, soc = 1,190 columns. Those 17 are exactly the descriptors his own combination search used; TPC and ALLCOMP are excluded as instructed, and so are `aai`, `acr` and the binary-profile descriptors, which he never used and which are not compositional. Order matters (Extra Trees splits by column index). Train it with `python scripts/train_regressor.py --config configs/pmic_split_all_composition_etr.yaml`. Result on 3,068 / 767: **CV R2 0.4018 (PCC 0.6354, RMSE 0.4753) and test R2 0.4709 (PCC 0.6958, RMSE 0.4523), gap 0.0691 - it does NOT qualify either.** Against the 24-column PAAC + Length + SOC on the same split that is +0.0074 CV and +0.0073 test, inside the documented noise level, with the gap unchanged: the ~0.069 gap is a property of this split, not of the feature set. Methodology is his combination search unchanged (plain concatenation, no feature selection); his separate single-feature engine would add `VarianceThreshold(0.01)` + `SelectKBest(k=100)` above 150 columns, which was deliberately NOT applied in the model itself; tested afterwards as one separate CV experiment (selector fitted inside the folds) it made CV WORSE (per-fold mean R2 0.3585 against 0.3900), so the test set was not scored. The numbers behind the facts about this dataset are in `runs/final_dataset_facts/`. This model is what `scripts/run_three_loops.py` now loads.

**Not done on the final dataset:** no loop, no V1 retraining or latent sweep, no APEX re-run, no overlap counts, no reliability-by-identity bins. Every run reported below used the OLD split.

## Three loops of V1 and V2 (run 2 Nov 2026, OLD 1,580 / 395 split)
`scripts/run_three_loops.py --out-root runs/v1_v2_3loops` makes one tiny real Gemini call (preflight; any failure stops everything, nothing falls back to a Qwen-only set-up), then runs `run_loop.py --macamp` for V1 and V2, 3 loops each, one after the other, with
`progress.json` / `progress.md` (per loop: batches done, Gemini calls and failures; a loop with more than 20% failed Gemini calls is marked and the run continues). `scripts/summarize_three_loops.py --root runs/v1_v2_3loops` writes the report
(`report/report.md`): the 20 kept computational candidates after loop 3 per version (lineage, charge, pmic_pred, Sa, Sb, ToxinPred 3 ML and Hybrid score, tox_flag, nearest-TRAIN identity, pLDDT, Sc with its two repeats, r, APEX PRIMARY as a sanity column),
per-loop summaries and a combined table. **What happened (details in `runs/v1_v2_3loops/NOTES.md` and CLAUDE.md):** the preflight passed but the Gemini quota ended after about 20 requests, so all six loops are marked (23 to 40 of 40 Gemini calls failed) and the review was Qwen-only;
in V1 loop 3 Qwen answered in free text for all 20 reviews, so that loop was ranked by G = sqrt(Sa) x sqrt(Sb) alone; the V2 kept set collapsed onto one TRAIN root seed; ToxinPred 3 ML scores of all 40 final kept peptides are >= 0.62 (tox_flag False rests on a -0.5 term of the Hybrid score).
The regressor is the selection tool and is least reliable far from TRAIN; APEX shows no rank agreement with our TEST labels (Spearman 0.015); there is no wet-lab validation. Nothing about activity is claimed.

## Review-quality guard, Qwen retry, caps and report columns (added 2 Nov 2026; code and tests only, NO loop has been run with them)
These follow from the three-loop run above (a review that was not a review, V2 collapsing onto one root, V1 near-copies). Each is a deviation from MAC-AMP and is documented in the file it touches.
- **Review with no parsed score = failed call** (`ampdesign/review_quality.py`, `macamp.review_guard`, default ON in `config.yaml`). A reviewer's reply with no `[Score_*]` tag at all (free text, or a failed call) counts as failed; 1 to 3 of the 4 scores is "partial" and not failed.
  **Qwen retry** (`macamp.retry_unparsed_review`, ON; `discussion_agents.run_pipeline(retry_unparsed=True)`, header change 11): a local (Ollama) reply with no parsed score is asked once more with a short format reminder appended to the data; the second reply is kept if it has at least one score,
  otherwise the first. Gemini replies and failed calls are not retried. Retried and recovered counts are in `round<L>_review_quality.json`, in every batch json (`format_check`) and in the progress file.
  **Hard stop:** if MORE than `macamp.max_unparsed_share` (0.20) of ONE reviewer's reviews in a loop have no parsed score, or Sc is exactly 0.0 for every batch of the loop, `ReviewQualityError` is raised after the batch that makes it certain (the share is over the reviews PLANNED for the loop,
  batches x `review_repeats`, so 5 of 20 stops, 4 of 20 does not). The arm stops with the files already written kept (`round<L>_scored.csv`, the batch jsons, `round<L>_review_quality.json`, a partial `summary.csv` / `run_meta.json` with `stopped`), `scripts/run_loop.py` writes
  `STOPPED_review_quality.json` and exits with code 3, and `scripts/run_three_loops.py` shows the arm as STOPPED with the reason in `progress.json` / `progress.md` while the OTHER arm carries on. **The rule applies to every reviewer, Gemini included: a Gemini reviewer that returns nothing (429) is a review with no parsed score.**
  Replayed read-only on the saved batch files of the 2 Nov run (`scratchpad` replay, no LLM call), all six loops would have stopped: five on Gemini (after batch 6 in V1 loop 1, after batch 2 in the others) and V1 loop 3 on Qwen free text (after batch 2). The Qwen retry itself cannot be replayed.
- **Caps on the kept set** (`ampdesign/caps.py`, `macamp.max_per_root`, `macamp.max_per_nn`; both `null` = OFF). `max_per_root` (V2): at most N kept peptides share one lineage root (the TRAIN seed, found through the winners of earlier loops with `ampdesign/lineage.py`); `max_per_nn` (made for V1): at most N share the same nearest-TRAIN peptide.
  The final selection walks the r ranking, skips a peptide over a cap and goes on down the list; skipped peptides are in `round<L>_cap_skipped.csv` (rank, r, root, nearest, reason, how many kept already shared it), the shortlist file has `root_seed` and `cap_skipped`, and `rank` keeps the uncapped rank (gaps), so the uncapped ranking is the shortlist file sorted by `rank`.
  The cap acts only inside the 100-peptide shortlist: if the shortlist has too few peptides that fit, FEWER than `n_keep` are kept, the round logs a WARNING and `cap.underfilled` is true (nothing is relaxed). `max_per_root` is not applied (and logged) to an arm without lineage files. MAC-AMP keeps the top by r.
- **Report** (`scripts/summarize_three_loops.py`): a `near-copy` column (nearest-TRAIN identity >= 0.9); the ToxinPred 3 ML score next to the Hybrid score in every table, an `ML flag` (ML >= 0.38) next to `tox_flag` (Hybrid >= 0.38); the ToxinPred 3 CLI is run on ALL candidates of each loop, so the flag shares are given for all / shortlist / kept and the Hybrid score is checked for every candidate;
  a table of reviews with no parsed score, retries and caps per loop; a stopped arm is named at the top. `tox_filter` is unchanged (off). `--out-dir` writes the report elsewhere.

## MAC-AMP port (module 1, module 2, Stage-0 ranking)
`ampdesign/macamp_port/` holds the upstream code that is needed (each file says which upstream file and function it comes from and what was
changed); `ampdesign/macamp_round.py` chains it. The generators and the agent-written scorer are untouched and parked; `review_simple.py` is
our earlier simplified review, kept under that name.

- **pMIC to MIC, in one place (`macamp_port/boundary.py`):** pMIC = -log10(MIC in uM), higher = more potent. Upstream wants MIC in ug/mL, lower =
  better: `MIC[ug/mL] = 10^(-pMIC) x MW / 1000`, MW from ProtParam per peptide. The converted MIC is what the reviewers see and what the Hill
  score `Sa = 1 / (1 + MIC)` uses; the reviewer prompt's "unit: ug/mL" line is left as it is.
- **Ranking:** `r = clip01( sqrt(Sa) * sqrt(Sb) * sigmoid(6 * ((Sc + 1) / 2 - 0.52)) )`. Sa (Hill, from our regressor) and Sb (Macrel) are per
  peptide. Sc is the Area Chair's MetaScore, one number per review batch of 10, in [-1, 1], shared by the batch (as upstream does). So inside a
  batch the order is by sqrt(Sa * Sb) alone, and toxicity and structure only reach the score through the reviewers' Sc.
- **Reviewers (default `qwen_gemini_reviewers_gemini_ac`):** two reviewers, Qwen (Ollama) and Gemini, and Gemini as Area Chair. The Area
  Chair's disagreement penalty (gamma = clip(1 - 0.6 D, 0.6, 1)) applies only when 3 or more reviewers gave a score, so with two reviewers it
  never fires: Sc is the plain mean of the two reviewers' scores and the Area Chair only writes the comments. **This review is not
  disagreement-aware; do not describe it that way.** (Gemini is also the chair, so the two reviewers and the chair are not three independent
  opinions; the Area Chair prompt still says "three independent reviewers" because the upstream prompt text is unchanged.) The penalty is also
  driven by the `[Dist]` groups in the Area Chair's text: if the Area Chair call fails there are no groups and no penalty, even with 3 reviewers.
  `macamp_round` now flags every failed reviewer / Area Chair call in the batch file, the summary (`llm_failures`) and the log.
  With the old three-Qwen mode (`qwen_reviewers_gemini_ac`) a 3-reviewer panel can lose up to 40% on a dimension; those three are one model
  sampled three times, not independent reviewers. A Dist group in which every reviewer picked a neutral state counts as maximal disagreement
  (upstream's `1 - |mean|`). Gamma multiplies the dimension's mean score, so for a negative mean the "penalty" moves the score toward zero, i.e. up.
- **Rescoring (`macamp.rescore_reviewer_scores: true`):** each reviewer's `[Score_*]` is recomputed from its own tags (upstream did this only for
  Perplexity), because Qwen's own arithmetic was wrong in the one real test. Qwen's thinking stays off (`macamp.ollama.think: false`).
- **Toxicity:** the ToxinPred 3 Hybrid Score (`toxicity`, plus `tox_failed`) and `tox_flag` (`toxicity >= macamp.tox_flag_threshold`, default 0.38,
  the threshold the ported `toxinpred3_predict` uses; empty if the tool failed) are written to the scored, shortlist and top tables. The ranking
  stays MAC-AMP-faithful: Stage 0 does not use toxicity, so a toxic peptide can rank high. `macamp.tox_filter` (default `false`) removes flagged
  peptides from the final top-N when `true` (the next best take their places; `rank` keeps its gaps; peptides with no ToxinPred 3 value are not
  removed). The hybrid score is the ML score plus a motif term (-0.5 for a non-toxin motif, clipped at 0), so a 0.00 does not mean the ML model
  found the peptide non-toxic (e.g. ML 0.46 with a non-toxin motif gives 0.00; ML 0.895 with one gives 0.395, which is flagged).
- **Missing Foldseek similarity (deviation, 27 Oct 2026):** Foldseek is not installed here, so similarity is missing for every peptide. The
  reviewers used to get `null` and misread it (Gemini scored Orig +0.83 as "low homology", Qwen claimed "high similarity"). Now `sim_score` is the
  text `"foldseek_similarity: not available"` for a missing value (numbers pass through unchanged), the reviewer prompt has a new provision 4
  ("do not infer it; score Orig only from batch diversity and low-complexity / k-mer evidence"), and the round logs how many shortlisted peptides
  had no similarity (`no_similarity` in the summary and per batch).
- **Review repeats (deviation, 28 Oct 2026):** `macamp.review_repeats` (default 1 = one review per batch, the faithful behaviour). With N > 1 every
  review batch is reviewed N times with fresh LLM calls and the batch's Sc is the mean of the N values; every Sc is stored in the batch json
  (`Sc_repeats`, their sd in `Sc_sd`, every review in full under `repeats`). It costs N times the LLM calls. Why it exists: Sc is built from sampled
  LLM text and moved by up to 0.47 between two runs of the same batch (Part B). It reduces that noise; it does not make the reviews independent
  or disagreement-aware.
- **Batch composition (deviation, 27 Oct 2026):** the shortlist is shuffled with a seeded RNG (`macamp.batch_shuffle_seed`, default 42; `null` =
  off) before it is cut into review batches of 10. Before, batch 0 held the best 10 by pre-score, so the batch-level Sc noise fell systematically on
  the best peptides. Each batch file lists the pre-score rank of its members (`prescore_ranks`).
- **Gemini model:** `gemini-2.5-flash` (set in `config.yaml`; not yet Tanish's choice). With the key we tested (25-26 Oct 2026) `gemini-2.5-pro`
  answered 404 ("no longer available to new users"), the 3.1 pro models 429 (quota), `gemini-3.5-flash` 503 ("high demand") on 6 of 6 Area Chair
  attempts, and `gemini-2.5-flash` answered every call.
- **Reviewer prompt (deviation, 27 Oct 2026):** line 141 of `INDEPENDENT_REVIEWER_AGENT_en.txt` said "the free-text Chinese comment" (an upstream
  translation leftover; Gemini then wrote its comments in Chinese, Qwen did not). The word is now "English". Together with the new provision 4
  above, that is the only difference to the upstream prompt (a test rebuilds our prompt from the upstream file and compares). The Area Chair
  prompt and `CoreWordList_en.json` are still byte-identical copies.
- **Qwen via Ollama:** `<think>` blocks are stripped before parsing; `num_ctx` is set to 16384 because the two prompts are ~5k and ~7k tokens and
  Ollama's default window is 4096; `think` can be switched off in `config.yaml` (`macamp.ollama.think`).
- **Tools:** Macrel's model needs scikit-learn 1.2.2 and ToxinPred3's hybrid model needs perl and a POSIX shell, so both run from a separate
  venv (`AMPTOOLS_PYTHON`, `TOXINPRED3_CMD`, `AMP_TOOLS_PATH`); Foldseek has no Windows build (`FOLDSEEK_WSL=1`). `scripts/check_real_tools.py`
  runs every tool on 5 peptides and prints the output or the error; `scripts/run_macamp_round.py` runs a round on a CSV of candidates.

## Windows notes
Developed and tested on Windows 11 / Python 3.11. Macrel is normally a Linux (conda) tool; ToxinPred 3, Macrel and Foldseek
command lines in `config.yaml` have not been run here: check them against your installs before enabling.
Qwen via Ollama: `reasoning_effort: none` on a reviewer switches thinking off (much faster; scores differ).

## Before trusting a number
- The regressor is moderate (R2 about 0.5, random split). Selection favours its errors; an independent predictor is needed, but APEX (the only one run so far) does not reproduce our TEST labels (Spearman 0.015), so it is a weak checker.
- The label tails are suspect (see CLAUDE.md, "pMIC labels"): about 2.6% of peptides have pMIC < -3, and the three lowest labels imply MICs above
  1,000 mg/mL. The data are compiled from 14 databases and are used as they are (Saloni: the data is correct and must not be preprocessed); the
  -6.85 label traces to DRAMP18471, where the source writes "7.07 M", almost certainly a unit typo for uM. A known source-data issue, documented,
  not corrected. The V2 seed rule is `diverse_potent` (potency order with a similarity filter), not `top_pmic`.
- Placeholders: scoring weights, seed rule parameters (`seed_max_identity`, `seed_exclude`), number of sites and k for ESM2, shortlist size. Tool command lines and output columns in `config.yaml` must be checked against your installs.
- Foldseek needs a reference set (`tools.foldseek.target`); which one is not decided.
