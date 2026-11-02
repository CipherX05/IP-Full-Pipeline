# V1 and V2, three loops each (2 Nov 2026)

Outputs are computational candidates: nothing was synthesised or tested. The regressor (the PAAC + Length + SOC Extra Trees, sha1 3bc2e59a..., random split) is the selection tool and is least reliable far from TRAIN; APEX shows no rank agreement with our TEST labels (Spearman 0.015); there is no wet-lab validation. Nothing about activity is claimed.

## What was run
- `scripts/run_three_loops.py --out-root runs/v1_v2_3loops` (16:07 to 20:43 IST, 4 h 35 min: V1 16:07-18:11, V2 18:11-20:43). It wrote `config_run.yaml` (the project `config.yaml` with only run-specific overrides: data and regressor paths, `loop.n_loops` 3, `loop.out_dir`, `macamp.review_repeats` 2, tool paths), ran the PREFLIGHT, then `scripts/run_loop.py --macamp --version v1` and `--version v2` one after the other (separate out dirs `arms/v1`, `arms/v2`, logs `arms/v1.log`, `arms/v2.log`).
- Settings (fixed before the run, not changed): V1 = the selected VAE (`runs/v1_sweep/selected/vae.pt`: beta_max 1.0, word_dropout 0.3, 98 epochs); V2 = `diverse_potent` seeds (max identity 0.5), filters net charge >= 1, Cys fraction <= 0.15, Cys count <= 1, `protect_wt_cys`, `drop_same_composition`, 100 seeds per loop (winners of the previous loop first); n_candidates 1000, expensive_top_k 100, n_keep 20, review batch 10, `review_repeats` 2, Qwen (qwen3.5:9b, thinking off) + Gemini (gemini-2.5-flash) reviewers, Gemini Area Chair, rescoring on, batch shuffle seed 42, tox_filter off, tox_flag threshold 0.38.
- PREFLIGHT (`preflight.json`): one tiny real call to gemini-2.5-flash passed (reply "OK", 4.2 s). The driver repeated it before the loops (also passed).
- After the loops: `scripts/run_apex.py` (APEX venv) on the kept 20 of every loop (`apex/`), `scripts/summarize_three_loops.py` (`report/`: `report.md`, `report.json`, `kept_<v>_loop<L>.csv`, `combined_final_kept.csv`, `compact_tables.md`). The report re-runs the ToxinPred 3 CLI on the kept peptides to get the ML score next to the Hybrid score (checked equal to the Hybrid score the loop used, all 120 kept rows).

## Failed Gemini calls per loop (a call = one Gemini reviewer answer or one Area Chair answer of one review; 40 per loop)
| loop | Gemini failed | reviewer / chair | Qwen failed | reviews with no parsed score (Qwen free text) |
|---|--:|--:|--:|--:|
| V1 loop 1 | 23 of 40 (57%) MARKED | 11 / 12 | 0 of 20 | 0 of 20 |
| V1 loop 2 | 40 of 40 (100%) MARKED | 20 / 20 | 0 of 20 | 1 of 20 |
| V1 loop 3 | 40 of 40 (100%) MARKED | 20 / 20 | 0 of 20 | **20 of 20** |
| V2 loop 1 | 40 of 40 (100%) MARKED | 20 / 20 | 0 of 20 | 0 of 20 |
| V2 loop 2 | 40 of 40 (100%) MARKED | 20 / 20 | 0 of 20 | 0 of 20 |
| V2 loop 3 | 40 of 40 (100%) MARKED | 20 / 20 | 0 of 20 | 0 of 20 |
Every failure is 429 RESOURCE_EXHAUSTED (one 503 in V1 loop 1). 17 Gemini calls succeeded in V1 loop 1 and the preflights made 3: 20 requests, as on 28 Oct (a daily cap of about 20 is the likely cause, not verified). So the review of every loop except the first 17 calls of V1 loop 1 was Qwen alone; "responders" per dimension was 1, not 2.

## A review that is not a review: V1 loop 3
In V1 loop 3 all 20 Qwen replies are free-text summaries ("Based on the data provided, ... variants of a protein ... peroxidase") instead of the four-line review format. No `[Score_...]` tag was parsed, responders were 0 on all four dimensions and Sc is exactly 0.0 for all 10 batches. The pipeline only flags the fixed "did not provide a comment" texts, so this was not flagged. Consequence: Sc is the same for every peptide, r = G x constant, and the V1 loop 3 kept set is ranked by G = sqrt(Sa) x sqrt(Sb) alone. V1 loop 2 had one such review of 20. Why Qwen ignored the format in loop 3 is not known (the prompt code is the same; the batches hold Cys-rich 37-42-mers). Nothing was changed or rerun.

## Time per stage (seconds; V1 / V2)
Setup: load regressor 0.1 / 0.2, load generator (VAE / ESM2) 10 / 82, 10 template structures 126 / 127. Per loop (loop 1, 2, 3): generation 0.6, 0.6, 0.8 / 454, 436, 494; cheap tools on 1,000 candidates 37, 36, 44 / 80, 81, 77; ESMFold on 100 peptides 319, 319, 420 / 474, 472, 418; LLM review 1943, 1697, 2415 / 2206, 1836, 1849; whole loop 2300, 2053, 2879 / 2760, 2389, 2344. Foldseek is not installed: similarity unavailable for 100 of 100 shortlisted peptides in every loop; Macrel, ToxinPred 3 and ESMFold had 0 failures.
