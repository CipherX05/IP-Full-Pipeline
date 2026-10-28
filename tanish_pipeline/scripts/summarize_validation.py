"""Summarise a validation done with run_macamp_round.py on held-out TEST peptides (two or more independent runs).

Usage: python scripts/summarize_validation.py --out-dir runs/partB_test30 [--config runs/partB_test30/config_partB.yaml]
Reads  <out-dir>/test30_drawn.csv (sequence, true_pmic), <out-dir>/run*/round1_shortlist.csv, round1_summary.json, round1_batch*.json
Writes <out-dir>/table_test30.csv and <out-dir>/summary_partB.md (+ summary_partB.json).
With n = 30 this is a sanity check only: the bootstrap intervals show how little a Spearman of 30 pairs pins down.
"""
import argparse, glob, json, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def rho(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b)[0])


def boot_ci(a, b, n=2000, seed=42):
    """Percentile 95% interval of Spearman(a, b), resampling the pairs with replacement."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rs = np.random.RandomState(seed)
    vals = [rho(a[i], b[i]) for i in (rs.randint(0, len(a), len(a)) for _ in range(n))]
    vals = [v for v in vals if not math.isnan(v)]
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (float("nan"), float("nan"))


def fmt(a, b):
    r = rho(a, b)
    lo, hi = boot_ci(a, b)
    return f"{r:+.3f}  (95% bootstrap interval {lo:+.2f} to {hi:+.2f})"


def g_of(sc):
    return 1.0 / (1.0 + math.exp(-6.0 * (0.5 * (sc + 1.0) - 0.52)))


def toxinpred3_table(seqs):
    """ToxinPred 3's own output for `seqs`: the ML score and the hybrid score (ML + motif term, clipped at 0). The port's toxinpred3_predict keeps only
    the hybrid score, so this calls the same command (same model 2, threshold 0.38, same dummy peptide for sequences < 10 residues) a second time and
    keeps both. Rows are matched by position, as the port does. Returns a DataFrame indexed by sequence with columns ml, hybrid, motif_neg, motif_pos."""
    import subprocess, tempfile
    from ampdesign.macamp_port import evaluation_service as es
    seqs = list(seqs)
    send = seqs + (["KLFKFFKDLLGKFLG"] if any(len(s) < 10 for s in seqs) else [])
    with tempfile.TemporaryDirectory() as tmp:
        fa, outp = os.path.join(tmp, "in.fa"), os.path.join(tmp, "out.csv")
        with open(fa, "w") as f:
            f.write("".join(f">seq{i}\n{s}\n" for i, s in enumerate(send)))
        cmd = f"{es._quote(os.environ.get('TOXINPRED3_CMD', 'toxinpred3'))} -i {fa} -o {outp} -m 2 -t 0.38"
        p = subprocess.run(cmd, shell=True, cwd=tmp, env=es._tool_env(), capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"toxinpred3 failed (exit {p.returncode}): {(p.stderr or p.stdout)[-500:]}")
        df = pd.read_csv(outp)
    df = df.iloc[:len(seqs)].reset_index(drop=True)
    return pd.DataFrame({"ml": df["ML Score"].to_numpy(), "hybrid": df["Hybrid Score"].to_numpy(), "motif_neg": df["MERCI Score Neg"].to_numpy(),
                         "motif_pos": df["MERCI Score Pos"].to_numpy()}, index=seqs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--config", default=None, help="config used for the runs; only needed for the full-TEST reference correlation")
    a = ap.parse_args()
    out = a.out_dir
    truth = pd.read_csv(os.path.join(out, "test30_drawn.csv"))[["bin", "sequence", "true_pmic"]]
    run_dirs = sorted(d for d in glob.glob(os.path.join(out, "run*")) if os.path.isdir(d))
    assert len(run_dirs) >= 2, "need two runs"
    runs = {}
    for d in run_dirs:
        name = os.path.basename(d)
        sh = pd.read_csv(os.path.join(d, "round1_shortlist.csv"))
        assert set(sh["sequence"]) == set(truth["sequence"]), f"{name}: the shortlist is not the 30 drawn peptides"
        runs[name] = {"short": sh.set_index("sequence"), "summary": json.load(open(os.path.join(d, "round1_summary.json"), encoding="utf-8")),
                      "batches": [json.load(open(p, encoding="utf-8")) for p in sorted(glob.glob(os.path.join(d, "round1_batch*.json")))]}
    r1, r2 = list(runs)[:2]

    # --- the table
    t = truth.copy()
    s1, s2 = runs[r1]["short"], runs[r2]["short"]
    for col in ("pmic_pred", "toxicity", "tox_flag"):               # tool outputs are deterministic: they must agree between runs
        v1, v2 = s1.loc[t["sequence"], col].to_numpy(), s2.loc[t["sequence"], col].to_numpy()
        assert pd.Series(v1).astype(str).tolist() == pd.Series(v2).astype(str).tolist() or np.allclose(np.asarray(v1, float), np.asarray(v2, float)), col
    t["pmic_pred"] = s1.loc[t["sequence"], "pmic_pred"].to_numpy()
    t["Sa"] = s1.loc[t["sequence"], "Sa"].to_numpy()                       # Hill score of the converted MIC
    t["Sb"] = s1.loc[t["sequence"], "Sb"].to_numpy()                       # Macrel P(AMP)
    t["tox_hybrid"] = s1.loc[t["sequence"], "toxicity"].to_numpy()         # ToxinPred 3 hybrid score = what the pipeline calls `toxicity`
    t["tox_flag"] = s1.loc[t["sequence"], "tox_flag"].to_numpy()
    tp_note = "ToxinPred 3 ML score not available (the second ToxinPred 3 call was not made: pass --config)"
    t["tox_ml"] = np.nan
    if a.config:                                                           # ToxinPred 3 ML score: second call of the same command, hybrid score checked
        from ampdesign.config import load_config
        for k, v in (load_config(a.config)["macamp"].get("env") or {}).items():
            os.environ.setdefault(k, str(v))
        try:
            tp = toxinpred3_table(t["sequence"].tolist())
            t["tox_ml"] = tp.loc[t["sequence"], "ml"].to_numpy()
            dev = float(np.abs(tp.loc[t["sequence"], "hybrid"].to_numpy() - t["tox_hybrid"].to_numpy()).max())
            tp_note = (f"ToxinPred 3 ML score from a second call of the same command; its hybrid score equals the pipeline's `toxicity` "
                       f"(largest difference {dev:.1e}). Hybrid = ML + motif term (-0.5 for a non-toxin motif hit), clipped at 0.")
            assert dev < 1e-6, f"hybrid score of the second ToxinPred 3 call differs from the pipeline's by {dev}"
        except RuntimeError as e:
            tp_note = f"ToxinPred 3 ML score not available: {e}"
    t["r_run1"], t["r_run2"] = s1.loc[t["sequence"], "r"].to_numpy(), s2.loc[t["sequence"], "r"].to_numpy()
    t["rank_run1"], t["rank_run2"] = s1.loc[t["sequence"], "rank"].to_numpy(), s2.loc[t["sequence"], "rank"].to_numpy()
    table = t.sort_values("true_pmic", ascending=False)[["sequence", "true_pmic", "pmic_pred", "Sa", "Sb", "tox_ml", "tox_hybrid", "tox_flag",
                                                         "r_run1", "r_run2", "rank_run1", "rank_run2"]]
    table.to_csv(os.path.join(out, "table_test30.csv"), index=False, float_format="%.4f")

    # --- correlations
    def block(df):
        return {"n": len(df),
                "true_vs_pred": fmt(df["true_pmic"], df["pmic_pred"]),
                "true_vs_r_run1": fmt(df["true_pmic"], df["r_run1"]),
                "true_vs_r_run2": fmt(df["true_pmic"], df["r_run2"]),
                "rank_run1_vs_rank_run2": fmt(df["rank_run1"], df["rank_run2"])}
    allb, exb = block(table), block(table[table["true_pmic"] >= -3])
    # reference only: without the LLM step (G = sqrt(Sa) * sqrt(Sb))
    G = s1.loc[table["sequence"], "G"].to_numpy()
    ref_g = fmt(table["true_pmic"], G)

    # --- Sc between runs (same seed -> same batch members, so the difference is the LLM noise only)
    b1, b2 = runs[r1]["batches"], runs[r2]["batches"]
    same_members = all(set(x["sequences"]) == set(y["sequences"]) for x, y in zip(b1, b2)) and len(b1) == len(b2)
    sc_rows = []
    for x, y in zip(b1, b2):
        sc_rows.append({"batch": x["batch"], "Sc_run1": x["Sc"], "Sc_run2": y["Sc"], "diff": y["Sc"] - x["Sc"],
                        "g_run1": g_of(x["Sc"]), "g_run2": g_of(y["Sc"]),
                        "components_run1": {k: round(v, 3) for k, v in x["components"].items()},
                        "components_run2": {k: round(v, 3) for k, v in y["components"].items()},
                        "responders_run1": min(x["responders"].values()), "responders_run2": min(y["responders"].values())})
    d = np.array([r["diff"] for r in sc_rows])

    # --- failed calls / tools
    fails = {name: {"llm_failures": r["summary"]["llm_failures"], "tool_failed": r["summary"]["failed"], "no_similarity": r["summary"]["no_similarity"],
                    "reviewers_failed": [b["reviewers_failed"] for b in r["batches"]], "area_chair_failed": [b["area_chair_failed"] for b in r["batches"]],
                    "seconds": r["summary"]["seconds"]} for name, r in runs.items()}

    # --- context: how new are these test peptides to the regressor (nearest TRAIN identity), and the full-TEST reference correlation
    nn = s1["nn_identity"]
    ctx = {"nn_identity_median": float(nn.median()), "nn_identity_max": float(nn.max()), "n_nn_identity_ge_0.8": int((nn >= 0.8).sum())}
    full = None
    if a.config:
        from ampdesign.config import load_config
        from ampdesign.factory import load_regressor
        cfg = load_config(a.config)
        for k, v in (cfg["macamp"].get("env") or {}).items():
            os.environ.setdefault(k, str(v))
        te = pd.read_csv(cfg["data"]["test_csv"])
        reg = load_regressor(cfg)
        pred = np.asarray(reg.predict(te[cfg["data"]["seq_col"]].astype(str).tolist()), float)
        full = {"n": len(te), "spearman_true_vs_pred": rho(te[cfg["data"]["y_col"]], pred)}

    res = {"all_30": allb, "excluding_true_pmic_below_-3": exb, "reference_true_vs_G_no_llm_all_30": ref_g, "same_batch_members_in_both_runs": same_members,
           "sc_per_batch": sc_rows, "sc_abs_diff_mean": float(np.abs(d).mean()), "sc_abs_diff_max": float(np.abs(d).max()),
           "failures": fails, "context": ctx, "full_test_reference": full}
    json.dump(res, open(os.path.join(out, "summary_partB.json"), "w", encoding="utf-8"), indent=2, default=str)

    L = []
    L.append("# Part B: sanity check on 30 held-out TEST peptides (n = 30: a sanity check only)\n")
    L.append("**Setup.** 30 peptides drawn from the TEST file (395): sorted by true pMIC, cut into 30 equal-count quantile bins, one random peptide per bin "
             "(`numpy.random.RandomState(42)`; bins and picks in `test30_drawn.csv`). None is in TRAIN (exact match). The regressor is the PAAC + Length + SOC "
             "Extra Trees (100 trees) fit on the 1,580 TRAIN rows only (checked: each tree saw 1,580 rows); random 80/20 split. Two independent runs of "
             "`scripts/run_macamp_round.py` with the project defaults (`config_partB.yaml` = `config.yaml` with data / regressor / out_dir set): Qwen "
             "(qwen3.5:9b, Ollama, thinking off) and Gemini as reviewers, Gemini as Area Chair, rescoring on, batch shuffle seed 42, batches of 10, "
             "Foldseek not installed (similarity not available for every peptide). Both runs use the same batch members, so differences between the runs come "
             "from LLM sampling only. The 10 Foldseek templates are the 10 most potent TRAIN peptides.\n")
    L.append(f"Table columns: `Sa` = Hill score of the converted MIC, `Sb` = Macrel P(AMP), `tox_ml` / `tox_hybrid` = ToxinPred 3 ML and hybrid score, `tox_flag` = "
             f"hybrid >= 0.38; `r` = Stage-0 score, `rank` = rank by r among the 30 (1 = best). {tp_note}\n")
    L.append(f"Same batch members in both runs: **{same_members}**. Tool outputs (pmic_pred, toxicity) agree between the runs. Nearest-TRAIN identity of the 30: "
             f"median {ctx['nn_identity_median']:.2f}, max {ctx['nn_identity_max']:.2f}, {ctx['n_nn_identity_ge_0.8']} with identity >= 0.8 "
             "(a random split puts related peptides on both sides).\n")
    L.append("## Spearman correlations\n")
    L.append("| | all 30 | excluding true pMIC < -3 |\n|---|---|---|")
    for k, lab in (("true_vs_pred", "true pMIC vs regressor pmic_pred"), ("true_vs_r_run1", "true pMIC vs r, run 1"), ("true_vs_r_run2", "true pMIC vs r, run 2"),
                   ("rank_run1_vs_rank_run2", "rank run 1 vs rank run 2")):
        L.append(f"| {lab} | {allb[k]} | {exb[k]} |")
    L.append(f"\nn = {allb['n']} and {exb['n']}. For reference only (not asked): true pMIC vs G = sqrt(Sa)*sqrt(Sb), i.e. the ranking without the LLM step, "
             f"all 30: {ref_g}.")
    if full:
        L.append(f"Reference: Spearman of true pMIC vs pmic_pred on the whole TEST file (n = {full['n']}): {full['spearman_true_vs_pred']:+.3f}.")
    L.append("\n## Sc per review batch\n")
    L.append("| batch | Sc run 1 | Sc run 2 | difference | g run 1 | g run 2 | components run 1 (EFF/Safe/DevStruct/Orig) | components run 2 | min responders (run1/run2) |\n|---|---|---|---|---|---|---|---|---|")
    for r in sc_rows:
        c1, c2 = r["components_run1"], r["components_run2"]
        L.append(f"| {r['batch']} | {r['Sc_run1']:+.3f} | {r['Sc_run2']:+.3f} | {r['diff']:+.3f} | {r['g_run1']:.3f} | {r['g_run2']:.3f} | "
                 f"{c1['EFF']:+.2f}/{c1['Safe']:+.2f}/{c1['DevStruct']:+.2f}/{c1['Orig']:+.2f} | {c2['EFF']:+.2f}/{c2['Safe']:+.2f}/{c2['DevStruct']:+.2f}/{c2['Orig']:+.2f} | "
                 f"{r['responders_run1']}/{r['responders_run2']} |")
    L.append(f"\nMean |difference| {np.abs(d).mean():.3f}, largest {np.abs(d).max():.3f} (Sc runs from -1 to +1; the gate g = sigmoid(6((Sc+1)/2 - 0.52)) turns that into a factor on r).\n")
    L.append("## Failed calls\n")
    for name, f in fails.items():
        L.append(f"- {name}: LLM failures {f['llm_failures']} (reviewers failed per batch {f['reviewers_failed']}, Area Chair failed per batch {f['area_chair_failed']}); "
                 f"tools failed {f['tool_failed']}; similarity not available for {f['no_similarity']}; {f['seconds']} s.")
    sbp = os.path.join(out, "sb_sanity_check.json")
    if os.path.exists(sbp):
        sbr = json.load(open(sbp, encoding="utf-8"))
        c = sbr["context_vs_least_potent_train"]
        L.append("\n## Sb sanity check (scripts/check_sb.py, done before these results were read)\n")
        L.append(f"TRAIN has only {sbr['n_train_with_pmic_ge_0.5']} peptides with pMIC >= 0.5 (not ~100); all {sbr['n_used']} were used. Each was shuffled once "
                 f"(residue order, seed 42; none unchanged). Mean Sb **{sbr['mean_sb_original']:.3f}** original vs **{sbr['mean_sb_shuffled']:.3f}** shuffled; "
                 f"AUC original vs shuffled **{sbr['auc_original_vs_shuffled']:.3f}** (95% bootstrap interval {sbr['auc_95ci'][0]:.2f} to {sbr['auc_95ci'][1]:.2f}; "
                 f"over 10 other shuffles {sbr['auc_over_10_other_shuffles']['min']:.2f} to {sbr['auc_over_10_other_shuffles']['max']:.2f}); the original scored higher "
                 f"in {100 * sbr['paired_frac_original_higher']:.0f}% of the pairs; Sb >= 0.5 for {100 * sbr['frac_sb_ge_0.5_original']:.0f}% vs "
                 f"{100 * sbr['frac_sb_ge_0.5_shuffled']:.0f}%. A shuffle keeps the composition, so this measures how much of Sb depends on residue order, not "
                 f"whether Sb separates AMPs from non-AMPs. For context only: the same {sbr['n_used']} vs the {c['n']} least potent TRAIN peptides "
                 f"(pMIC <= {c['pmic_max_of_these']:.1f}, mean Sb {c['mean_sb']:.3f}): AUC {c['auc_amps_vs_these']:.3f} ({c['auc_95ci'][0]:.2f} to {c['auc_95ci'][1]:.2f}). "
                 f"The sample contains {sbr['suspect_top_label_family_in_sample']} peptides of the suspect Cys-rich family (CTTC motif).\n")
    L.append("\n## How far to trust this\n")
    L.append("n = 30 pairs: a Spearman has a standard error of roughly 0.2 and the intervals above are wide, so differences of a few tenths between the numbers "
             "are not distinguishable. Stratifying by true pMIC spreads the labels evenly, which changes the correlation compared with the whole TEST file "
             "(compare the reference line). Only one peptide has true pMIC < -3, so the 'excluding' column changes one pair. Two runs show the LLM noise of "
             "Sc on one set of 30 peptides, not its distribution. The peptides are from a random split: related peptides are on both sides, so this does not "
             "say how the pipeline behaves on dissimilar sequences. No conclusion beyond that is supported.\n")
    open(os.path.join(out, "summary_partB.md"), "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))
    print("\nTABLE\n" + table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
