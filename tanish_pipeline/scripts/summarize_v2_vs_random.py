"""Summary of one V2 run and one random-baseline run (scripts/run_loop.py --macamp, n_loops 1) for the report. Reads the files the two runs wrote, computes
nothing new about the peptides except (a) the nearest-TRAIN identity of every candidate, (b) the regressor's prediction for the seeds (for the variance
decomposition) and (c) the statistics below; changes no setting and trains nothing.

Usage: python scripts/summarize_v2_vs_random.py --config CONFIG --v2-dir DIR --random-dir DIR --out DIR

Writes <out>/summary_v2_vs_random.md and .json, top20_<arm>.csv. All peptides are COMPUTATIONAL CANDIDATES. Selection (Sa, the shortlist, r) and the evaluation
columns (pmic_pred) use the SAME regressor, so nothing here supports a claim that V2 beats random."""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from ampdesign.config import load_config
from ampdesign.data import load_table
from ampdesign.factory import load_regressor
from ampdesign.macamp_round import apply_env
from ampdesign.similarity import nearest


def md(df: pd.DataFrame, floatfmt="{:.3f}") -> str:
    """A GitHub markdown table (no tabulate in this environment)."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else floatfmt.format(v)
        return "" if v is None or (v is pd.NA) else str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "|".join("---" for _ in df.columns) + "|\n"
    return head + "\n".join("| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)) + "\n"


def edits(r) -> str:
    return ";".join(f"{p}:{w}>{m}" for p, w, m in zip(str(r.positions).split(";"), str(r.wt).split(";"), str(r.mut).split(";")))


def flag01(col) -> pd.Series:
    return col.map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}).astype(float)


def dist(x) -> dict:
    x = pd.Series(x).dropna().astype(float)
    return {"n": int(len(x)), "min": float(x.min()), "q25": float(x.quantile(.25)), "median": float(x.median()), "mean": float(x.mean()),
            "q75": float(x.quantile(.75)), "max": float(x.max())}


def variance_decomposition(df: pd.DataFrame, col="pmic_pred", by="seed") -> dict:
    """One-way decomposition of the variance of `col` into between-group and within-group sums of squares (eta^2 = SS_between / SS_total)."""
    x = df[col].astype(float)
    g = df.groupby(by)[col]
    n, k = len(df), g.ngroups
    ss_tot = float(((x - x.mean()) ** 2).sum())
    ss_within = float(((x - g.transform("mean")) ** 2).sum())
    ss_between = ss_tot - ss_within
    sizes = g.size()
    return {"n": int(n), "n_groups": int(k), "group_size_min": int(sizes.min()), "group_size_median": float(sizes.median()), "group_size_max": int(sizes.max()),
            "ss_total": ss_tot, "ss_between": ss_between, "ss_within": ss_within,
            "share_between": ss_between / ss_tot if ss_tot else float("nan"), "share_within": ss_within / ss_tot if ss_tot else float("nan"),
            "sd_total": float(x.std(ddof=1)), "sd_between_group_means": float(g.mean().std(ddof=1)) if k > 1 else float("nan"),
            "sd_within_pooled": float(np.sqrt(ss_within / (n - k))) if n > k else float("nan"),
            "mean_within_group_range": float((g.max() - g.min()).mean())}


def load_arm(d: str, train_seqs: list) -> dict:
    j = lambda f: json.load(open(os.path.join(d, f), encoding="utf-8"))
    cand = pd.read_csv(os.path.join(d, "loop1_candidates.csv"))
    scored = pd.read_csv(os.path.join(d, "round1_scored.csv"))
    top = pd.read_csv(glob.glob(os.path.join(d, "round1_top*.csv"))[0])
    short = pd.read_csv(os.path.join(d, "round1_shortlist.csv"))
    summ, meta = j("round1_summary.json"), j("run_meta.json")
    setup = j("setup_seconds.json") if os.path.exists(os.path.join(d, "setup_seconds.json")) else {}
    lin = cand.drop_duplicates("sequence").set_index("sequence")[["seed", "positions", "wt", "mut", "esm_logodds", "n_mut"]]
    scored = scored.join(lin, on="sequence")
    scored["tox01"] = flag01(scored["tox_flag"])
    top = top.drop(columns=[c for c in ("seed", "positions", "wt", "mut", "esm_logodds", "n_mut") if c in top]).join(lin, on="sequence")
    short = short.join(lin, on="sequence")
    scored["nn_identity_all"] = [nearest(s, train_seqs)[0] for s in scored["sequence"]]
    return dict(cand=cand, scored=scored, top=top, short=short, summary=summ, meta=meta, setup=setup)


def arm_report(name: str, a: dict, train: pd.DataFrame, out_dir: str) -> tuple[str, dict]:
    cand, scored, top, short, summ, meta, setup = (a[k] for k in ("cand", "scored", "top", "short", "summary", "meta", "setup"))
    top = top.copy()
    top["edits"] = [edits(r) for r in top.itertuples()]
    top["tox_hybrid"] = top["toxicity"]
    cols = ["rank", "sequence", "seed", "edits", "pmic_pred", "Sa", "Sb", "tox_hybrid", "tox_flag", "nn_identity", "Sc", "r"]
    out, res = [f"## {name}\n"], {}
    n1, n2 = int((cand["n_mut"] == 1).sum()), int((cand["n_mut"] == 2).sum())
    res["candidates"] = {"total": len(cand), "singles": n1, "doubles": n2, "seeds": int(cand["seed"].nunique()), "shortlisted": int(len(short))}
    out.append(f"**Candidates generated:** {len(cand)} ({n1} single, {n2} double mutants) from {cand['seed'].nunique()} seeds; shortlist {len(short)}; kept {len(top)}.\n")
    out.append("### Top 20 (Stage-0 rank r; positions 0-based, `pos:wt>mut`)\n")
    out.append(md(top[cols]))
    top.to_csv(os.path.join(out_dir, f"top20_{name.split()[0].lower()}.csv"), index=False)

    p_top, p_all = top["pmic_pred"], scored["pmic_pred"]
    tf = flag01(top["tox_flag"])
    res["pmic_pred"] = {"top20_mean": float(p_top.mean()), "top20_median": float(p_top.median()), "all_mean": float(p_all.mean()), "all_median": float(p_all.median()),
                        "shortlist_mean": float(short["pmic_pred"].mean()), "shortlist_median": float(short["pmic_pred"].median())}
    res["tox_flag"] = {"top20_flagged": int(tf.sum()), "top20_known": int(tf.notna().sum()), "top20_fraction": float(tf.mean()),
                       "shortlist_fraction": float(flag01(short["tox_flag"]).mean()), "all_fraction": float(scored["tox01"].mean())}
    res["nn_identity"] = {"top20": dist(top["nn_identity"]), "shortlist": dist(short["nn_identity"]), "all_candidates": dist(scored["nn_identity_all"])}
    res["nn_identity"]["top20_ge_0.9"] = int((top["nn_identity"] >= 0.9).sum())
    res["nn_identity"]["all_ge_0.9"] = int((scored["nn_identity_all"] >= 0.9).sum())
    out.append(f"**pmic_pred** (the loop's own regressor): top 20 mean {p_top.mean():.3f}, median {p_top.median():.3f}; all {len(scored)} candidates mean {p_all.mean():.3f}, "
               f"median {p_all.median():.3f}; shortlist mean {short['pmic_pred'].mean():.3f}.\n")
    out.append(f"**tox_flag (ToxinPred 3 hybrid >= 0.38):** top 20: {int(tf.sum())} of {int(tf.notna().sum())} with a value = {tf.mean():.2f}; "
               f"shortlist {flag01(short['tox_flag']).mean():.2f}; all candidates {scored['tox01'].mean():.2f}.\n")
    d = res["nn_identity"]
    out.append("**nn_identity** (our identity, ampdesign.similarity: global alignment, match 1 / mismatch 0 / gap -1, divided by the longer length; to the nearest of the "
               f"{len(train):,} TRAIN peptides; every candidate is 1-2 substitutions from a TRAIN seed, so it is high by construction):\n")
    out.append(md(pd.DataFrame([{"set": k, **{m: d[k][m] for m in ("n", "min", "q25", "median", "mean", "q75", "max")}} for k in ("top20", "shortlist", "all_candidates")])))

    train_by_seq = train.set_index("sequence")
    by_seed = top.groupby("seed").size().sort_values(ascending=False)
    seed_tab = pd.DataFrame({"seed": by_seed.index, "n_in_top20": by_seed.values,
                             "seed_pMIC": [train_by_seq.loc[s, "pMIC"] if s in train_by_seq.index else np.nan for s in by_seed.index],
                             "length": [len(s) for s in by_seed.index], "n_Cys": [s.count("C") for s in by_seed.index]})
    res["top20_by_seed"] = {"n_seeds_in_top20": int(len(by_seed)), "counts": {s: int(c) for s, c in by_seed.items()}}
    out.append(f"**Top 20 by seed** ({len(by_seed)} different seeds of {cand['seed'].nunique()}):\n")
    out.append(md(seed_tab))

    # Sc per batch and the spread across the repeats
    bt = pd.DataFrame(summ["batches"])
    rep = np.array(bt["Sc_repeats"].tolist(), dtype=float)
    bt["Sc_rep1"], bt["Sc_rep2"] = rep[:, 0], (rep[:, 1] if rep.shape[1] > 1 else np.nan)
    bt["abs_diff"] = np.abs(rep[:, 0] - rep[:, 1]) if rep.shape[1] > 1 else np.nan
    bt["min_responders"] = [min(r.values()) if isinstance(r, dict) and r else np.nan for r in bt["responders"]]
    bt["llm_failed"] = [bool(x or y) for x, y in zip(bt["reviewers_failed"].map(bool), bt["area_chair_failed"])]
    res["batches"] = {"n_batches": int(len(bt)), "Sc_mean": float(bt["Sc"].mean()), "Sc_sd_across_batches": float(bt["Sc"].std(ddof=1)) if len(bt) > 1 else float("nan"),
                      "mean_abs_diff_between_repeats": float(bt["abs_diff"].mean()), "max_abs_diff_between_repeats": float(bt["abs_diff"].max()),
                      "sd_between_repeats_mean": float(bt["Sc_sd"].mean()) if "Sc_sd" in bt else float("nan"),
                      "per_batch": bt[["batch", "Sc", "Sc_rep1", "Sc_rep2", "abs_diff", "seconds"]].to_dict("records")}
    out.append("### Sc per review batch (each batch reviewed twice; Sc = mean of the two)\n")
    out.append(md(bt[["batch", "size", "Sc", "Sc_rep1", "Sc_rep2", "Sc_sd", "abs_diff", "min_responders", "penalty_applied", "llm_failed", "seconds"]].rename(columns={"Sc_sd": "sd (2 repeats)"})))
    out.append(f"Mean |difference| between the two repeats of a batch: {res['batches']['mean_abs_diff_between_repeats']:.3f} (max {res['batches']['max_abs_diff_between_repeats']:.3f}); "
               f"the spread of Sc across the {len(bt)} batches is sd {res['batches']['Sc_sd_across_batches']:.3f}. Sc is shared by the 10 peptides of a batch.\n")

    # failed calls
    f = summ["failed"]
    res["failures"] = {"tools": f, "llm": summ["llm_failures"], "batches_with_a_failed_llm_call": int(bt["llm_failed"].sum()), "no_similarity": summ["no_similarity"],
                       "log_warnings": [m for m in meta.get("messages", []) if "WARNING" in m or "failed" in m]}
    out.append(f"**Failed calls:** LLM: {int(bt['llm_failed'].sum())} of {len(bt)} batches had a failed reviewer or Area Chair call in either repeat "
               f"({summ['llm_failures']}); tools on {summ['candidates']} candidates / {summ['shortlisted']} shortlisted: Macrel {f['macrel']}, ToxinPred 3 {f['toxinpred3']}, "
               f"structure {f['structure']}, Foldseek {f['foldseek']} (Foldseek is not installed here, so the reviewers got 'foldseek_similarity: not available').\n")

    # time per stage
    st, tt = summ["seconds_stage"], summ.get("tool_timings") or {}
    loop_stage = (meta.get("stage_seconds") or [{}])[0]
    gen_msgs = [m for m in meta.get("messages", []) if "ESM2 scoring" in m]
    res["seconds"] = {"setup": setup, "loop": loop_stage, "round": st, "round_total": summ["seconds"], "tools_cheap": tt.get("cheap"), "tools_structure": tt.get("structure"),
                      "generation_message": gen_msgs[0] if gen_msgs else None}
    rows = [("load regressor (Pfeature featurizer + joblib)", setup.get("load_regressor")), ("load generator (ESM2 650M on CPU)", setup.get("load_generator")),
            ("Foldseek template structures (ESMFold, 10 peptides)", setup.get("template_structures")),
            ("seeds + candidate generation (seed filters and ranking, ESM2 log-odds of every seed, edits)", loop_stage.get("generate_seeds_and_candidates")),
            ("cheap tools on all candidates (ProtParam, ToxinPred 3, Macrel, regressor)", st["cheap_tools_all_candidates"]),
            ("structure tools on the shortlist (ESMFold, Foldseek attempt)", st["structure_tools_shortlist"]), (f"LLM review ({len(bt)} batches x {int(bt['review_repeats'].iloc[0])} repeats)", st["llm_review"]),
            ("scoring and writing", st["scoring_and_writing"]), ("round total", summ["seconds"])]
    out.append("### Time per stage (seconds)\n")
    out.append(md(pd.DataFrame(rows, columns=["stage", "seconds"]), "{:.1f}"))
    if gen_msgs:
        out.append(f"Log: {gen_msgs[0]}\n")
    if tt.get("cheap"):
        out.append("Tool timings inside the cheap stage (s): " + ", ".join(f"{k} {v:.1f}" for k, v in tt["cheap"].items()) + "; structure stage: "
                   + (", ".join(f"{k} {v:.1f}" for k, v in (tt.get("structure") or {}).items()) or "n/a") + ".\n")
    return "\n".join(out), res


def seed_family_report(name: str, scored: pd.DataFrame, train: pd.DataFrame, reg) -> tuple[str, dict]:
    sc = scored.dropna(subset=["seed"]).copy()
    vd = variance_decomposition(sc)
    seeds = sorted(sc["seed"].unique())
    seed_pred = dict(zip(seeds, np.asarray(reg.predict(seeds), dtype=float)))
    sc["seed_pred"] = sc["seed"].map(seed_pred)
    sc["delta"] = sc["pmic_pred"] - sc["seed_pred"]
    res = {"decomposition": vd, "delta_vs_seed": {}}
    for label, sub in (("single", sc[sc["n_mut"] == 1]), ("double", sc[sc["n_mut"] == 2]), ("all", sc)):
        if len(sub):
            res["delta_vs_seed"][label] = {"n": int(len(sub)), "mean": float(sub["delta"].mean()), "mean_abs": float(sub["delta"].abs().mean()), "sd": float(sub["delta"].std(ddof=1)),
                                           "q05": float(sub["delta"].quantile(.05)), "q95": float(sub["delta"].quantile(.95))}
    # does the regressor follow ESM2's preference inside a seed family? (descriptive; both numbers are within-seed, seed mean removed)
    within = sc["pmic_pred"] - sc.groupby("seed")["pmic_pred"].transform("mean")
    lo_within = sc["esm_logodds"] - sc.groupby("seed")["esm_logodds"].transform("mean")
    ok = within.notna() & lo_within.notna() & (within.std() > 0) & (lo_within.std() > 0)
    res["within_seed_spearman_pmic_vs_esm_logodds"] = float(spearmanr(within[ok], lo_within[ok])[0]) if ok.sum() > 2 else float("nan")
    res["ties"] = {"distinct_pmic_pred": int(sc["pmic_pred"].nunique()), "n": int(len(sc))}
    txt = [f"### {name}\n",
           f"{vd['n']} candidates in {vd['n_groups']} seed families (family size min {vd['group_size_min']}, median {vd['group_size_median']:g}, max {vd['group_size_max']}). "
           f"Total variance of pmic_pred: sd {vd['sd_total']:.3f}.\n",
           md(pd.DataFrame([{"part": "between seed families", "share of total SS": vd["share_between"], "sd": vd["sd_between_group_means"]},
                            {"part": "within a seed family", "share of total SS": vd["share_within"], "sd": vd["sd_within_pooled"]}]), "{:.4f}"),
           f"(sd of the {vd['n_groups']} family means; pooled within-family sd.) Mean within-family range of pmic_pred (max - min): "
           f"{vd['mean_within_group_range']:.3f}.\n",
           "Change of pmic_pred relative to the regressor's prediction for the seed itself (candidate - seed; seeds are TRAIN peptides, so their predictions are in-sample):\n",
           md(pd.DataFrame([{"edits": k, **v} for k, v in res["delta_vs_seed"].items()]), "{:.3f}"),
           f"Within a seed family, Spearman correlation between pmic_pred and esm_logodds (both with the family mean removed): {res['within_seed_spearman_pmic_vs_esm_logodds']:.3f}. "
           f"Distinct pmic_pred values: {res['ties']['distinct_pmic_pred']} of {res['ties']['n']}.\n"]
    return "\n".join(txt), res


def summarize(train: pd.DataFrame, reg, v2_dir: str, random_dir: str, out: str) -> dict:
    args = argparse.Namespace(out=out)
    os.makedirs(out, exist_ok=True)
    train_seqs = train["sequence"].tolist()
    arms = {"V2": load_arm(v2_dir, train_seqs), "Random": load_arm(random_dir, train_seqs)}
    md_parts, js = ["# V2 versus random-edit baseline: one loop each\n",
                    "All peptides are computational candidates (nothing synthesised or tested). **Selection and evaluation use the same regressor** (Sa comes from it, and "
                    "`pmic_pred` is its output), so these numbers do not support a claim that V2 beats random; an independent predictor is a later step.\n"], {}
    for name, a in arms.items():
        t, r = arm_report(f"{name} arm", a, train, args.out)
        md_parts.append(t); js[name] = r
    # side by side
    def row(label, f):
        return {"quantity": label, "V2": f(arms["V2"], js["V2"]), "Random": f(arms["Random"], js["Random"])}
    comp = pd.DataFrame([
        row("candidates", lambda a, r: r["candidates"]["total"]), row("singles / doubles", lambda a, r: f"{r['candidates']['singles']} / {r['candidates']['doubles']}"),
        row("pmic_pred, top 20 mean", lambda a, r: r["pmic_pred"]["top20_mean"]), row("pmic_pred, top 20 median", lambda a, r: r["pmic_pred"]["top20_median"]),
        row("pmic_pred, all mean", lambda a, r: r["pmic_pred"]["all_mean"]), row("pmic_pred, all median", lambda a, r: r["pmic_pred"]["all_median"]),
        row("Sa, all mean", lambda a, r: float(a["scored"]["Sa"].mean())), row("Sb, all mean", lambda a, r: float(a["scored"]["Sb"].mean())),
        row("ToxinPred 3 hybrid, all mean", lambda a, r: float(a["scored"]["toxicity"].mean())),
        row("tox_flag fraction, top 20", lambda a, r: r["tox_flag"]["top20_fraction"]), row("tox_flag fraction, all candidates", lambda a, r: r["tox_flag"]["all_fraction"]),
        row("nn_identity, top 20 median", lambda a, r: r["nn_identity"]["top20"]["median"]), row("nn_identity, all median", lambda a, r: r["nn_identity"]["all_candidates"]["median"]),
        row("esm_logodds, all mean (singles)", lambda a, r: float(a["cand"].loc[a["cand"]["n_mut"] == 1, "esm_logodds"].mean())),
        row("esm_logodds, all mean (doubles)", lambda a, r: float(a["cand"].loc[a["cand"]["n_mut"] == 2, "esm_logodds"].mean())),
        row("esm_logodds, top 20 mean", lambda a, r: float(a["top"]["esm_logodds"].mean())),
        row("seeds represented in the top 20", lambda a, r: r["top20_by_seed"]["n_seeds_in_top20"]), row("mean |Sc repeat difference|", lambda a, r: r["batches"]["mean_abs_diff_between_repeats"])])
    md_parts.append("## Side by side\n\n" + md(comp))
    md_parts.append("## Variance of pmic_pred: between seed families versus within a seed family\n")
    js["variance"] = {}
    for name in ("V2", "Random"):
        t, r = seed_family_report(f"{name} candidates", arms[name]["scored"], train, reg)
        md_parts.append(t); js["variance"][name] = r
    md_parts.append("\n---\nGenerated by scripts/summarize_v2_vs_random.py from the two runs' own output files. No setting was changed after the results were seen.\n")
    with open(os.path.join(args.out, "summary_v2_vs_random.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_parts))
    with open(os.path.join(args.out, "summary_v2_vs_random.json"), "w", encoding="utf-8") as f:
        json.dump(js, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return js


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--v2-dir", required=True)
    ap.add_argument("--random-dir", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    cfg = load_config(a.config); d = cfg["data"]
    apply_env(cfg)
    summarize(load_table(d["train_csv"], d["seq_col"], d["y_col"]), load_regressor(cfg), a.v2_dir, a.random_dir, a.out)
    print(f"wrote {os.path.join(a.out, 'summary_v2_vs_random.md')}")
