"""V2 on its own: seeds -> frozen ESM2 log-odds -> computational candidates with their lineage. No scoring, no LLM, no training.

Usage: python scripts/generate_v2_candidates.py --config config.yaml --out-dir runs/v2_test5 [--n-seeds 5] [--n-target 1000] [--show 10]
Writes  <out-dir>/candidates.csv  (sequence, seed, positions, wt, mut, esm_logodds, n_mut; positions are 0-based)
        <out-dir>/seeds.csv       (the seeds, their pMIC, net charge, Cys fraction)
        <out-dir>/run_info.json   (filters, generator statistics, timings, rule check, diagnostics)
and checks every candidate against the rules with an independent function (esm_lm.rule_violations). The outputs are computational candidates:
nothing here has been synthesised or tested, and none has been scored by the pipeline yet.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
from ampdesign.config import load_config
from ampdesign.data import load_table
from ampdesign.generators.esm_lm import ESM2Scorer, SeedGuidedGenerator, SiteRules, rule_violations
from ampdesign.loop import cys_fraction, net_charge, select_seeds, seed_options_from_config


def diagnostics(cand: pd.DataFrame, seeds_df: pd.DataFrame) -> dict:
    """Numbers that show how the rules behaved on the real ESM2 output."""
    single, double = cand[cand["n_mut"] == 1], cand[cand["n_mut"] == 2]
    muts = pd.Series([m for ms in cand["mut"] for m in str(ms).split(";")])
    dq = []                                                  # change of the simple net charge (K + R - D - E) caused by each candidate
    for r in cand.itertuples():
        dq.append(net_charge(r.sequence) - net_charge(r.seed))
    rel = []                                                 # relative position of every edit (0 = first residue, 1 = last)
    for r in cand.itertuples():
        L = len(r.seed)
        rel += [int(p) / max(L - 1, 1) for p in str(r.positions).split(";")]
    per_seed = single.groupby("seed").size().reindex(seeds_df["sequence"]).fillna(0).astype(int)
    return {"n_single": int(len(single)), "n_double": int(len(double)),
            "singles_per_seed": per_seed.value_counts().sort_index().to_dict(),
            "singles_negative_logodds_share": float((single["esm_logodds"] < 0).mean()) if len(single) else None,
            "singles_logodds_quantiles": single["esm_logodds"].quantile([0, .25, .5, .75, 1]).round(3).tolist() if len(single) else None,
            "mut_residue_counts": muts.value_counts().to_dict(),
            "net_charge_change_counts": pd.Series(dq).value_counts().sort_index().to_dict(),
            "share_lowering_net_charge": float((np.array(dq) < 0).mean()), "share_raising_net_charge": float((np.array(dq) > 0).mean()),
            "relative_position_quartile_counts": np.histogram(rel, bins=[0, .25, .5, .75, 1.0001])[0].tolist(),
            "edits_in_last_residue": int(sum(1 for r in cand.itertuples() for p in str(r.positions).split(";") if int(p) == len(r.seed) - 1)),
            "n_edits": len(rel)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-seeds", type=int, default=None, help="default: esm2.n_seeds")
    ap.add_argument("--n-target", type=int, default=None, help="default: loop.n_candidates")
    ap.add_argument("--device", default=None, help="default: esm2.device")
    ap.add_argument("--show", type=int, default=10)
    a = ap.parse_args()
    cfg = load_config(a.config)
    e, d = cfg["esm2"], cfg["data"]
    os.makedirs(a.out_dir, exist_ok=True)
    train = load_table(d["train_csv"], d["seq_col"], d["y_col"])
    n_seeds = a.n_seeds if a.n_seeds is not None else e.get("n_seeds", 100)
    n_target = a.n_target if a.n_target is not None else cfg["loop"]["n_candidates"]

    seeds, finfo = select_seeds(train, [], set(), e.get("seed_rule", "diverse_potent"), n_seeds, seed_options_from_config(e), print, 1)
    meta = train.set_index("sequence")
    seeds_df = pd.DataFrame({"seed_order": range(1, len(seeds) + 1), "sequence": seeds, "pMIC": [float(meta.loc[s, "pMIC"]) for s in seeds],
                             "length": [len(s) for s in seeds], "net_charge": [net_charge(s) for s in seeds], "cys_fraction": [round(cys_fraction(s), 3) for s in seeds]})
    seeds_df.to_csv(os.path.join(a.out_dir, "seeds.csv"), index=False)

    t = time.time()
    path = e["finetuned_dir"] if e.get("use_finetuned", False) and os.path.isdir(e.get("finetuned_dir") or "") else e["model"]
    scorer = ESM2Scorer(path, device=a.device or e.get("device") or "cpu")
    load_s = time.time() - t
    n_trainable = sum(p.numel() for p in scorer.model.parameters() if p.requires_grad)
    rules = SiteRules.from_config(e)
    gen = SeedGuidedGenerator(scorer, rules)
    t = time.time()
    cand = gen.generate(seeds, known=set(train["sequence"]), n_target=n_target)
    gen_s = time.time() - t
    cand.to_csv(os.path.join(a.out_dir, "candidates.csv"), index=False, float_format="%.4f")

    bad = rule_violations(cand, rules, known=set(train["sequence"]))
    diag = diagnostics(cand, seeds_df)
    import torch, transformers
    info = {"model": path, "device": str(scorer.device), "trainable_parameters": int(n_trainable), "rules": rules.__dict__, "n_seeds": len(seeds), "n_target": n_target,
            "seed_rule": e.get("seed_rule", "diverse_potent"), "seed_filters": finfo, "generator_stats": gen.last_stats,
            "seconds_model_load": round(load_s, 1), "seconds_generate_total": round(gen_s, 1),
            "seconds_per_seed_mean": round(gen.last_stats["seconds_per_seed_mean"], 2), "seconds_per_seed_max": round(gen.last_stats["seconds_per_seed_max"], 2),
            "rule_violations": bad, "diagnostics": diag, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
    json.dump(info, open(os.path.join(a.out_dir, "run_info.json"), "w", encoding="utf-8"), indent=2, default=str)

    print(f"\n{len(cand)} computational candidates from {len(seeds)} seeds ({diag['n_single']} single + {diag['n_double']} double mutants), target {n_target}; "
          f"model load {load_s:.0f} s, ESM2 scoring {gen.last_stats['seconds_per_seed_mean']:.1f} s per seed (max {gen.last_stats['seconds_per_seed_max']:.1f}), "
          f"{n_trainable} trainable parameters")
    print("generator stats:", json.dumps({k: v for k, v in gen.last_stats.items() if not k.startswith("seconds")}))
    print("RULE CHECK:", "all rules hold" if not bad else f"{len(bad)} VIOLATIONS: {bad[:5]}")
    print("diagnostics:", json.dumps({k: v for k, v in diag.items() if k not in ("mut_residue_counts",)}, default=str))
    print("substituted-to residues:", diag["mut_residue_counts"])
    if a.show and len(cand):
        idx = np.unique(np.linspace(0, len(cand) - 1, min(a.show, len(cand))).round().astype(int))
        pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
        print(f"\n{len(idx)} example rows (evenly spaced through candidates.csv):")
        print(cand.iloc[idx].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
