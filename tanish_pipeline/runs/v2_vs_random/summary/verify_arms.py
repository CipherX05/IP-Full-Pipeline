"""Independent checks on the two real arms (plain pandas / json, not the generator's own checker), plus numbers the summary does not print."""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = r"C:\Users\tanis\OneDrive\Documents\Summer Sem 3\IP\Full Pipeline\tanish_pipeline\runs\v2_vs_random"
TRAIN = pd.read_csv(r"C:\Users\tanis\OneDrive\Documents\Summer Sem 3\IP\tool\Dataset\Extracellular_Natural_TRAIN.csv")
train_set = set(TRAIN["Sequence"])
AA = set("ACDEFGHIKLMNPQRSTVWY")
out = {}

arms = {a: os.path.join(ROOT, "arms", a) for a in ("v2", "random")}
cand = {a: pd.read_csv(os.path.join(d, "loop1_candidates.csv")) for a, d in arms.items()}
scored = {a: pd.read_csv(os.path.join(d, "round1_scored.csv")).join(cand[a].set_index("sequence")[["seed", "n_mut", "esm_logodds", "positions"]], on="sequence") for a, d in arms.items()}

# ---- 1. rules, written out independently
for a, c in cand.items():
    bad = []
    if c["sequence"].duplicated().any(): bad.append("duplicates")
    if set(c["sequence"]) & train_set: bad.append("in TRAIN")
    if set(c["sequence"]) & set(c["seed"]): bad.append("equals a seed")
    for r in c.itertuples():
        pos = [int(p) for p in str(r.positions).split(";")]; mut = str(r.mut).split(";"); wt = str(r.wt).split(";")
        if len(r.sequence) != len(r.seed) or not set(r.sequence) <= AA: bad.append("length/alphabet")
        if 0 in pos: bad.append("position 0")
        if any(m in "MC" for m in mut): bad.append("to Met/Cys")
        if "C" in wt or r.sequence.count("C") != r.seed.count("C"): bad.append("Cys edited")
        if sum(x != y for x, y in zip(r.seed, r.sequence)) != len(pos) or len(pos) != r.n_mut or any(r.seed[p] != w or r.sequence[p] != m for p, w, m in zip(pos, wt, mut)): bad.append("lineage")
    seeds = set(c["seed"])
    seed_bad = [s for s in seeds if (s.count("K") + s.count("R") - s.count("D") - s.count("E")) < 1 or s.count("C") / len(s) > 0.15 or s.count("C") > 1 or s not in train_set]
    out[f"rules_{a}"] = {"rows": len(c), "violations": sorted(set(bad)), "n_seeds": len(seeds), "seeds_failing_filters_or_not_in_TRAIN": len(seed_bad), "n_single": int((c.n_mut == 1).sum()), "n_double": int((c.n_mut == 2).sum())}
plan = {a: cand[a].groupby(["seed", "n_mut"]).size().to_dict() for a in cand}
out["same_seeds_and_per_seed_mix"] = plan["v2"] == plan["random"]
out["sequence_overlap_v2_random"] = len(set(cand["v2"]["sequence"]) & set(cand["random"]["sequence"]))
out["seed_sets_equal"] = set(cand["v2"]["seed"]) == set(cand["random"]["seed"])

# ---- 2. LLM failures per review (each review = Qwen + Gemini reviewer + Gemini chair)
for a, d in arms.items():
    tot = dict(reviews=0, gemini_reviewer_failed=0, qwen_reviewer_failed=0, chair_failed=0, reviews_with_both_reviewers=0)
    per_batch = []
    for b in range(10):
        j = json.load(open(os.path.join(d, f"round1_batch{b}.json"), encoding="utf-8"))
        row = []
        for rep in j["repeats"]:
            tot["reviews"] += 1
            rf = rep["reviewers_failed"]
            tot["gemini_reviewer_failed"] += any("emini" in x for x in rf)
            tot["qwen_reviewer_failed"] += any("wen" in x for x in rf)
            tot["chair_failed"] += bool(rep["area_chair_failed"])
            tot["reviews_with_both_reviewers"] += (not rf)
            row.append((len(rf), int(bool(rep["area_chair_failed"]))))
        per_batch.append(row)
    out[f"llm_{a}"] = {**tot, "names_failed": sorted({x for b in range(10) for rep in json.load(open(os.path.join(d, f'round1_batch{b}.json'), encoding='utf-8'))['repeats'] for x in rep['reviewers_failed']})}

# ---- 3. Sc by reviewer composition (responders = reviewers that answered)
sc_rows = []
for a, d in arms.items():
    s = json.load(open(os.path.join(d, "round1_summary.json"), encoding="utf-8"))
    for b in s["batches"]:
        sc_rows.append({"arm": a, "batch": b["batch"], "Sc": b["Sc"], "reviewers_answering": min(b["responders"].values())})
sc = pd.DataFrame(sc_rows)
out["Sc_by_arm_and_reviewers"] = {f"{a}|{k}": {"n_batches": int(len(g)), "mean_Sc": float(g.Sc.mean())} for (a, k), g in sc.groupby(["arm", "reviewers_answering"])}
out["Sc_two_reviewers_vs_qwen_only_overall"] = {str(k): {"n_batches": int(len(g)), "mean_Sc": float(g.Sc.mean())} for k, g in sc.groupby("reviewers_answering")}

# ---- 4. ranking by G alone (no LLM): top 20 of 1000 by G_pre = sqrt(Sa)*sqrt(Sb)
g20 = {}
for a, s in scored.items():
    t = s.sort_values(["G_pre", "sequence"], ascending=[False, True]).head(20)
    g20[a] = {"pmic_pred_mean": float(t.pmic_pred.mean()), "pmic_pred_median": float(t.pmic_pred.median()), "tox_flag_fraction": float(t.tox_flag.astype(float).mean()),
              "n_seeds": int(t.seed.nunique()), "top_seed_count": int(t.seed.value_counts().iloc[0]), "n_single": int((t.n_mut == 1).sum()), "esm_logodds_mean": float(t.esm_logodds.mean())}
out["top20_by_G_alone"] = g20
# how many of the Stage-0 top 20 are also in the G-alone top 20
for a, d in arms.items():
    top = pd.read_csv(os.path.join(d, "round1_top20.csv")); t = scored[a].sort_values(["G_pre", "sequence"], ascending=[False, True]).head(20)
    out[f"stage0_top20_in_G_top20_{a}"] = int(len(set(top.sequence) & set(t.sequence)))

# ---- 5. seed with the highest label: share of the top 20 and of the candidates
best_seed = "SFIKRSLKLIKSLVLIK"
for a, d in arms.items():
    top = pd.read_csv(os.path.join(d, "round1_top20.csv")).join(cand[a].set_index("sequence")[["seed"]], on="sequence")
    s = scored[a]
    out[f"best_seed_family_{a}"] = {"in_top20": int((top.seed == best_seed).sum()), "candidates": int((s.seed == best_seed).sum()), "mean_pmic_pred_family": float(s[s.seed == best_seed].pmic_pred.mean()),
                                    "mean_pmic_pred_other_families": float(s[s.seed != best_seed].pmic_pred.mean())}
    t = top[top.seed != best_seed]
    out[f"top20_mean_pmic_excluding_best_seed_{a}"] = {"n": int(len(t)), "mean": float(t.pmic_pred.mean()), "median": float(t.pmic_pred.median())}

# ---- 6. context: label spread of TRAIN; within-family correlation among singles only
out["TRAIN_pMIC_sd"] = float(TRAIN["pMIC"].std()); out["regressor_test_RMSE_recorded"] = 0.6970
for a, s in scored.items():
    sg = s[s.n_mut == 1]
    w = sg.pmic_pred - sg.groupby("seed").pmic_pred.transform("mean"); l = sg.esm_logodds - sg.groupby("seed").esm_logodds.transform("mean")
    out[f"within_seed_spearman_singles_only_{a}"] = float(spearmanr(w, l)[0])
    out[f"pmic_pred_sd_all_{a}"] = float(s.pmic_pred.std())
# exact-seed-prediction cases
for a, s in scored.items():
    out[f"candidates_with_pmic_pred_equal_to_a_TRAIN_label_{a}"] = int(s.pmic_pred.round(6).isin(set(TRAIN.pMIC.round(6))).sum())

# ---- 7. the key must be nowhere in the run folders (compared in memory, only a count is printed)
secret = os.environ.get("GEMINI_API_KEY")
hits = 0; files = 0
if secret:
    for base in (ROOT, os.path.join(os.path.dirname(ROOT), "smoke_v2_vs_random")):
        for dp, dn, fn in os.walk(base):
            for f in fn:
                if f.endswith((".pdb", ".joblib")): continue
                files += 1
                try:
                    if secret in open(os.path.join(dp, f), encoding="utf-8", errors="ignore").read(): hits += 1
                except Exception: pass
out["api_key_scan"] = {"variable_visible": bool(secret), "files_scanned": files, "files_containing_it": hits}

json.dump(out, open(os.path.join(ROOT, "summary", "verification.json"), "w", encoding="utf-8"), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
