"""Summaries of the APEX runs (scripts/run_apex.py outputs). Usage:
    python scripts/summarize_apex.py --test-apex runs/apex_validation/apex_test.csv --regressor-preds runs/regressor_by_identity/per_peptide.csv --val-dir runs/apex_validation \\
        --arm V1=runs/apex_candidates/apex_v1.csv --arm V2=...apex_v2.csv --arm random=...apex_random.csv --lineage V2=.../loop1_candidates.csv --lineage random=... \\
        --seeds-apex runs/apex_candidates/apex_seeds.csv --saved-top20 runs/v1_cheap/comparison.json --cand-dir runs/apex_candidates
VALIDATION (TEST file, 395 peptides): APEX PRIMARY (mean of its 34 strain pMIC, no recalibration) against the true pMIC for the peptides APEX scored (length 8 to 50, standard residues):
Spearman, Pearson, R2 = 1 - SSE / SST (APEX pMIC used as it is as the prediction), RMSE and the mean error (pred - true), overall and for the length bins 8-15, 16-30, 31-50, next to the SAVED regressor on
the same peptides; SECONDARY (mean over the E. coli strains) the same way. 95% bootstrap intervals for the Spearman correlations (2,000 resamples of the peptides, RNG seed 42, fixed before the run).
CANDIDATES (1,000 saved computational candidates per arm, not regenerated): mean and median PRIMARY over the scored candidates, for all and for the top 20 by G (G_pre, ties by sequence, the same
rule as the saved selection and checked against it), the share flagged; for V2 and random also delta = APEX(candidate) - APEX(seed) (seeds from the lineage file, scored by APEX like the rest).
APEX was selected by nobody here: the candidates were chosen with OUR regressor. APEX is independent of that regressor but its training data include DBAASP (one of our 14 sources), so a
high agreement can come from sequences it has seen: these numbers are a sanity measure only."""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
from scipy import stats

PRIMARY, SECONDARY = "apex_primary", "apex_ecoli"
LEN_BINS = [("8-15", 8, 15), ("16-30", 16, 30), ("31-50", 31, 50)]
BOOT_N, BOOT_SEED = 2000, 42


def metrics(y, p) -> dict:
    """Each quantity is computed whenever it is defined: rmse and mean error from 1 point, R2 from 2 (and a label spread), the correlations from 3."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    n, nan = len(y), float("nan")
    out = {"n": n, "spearman": nan, "pearson": nan, "r2": nan, "rmse": nan, "mean_error": nan}
    if n >= 1:
        out["rmse"], out["mean_error"] = float(np.sqrt(((p - y) ** 2).mean())), float((p - y).mean())
    if n >= 2:
        sst = ((y - y.mean()) ** 2).sum()
        out["r2"] = float(1.0 - ((p - y) ** 2).sum() / sst) if sst > 0 else nan
    if n >= 3 and y.std() > 0 and p.std() > 0:
        out["spearman"], out["pearson"] = float(stats.spearmanr(y, p).statistic), float(stats.pearsonr(y, p).statistic)
    return out


def boot_spearman(y, preds: dict, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    """95% percentile intervals of the Spearman correlation for several predictors, on the SAME resamples of the peptides."""
    y = np.asarray(y, float)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(y), size=(n_boot, len(y)))
    out = {}
    for k, p in preds.items():
        p = np.asarray(p, float)
        r = np.array([stats.spearmanr(y[i], p[i]).statistic for i in idx])
        r = r[~np.isnan(r)]
        out[k] = [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]
    return out


def validation(df: pd.DataFrame, seq_col: str = "Sequence", y_col: str = "pMIC", reg_col: str = "pmic_pred") -> dict:
    """df: the TEST rows with the APEX columns and the regressor's prediction. Rows APEX did not score are counted (by flag) and left out of every metric."""
    scored = df[df["apex_flag"] == "ok"].copy()
    scored["_len"] = scored[seq_col].str.len()
    out = {"n_total": len(df), "n_scored": len(scored), "n_flagged": len(df) - len(scored), "flag_counts": df["apex_flag"].value_counts().to_dict(), "sets": {}}
    sets = [("all scored", scored)] + [(f"length {lab}", scored[(scored["_len"] >= lo) & (scored["_len"] <= hi)]) for lab, lo, hi in LEN_BINS]
    for name, sub in sets:
        y = sub[y_col].to_numpy(float)
        row = {"apex_primary": metrics(y, sub[PRIMARY]), "apex_ecoli": metrics(y, sub[SECONDARY]), "regressor": metrics(y, sub[reg_col])}
        if len(sub) >= 3:
            ci = boot_spearman(y, {"apex_primary": sub[PRIMARY], "apex_ecoli": sub[SECONDARY], "regressor": sub[reg_col]})
            for k in ci:
                row[k]["spearman_ci95"] = ci[k]
        out["sets"][name] = row
    out["regressor_all_test"] = metrics(df[y_col], df[reg_col])
    return out


def top_by_g(df: pd.DataFrame, n: int = 20) -> list:
    g = "G" if "G" in df else "G_pre"
    return df.sort_values([g, "sequence"], ascending=[False, True], kind="stable")["sequence"].head(n).tolist()


def _dist(x) -> dict:
    x = pd.Series(list(x), dtype=float).dropna()
    return {"n": int(len(x)), "mean": float(x.mean()) if len(x) else None, "median": float(x.median()) if len(x) else None}


def arm_stats(df: pd.DataFrame, top: list) -> dict:
    """df: one arm with the APEX columns. top: the top-20 sequences (saved selection)."""
    t = df[df["sequence"].isin(set(top))]
    assert len(t) == len(top), "top-20 sequences not all in the arm"
    return {"n": len(df), "n_flagged": int((df["apex_flag"] != "ok").sum()), "flagged_share": float((df["apex_flag"] != "ok").mean()),
            "flag_counts": df["apex_flag"].value_counts().to_dict(),
            "primary_all": _dist(df[PRIMARY]), "ecoli_all": _dist(df[SECONDARY]),
            "top_n": len(t), "top_n_flagged": int((t["apex_flag"] != "ok").sum()), "primary_top": _dist(t[PRIMARY]), "ecoli_top": _dist(t[SECONDARY]),
            "spearman_pmic_pred_vs_primary": float(stats.spearmanr(df.dropna(subset=[PRIMARY])["pmic_pred"], df.dropna(subset=[PRIMARY])[PRIMARY]).statistic) if "pmic_pred" in df else None}


def delta_stats(df: pd.DataFrame, seeds: pd.DataFrame, top: list, col: str = PRIMARY) -> dict:
    """df: arm with columns sequence, seed and the APEX columns; seeds: the seeds scored by APEX (sequence + APEX columns). delta = APEX(candidate) - APEX(seed), both scored."""
    sv = seeds.set_index("sequence")[col]
    d = df.assign(seed_value=df["seed"].map(sv))
    d["delta"] = d[col] - d["seed_value"]
    def part(x):
        dd = x["delta"].dropna()
        return {"n": int(len(dd)), "median": float(dd.median()) if len(dd) else None, "mean": float(dd.mean()) if len(dd) else None,
                "share_positive": float((dd > 0).mean()) if len(dd) else None, "n_no_delta": int(len(x) - len(dd))}
    s = seeds.drop_duplicates("sequence")
    return {"all": part(d), "top": part(d[d["sequence"].isin(set(top))]), "n_seeds": int(s["sequence"].nunique()), "n_seeds_flagged": int((s["apex_flag"] != "ok").sum()),
            "seed_primary": _dist(s[PRIMARY])}


def f3(v, k=3):
    return "n/a" if v is None or v != v else f"{v:.{k}f}"


def md_validation(v: dict) -> str:
    head = "| set | n | predictor | Spearman (95% interval) | Pearson | R2 (no recalibration) | RMSE | mean error (pred - true) |\n|---|--:|---|--:|--:|--:|--:|--:|\n"
    rows = ""
    for name, row in v["sets"].items():
        for lab, key in (("APEX PRIMARY", "apex_primary"), ("APEX E. coli (secondary)", "apex_ecoli"), ("our regressor", "regressor")):
            m = row[key]
            ci = m.get("spearman_ci95")
            rows += (f"| {name} | {m['n']} | {lab} | {f3(m['spearman'])}" + (f" ({f3(ci[0], 2)} to {f3(ci[1], 2)})" if ci else "") +
                     f" | {f3(m['pearson'])} | {f3(m['r2'])} | {f3(m['rmse'])} | {f3(m['mean_error'])} |\n")
    r = v["regressor_all_test"]
    return (f"TEST file: {v['n_total']} peptides, {v['n_scored']} scored by APEX, {v['n_flagged']} flagged ({v['flag_counts']}). Flagged peptides are in no metric below.\n\n" + head + rows +
            f"\nOur regressor on all {r['n']} TEST peptides (recorded): R2 {f3(r['r2'], 4)}, PCC {f3(r['pearson'], 4)}, RMSE {f3(r['rmse'], 4)}.\n")


def md_candidates(res: dict) -> str:
    head = "| arm | flagged | PRIMARY all (n) mean / median | PRIMARY top 20 (n) mean / median | E. coli all mean / median | E. coli top 20 mean / median | Spearman(pmic_pred, PRIMARY) |\n|---|--:|--:|--:|--:|--:|--:|\n"
    rows = ""
    for name, a in res["arms"].items():
        pa, pt, ea, et = a["primary_all"], a["primary_top"], a["ecoli_all"], a["ecoli_top"]
        rows += (f"| {name} | {a['n_flagged']} of {a['n']} ({100 * a['flagged_share']:.1f}%); top 20: {a['top_n_flagged']} | ({pa['n']}) {f3(pa['mean'])} / {f3(pa['median'])} | ({pt['n']}) {f3(pt['mean'])} / {f3(pt['median'])} | "
                 f"{f3(ea['mean'])} / {f3(ea['median'])} | {f3(et['mean'])} / {f3(et['median'])} | {f3(a['spearman_pmic_pred_vs_primary'])} |\n")
    d = "\n| arm | set | n with delta | median delta | mean delta | share delta > 0 |\n|---|---|--:|--:|--:|--:|\n"
    for name, s in res.get("delta", {}).items():
        for lab, k in (("all 1,000", "all"), ("top 20", "top")):
            x = s[k]
            d += f"| {name} | {lab} | {x['n']} | {f3(x['median'])} | {f3(x['mean'])} | {f3(x['share_positive'])} |\n"
        d += f"| {name} | seeds | {s['n_seeds']} ({s['n_seeds_flagged']} flagged) | median APEX(seed) {f3(s['seed_primary']['median'])} | mean {f3(s['seed_primary']['mean'])} | |\n"
    return head + rows + d


def split_arg(text: str):
    name, rest = text.split("=", 1)
    return name, rest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-apex"); ap.add_argument("--regressor-preds"); ap.add_argument("--val-dir")
    ap.add_argument("--arm", action="append", default=[]); ap.add_argument("--lineage", action="append", default=[]); ap.add_argument("--seeds-apex"); ap.add_argument("--saved-top20")
    ap.add_argument("--cand-dir"); a = ap.parse_args()
    if a.test_apex:
        t = pd.read_csv(a.test_apex)
        r = pd.read_csv(a.regressor_preds).rename(columns={"sequence": "Sequence"})[["Sequence", "pmic_pred"]]
        m = t.merge(r, on="Sequence", how="left", validate="one_to_one")
        assert len(m) == len(t) and m["pmic_pred"].notna().all(), "regressor predictions missing for some TEST peptides"
        v = validation(m)
        os.makedirs(a.val_dir, exist_ok=True)
        json.dump(v, open(os.path.join(a.val_dir, "validation.json"), "w", encoding="utf-8"), indent=2)
        text = md_validation(v)
        open(os.path.join(a.val_dir, "validation.md"), "w", encoding="utf-8").write(text)
        print(text)
    if a.arm:
        saved = json.load(open(a.saved_top20, encoding="utf-8"))["arms"]
        saved_key = {"V1": "V1 (VAE, de novo)", "V2": "V2 (ESM2 edits, saved run)", "random": "Random edits (saved run)"}
        seeds = pd.read_csv(a.seeds_apex) if a.seeds_apex else None
        lin = dict(split_arg(x) for x in a.lineage)
        res = {"arms": {}, "delta": {}}
        for arm in a.arm:
            name, path = split_arg(arm)
            df = pd.read_csv(path)
            top = top_by_g(df)
            assert top == saved[saved_key[name]]["top_sequences"], f"{name}: top 20 by G differs from the saved selection"
            res["arms"][name] = arm_stats(df, top)
            if name in lin:
                l = pd.read_csv(lin[name])[["sequence", "seed"]]
                dm = df.drop(columns=["seed"], errors="ignore").merge(l, on="sequence", how="left", validate="one_to_one")
                assert dm["seed"].notna().all() and len(dm) == len(df)
                res["delta"][name] = delta_stats(dm, seeds, top)
        os.makedirs(a.cand_dir, exist_ok=True)
        json.dump(res, open(os.path.join(a.cand_dir, "candidates.json"), "w", encoding="utf-8"), indent=2)
        text = md_candidates(res)
        open(os.path.join(a.cand_dir, "candidates.md"), "w", encoding="utf-8").write(text)
        print(text)
