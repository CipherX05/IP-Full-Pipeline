"""Quick sanity check of Sb (Macrel P(AMP), as the port computes it): ~100 TRAIN peptides with pMIC >= 0.5 versus the SAME sequences shuffled.

Usage: python scripts/check_sb.py --config config.yaml [--n 100] [--out-dir runs/partB_test30]
Needs AMPTOOLS_PYTHON (the scikit-learn 1.2.2 venv with macrel) - taken from the config's macamp.env if not already set.

Read the result with this in mind: a residue shuffle keeps the composition (so charge, pI, aliphatic index, Boman index, the composition groups
are unchanged) and changes only what depends on ORDER (hydrophobic moment, instability index, the CTD-type 'residue0' features). So the AUC
below measures how much of Sb comes from order, not whether Sb separates AMPs from non-AMPs. A second, clearly labelled comparison against the
least potent TRAIN peptides is printed for context.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def shuffled(seq: str, rs: np.random.RandomState) -> str:
    chars = list(seq)
    for _ in range(50):
        rs.shuffle(chars)
        if "".join(chars) != seq:
            break
    return "".join(chars)


def boot_auc(pos, neg, n=2000, seed=42):
    rs = np.random.RandomState(seed)
    pos, neg = np.asarray(pos), np.asarray(neg)
    vals = []
    for _ in range(n):
        p, q = pos[rs.randint(0, len(pos), len(pos))], neg[rs.randint(0, len(neg), len(neg))]
        vals.append(roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(q))], np.r_[p, q]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def auc(pos, neg):
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def sb(seqs):
    from ampdesign.macamp_port.evaluation_service import macrel_predict
    out = macrel_predict(seqs=list(seqs))
    if not isinstance(out, list):
        raise RuntimeError(f"Macrel failed: {str(out)[:500]}")
    return np.asarray(out, float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    from ampdesign.config import load_config
    cfg = load_config(a.config)
    for k, v in (cfg["macamp"].get("env") or {}).items():
        os.environ.setdefault(k, str(v))
    d = cfg["data"]
    tr = pd.read_csv(d["train_csv"]).rename(columns={d["seq_col"]: "sequence", d["y_col"]: "pMIC"})
    pool = tr[tr["pMIC"] >= 0.5]
    amps = pool.sample(n=min(a.n, len(pool)), random_state=42).reset_index(drop=True)
    seqs = amps["sequence"].tolist()
    rs = np.random.RandomState(42)
    shuf = [shuffled(s, rs) for s in seqs]
    unchanged = sum(s == t for s, t in zip(seqs, shuf))
    sb_orig, sb_shuf = sb(seqs), sb(shuf)

    res = {"n_train_with_pmic_ge_0.5": int(len(pool)), "n_used": len(seqs), "seed": 42, "shuffles_identical_to_original": int(unchanged),
           "mean_sb_original": float(sb_orig.mean()), "mean_sb_shuffled": float(sb_shuf.mean()),
           "median_sb_original": float(np.median(sb_orig)), "median_sb_shuffled": float(np.median(sb_shuf)),
           "frac_sb_ge_0.5_original": float((sb_orig >= 0.5).mean()), "frac_sb_ge_0.5_shuffled": float((sb_shuf >= 0.5).mean()),
           "auc_original_vs_shuffled": auc(sb_orig, sb_shuf), "auc_95ci": boot_auc(sb_orig, sb_shuf),
           "paired_frac_original_higher": float((sb_orig > sb_shuf).mean()), "paired_mean_difference": float((sb_orig - sb_shuf).mean())}
    # stability over 10 independent shuffles (the headline above is shuffle seed 42)
    aucs, means = [], []
    for k in range(10):
        r = np.random.RandomState(1000 + k)
        s2 = sb([shuffled(s, r) for s in seqs])
        aucs.append(auc(sb_orig, s2))
        means.append(float(s2.mean()))
    res["auc_over_10_other_shuffles"] = {"mean": float(np.mean(aucs)), "min": float(np.min(aucs)), "max": float(np.max(aucs))}
    res["mean_sb_shuffled_over_10_other_shuffles"] = {"mean": float(np.mean(means)), "min": float(np.min(means)), "max": float(np.max(means))}
    # context only: the same AMPs vs the least potent TRAIN peptides (different composition, unlike the shuffles)
    low = tr.nsmallest(len(seqs), "pMIC")
    sb_low = sb(low["sequence"].tolist())
    res["context_vs_least_potent_train"] = {"n": len(low), "pmic_max_of_these": float(low["pMIC"].max()), "mean_sb": float(sb_low.mean()),
                                            "auc_amps_vs_these": auc(sb_orig, sb_low), "auc_95ci": boot_auc(sb_orig, sb_low)}
    res["suspect_top_label_family_in_sample"] = int(sum("SCTTC" in s or "CTTC" in s for s in seqs))
    print(json.dumps(res, indent=2))
    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
        json.dump(res, open(os.path.join(a.out_dir, "sb_sanity_check.json"), "w", encoding="utf-8"), indent=2)
        pd.DataFrame({"sequence": seqs, "pMIC": amps["pMIC"], "sb_original": sb_orig, "shuffled": shuf, "sb_shuffled": sb_shuf}).to_csv(
            os.path.join(a.out_dir, "sb_sanity_check_sequences.csv"), index=False, float_format="%.4f")
