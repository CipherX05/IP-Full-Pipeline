"""How reliable is the saved regressor far from the training data? Usage:
    python scripts/regressor_by_identity.py --config runs/v2_vs_random/config_run.yaml [--out-dir runs/regressor_by_identity]
For every peptide of the TEST file (395) the nearest-TRAIN identity is computed with our metric (ampdesign.similarity.identity: global alignment, match 1 /
mismatch 0 / gap -1, divided by the longer length, best over the 1,580 TRAIN peptides); the peptides are binned (<0.4, 0.4-0.6, 0.6-0.8, >=0.8) and R2, PCC,
RMSE (+ MAE, mean error, label sd) of the SAVED regressor are computed per bin (ampdesign/analysis.py). A bin with fewer than 20 peptides is flagged.
The regressor is the saved model trained on TRAIN only (the config's regressor.path); it is loaded and used as it is, nothing about it is changed or refitted.
Writes per_peptide.csv, bins.json and bins.md into --out-dir. The TEST file is read here (and only here) for evaluation; nothing is generated."""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
from ampdesign.analysis import identity_bins_table
from ampdesign.config import load_config
from ampdesign.data import load_table
from ampdesign.factory import load_regressor
from ampdesign.macamp_round import apply_env
from ampdesign.similarity import nearest

RECORDED_TEST = {"r2": 0.5143, "pcc": 0.7197, "rmse": 0.6970}          # CLAUDE.md: the saved PAAC + Length + SOC Extra Trees on the whole TEST file


def md(rows, n_test) -> str:
    f = lambda v, k=3: "n/a" if v != v else f"{v:.{k}f}"
    head = "| nearest-TRAIN identity | n | R2 | PCC | RMSE | MAE | mean error (pred - true) | label sd | note |\n|---|--:|--:|--:|--:|--:|--:|--:|---|\n"
    body = "".join(f"| {r['bin']} | {r['n']} | {f(r['r2'])} | {f(r['pcc'])} | {f(r['rmse'])} | {f(r['mae'])} | {f(r['mean_error'])} | {f(r['label_sd'])} | "
                   f"{'fewer than 20 peptides: too few to read' if r['small'] and r['bin'] != 'all' else ''} |\n" for r in rows)
    return f"TEST file, n = {n_test}. R2 = 1 - SSE / SST with the label mean inside the bin.\n\n" + head + body


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="runs/v2_vs_random/config_run.yaml"); ap.add_argument("--out-dir", default="runs/regressor_by_identity"); a = ap.parse_args()
    cfg = load_config(a.config)
    apply_env(cfg)                                              # PFEATURE_PARENT for the regressor's Pfeature featurizer (a path, not a secret)
    d = cfg["data"]
    train = load_table(d["train_csv"], d["seq_col"], d["y_col"])
    test = load_table(d["test_csv"], d["seq_col"], d["y_col"])
    assert not set(train["sequence"]) & set(test["sequence"]), "TRAIN and TEST overlap"
    reg = load_regressor(cfg)                                   # the saved TRAIN-only model, unchanged
    pred = np.asarray(reg.predict(test["sequence"].tolist()), float)
    train_seqs = train["sequence"].tolist()
    nn = [nearest(s, train_seqs) for s in test["sequence"]]
    per = pd.DataFrame({"sequence": test["sequence"], "pMIC": test["pMIC"], "pmic_pred": pred, "nn_identity": [x[0] for x in nn], "nn_train_sequence": [x[1] for x in nn]})
    rows = identity_bins_table(per["nn_identity"], per["pMIC"], per["pmic_pred"])
    os.makedirs(a.out_dir, exist_ok=True)
    per.to_csv(os.path.join(a.out_dir, "per_peptide.csv"), index=False)
    overall = rows[-1]
    ok = all(abs(overall[k] - v) < 6e-4 for k, v in RECORDED_TEST.items())
    out = {"n_test": len(test), "n_train": len(train), "regressor": cfg["regressor"]["path"], "bins": rows, "overall_matches_recorded_test_scores": ok, "recorded": RECORDED_TEST,
           "nn_identity_of_test": {"min": float(per["nn_identity"].min()), "median": float(per["nn_identity"].median()), "max": float(per["nn_identity"].max())}}
    with open(os.path.join(a.out_dir, "bins.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    text = md(rows, len(test)) + f"\nOverall row equals the recorded test scores (R2 {RECORDED_TEST['r2']}, PCC {RECORDED_TEST['pcc']}, RMSE {RECORDED_TEST['rmse']}): {ok}.\n"
    with open(os.path.join(a.out_dir, "bins.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print("nearest-TRAIN identity of the TEST peptides: min {min:.3f}, median {median:.3f}, max {max:.3f}".format(**out["nn_identity_of_test"]))
