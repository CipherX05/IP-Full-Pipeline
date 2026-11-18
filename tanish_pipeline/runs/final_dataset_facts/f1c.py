"""Part 1c: cross-validation detail and test statistics for BOTH saved models (PAAC+Length+SOC, 24 cols; all composition, 1,190 cols).
Same pipeline as the project (StandardScaler + ExtraTrees(100, seed 42)), same folds (KFold shuffle, seed 42). Test predictions come from the SAVED models
(no refit); the bootstrap resamples the 767 test rows only. Results go to the scratchpad as JSON and are printed."""
import sys, json
sys.path.insert(0, r"C:\Users\tanis\OneDrive\Documents\Summer Sem 3\IP\Full Pipeline\tanish_pipeline")
import numpy as np, pandas as pd, joblib
from sklearn.base import clone
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from ampdesign.regressor import ESTIMATORS, metrics
SP = r"C:\Users\tanis\AppData\Local\Temp\claude\61b9bfa3f751c6ea\a6f679e1-6cfd-47f7-95ea-dc116af17056\scratchpad"
MD = r"C:\Users\tanis\OneDrive\Documents\Summer Sem 3\IP\Full Pipeline\tanish_pipeline\models"

Xtr, Xte = np.load(SP + r"\X_TRAIN_all.npy"), np.load(SP + r"\X_TEST_all.npy")
ytr, yte = np.load(SP + r"\y_TRAIN.npy"), np.load(SP + r"\y_TEST.npy")
meta = json.load(open(SP + r"\cols_all.json")); blocks = np.array(meta["blocks"])
sel24 = [i for i, b in enumerate(blocks) if b in ("paac", "length", "soc")]          # order inside the all-matrix: paac cols, Length, soc cols = make_paac_length_soc order
assert len(sel24) == 24
MODELS = {"PAAC+Length+SOC (24)": (sel24, MD + r"\pmic_split_paac_soc_etr.joblib", 0.4637, 0.3945),
          "all composition (1190)": (list(range(Xtr.shape[1])), MD + r"\pmic_split_all_composition_etr.joblib", 0.4709, 0.4018)}

def new_pipe():
    return make_pipeline(StandardScaler(), ESTIMATORS["ETR"]())

def cv(X, y, k):
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    oof = np.zeros(len(y)); per = []
    for tr, va in kf.split(X):
        p = new_pipe().fit(X[tr], y[tr]); oof[va] = p.predict(X[va]); per.append(r2_score(y[va], oof[va]))
    m = metrics(y, oof)
    return {"k": k, "pooled_r2": m["r2"], "pooled_pcc": m["pcc"], "pooled_rmse": m["rmse"], "fold_r2": [float(x) for x in per],
            "fold_r2_mean": float(np.mean(per)), "fold_r2_sd": float(np.std(per, ddof=1))}

if __name__ == "__main__":
    ident = pd.read_csv(SP + r"\new_test_identity.csv")
    assert np.allclose(ident.pMIC.to_numpy(), yte)                      # same row order as the test matrix
    rng = np.random.RandomState(42)
    boot_idx = rng.randint(0, len(yte), size=(1000, len(yte)))
    out = {}
    for name, (cols, path, rec_test, rec_cv) in MODELS.items():
        print(f"\n######## {name}", flush=True)
        X, XT = Xtr[:, cols], Xte[:, cols]
        r = {"n_columns": len(cols)}
        for k in (5, 10, 20):
            r[f"cv{k}"] = cv(X, ytr, k)
            c = r[f"cv{k}"]
            print(f"  {k:2d}-fold: pooled out-of-fold R2 {c['pooled_r2']:.4f}  PCC {c['pooled_pcc']:.4f}  RMSE {c['pooled_rmse']:.4f} | per-fold R2 mean {c['fold_r2_mean']:.4f} sd {c['fold_r2_sd']:.4f} (min {min(c['fold_r2']):.3f}, max {max(c['fold_r2']):.3f})", flush=True)
        pipe = joblib.load(path)["pipe"]                                  # the SAVED model: no refit
        p = pipe.predict(XT)
        t = metrics(yte, p); r["test"] = t
        r2s = np.array([r2_score(yte[i], p[i]) for i in boot_idx])
        r["test_r2_boot_ci95"] = [float(np.percentile(r2s, 2.5)), float(np.percentile(r2s, 97.5))]
        print(f"  TEST (saved model): R2 {t['r2']:.4f}  PCC {t['pcc']:.4f}  RMSE {t['rmse']:.4f}  MAE {t['mae']:.4f}   [recorded R2 {rec_test}]")
        print(f"  TEST R2 bootstrap 95% CI (1,000 resamples of the 767 test rows, no refit): {r['test_r2_boot_ci95'][0]:.4f} to {r['test_r2_boot_ci95'][1]:.4f}  (boot mean {r2s.mean():.4f}, sd {r2s.std(ddof=1):.4f})")
        assert abs(t["r2"] - rec_test) < 5e-4, f"saved-model test R2 {t['r2']} does not match the recorded {rec_test}: feature cache differs from the training features"
        if name.startswith("all"):
            r["by_identity"] = []
            print("  by nearest-TRAIN identity bin (TEST):")
            for lo, hi, nm in [(0, .4, "< 0.4"), (.4, .6, "0.4 to 0.6"), (.6, .8, "0.6 to 0.8"), (.8, 1.0001, ">= 0.8")]:
                m_ = ((ident.nn_identity >= lo) & (ident.nn_identity < hi)).to_numpy()
                b = metrics(yte[m_], p[m_]); b.update(n=int(m_.sum()), bin=nm, y_sd=float(yte[m_].std(ddof=1)))
                r["by_identity"].append(b)
                print(f"     {nm:11s} n {b['n']:4d}  R2 {b['r2']:7.4f}  PCC {b['pcc']:.4f}  RMSE {b['rmse']:.4f}  (label sd in bin {b['y_sd']:.3f})")
        out[name] = r
    json.dump(out, open(SP + r"\f1c_results.json", "w"), indent=2)
    print("\nsaved f1c_results.json")
