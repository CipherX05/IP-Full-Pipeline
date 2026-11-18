"""Part 2 (ONE extra test): SelectKBest(f_regression, k=100) on the 1,190 all-composition columns, INSIDE the CV pipeline.

SETTINGS AND DECISION RULE, FIXED BEFORE ANY CV NUMBER WAS SEEN (written while the feature extraction was still running):
  * score function: f_regression  -- the one tool.ipynb's single-feature engine uses (`SelectKBest(f_regression, k=100)`, applied there when more than 150
    columns survive). k = 100.
  * pipeline per fold: StandardScaler -> SelectKBest(f_regression, k=100) -> ExtraTrees(100 trees, random_state 42), fitted on the TRAINING folds only.
    (f_regression is invariant to column scaling, so the order of scaler and selector does not change which columns are chosen.)
  * folds: KFold(5, shuffle=True, random_state=42), the project's folds.
  * NOT applied: the engine's VarianceThreshold(0.01) (not requested) and its median imputation (the matrix has no NaN). The engine fits both selectors on the WHOLE
    training set before cross-validating; here the selector is refitted inside every fold, so these numbers are not comparable with that engine's recorded ones.
  * the statistic compared: the MEAN OF THE 5 PER-FOLD R2 values (the same statistic as the sd it is compared with), sample sd (ddof=1) of the 1,190 model's
    5 per-fold R2 values (from Part 1c).
  * RULE: score the test set ONLY IF  mean_fold_R2(SelectKBest) - mean_fold_R2(1,190 model)  >  sd_fold_R2(1,190 model).  Then score it ONCE (fit on all TRAIN,
    predict the 767 test rows). Otherwise the test set is not touched.
  * no other estimator, no combination search, no other k, no other score function, whatever the outcome."""
import sys, json
sys.path.insert(0, r"C:\Users\tanis\OneDrive\Documents\Summer Sem 3\IP\Full Pipeline\tanish_pipeline")
import numpy as np
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from ampdesign.regressor import ESTIMATORS, metrics
SP = r"C:\Users\tanis\AppData\Local\Temp\claude\61b9bfa3f751c6ea\a6f679e1-6cfd-47f7-95ea-dc116af17056\scratchpad"
K = 100

def pipe():
    return make_pipeline(StandardScaler(), SelectKBest(f_regression, k=K), ESTIMATORS["ETR"]())

if __name__ == "__main__":
    Xtr, ytr = np.load(SP + r"\X_TRAIN_all.npy"), np.load(SP + r"\y_TRAIN.npy")
    meta = json.load(open(SP + r"\cols_all.json")); blocks = np.array(meta["blocks"]); cols = np.array(meta["columns"])
    ref = json.load(open(SP + r"\f1c_results.json"))["all composition (1190)"]["cv5"]      # the 1,190 model's 5-fold result from Part 1c
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(ytr)); per = []; sel_sets = []; sel_blocks = []
    for i, (tr, va) in enumerate(kf.split(Xtr), 1):
        p = pipe().fit(Xtr[tr], ytr[tr]); oof[va] = p.predict(Xtr[va]); per.append(r2_score(ytr[va], oof[va]))
        mask = p.named_steps["selectkbest"].get_support(); sel_sets.append(set(np.flatnonzero(mask)))
        sel_blocks.append({b: int((blocks[mask] == b).sum()) for b in dict.fromkeys(blocks) if (blocks[mask] == b).any()})
        print(f"  fold {i}: R2 {per[-1]:.4f}", flush=True)
    m = metrics(ytr, oof)
    mean_, sd_ = float(np.mean(per)), float(np.std(per, ddof=1))
    print(f"\nSelectKBest(f_regression, k={K}) + ETR(100), 5-fold CV on the 1,190 columns, selector fitted inside each fold:")
    print(f"  per-fold R2 {[round(x,4) for x in per]}")
    print(f"  per-fold R2 mean {mean_:.4f}  sd {sd_:.4f}   |  pooled out-of-fold R2 {m['r2']:.4f}  PCC {m['pcc']:.4f}  RMSE {m['rmse']:.4f}  MAE {m['mae']:.4f}")
    print(f"  1,190-column model (Part 1c, same folds): per-fold R2 mean {ref['fold_r2_mean']:.4f}  sd {ref['fold_r2_sd']:.4f}  |  pooled R2 {ref['pooled_r2']:.4f}  PCC {ref['pooled_pcc']:.4f}  RMSE {ref['pooled_rmse']:.4f}")
    diff = mean_ - ref["fold_r2_mean"]
    fire = diff > ref["fold_r2_sd"]
    print(f"  difference in per-fold mean R2: {diff:+.4f}   threshold (the 1,190 model's fold sd): {ref['fold_r2_sd']:.4f}   -> rule says: {'SCORE the test set once' if fire else 'do NOT score the test set'}")
    inter = set.intersection(*sel_sets); union = set.union(*sel_sets)
    print(f"  columns chosen in all 5 folds: {len(inter)} of {K}; in at least one fold: {len(union)}")
    avg_blocks = {b: float(np.mean([sb.get(b, 0) for sb in sel_blocks])) for b in dict.fromkeys(blocks)}
    print("  mean number of selected columns per module over the folds:", {b: round(v, 1) for b, v in avg_blocks.items() if v > 0})
    res = {"per_fold_r2": per, "mean": mean_, "sd": sd_, "pooled": m, "ref": ref, "diff": diff, "threshold": ref["fold_r2_sd"], "test_scored": bool(fire),
           "cols_in_all_folds": len(inter), "cols_in_any_fold": len(union), "selected_blocks_mean": avg_blocks}
    if fire:
        Xte, yte = np.load(SP + r"\X_TEST_all.npy"), np.load(SP + r"\y_TEST.npy")
        p = pipe().fit(Xtr, ytr); t = metrics(yte, p.predict(Xte)); res["test"] = t
        print(f"  TEST (scored once): R2 {t['r2']:.4f}  PCC {t['pcc']:.4f}  RMSE {t['rmse']:.4f}  MAE {t['mae']:.4f}")
    json.dump(res, open(SP + r"\f2_results.json", "w"), indent=2)
    print("saved f2_results.json")
