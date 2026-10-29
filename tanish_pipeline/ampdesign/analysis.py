"""Small analysis helpers (pure functions, checked by hand in tests/test_analysis.py).

identity_bins_table: how reliable is a regressor at different distances from the training data? Each held-out peptide has a nearest-TRAIN identity (our metric,
ampdesign.similarity.identity); the peptides are binned by it and R2, PCC, RMSE (and the label sd, mean error and MAE) are computed per bin. R2 here is
1 - SSE / SST with the mean of the labels INSIDE the bin, so a bin with a narrow label range can have a low R2 even for small errors; compare it with the RMSE.
A bin with fewer than `min_n` peptides is flagged: its numbers are too noisy to read.

arm_summary: the numbers reported for one set of candidates (V1, V2 or the random baseline) ranked by G = sqrt(Sa) * sqrt(Sb): pmic_pred of the top N and of all,
the share flagged by ToxinPred 3 (tox_flag), the nearest-TRAIN identity distribution, the number of distinct sources (seeds) and of distinct nearest-TRAIN neighbours.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BIN_EDGES = (0.4, 0.6, 0.8)
BIN_LABELS = ("<0.4", "0.4-0.6", "0.6-0.8", ">=0.8")


def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    n = len(y)
    err = p - y
    sst = float(((y - y.mean()) ** 2).sum()) if n else float("nan")
    out = {"n": int(n), "r2": float(1.0 - (err ** 2).sum() / sst) if n >= 2 and sst > 0 else float("nan"),
           "pcc": float(np.corrcoef(y, p)[0, 1]) if n >= 3 and y.std() > 0 and p.std() > 0 else float("nan"),
           "rmse": float(np.sqrt((err ** 2).mean())) if n else float("nan"), "mae": float(np.abs(err).mean()) if n else float("nan"),
           "mean_error": float(err.mean()) if n else float("nan"), "label_sd": float(y.std(ddof=1)) if n >= 2 else float("nan")}
    return out


def assign_bin(identity: float, edges=BIN_EDGES) -> int:
    """0 for identity < edges[0], 1 for edges[0] <= identity < edges[1], ..., len(edges) for identity >= edges[-1]."""
    return int(sum(identity >= e for e in edges))


def identity_bins_table(identity, y, pred, edges=BIN_EDGES, labels=BIN_LABELS, min_n: int = 20) -> list[dict]:
    """One row per bin plus a final 'all' row: bin, n, r2, pcc, rmse, mae, mean_error, label_sd, small (n < min_n)."""
    identity, y, pred = (np.asarray(a, float) for a in (identity, y, pred))
    which = np.array([assign_bin(i, edges) for i in identity])
    rows = []
    for k, lab in enumerate(labels):
        m = which == k
        rows.append({"bin": lab, **_metrics(y[m], pred[m]), "small": bool(m.sum() < min_n)})
    rows.append({"bin": "all", **_metrics(y, pred), "small": bool(len(y) < min_n)})
    return rows


def _dist(x) -> dict:
    x = pd.Series(list(x), dtype=float).dropna()
    if not len(x):
        return {"n": 0, "min": None, "q25": None, "median": None, "mean": None, "q75": None, "max": None}
    return {"n": int(len(x)), "min": float(x.min()), "q25": float(x.quantile(.25)), "median": float(x.median()), "mean": float(x.mean()), "q75": float(x.quantile(.75)), "max": float(x.max())}


def _share_true(flags) -> tuple[float | None, int, int]:
    """(share of True among the values that are not missing, number True, number with a value)."""
    f = pd.Series(list(flags)).map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}).dropna()
    return (float(f.mean()) if len(f) else None), int(f.sum()), int(len(f))


def bin_shares(identity, edges=BIN_EDGES, labels=BIN_LABELS) -> dict:
    identity = np.asarray(list(identity), float)
    which = np.array([assign_bin(i, edges) for i in identity])
    return {lab: float((which == k).mean()) if len(identity) else None for k, lab in enumerate(labels)}


def arm_summary(df: pd.DataFrame, top_n: int = 20) -> dict:
    """df columns: sequence, pmic_pred, G (or G_pre), tox_flag, nn_identity, nn_seq, source (the seed; may be missing for a de novo set).
    The top N is taken by G, descending, ties by sequence (the same order as the MAC-AMP round's pre-score)."""
    g = "G" if "G" in df else "G_pre"
    d = df.sort_values([g, "sequence"], ascending=[False, True], kind="stable").reset_index(drop=True)
    top = d.head(top_n)
    has_src = "source" in d and d["source"].notna().any()
    s_top, k_top, n_top = _share_true(top["tox_flag"])
    s_all, k_all, n_all = _share_true(d["tox_flag"])
    return {"n_candidates": int(len(d)), "top_n": int(len(top)),
            "pmic_pred_top": {"mean": float(top["pmic_pred"].mean()), "median": float(top["pmic_pred"].median())},
            "pmic_pred_all": {"mean": float(d["pmic_pred"].mean()), "median": float(d["pmic_pred"].median())},
            "tox_flag_top": {"share": s_top, "flagged": k_top, "with_value": n_top}, "tox_flag_all": {"share": s_all, "flagged": k_all, "with_value": n_all},
            "nn_identity_top": _dist(top["nn_identity"]), "nn_identity_all": _dist(d["nn_identity"]),
            "bin_share_top": bin_shares(top["nn_identity"]), "bin_share_all": bin_shares(d["nn_identity"]),
            "distinct_sources_top": int(top["source"].nunique()) if has_src else None, "distinct_sources_all": int(d["source"].nunique()) if has_src else None,
            "distinct_nn_train_peptides_top": int(top["nn_seq"].nunique()), "distinct_nn_train_peptides_all": int(d["nn_seq"].nunique()),
            "Sa_mean_all": float(d["Sa"].mean()) if "Sa" in d else None, "Sb_mean_all": float(d["Sb"].mean()) if "Sb" in d else None,
            "top_sequences": top["sequence"].tolist()}
