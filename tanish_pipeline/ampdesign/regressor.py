"""Module 1, Sa: the pMIC regressor (one model per target; here the extracellular natural dataset).

Evaluation follows the project record: 5-fold KFold(shuffle, seed 42) on train, out-of-fold predictions
pooled and scored once (this is the "train" number in the sheets), then one refit on all train and one
prediction of the test set. A result "qualifies" only if |train - test| R2 <= 0.02 (Saloni's rule).

Features: plug in your own extraction (Pfeature, Ankh, ESM3...) with CallableFeaturizer. Built in:
CompositionFeaturizer (AAC + DPC + length, for tests and quick baselines) and EmbeddingFeaturizer
(ESM2 / ProtBERT mean-pooled; needs torch + transformers + model download).
"""
from __future__ import annotations

import itertools
from typing import Callable, Sequence

import joblib
import numpy as np
from scipy.stats import pearsonr
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from . import AA
from .data import kfold

GAP_LIMIT = 0.02  # Saloni's rule, with a 1e-9 tolerance as in the score sheets


class CompositionFeaturizer:
    """AAC (20) + DPC (400) + length: simple, fast, deterministic."""

    _dipeps = ["".join(p) for p in itertools.product(AA, repeat=2)]

    def __call__(self, seqs: Sequence[str]) -> np.ndarray:
        rows = []
        for s in seqs:
            L = len(s)
            aac = [s.count(a) / L for a in AA]
            dp = {d: 0 for d in self._dipeps}
            for i in range(L - 1):
                dp[s[i:i + 2]] += 1
            dpc = [dp[d] / max(L - 1, 1) for d in self._dipeps]
            rows.append(aac + dpc + [L])
        return np.asarray(rows, dtype=float)


class CallableFeaturizer:
    """Wrap your own function: list[str] -> 2-D array (e.g. your Pfeature or Ankh extraction code)."""

    def __init__(self, fn: Callable[[Sequence[str]], np.ndarray]):
        self.fn = fn

    def __call__(self, seqs):
        return np.asarray(self.fn(list(seqs)), dtype=float)


class EmbeddingFeaturizer:
    """Mean-pooled hidden states from a HuggingFace encoder (ESM2, ProtBERT). Untested here: no model access."""

    def __init__(self, model_name: str = "facebook/esm2_t33_650M_UR50D", batch_size: int = 16, device: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).eval()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.batch_size = batch_size
        self.spaced = "prot_bert" in model_name.lower()  # ProtBERT wants space-separated residues

    def __call__(self, seqs):
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(seqs), self.batch_size):
                chunk = [" ".join(s) if self.spaced else s for s in seqs[i:i + self.batch_size]]
                enc = self.tok(chunk, return_tensors="pt", padding=True).to(self.device)
                h = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1)
                out.append(((h * mask).sum(1) / mask.sum(1)).cpu().numpy())
        return np.vstack(out)


ESTIMATORS = {
    # 100 trees, as in the project record (tool.ipynb: ExtraTreesRegressor(n_estimators=100, random_state=42)); with 300 the recorded
    # PAAC+SOC+Length row moves from 0.5164 / 0.5143 to 0.5209 / 0.5126.
    "ETR": lambda: ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "SVR": lambda: SVR(),
}


def metrics(y, p) -> dict:
    return {
        "r2": float(r2_score(y, p)),
        "pcc": float(pearsonr(y, p)[0]),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "mae": float(mean_absolute_error(y, p)),
    }


class PMICRegressor:
    def __init__(self, featurizer: Callable, estimator: str = "ETR"):
        self.featurizer = featurizer
        self.estimator_name = estimator
        self.pipe = make_pipeline(StandardScaler(), ESTIMATORS[estimator]())

    def evaluate_and_fit(self, train_seqs, train_y, test_seqs, test_y) -> dict:
        """Pooled 5-fold CV on train, then refit on all train and score test once. Returns a report."""
        Xtr, Xte = self.featurizer(train_seqs), self.featurizer(test_seqs)
        ytr, yte = np.asarray(train_y, float), np.asarray(test_y, float)
        oof = cross_val_predict(clone(self.pipe), Xtr, ytr, cv=kfold())
        cv = metrics(ytr, oof)
        self.pipe.fit(Xtr, ytr)
        te = metrics(yte, self.pipe.predict(Xte))
        gap = abs(cv["r2"] - te["r2"])
        return {"cv": cv, "test": te, "gap": gap, "qualifies": gap <= GAP_LIMIT + 1e-9,
                "estimator": self.estimator_name, "split": "random 80/20"}

    def predict(self, seqs) -> np.ndarray:
        """Predicted pMIC (higher = more potent)."""
        return self.pipe.predict(self.featurizer(list(seqs)))

    def save(self, path: str, meta: dict | None = None):
        """meta: free-form facts to keep with the model, e.g. {"featurizer": "esm2:facebook/..."} (checked by run_loop.py)."""
        joblib.dump({"pipe": self.pipe, "est": self.estimator_name, "meta": dict(meta or {})}, path)  # featurizer is rebuilt by the caller

    @staticmethod
    def load_meta(path: str) -> dict:
        return joblib.load(path).get("meta", {})

    @classmethod
    def load(cls, path: str, featurizer: Callable) -> "PMICRegressor":
        d = joblib.load(path)
        obj = cls(featurizer, d["est"])
        obj.pipe = d["pipe"]
        return obj
