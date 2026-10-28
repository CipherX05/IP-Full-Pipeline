"""Data loading and the split rule.

Project record: 1,975 extracellular natural peptides, 5-50 residues, split 1,580 train / 395 test,
5-fold KFold(shuffle=True, random_state=42) inside train. The test set is never used for
generation, fine-tuning or selection.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import KFold, train_test_split

from . import AA

_AA = set(AA)


def is_canonical(seq: str) -> bool:
    return bool(seq) and set(seq) <= _AA


def load_table(path: str, seq_col: str = "sequence", y_col: str = "pMIC") -> pd.DataFrame:
    """Read a CSV with a sequence column and a pMIC column. Raises on non-canonical residues."""
    df = pd.read_csv(path)
    missing = {seq_col, y_col} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}; found {list(df.columns)}")
    df = df[[seq_col, y_col]].rename(columns={seq_col: "sequence", y_col: "pMIC"})
    df["sequence"] = df["sequence"].astype(str).str.strip().str.upper()
    bad = df[~df["sequence"].map(is_canonical)]
    if len(bad):
        raise ValueError(f"{path}: {len(bad)} sequences have non-canonical residues, e.g. {bad['sequence'].iloc[0]!r}")
    return df.reset_index(drop=True)


def random_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Random split only (no cluster split, by decision)."""
    train, test = train_test_split(df, test_size=test_size, random_state=seed, shuffle=True)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def load_split(train_path: str, test_path: str, **kw):
    """Use this when the 1,580 / 395 files already exist (preferred: keeps the exact project split)."""
    train, test = load_table(train_path, **kw), load_table(test_path, **kw)
    overlap = set(train["sequence"]) & set(test["sequence"])
    if overlap:
        raise ValueError(f"{len(overlap)} sequences appear in both train and test, e.g. {next(iter(overlap))!r}")
    return train, test


def kfold(k: int = 5, seed: int = 42) -> KFold:
    return KFold(n_splits=k, shuffle=True, random_state=seed)
