"""OURS. Lineage of V2 candidates: who is whose parent, and which TRAIN peptide ("root") a candidate descends from.

V2 writes `loop<L>_candidates.csv` (sequence, seed, positions, ...) in the arm's out dir before each round. The seed of a loop-2+ candidate can itself be a
winner of the previous loop, so the root is found by following the seed chain back to a TRAIN peptide. The cap `macamp.max_per_root` (macamp_round.py)
and the report (scripts/summarize_three_loops.py) both use these functions, so they cannot disagree about what a root is."""
from __future__ import annotations

import os

import pandas as pd


def edits(a: str, b: str) -> str:
    """Substitutions that turn a into b (same length), residues numbered from 1: 'V14K;L9S'. '' if identical, 'length differs' otherwise."""
    if a == b:
        return ""
    if len(a) != len(b):
        return "length differs"
    return ";".join(f"{x}{i + 1}{y}" for i, (x, y) in enumerate(zip(a, b)) if x != y)


def parents_of(arm_dir: str, n_loops: int) -> dict:
    """{candidate: immediate seed} over loops 1..n_loops of a V2 arm (empty for a de novo arm: it writes no loop<L>_candidates.csv)."""
    out = {}
    for L in range(1, int(n_loops) + 1):
        f = os.path.join(arm_dir, f"loop{L}_candidates.csv")
        if os.path.exists(f):
            d = pd.read_csv(f)
            out.update(dict(zip(d["sequence"], d["seed"])))
    return out


def root_of(seq: str, parents: dict, train: set) -> str:
    """The TRAIN peptide a V2 candidate descends from (itself if it is a TRAIN peptide or has no recorded parent). Cannot loop forever."""
    seen = set()
    while seq not in train and seq in parents and seq not in seen:
        seen.add(seq)
        seq = parents[seq]
    return seq
