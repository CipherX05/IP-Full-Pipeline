"""Nearest-training-peptide similarity: how new is a generated peptide?

Our own definition (global alignment, match +1, mismatch 0, gap -1; score / longer length).
It is NOT the exact normalised Needleman-Wunsch used in the MAC-AMP paper, so do not compare numbers.
"""
from __future__ import annotations

from Bio import Align

_aligner = Align.PairwiseAligner()
_aligner.mode = "global"
_aligner.match_score = 1.0
_aligner.mismatch_score = 0.0
_aligner.open_gap_score = -1.0
_aligner.extend_gap_score = -1.0


def identity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    return max(0.0, _aligner.score(a, b)) / max(len(a), len(b))


def nearest(seq: str, reference: list[str]) -> tuple[float, str]:
    best, best_seq = -1.0, ""
    for r in reference:
        s = identity(seq, r)
        if s > best:
            best, best_seq = s, r
            if best == 1.0:
                break
    return best, best_seq
