"""OURS (not upstream code). The ONE place where our pMIC is converted to upstream's MIC. Nothing in the ported files converts anything.

Our label:     pMIC = -log10(MIC in uM)                         HIGHER = MORE POTENT   (stated by Tanish, 25 Oct 2026)
Upstream's:    MIC in ug/mL, or log10 of it                     LOWER  = better

    MIC[uM]    = 10 ** (-pMIC)
    MIC[ug/mL] = MIC[uM] * MW / 1000        (MW in g/mol = Da, from ProtParam: 1 uM of a 2000 Da peptide is 2 ug/mL)
    log10 MIC[ug/mL] = -pMIC + log10(MW / 1000)

The molecular weight is per peptide, so the same pMIC gives a different MIC in ug/mL for different peptides.

The upstream reviewer prompt says mic_value is "unit: ug/mL, smaller values indicate better", and the Hill score 1 / (1 + MIC) was designed on
that scale. We therefore FEED THE CONVERTED MIC (ug/mL) and leave the prompt text unchanged.

Upstream's predict_mic / predict_mic_score called an external `predict` module that is not in the repo. Our regressor replaces it:
register it once with set_regressor(...), then evaluation_service.predict_mic(sequences, mic_regression_root, default_sign) works with
upstream's signature (mic_regression_root may be the regressor itself, or ignored when one is registered).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from Bio.SeqUtils.ProtParam import ProteinAnalysis

_REGRESSOR = None


def molecular_weight(seq: str) -> float:
    """Average molecular weight in g/mol (Da) as ProtParam computes it."""
    return float(ProteinAnalysis(seq).molecular_weight())


def mic_um_from_pmic(pmic: float) -> float:
    """pMIC = -log10(MIC in uM)  ->  MIC in uM."""
    return 10.0 ** (-float(pmic))


def mic_ug_per_ml_from_pmic(pmic: float, seq: str) -> float:
    return mic_um_from_pmic(pmic) * molecular_weight(seq) / 1000.0


def log10_mic_ug_per_ml_from_pmic(pmic: float, seq: str) -> float:
    """What upstream's predict_mic returned (before its own 10 ** m): log10 of MIC in ug/mL, LOWER = more potent."""
    return -float(pmic) + math.log10(molecular_weight(seq) / 1000.0)


def pmic_from_mic_ug_per_ml(mic: float, seq: str) -> float:
    """Inverse (used by tests and when a MIC in ug/mL has to be shown against pMIC)."""
    return -math.log10(float(mic) * 1000.0 / molecular_weight(seq))


def set_regressor(reg) -> None:
    """Register the pMIC regressor (anything with .predict(list[str]) -> pMIC array, e.g. PMICRegressor)."""
    global _REGRESSOR
    _REGRESSOR = reg


def get_regressor():
    return _REGRESSOR


def predict_log10_mic_ug_per_ml(sequences: Sequence[str], regressor=None) -> list[float]:
    """Replacement for upstream's external `predict.predict_mic(sequences, "EC", root, default_sign)`: log10 MIC in ug/mL."""
    reg = regressor if regressor is not None and hasattr(regressor, "predict") else _REGRESSOR
    if reg is None:
        raise RuntimeError("no pMIC regressor registered: call boundary.set_regressor(regressor) first")
    seqs = list(sequences)
    pmic = np.asarray(reg.predict(seqs), dtype=float)
    return [log10_mic_ug_per_ml_from_pmic(p, s) for p, s in zip(pmic, seqs)]
