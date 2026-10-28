"""Hill score Sa, the Stage-0 ranking score, the Foldseek similarity score and the pMIC boundary: hand-computed expectations."""
import math
import numpy as np
import pytest
from ampdesign.macamp_port import boundary, evaluation_service as es
from ampdesign.macamp_port.mic_hill_mapping import (hill_score_from_mic, hill_score_m0_1_a1_from_logmic, hill_score_m0_1_a1_from_mic,
                                                    mic_from_score_m0_1_a1)

sig = lambda x: 1 / (1 + math.exp(-x))


# ---------------------------------------------------------------- Hill score  s = 1 / (1 + MIC)
def test_hill_from_mic_by_hand():
    s = hill_score_m0_1_a1_from_mic([1.0, 0.1, 99.0, 3.0])
    assert s == pytest.approx([0.5, 1 / 1.1, 0.01, 0.25])
    assert hill_score_m0_1_a1_from_mic(0.0) == 0.0 and hill_score_m0_1_a1_from_mic(-5.0) == 0.0     # non-positive MIC -> 0.0 (as upstream)
    assert hill_score_m0_1_a1_from_mic([np.nan])[0] == 0.0                                          # NaN -> 0.0 too (nan > 0 is False)


def test_hill_from_log10_mic_ignores_default_sign():
    for sign in (-1, 1):
        s = hill_score_m0_1_a1_from_logmic([0.0, -1.0, math.log10(3)], sign)
        assert s == pytest.approx([0.5, 1 / 1.1, 0.25])
    assert mic_from_score_m0_1_a1(0.25) == pytest.approx(3.0)


def test_hill_is_monotone_lower_mic_higher_score():
    mics = np.array([0.01, 0.1, 1, 10, 100, 1000])
    s = hill_score_m0_1_a1_from_mic(mics)
    assert np.all(np.diff(s) < 0) and s.max() < 1 and s.min() > 0


def test_other_hill_form_at_its_midpoint():
    assert hill_score_from_mic(128) == pytest.approx(0.75)                                         # tanh(0) = 0


# ---------------------------------------------------------------- Stage-0 compute_rewards
#   G = sqrt(Sa) * sqrt(Sb) ;  g = sigmoid(6 * ((Sc + 1) / 2 - 0.52)) ;  r = clip01(G * g)
def test_stage0_by_hand():
    G = 0.9 * 0.8                                               # Sa = 0.81, Sb = 0.64
    assert es.compute_rewards(0.81, 0.64, 0.0) == pytest.approx(G * sig(6 * (0.50 - 0.52)))      # sigmoid(-0.12) = 0.470036  -> 0.338426
    assert es.compute_rewards(0.81, 0.64, 1.0) == pytest.approx(G * sig(6 * (1.00 - 0.52)))      # sigmoid( 2.88) = 0.946849  -> 0.681731
    assert es.compute_rewards(0.81, 0.64, -1.0) == pytest.approx(G * sig(6 * (0.00 - 0.52)))     # sigmoid(-3.12) = 0.042290  -> 0.030449
    assert es.compute_rewards(0.81, 0.64, 0.0) == pytest.approx(0.338426, abs=1e-6)
    assert es.compute_rewards(0.81, 0.64, 1.0) == pytest.approx(0.681731, abs=1e-6)
    assert es.compute_rewards(0.81, 0.64, -1.0) == pytest.approx(0.030449, abs=1e-6)


def test_stage0_gate_is_one_half_at_sc_0_04():
    # Sc01 = 0.52 <=> Sc = 0.04, where sigmoid(0) = 0.5
    assert es.compute_rewards(1.0, 1.0, 0.04) == pytest.approx(0.5)


def test_stage0_floor_and_ceiling():
    assert es.compute_rewards(0.0, 1.0, 0.0) == pytest.approx(math.sqrt(1e-6) * 1.0 * sig(-0.12))      # Sa = 0 is floored at eps = 1e-6
    assert es.compute_rewards(-1.0, 1.0, 0.0) == es.compute_rewards(0.0, 1.0, 0.0)                    # a failed tool (-1.0) is the same as 0
    assert es.compute_rewards(1.0, 1.0, 1.0) == pytest.approx(sig(6 * 0.48)) and es.compute_rewards(1.0, 1.0, 1.0) < 1.0
    assert 0.0 <= es.compute_rewards(5.0, 5.0, 5.0) <= 1.0                                           # clip01 on the outside


def test_stage0_range_of_sc_is_minus_one_to_one():
    """The Area Chair's Sc is clip(mean of the four dimension Metacores, -1, 1) (area_chair_calculate_helper._clip_unit), so
    (Sc + 1) / 2 is in [0, 1] and the gate g runs from sigmoid(-3.12) = 0.042 to sigmoid(2.88) = 0.947."""
    g = lambda sc: es.compute_rewards(1.0, 1.0, sc)
    assert g(-1.0) == pytest.approx(0.042290, abs=1e-6) and g(1.0) == pytest.approx(0.946849, abs=1e-6)
    assert g(-1.0) < g(0.0) < g(1.0)


def test_stage0_is_monotone_in_each_signal():
    base = es.compute_rewards(0.3, 0.5, 0.0)
    assert es.compute_rewards(0.4, 0.5, 0.0) > base and es.compute_rewards(0.3, 0.6, 0.0) > base and es.compute_rewards(0.3, 0.5, 0.2) > base


# ---------------------------------------------------------------- Foldseek similarity score
def test_foldseek_similarity_by_hand():
    # e = 1e-6 -> e_bonus 1 ; tm = 0.5 -> tanh(.5)/tanh(2) = 0.479361 ; identity 0.4 ; coverage not given -> 1
    # 0.35 * 0.479361 + 0.45 * 0.4 + 0.10 * 1 + 0.10 * 1 = 0.547776 -> 0.548
    assert es.foldseek_similarity_score(1e-6, 0.5, 0.4) == 0.548
    # e = 100 -> e_bonus 0 ; tm = 2 -> 1 ; identity 1 ; coverage min(0.5, 0.8) = 0.5 : 0.35 + 0.45 + 0.05 + 0 = 0.85
    assert es.foldseek_similarity_score(100, 2, 1, 0.5, 0.8) == 0.85
    assert es.foldseek_similarity_score(None, 2, 1) == 1.0       # e-value missing -> bonus 1 ; 0.35 + 0.45 + 0.1 + 0.1


# ---------------------------------------------------------------- boundary: pMIC (-log10 uM) -> MIC (ug/mL)
def test_pmic_to_mic_by_hand(monkeypatch):
    monkeypatch.setattr(boundary, "molecular_weight", lambda seq: 2000.0)
    assert boundary.mic_um_from_pmic(0.0) == 1.0 and boundary.mic_um_from_pmic(-1.0) == pytest.approx(10.0)
    assert boundary.mic_ug_per_ml_from_pmic(0.0, "X") == pytest.approx(2.0)          # 1 uM of a 2000 Da peptide = 2 ug/mL
    assert boundary.mic_ug_per_ml_from_pmic(-1.0, "X") == pytest.approx(20.0)        # 10 uM = 20 ug/mL
    assert boundary.mic_ug_per_ml_from_pmic(1.0, "X") == pytest.approx(0.2)          # HIGHER pMIC = MORE potent = LOWER MIC
    assert boundary.log10_mic_ug_per_ml_from_pmic(-1.0, "X") == pytest.approx(math.log10(20.0))
    assert boundary.pmic_from_mic_ug_per_ml(20.0, "X") == pytest.approx(-1.0)


def test_molecular_weight_comes_from_protparam():
    # glycine-glycine: 2 x 75.0666 (free glycine) - 18.0153 (one water) = 132.1179
    assert boundary.molecular_weight("GG") == pytest.approx(132.1179, abs=1e-3)
    assert boundary.mic_ug_per_ml_from_pmic(0.0, "GG") == pytest.approx(0.1321179, abs=1e-6)


class FakeReg:
    def __init__(self, vals): self.vals = vals
    def predict(self, seqs): return np.array(self.vals[:len(seqs)])


def test_predict_mic_and_score_use_the_boundary_conversion(monkeypatch):
    monkeypatch.setattr(boundary, "molecular_weight", lambda seq: 2000.0)
    reg = FakeReg([0.0, -1.0])
    # MIC in ug/mL: [2, 20] ; Hill score 1 / (1 + MIC): [1/3, 1/21]
    assert es.predict_mic(["A", "B"], reg, -1) == pytest.approx([2.0, 20.0])
    assert es.predict_mic_score(["A", "B"], reg, -1) == pytest.approx([1 / 3, 1 / 21])
    boundary.set_regressor(reg)
    try:
        assert es.predict_mic(["A", "B"], "ignored upstream root path", -1) == pytest.approx([2.0, 20.0])
    finally:
        boundary.set_regressor(None)


def test_predict_mic_without_a_regressor_returns_upstreams_zero_fallback():
    boundary.set_regressor(None)
    assert es.predict_mic(["A", "B"], None, -1) == [0.0, 0.0]


def test_more_potent_peptide_gets_a_higher_sa(monkeypatch):
    monkeypatch.setattr(boundary, "molecular_weight", lambda seq: 2000.0)
    sa = es.predict_mic_score(["potent", "weak"], FakeReg([1.0, -2.0]), -1)
    assert sa[0] > sa[1]
