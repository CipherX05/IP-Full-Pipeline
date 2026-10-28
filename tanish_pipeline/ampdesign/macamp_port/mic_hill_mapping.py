# Ported from MAC-AMP (https://github.com/CLMFAP/MAC-AMP_v1, MIT licence, see LICENSE_MAC-AMP.txt in this folder).
# Source: Generation_Module/utils/mic_hill_mapping.py: hill_score_m0_1_a1_from_mic, hill_score_from_mic,
#         hill_score_m0_1_a1_from_logmic, mic_from_score_m0_1_a1.
# Changes: Chinese comments/docstrings translated to English; the `if __name__ == "__main__"` test block is not copied (it calls
#          hill_score_m0_1_a1_from_logmic without its required default_sign argument and its expected values do not match its own inputs).
#          Behaviour is unchanged. NOTE: the MIC here is upstream's, in ug/mL, LOWER = better. This file never converts from pMIC;
#          that happens once, in boundary.py.
import numpy as np
import pandas as pd

# ------------------------------
# Base mapping: M0 = 1, alpha = 1
# s = 1 / (1 + (MIC / M0)**alpha) = 1 / (1 + MIC)
# ------------------------------

def hill_score_m0_1_a1_from_mic(mic):
    """
    Input: mic (scalar/list/ndarray/Series); MIC must be > 0.
    Output: ndarray of the same length, range (0, 1].
    """
    mic_arr = np.asarray(mic, dtype=float)
    s = 1.0 / (1.0 + mic_arr)
    # Non-positive or NaN MIC gets score 0.0 (the upstream comment said NaN, but the code returns 0.0 and that is kept)
    s = np.where(mic_arr > 0, s, 0.0)
    return s

def hill_score_from_mic(mic: float) -> float:
    """
    Compute the hill score of a given MIC value with the formula
    g(x) = 0.75 - 0.25 * tanh(1.46e-6 * (x - 128)^3).

    Parameters
    ----
    mic : float
        MIC value (x in the formula)

    Returns
    ----
    float
        the value of g(x)
    """
    return 0.75 - 0.25 * np.tanh(1.46e-6 * (mic - 128) ** 3)

def hill_score_m0_1_a1_from_logmic(log_mic, default_sign):
    """
    Input: log_mic (log10(MIC)), scalar/list/ndarray/Series.
    Output: array of scores.
    default_sign is accepted for compatibility and is not used (its branch is commented out upstream).
    """
    log_arr = np.asarray(log_mic, dtype=float)
    mic = np.power(10.0, log_arr)
    return hill_score_m0_1_a1_from_mic(mic)
    # if default_sign==-1:
    #     return hill_score_m0_1_a1_from_mic(mic)
    # else:
    #     return hill_score_from_mic(mic)

def mic_from_score_m0_1_a1(score):
    """
    Inverse: given a score s, return the MIC (s in (0, 1]).
      s = 1 / (1 + MIC)  =>  MIC = 1/s - 1
    """
    s = np.asarray(score, dtype=float)
    return (1.0 / s) - 1.0
