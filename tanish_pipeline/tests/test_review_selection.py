import math
import numpy as np
import pytest
from ampdesign import review_simple as rv, selection as sel


def test_parse_scores_ignores_bad_values():
    obj = [{"id": 0, "EFF": 5, "SAFE": 4, "STRUCT": 3, "ORIG": 2}, {"id": 1, "EFF": 9, "SAFE": "x"}, {"id": 7, "EFF": 1}, "junk"]
    a = rv.parse_scores(obj, 2)
    assert list(a[0]) == [5, 4, 3, 2] and np.isnan(a[1]).all()
    assert np.isnan(rv.parse_scores("not a list", 2)).all()


def test_reviewer_prompt_states_the_pmic_direction():
    # a local Qwen once wrote "high predicted MIC" for a high pMIC: the prompt must say which way pMIC points
    for focus in ("efficacy", "safety"):
        s = rv.reviewer_system(focus)
        assert "HIGHER = MORE POTENT" in s and "tox_prob" in s and "nn_identity" in s and "JSON only" in s


def test_area_chair_numbers():
    r1 = np.array([[5, 5, 5, 5], [3, 3, 3, 3]], float)
    r2 = np.array([[5, 5, 5, 5], [1, 1, 1, 1]], float)
    out = rv.area_chair({"a": r1, "b": r2})
    assert abs(out["D"][0]) < 1e-12 and abs(out["gamma"][0] - 1.0) < 1e-12 and abs(out["meta"][0] - 1.0) < 1e-12
    # candidate 1: mean 2, spread 2/4=0.5 -> gamma = 1 - 0.3 = 0.7 -> meta = 0.7 * 2 / 5 = 0.28
    assert abs(out["D"][1] - 0.5) < 1e-12 and abs(out["gamma"][1] - 0.7) < 1e-12 and abs(out["meta"][1] - 0.28) < 1e-12


def test_area_chair_one_reviewer_missing_is_not_filled():
    r1 = np.array([[4, 4, 4, 4]], float); r2 = np.full((1, 4), np.nan)
    out = rv.area_chair({"a": r1, "b": r2})
    assert out["n_reviewers"][0] == 1 and abs(out["meta"][0] - 0.8) < 1e-12


def test_default_scorer_direction_and_missing():
    f = sel.make_default_scorer(-6, 3)
    base = {"pmic_pred": -1.0, "amp_prob": 0.5, "tox_prob": 0.2, "meta": 0.6}
    assert f({**base, "pmic_pred": 1.0}) > f(base) > f({**base, "pmic_pred": -4.0})   # higher pMIC = better
    assert f({**base, "tox_prob": 0.9}) < f(base)
    assert math.isfinite(f({"pmic_pred": 0.0, "amp_prob": float("nan"), "tox_prob": float("nan"), "meta": float("nan")}))
    assert math.isnan(f({}))


GOOD = """
def score(row):
    s = 0.0
    if not isnan(row['pmic_pred']):
        s = s + 0.1 * row['pmic_pred']
    if not isnan(row['tox_prob']):
        s = s - row['tox_prob']
    return s
"""
ROWS = [{"pmic_pred": -1.0, "tox_prob": 0.2}, {"pmic_pred": 1.5, "tox_prob": 0.7}, {"pmic_pred": float("nan"), "tox_prob": 0.1}]


def test_validator_accepts_good():
    fn = sel.validate_scorer(GOOD, ROWS); assert fn(ROWS[0]) == pytest.approx(-0.1 - 0.2)


@pytest.mark.parametrize("code,msg", [
    ("import os\ndef score(row):\n    return 1.0", "only function definitions"),
    ("def score(row):\n    import os\n    return 1.0", "Import is not allowed"),
    ("def score(row):\n    return __import__('os').getcwd()", "dunder|whitelisted"),
    ("def score(row):\n    return row.keys()", "attribute|whitelisted"),
    ("def score(row):\n    return open('x')", "whitelisted"),
    ("def score(row):\n    while True:\n        pass", "While"),
    ("def score(row):\n    return float('nan')", "finite"),
    ("def score(row):\n    return -row['pmic_pred'] if not isnan(row['pmic_pred']) else 0.0", "higher predicted pMIC"),
    ("def score(row):\n    return row['tox_prob']", "toxicity"),
    ("x = 1\ndef score(row):\n    return 0.0", "only function definitions"),
])
def test_validator_rejects(code, msg):
    with pytest.raises(sel.ValidationError, match=msg):
        sel.validate_scorer(code, ROWS)


def test_validator_known_good_bad():
    good = [{"pmic_pred": 2.0, "tox_prob": 0.1}] * 3; bad = [{"pmic_pred": -4.0, "tox_prob": 0.8}] * 3
    sel.validate_scorer(GOOD, ROWS, good, bad)
    with pytest.raises(sel.ValidationError, match="known good"):
        sel.validate_scorer(GOOD, ROWS, bad, good)


def test_propose_scorer_retries_with_feedback():
    class LLM:
        def __init__(self): self.n = 0; self.users = []
        def chat(self, system, user):
            self.n += 1; self.users.append(user)
            return "```python\nimport os\ndef score(row):\n    return 0.0\n```" if self.n == 1 else GOOD
    llm = LLM(); fn, code, hist = sel.propose_scorer(llm, ROWS, (-6, 3))
    assert fn is not None and [h[1] for h in hist] == ["rejected", "accepted"] and "rejected" in llm.users[1]


def test_propose_scorer_gives_up():
    class Bad:
        def chat(self, s, u): return "def score(row):\n    return float('nan')"
    fn, code, hist = sel.propose_scorer(Bad(), ROWS, (-6, 3), max_tries=2)
    assert fn is None and len(hist) == 2
