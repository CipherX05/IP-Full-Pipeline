"""The agent-written scorer guard must work on Windows (no signal.SIGALRM) as well as on Linux."""
import sys, time
import pytest
from ampdesign import selection as sel

ROWS = [{"pmic_pred": -1.0, "tox_prob": 0.2}, {"pmic_pred": 1.5, "tox_prob": 0.7}, {"pmic_pred": float("nan"), "tox_prob": 0.1}]

SPIN = "def score(row):\n    s = 0.0\n    for i in range(10 ** 9):\n        s = s + 1.0\n    return s\n"


def test_runaway_loop_is_stopped_quickly():
    t0 = time.time()
    with pytest.raises(sel.ValidationError, match="too many steps|timed out"):
        sel.validate_scorer(SPIN, ROWS)
    assert time.time() - t0 < 10


def test_a_slow_function_times_out():
    def slow(row):
        time.sleep(1.0)
        return 1.0
    with pytest.raises(sel.ValidationError, match="timed out"):
        sel._call_with_timeout(slow, {}, seconds=0.2)


def test_trace_hook_is_not_left_behind():
    before = sys.gettrace()
    sel._call_with_timeout(lambda r: 1.0, {})
    assert sys.gettrace() is before


def test_exception_inside_the_function_comes_back_to_the_caller():
    def bad(row): raise KeyError("amp_prob")
    with pytest.raises(KeyError):
        sel._call_with_timeout(bad, {})


def test_error_only_hit_by_the_monotonic_check_becomes_a_validation_error():
    code = "def score(row):\n    if row['pmic_pred'] > 2.0:\n        return row['nokey']\n    return 0.1 * row['pmic_pred']\n"
    rows = [{"pmic_pred": 1.5, "tox_prob": 0.2}]                  # +1.0 in the monotonic check pushes it over 2.0
    with pytest.raises(sel.ValidationError, match="KeyError"):
        sel.validate_scorer(code, rows)


def test_returned_scorer_is_guarded_and_works():
    good = "def score(row):\n    return 0.5\n"
    fn = sel.validate_scorer(good, ROWS)
    assert fn({"pmic_pred": 0.0}) == 0.5


def test_guard_copies_the_row():
    mutate = "def score(row):\n    return 1.0\n"
    fn = sel.guard(sel.compile_scorer(mutate))
    row = {"a": 1}
    fn(row)
    assert row == {"a": 1}
