"""ampdesign/analysis.py: the reliability-by-identity table and the per-arm summary, checked against hand calculations."""
import math

import numpy as np
import pandas as pd
import pytest

from ampdesign.analysis import BIN_LABELS, arm_summary, assign_bin, bin_shares, identity_bins_table


def test_bins_are_left_closed_and_right_open_with_the_edges_0_4_0_6_0_8():
    assert [assign_bin(i) for i in (0.0, 0.3999, 0.4, 0.5999, 0.6, 0.7999, 0.8, 1.0)] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert BIN_LABELS == ("<0.4", "0.4-0.6", "0.6-0.8", ">=0.8")


def test_identity_bins_table_matches_hand_calculated_r2_rmse_and_mean_error():
    ident = [0.1, 0.39, 0.4, 0.59, 0.6, 0.79, 0.8, 1.0]
    y = [0.0, 2.0, 1.0, 3.0, 0.0, 4.0, 1.0, 2.0]
    p = [0.0, 2.0, 2.0, 2.0, 1.0, 3.0, 0.0, 4.0]
    rows = {r["bin"]: r for r in identity_bins_table(ident, y, p, min_n=2)}
    assert [r["n"] for r in rows.values()] == [2, 2, 2, 2, 8]
    assert rows["<0.4"]["r2"] == pytest.approx(1.0) and rows["<0.4"]["rmse"] == 0.0                           # perfect
    assert rows["0.4-0.6"]["r2"] == pytest.approx(0.0) and rows["0.4-0.6"]["rmse"] == pytest.approx(1.0)      # SSE 2, SST 2 (predicting the bin mean)
    assert rows["0.6-0.8"]["r2"] == pytest.approx(0.75) and rows["0.6-0.8"]["rmse"] == pytest.approx(1.0) and rows["0.6-0.8"]["mean_error"] == pytest.approx(0.0)      # SSE 2, SST 8
    assert rows[">=0.8"]["rmse"] == pytest.approx(math.sqrt((1 + 4) / 2)) and rows[">=0.8"]["mean_error"] == pytest.approx(0.5) and rows[">=0.8"]["mae"] == pytest.approx(1.5)
    yy, pp = np.array(y), np.array(p)
    assert rows["all"]["r2"] == pytest.approx(1 - ((pp - yy) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()) and rows["all"]["label_sd"] == pytest.approx(yy.std(ddof=1))
    assert math.isnan(rows["<0.4"]["pcc"])                                                                      # fewer than 3 points: no correlation


def test_pcc_and_the_small_bin_flag():
    rng = np.random.RandomState(0)
    ident = np.concatenate([np.full(25, 0.9), np.full(5, 0.1)])
    y = rng.normal(size=30)
    p = y + rng.normal(scale=0.5, size=30)
    rows = {r["bin"]: r for r in identity_bins_table(ident, y, p)}                                              # default min_n = 20
    assert rows[">=0.8"]["pcc"] == pytest.approx(np.corrcoef(y[:25], p[:25])[0, 1]) and rows[">=0.8"]["small"] is False
    assert rows["<0.4"]["small"] is True and rows["<0.4"]["n"] == 5 and rows["0.4-0.6"]["n"] == 0 and math.isnan(rows["0.4-0.6"]["rmse"])
    assert rows["all"]["n"] == 30 and rows["all"]["small"] is False


def test_a_bin_is_small_when_it_has_fewer_than_20_peptides_so_19_is_small_and_20_is_not():
    ident = np.concatenate([np.full(20, 0.9), np.full(19, 0.1)])
    y = np.arange(39, dtype=float)
    rows = {r["bin"]: r for r in identity_bins_table(ident, y, y + 0.1)}
    assert rows[">=0.8"]["n"] == 20 and rows[">=0.8"]["small"] is False
    assert rows["<0.4"]["n"] == 19 and rows["<0.4"]["small"] is True


def test_r2_is_nan_when_the_labels_in_a_bin_do_not_vary():
    rows = {r["bin"]: r for r in identity_bins_table([0.9, 0.9, 0.9], [1.0, 1.0, 1.0], [1.0, 2.0, 0.0], min_n=1)}
    assert math.isnan(rows[">=0.8"]["r2"]) and rows[">=0.8"]["rmse"] == pytest.approx(math.sqrt(2 / 3))


def _df():
    return pd.DataFrame({"sequence": list("abcdef"), "pmic_pred": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "G": [0.5, 0.9, 0.9, 0.1, 0.7, 0.2],
                         "Sa": [0.1] * 6, "Sb": [0.3] * 6, "tox_flag": [True, False, "True", "False", np.nan, True],
                         "nn_identity": [0.95, 0.5, 0.3, 0.7, 0.85, 0.2], "nn_seq": ["X", "Y", "Y", "Z", "X", "W"], "source": ["s1", "s1", "s2", "s2", "s3", None]})


def test_arm_summary_ranks_by_G_with_ties_by_sequence_and_summarises_the_top_n():
    s = arm_summary(_df(), top_n=3)
    assert s["top_sequences"] == ["b", "c", "e"]                                                                 # G 0.9, 0.9 (tie -> sequence order b, c), then 0.7
    assert s["pmic_pred_top"] == {"mean": pytest.approx((2 + 3 + 5) / 3), "median": 3.0} and s["pmic_pred_all"] == {"mean": 3.5, "median": 3.5}
    assert s["tox_flag_top"] == {"share": pytest.approx(0.5), "flagged": 1, "with_value": 2}                    # b False, c "True", e missing -> 1 of 2 with a value
    assert s["tox_flag_all"]["with_value"] == 5 and s["tox_flag_all"]["flagged"] == 3
    assert s["nn_identity_top"]["median"] == 0.5 and s["nn_identity_top"]["min"] == 0.3 and s["nn_identity_top"]["max"] == 0.85
    assert s["distinct_sources_top"] == 3 and s["distinct_sources_all"] == 3 and s["distinct_nn_train_peptides_top"] == 2 and s["distinct_nn_train_peptides_all"] == 4
    assert s["bin_share_top"] == {"<0.4": pytest.approx(1 / 3), "0.4-0.6": pytest.approx(1 / 3), "0.6-0.8": 0.0, ">=0.8": pytest.approx(1 / 3)}
    assert s["bin_share_all"] == {"<0.4": pytest.approx(2 / 6), "0.4-0.6": pytest.approx(1 / 6), "0.6-0.8": pytest.approx(1 / 6), ">=0.8": pytest.approx(2 / 6)}
    assert s["Sa_mean_all"] == pytest.approx(0.1) and s["n_candidates"] == 6 and s["top_n"] == 3


def test_a_de_novo_set_has_no_sources():
    d = _df().drop(columns=["source"])
    s = arm_summary(d, top_n=2)
    assert s["distinct_sources_top"] is None and s["distinct_sources_all"] is None and s["distinct_nn_train_peptides_top"] == 1
    assert arm_summary(_df().assign(source=None), top_n=2)["distinct_sources_top"] is None
    assert bin_shares([0.1, 0.5, 0.9, 0.95]) == {"<0.4": 0.25, "0.4-0.6": 0.25, "0.6-0.8": 0.0, ">=0.8": 0.5}


def test_G_pre_is_accepted_in_place_of_G():
    d = _df().rename(columns={"G": "G_pre"})
    assert arm_summary(d, top_n=1)["top_sequences"] == ["b"]
