"""scripts/summarize_apex.py against hand calculations: metrics, length bins, flagged rows left out, top 20 by G with ties, arm statistics, the delta to the seed, and the CLI."""
import importlib.util, json, math, os, subprocess, sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
spec = importlib.util.spec_from_file_location("summarize_apex", os.path.join(ROOT, "scripts", "summarize_apex.py"))
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)


def test_metrics_hand_calculation_and_no_recalibration():
    m = sa.metrics([0, 1, 2, 3], [0, 1, 2, 5])
    assert m["n"] == 4 and m["rmse"] == pytest.approx(1.0) and m["mean_error"] == pytest.approx(0.5)
    assert m["r2"] == pytest.approx(1 - 4 / 5) and m["spearman"] == pytest.approx(1.0) and m["pearson"] == pytest.approx(np.corrcoef([0, 1, 2, 3], [0, 1, 2, 5])[0, 1])
    shifted = sa.metrics([0, 1, 2, 3], [10, 11, 12, 13])                                  # perfectly correlated but 10 too high: R2 is far below 0, the correlations are 1
    assert shifted["spearman"] == pytest.approx(1.0) and shifted["pearson"] == pytest.approx(1.0) and shifted["r2"] == pytest.approx(1 - 400 / 5) and shifted["mean_error"] == pytest.approx(10.0)
    assert math.isnan(sa.metrics([1, 2], [1, 2])["spearman"]) and math.isnan(sa.metrics([1, 1, 1], [1, 2, 3])["r2"])


def test_bootstrap_interval_is_reproducible_and_collapses_for_a_perfect_ranking():
    y = np.arange(30.0)
    a = sa.boot_spearman(y, {"p": y * 2 + 1}, n_boot=200)
    assert a == sa.boot_spearman(y, {"p": y * 2 + 1}, n_boot=200) and a["p"] == [pytest.approx(1.0), pytest.approx(1.0)]


def _test_df():
    rows = []                                                                              # (sequence, pMIC, apex_primary, apex_ecoli, flag, regressor)
    for L, y, ap, ae, flag, rg in [(7, 0.0, np.nan, np.nan, "too_short", 0.1), (8, 1.0, 1.0, 1.5, "ok", 1.1), (15, 2.0, 2.5, 2.0, "ok", 2.1), (16, 3.0, 3.0, 3.5, "ok", 2.9),
                                   (30, 4.0, 4.5, 4.0, "ok", 4.1), (31, 5.0, 5.0, 5.5, "ok", 5.2), (50, 6.0, 6.5, 6.0, "ok", 5.9), (51, 7.0, np.nan, np.nan, "too_long", 7.0)]:
        rows.append({"Sequence": "A" * L, "pMIC": y, "apex_primary": ap, "apex_ecoli": ae, "apex_flag": flag, "pmic_pred": rg})
    return pd.DataFrame(rows)


def test_validation_counts_flagged_leaves_them_out_and_bins_by_length_inclusively():
    v = sa.validation(_test_df())
    assert (v["n_total"], v["n_scored"], v["n_flagged"]) == (8, 6, 2) and v["flag_counts"] == {"ok": 6, "too_short": 1, "too_long": 1}
    s = v["sets"]
    assert [s[k]["apex_primary"]["n"] for k in ("all scored", "length 8-15", "length 16-30", "length 31-50")] == [6, 2, 2, 2]       # 8 and 15 | 16 and 30 | 31 and 50 (inclusive)
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]); p = np.array([1.0, 2.5, 3.0, 4.5, 5.0, 6.5])
    assert s["all scored"]["apex_primary"]["rmse"] == pytest.approx(math.sqrt(((p - y) ** 2).mean())) and s["all scored"]["apex_primary"]["mean_error"] == pytest.approx(0.25)
    assert s["all scored"]["apex_primary"]["r2"] == pytest.approx(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    r = np.array([1.1, 2.1, 2.9, 4.1, 5.2, 5.9])                                                  # the regressor on the SAME six peptides, not on all eight
    assert s["all scored"]["regressor"]["rmse"] == pytest.approx(math.sqrt(((r - y) ** 2).mean()))
    assert s["length 8-15"]["apex_ecoli"]["mean_error"] == pytest.approx(((1.5 - 1.0) + (2.0 - 2.0)) / 2)
    assert v["regressor_all_test"]["n"] == 8 and "spearman_ci95" in s["all scored"]["apex_primary"] and "spearman_ci95" not in s["length 8-15"]["apex_primary"]


def test_top_by_g_orders_by_G_then_sequence_and_accepts_G_pre():
    df = pd.DataFrame({"sequence": ["c", "a", "b", "d"], "G_pre": [0.5, 0.9, 0.9, 0.1]})
    assert sa.top_by_g(df, 3) == ["a", "b", "c"] and sa.top_by_g(df.rename(columns={"G_pre": "G"}), 1) == ["a"]


def _arm():
    return pd.DataFrame({"sequence": ["s1", "s2", "s3", "s4", "s5"], "seed": ["p", "p", "q", "q", "r"], "pmic_pred": [1.0, 2.0, 3.0, 4.0, 5.0],
                         "apex_flag": ["ok", "ok", "too_short", "ok", "ok"], "apex_primary": [1.0, 2.0, np.nan, 4.0, 6.0], "apex_ecoli": [1.5, 2.5, np.nan, 4.5, 6.5]})


def test_arm_statistics_use_only_scored_candidates_and_count_flagged():
    a = sa.arm_stats(_arm(), ["s2", "s3", "s5"])
    assert a["n"] == 5 and a["n_flagged"] == 1 and a["flagged_share"] == pytest.approx(0.2)
    assert a["primary_all"] == {"n": 4, "mean": pytest.approx(3.25), "median": pytest.approx(3.0)}
    assert a["primary_top"] == {"n": 2, "mean": pytest.approx(4.0), "median": pytest.approx(4.0)} and a["top_n"] == 3 and a["top_n_flagged"] == 1
    assert a["ecoli_all"]["mean"] == pytest.approx(3.75) and a["spearman_pmic_pred_vs_primary"] == pytest.approx(1.0)
    with pytest.raises(AssertionError):
        sa.arm_stats(_arm(), ["s2", "nope"])


def test_delta_to_the_seed_is_candidate_minus_seed_and_missing_when_either_is_unscored():
    seeds = pd.DataFrame({"sequence": ["p", "q", "r"], "apex_flag": ["ok", "ok", "too_short"], "apex_primary": [2.0, 5.0, np.nan], "apex_ecoli": [2.0, 5.0, np.nan]})
    d = sa.delta_stats(_arm(), seeds, ["s1", "s4", "s5"])
    # s1: 1-2=-1, s2: 2-2=0, s3: candidate unscored, s4: 4-5=-1, s5: seed unscored
    assert d["all"] == {"n": 3, "median": pytest.approx(-1.0), "mean": pytest.approx(-2 / 3), "share_positive": pytest.approx(0.0), "n_no_delta": 2}
    assert d["top"]["n"] == 2 and d["top"]["median"] == pytest.approx(-1.0) and d["top"]["n_no_delta"] == 1
    assert d["n_seeds"] == 3 and d["n_seeds_flagged"] == 1 and d["seed_primary"]["median"] == pytest.approx(3.5)
    seeds.loc[0, "apex_primary"] = -5.0                                                              # seed p much lower: both p-candidates now have a positive delta
    d2 = sa.delta_stats(_arm(), seeds, ["s1"])
    assert d2["all"]["share_positive"] == pytest.approx(2 / 3) and d2["all"]["median"] == pytest.approx(6.0)


def test_cli_checks_the_top_20_against_the_saved_selection(tmp_path):
    arm = _arm().assign(G_pre=[0.9, 0.8, 0.7, 0.6, 0.5])
    arm.to_csv(tmp_path / "arm.csv", index=False)
    pd.DataFrame({"sequence": ["s1", "s2", "s3", "s4", "s5"], "seed": ["p", "p", "q", "q", "r"]}).to_csv(tmp_path / "lin.csv", index=False)
    pd.DataFrame({"sequence": ["p", "q", "r"], "apex_flag": ["ok"] * 3, "apex_primary": [1.0, 2.0, 3.0], "apex_ecoli": [1.0, 2.0, 3.0]}).to_csv(tmp_path / "seeds.csv", index=False)
    saved = {"arms": {"V2 (ESM2 edits, saved run)": {"top_sequences": ["s1", "s2", "s3", "s4", "s5"]}}}
    json.dump(saved, open(tmp_path / "cmp.json", "w", encoding="utf-8"))
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "summarize_apex.py"), "--arm", f"V2={tmp_path / 'arm.csv'}", "--lineage", f"V2={tmp_path / 'lin.csv'}", "--seeds-apex", str(tmp_path / "seeds.csv"),
           "--saved-top20", str(tmp_path / "cmp.json"), "--cand-dir", str(tmp_path / "o")]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    assert p.returncode == 0, p.stderr[-600:]
    res = json.load(open(tmp_path / "o" / "candidates.json", encoding="utf-8"))
    assert res["arms"]["V2"]["n_flagged"] == 1 and res["delta"]["V2"]["all"]["n"] == 4
    saved["arms"]["V2 (ESM2 edits, saved run)"]["top_sequences"] = ["s2", "s1", "s3", "s4", "s5"]                  # a different order: the selection does not match the saved one
    json.dump(saved, open(tmp_path / "cmp.json", "w", encoding="utf-8"))
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    assert p.returncode != 0 and "differs from the saved selection" in p.stderr
