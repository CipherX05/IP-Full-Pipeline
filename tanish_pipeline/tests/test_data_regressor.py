import pandas as pd, pytest
from ampdesign.data import load_table, load_split, random_split
from ampdesign.regressor import PMICRegressor, CompositionFeaturizer
from ampdesign.similarity import identity, nearest


def test_load_table_rejects_noncanonical(tmp_path):
    p = tmp_path / "a.csv"; pd.DataFrame({"sequence": ["ACDK", "ACXK"], "pMIC": [1, 2]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="non-canonical"):
        load_table(str(p))


def test_load_split_rejects_overlap(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    pd.DataFrame({"sequence": ["ACDK", "KKLL"], "pMIC": [1, 2]}).to_csv(a, index=False)
    pd.DataFrame({"sequence": ["KKLL"], "pMIC": [2]}).to_csv(b, index=False)
    with pytest.raises(ValueError, match="both train and test"):
        load_split(str(a), str(b))


def test_random_split_sizes(toy):
    tr, te = random_split(toy)
    assert (len(tr), len(te)) == (240, 60) and not set(tr.sequence) & set(te.sequence)


def test_regressor_report_and_predict(toy):
    tr, te = random_split(toy)
    reg = PMICRegressor(CompositionFeaturizer(), "ETR")
    rep = reg.evaluate_and_fit(tr.sequence, tr.pMIC, te.sequence, te.pMIC)
    assert rep["cv"]["r2"] > 0.5 and rep["test"]["r2"] > 0.5            # the toy rule is learnable
    assert abs(rep["gap"] - abs(rep["cv"]["r2"] - rep["test"]["r2"])) < 1e-12
    assert rep["qualifies"] == (rep["gap"] <= 0.02 + 1e-9)
    p = reg.predict(["KKKKRRRRLL", "DDDDEEEEGG"])
    assert p[0] > p[1]                                                   # higher = more potent direction learnt


def test_regressor_save_load(toy, tmp_path):
    tr, te = random_split(toy)
    reg = PMICRegressor(CompositionFeaturizer(), "SVR"); reg.evaluate_and_fit(tr.sequence, tr.pMIC, te.sequence, te.pMIC)
    reg.save(str(tmp_path / "m.joblib"))
    reg2 = PMICRegressor.load(str(tmp_path / "m.joblib"), CompositionFeaturizer())
    assert list(reg.predict(te.sequence[:5])) == list(reg2.predict(te.sequence[:5]))


def test_similarity():
    assert identity("ACDK", "ACDK") == 1.0
    assert identity("AAAA", "CCCC") == 0.0
    assert abs(identity("AAAA", "AAAC") - 0.75) < 1e-9
    s, n = nearest("AAAC", ["CCCC", "AAAA"]); assert n == "AAAA" and abs(s - 0.75) < 1e-9
