import os, sys
import numpy as np, pandas as pd, pytest
import pfeature_features as pf


# Fakes that behave like Pfeature's functions: read a FASTA, write a CSV, leave a temp file in the CURRENT folder, leave
# sys.stdout redirected to a file, and (on Windows) raise PermissionError during clean-up AFTER the CSV is written.
def _seqs(fasta):
    return [l.strip() for l in open(fasta, encoding="utf-8") if l.strip() and not l.startswith(">")]


class Fake:
    def __init__(self, make_table, leak=True, perm_error=True):
        self.make_table, self.leak, self.perm_error, self.calls = make_table, leak, perm_error, []

    def __call__(self, fasta, out, *extra):
        seqs = _seqs(fasta); self.calls.append((list(seqs), extra))
        self.make_table(seqs, extra).to_csv(out, index=False)
        if self.leak:
            sys.stdout = open("tempfile_out", "w")          # never closed by the library
        if self.perm_error:
            raise PermissionError("cannot remove tempfile_out")


def paac_table(seqs, extra):
    return pd.DataFrame({"PAAC1_K": [s.count("K") / len(s) for s in seqs], "PAAC1_lam1": [float(extra[0])] * len(seqs)})


def soc_table(seqs, extra):
    return pd.DataFrame({"SOC1_SC1": [float(len(set(s))) for s in seqs]})


@pytest.fixture
def feat():
    paac, soc = Fake(paac_table), Fake(soc_table)
    return pf.PfeatureFeaturizer(("paac", "length", "soc"), funcs={"paac": paac, "soc": soc}), paac, soc


def test_columns_follow_the_given_order_and_use_the_notebook_settings(feat):
    f, paac, soc = feat
    X = f(["KKAA", "ACDEFG"])
    assert X.shape == (2, 4)
    assert X[0].tolist() == [0.5, 1.0, 4.0, 2.0]                 # PAAC (2 cols), Length, SOC
    assert X[1].tolist() == [0.0, 1.0, 6.0, 6.0]
    assert paac.calls[0][1] == (1, 0.05) and soc.calls[0][1] == (1,)       # lambda / weight / lag from tool.ipynb
    assert pf.make_paac_length_soc().descriptors == ["paac", "length", "soc"]


def test_pfeature_quirks_are_cleaned_up(feat, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    f, _, _ = feat
    out_before, cwd_before = sys.stdout, os.getcwd()
    f(["KKAA", "ACDEFG"])
    assert sys.stdout is out_before and os.getcwd() == cwd_before         # stdout restored, folder restored
    assert not (tmp_path / "tempfile_out").exists()                      # the library's temp file went to a temp folder


def test_a_real_error_is_not_swallowed(tmp_path):
    def no_output(fasta, out, *extra):
        raise PermissionError("denied")
    f = pf.PfeatureFeaturizer(("paac",), funcs={"paac": no_output})
    cwd = os.getcwd()
    with pytest.raises(PermissionError):
        f(["KKAA"])
    assert os.getcwd() == cwd


def test_row_count_mismatch_is_reported():
    f = pf.PfeatureFeaturizer(("soc",), funcs={"soc": Fake(lambda seqs, e: pd.DataFrame({"a": [1.0]}), leak=False, perm_error=False)})
    with pytest.raises(RuntimeError, match="returned 1 rows for 2 sequences"):
        f(["KKAA", "ACDE"])


def test_rows_are_cached_and_duplicates_keep_their_position(feat):
    f, paac, soc = feat
    a = f(["KKAA", "ACDEFG", "KKAA"])
    assert a[0].tolist() == a[2].tolist() and len(paac.calls) == 1 and paac.calls[0][0] == ["KKAA", "ACDEFG"]
    f(["ACDEFG", "KKAA"])
    assert len(paac.calls) == 1                                          # nothing new -> no Pfeature call
    f(["WWWWW", "KKAA"])
    assert len(paac.calls) == 2 and paac.calls[1][0] == ["WWWWW"]        # only the new sequence is computed


def test_unknown_descriptor_and_missing_library():
    with pytest.raises(ValueError, match="unknown descriptors"):
        pf.PfeatureFeaturizer(("paac", "nope"))
    f = pf.PfeatureFeaturizer(("paac",), funcs={})
    with pytest.raises(ImportError, match="no function"):
        f(["KKAA"])


def test_load_pfeature_explains_how_to_point_at_the_package(monkeypatch):
    monkeypatch.delenv("PFEATURE_PARENT", raising=False)
    def refuse(name):
        raise ImportError(f"No module named {name!r}")
    monkeypatch.setattr(pf.importlib, "import_module", refuse)
    with pytest.raises(ImportError, match="PFEATURE_PARENT"):
        pf.load_pfeature()


def test_a_namespace_package_without_the_functions_is_not_accepted(monkeypatch):
    # On Windows `import pfeature` can resolve to a plain folder called Pfeature: a module object with no functions
    import types
    monkeypatch.delenv("PFEATURE_PARENT", raising=False)
    monkeypatch.setattr(pf.importlib, "import_module", lambda name: types.ModuleType(name))
    with pytest.raises(ImportError, match="no paac_wp"):
        pf.load_pfeature()


def test_the_settings_table_matches_the_notebook():
    s = pf.SETTINGS
    assert s["paac"] == ("paac_wp", (1, 0.05)) and s["soc"] == ("soc_wp", (1,)) and s["qos"] == ("qos_wp", (1, 0.1))
    assert s["apaac"][1] == (1, 0.05) and s["dpc"][1] == (1,) and len(s) == 17


def test_real_pfeature_if_it_can_be_imported():
    try:
        pf.load_pfeature()
    except ImportError:
        pytest.skip("Pfeature not importable here (set PFEATURE_PARENT)")
    cwd, out = os.getcwd(), sys.stdout
    X = pf.make_paac_length_soc()(["KWKLFKKIGAVLKVL", "GIGKFLHSAKKFGKAFVGEIMNS", "FLPLLAGLAANFLPKIFCKITRKC"])
    assert X.shape == (3, 21 + 1 + 2) and np.isfinite(X).all()
    assert X[:, 21].tolist() == [15.0, 23.0, 24.0]                       # the Length column sits between PAAC and SOC
    assert os.getcwd() == cwd and sys.stdout is out
