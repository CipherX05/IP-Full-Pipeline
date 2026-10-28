import sys
import numpy as np, pytest
from ampdesign.data import random_split
from ampdesign.features import build_featurizer, featurizer_spec, load_callable
from ampdesign.factory import build_llms, build_tools, load_independent, load_regressor
from ampdesign.regressor import CallableFeaturizer, CompositionFeaturizer, PMICRegressor
from ampdesign.tools import CommandTool, ESMFoldTool, FoldseekTool, ProtParamTool

FEATS = "import numpy as np\ndef make_featurizer():\n    return lambda seqs: np.array([[len(s), s.count('K')] for s in seqs], float)\n"


@pytest.fixture
def own_module(tmp_path, monkeypatch):
    """A user module on the import path, with a unique name so modules do not leak between tests."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.chdir(tmp_path)
    def make(name, text=FEATS):
        (tmp_path / f"{name}.py").write_text(text, encoding="utf-8")
        return name
    yield make
    for m in [m for m in sys.modules if m.startswith("own_feats_")]:
        del sys.modules[m]


def test_custom_featurizer_is_loaded_from_config(own_module):
    name = own_module("own_feats_a")
    rc = {"featurizer": "custom", "custom": f"{name}:make_featurizer"}
    f = build_featurizer(rc, "x")
    assert isinstance(f, CallableFeaturizer) and f(["KKA", "AA"]).tolist() == [[3, 2], [2, 0]]
    assert featurizer_spec(rc, "x") == f"custom:{name}:make_featurizer"


def test_custom_featurizer_trains_a_regressor(own_module, toy):
    # features that carry the toy rule (pMIC rises with the K+R fraction), so the regressor has something to learn
    name = own_module("own_feats_b", "import numpy as np\ndef make_featurizer():\n"
                                     "    return lambda seqs: np.array([[(s.count('K') + s.count('R')) / len(s), len(s)] for s in seqs], float)\n")
    f = build_featurizer({"featurizer": "custom", "custom": f"{name}:make_featurizer"}, "x")
    tr, te = random_split(toy)
    rep = PMICRegressor(f, "ETR").evaluate_and_fit(tr.sequence, tr.pMIC, te.sequence, te.pMIC)
    assert rep["cv"]["r2"] > 0.3


def test_featurizer_errors_are_clear(own_module):
    with pytest.raises(ValueError, match="regressor.custom"):
        build_featurizer({"featurizer": "custom", "custom": ""}, "x")
    with pytest.raises(ImportError, match="no_such_module_xyz"):
        build_featurizer({"featurizer": "custom", "custom": "no_such_module_xyz:f"}, "x")
    name = own_module("own_feats_c")
    with pytest.raises(AttributeError, match="nope"):
        load_callable(f"{name}:nope")
    with pytest.raises(ValueError, match="module:attribute"):
        load_callable("justaname")
    with pytest.raises(ValueError, match="unknown featurizer"):
        build_featurizer({"featurizer": "pfeature"}, "x")
    assert isinstance(build_featurizer({"featurizer": "composition"}, "x"), CompositionFeaturizer)
    assert featurizer_spec({"featurizer": "esm2"}, "facebook/esm2_t33_650M_UR50D") == "esm2:facebook/esm2_t33_650M_UR50D"


def _trained(toy, tmp_path, spec):
    tr, te = random_split(toy)
    reg = PMICRegressor(CompositionFeaturizer(), "ETR"); reg.evaluate_and_fit(tr.sequence, tr.pMIC, te.sequence, te.pMIC)
    path = str(tmp_path / "m.joblib"); reg.save(path, meta={"featurizer": spec} if spec else None)
    return reg, path, te


def test_regressor_meta_roundtrip_and_old_files(toy, tmp_path):
    reg, path, te = _trained(toy, tmp_path, "composition")
    assert PMICRegressor.load_meta(path) == {"featurizer": "composition"}
    sub = tmp_path / "old"; sub.mkdir()
    _, old, _ = _trained(toy, sub, None)                # a model saved without meta (older files) still loads
    assert PMICRegressor.load_meta(old) == {}


def test_load_regressor_checks_the_featurizer(toy, tmp_path):
    reg, path, te = _trained(toy, tmp_path, "composition")
    cfg = {"regressor": {"featurizer": "composition", "path": path}, "esm2": {"model": "facebook/esm2_t33_650M_UR50D"}}
    loaded = load_regressor(cfg)
    assert np.allclose(loaded.predict(te.sequence[:5]), reg.predict(te.sequence[:5]), rtol=0, atol=1e-9)   # parallel trees: sums can differ in the last bit
    cfg["regressor"] = {"featurizer": "esm2", "path": path}
    with pytest.raises(ValueError, match="trained with featurizer 'composition'"):
        load_regressor(cfg)


def test_build_tools_defaults_and_commands():
    cheap, exp = build_tools({"protparam": True, "macrel": {"enabled": True, "name": "amp_prob", "command": "macrel x", "out_path": "{out}/o",
                                                            "seq_col": "Sequence", "prob_col": "P"},
                              "toxinpred3": {"enabled": False}, "esmfold": False, "foldseek": False}, "out")
    assert [type(t) for t in cheap] == [ProtParamTool, CommandTool] and exp == []


def test_build_tools_structure_and_foldseek_share_the_pdb_folder(tmp_path):
    cheap, exp = build_tools({"protparam": True, "esmfold": True, "foldseek": {"enabled": True, "target": str(tmp_path), "threads": 4}}, str(tmp_path / "run"))
    assert [type(t) for t in exp] == [ESMFoldTool, FoldseekTool]
    assert exp[0].pdb_dir == exp[1].pdb_dir == str(tmp_path / "run" / "structures") and exp[1].threads == 4
    _, exp2 = build_tools({"esmfold": True, "foldseek": {"enabled": False}}, str(tmp_path / "run"))
    assert exp2[0].pdb_dir is None                                      # no structure files are written unless Foldseek needs them


def test_build_tools_rejects_incomplete_foldseek(tmp_path):
    with pytest.raises(ValueError, match="needs tools.esmfold"):
        build_tools({"esmfold": False, "foldseek": {"enabled": True, "target": "t"}}, "o")
    with pytest.raises(ValueError, match="target"):
        build_tools({"esmfold": True, "foldseek": {"enabled": True, "target": ""}}, "o")


def test_build_llms_without_llm_and_independent_hook(own_module):
    assert build_llms({}, no_llm=True) == ({}, None, None)
    assert load_independent({"loop": {"finalist_check": ""}}) is None and load_independent({"loop": {}}) is None
    name = own_module("own_feats_d", "def predict(seqs):\n    return [float(len(s)) for s in seqs]\n")
    assert load_independent({"loop": {"finalist_check": f"{name}:predict"}})(["AAA"]) == [3.0]


def test_build_llms_builds_clients_from_config():
    cfg = {"reviewers": {"efficacy": {"name": "q1", "base_url": "http://localhost:11434/v1", "model": "qwen3.5:9b", "api_key": "ollama"}},
           "chair": {"name": "g", "base_url": "http://localhost:1/v1", "model": "m", "api_key_env": "SOME_UNSET_KEY_VAR"},
           "agent_written_scorer": True}
    reviewers, chair, scorer_llm = build_llms(cfg)
    assert list(reviewers) == ["efficacy"] and chair.model == "m" and scorer_llm is chair
    cfg["agent_written_scorer"] = False
    assert build_llms(cfg)[2] is None
