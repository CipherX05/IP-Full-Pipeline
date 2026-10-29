"""scripts/regressor_by_identity.py (real saved regressor, toy data, subprocess) and scripts/score_v1_cheap.py (in-process, fake cheap tools): outputs checked against
independent calculations. Nothing here needs the project's data, the external tools or an LLM."""
import hashlib, importlib.util, json, os, random

import numpy as np
import pandas as pd
import pytest
import yaml

from ampdesign import AA
from ampdesign.similarity import nearest
from test_scripts import run, workdir  # noqa: F401  (workdir is a fixture)

ROOT = os.path.join(os.path.dirname(__file__), "..")


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- Task 2 script: the saved regressor by nearest-TRAIN identity
def test_regressor_by_identity_matches_independent_calculations_and_leaves_the_model_untouched(workdir):
    tmp, cfg_path, cfg = workdir
    run("make_split.py", "--all", str(tmp / "all.csv"), "--out", str(tmp / "data"))
    run("train_regressor.py", "--config", cfg_path)
    model_file = cfg["regressor"]["path"]
    sha_before = hashlib.sha1(open(model_file, "rb").read()).hexdigest()
    out = tmp / "byid"
    p = run("regressor_by_identity.py", "--config", cfg_path, "--out-dir", str(out))
    assert sha_before == hashlib.sha1(open(model_file, "rb").read()).hexdigest()                                    # the saved model is only read
    per = pd.read_csv(out / "per_peptide.csv")
    train = pd.read_csv(tmp / "data" / "train.csv")
    test = pd.read_csv(tmp / "data" / "test.csv")
    assert len(per) == len(test) == 60 and list(per["sequence"]) == list(test["sequence"])
    for s, i in zip(per["sequence"].head(8), per["nn_identity"].head(8)):                                           # nearest-TRAIN identity = ampdesign.similarity.nearest
        assert i == pytest.approx(nearest(s, train["sequence"].tolist())[0])
    from ampdesign.features import build_featurizer
    from ampdesign.regressor import PMICRegressor
    reg = PMICRegressor.load(model_file, build_featurizer(cfg["regressor"], cfg["esm2"]["model"]))
    assert np.allclose(per["pmic_pred"], reg.predict(test["sequence"].tolist()))
    res = json.loads((out / "bins.json").read_text(encoding="utf-8"))
    bins = {r["bin"]: r for r in res["bins"]}
    assert sum(bins[k]["n"] for k in ("<0.4", "0.4-0.6", "0.6-0.8", ">=0.8")) == 60 and bins["all"]["n"] == 60
    from sklearn.metrics import mean_squared_error, r2_score
    assert bins["all"]["r2"] == pytest.approx(r2_score(per["pMIC"], per["pmic_pred"])) and bins["all"]["rmse"] == pytest.approx(mean_squared_error(per["pMIC"], per["pmic_pred"]) ** 0.5)
    for lab, lo, hi in (("<0.4", -1, 0.4), ("0.4-0.6", 0.4, 0.6), ("0.6-0.8", 0.6, 0.8), (">=0.8", 0.8, 2)):
        m = (per["nn_identity"] >= lo) & (per["nn_identity"] < hi)
        assert bins[lab]["n"] == int(m.sum())
        if m.sum() >= 3:
            assert bins[lab]["rmse"] == pytest.approx(mean_squared_error(per["pMIC"][m], per["pmic_pred"][m]) ** 0.5) and bins[lab]["r2"] == pytest.approx(r2_score(per["pMIC"][m], per["pmic_pred"][m]))
        assert bins[lab]["small"] == (m.sum() < 20)
    assert res["overall_matches_recorded_test_scores"] is False                                                     # the toy model is not the recorded one
    text = (out / "bins.md").read_text(encoding="utf-8")
    assert "fewer than 20 peptides" in text or all(bins[k]["n"] >= 20 for k in ("<0.4", "0.4-0.6", "0.6-0.8", ">=0.8"))
    assert "TEST file, n = 60" in p.stdout


# ---------------------------------------------------------------- Task 3 script: V1 through the cheap tools, side by side with saved V2 / random runs
class FakeReg:
    def predict(self, seqs):
        return np.array([4.0 * (s.count("K") + s.count("R")) / len(s) - 2.0 for s in seqs])


class FakeEvaluator:
    """Stands in for the real tools: deterministic values from the sequence."""
    def __init__(self, **kw):
        pass

    def run_cheap_tools(self, seqs):
        mic = [10 ** (-(4.0 * (s.count("K") + s.count("R")) / len(s) - 2.0)) for s in seqs]
        return {"mic_original": mic, "mic_score": [1 / (1 + m) for m in mic], "antimicrobial_activity": [0.5 + 0.4 * ((s.count("L") + 1) % 3) / 2 for s in seqs],
                "toxicity": [0.1 * (s.count("W") % 8) for s in seqs], "timings": {"Macrel": 0.0}}


def make_saved_arm(d, train, seed_pool, label, rng):
    os.makedirs(d, exist_ok=True)
    rows, lin = [], []
    for i in range(40):
        seed = seed_pool[i % len(seed_pool)]
        pos = rng.randrange(1, len(seed))
        mut = seed[:pos] + rng.choice([a for a in AA if a != seed[pos]]) + seed[pos + 1:]
        if mut in train or mut in {r["sequence"] for r in rows}:
            continue
        sa, sb = rng.random(), rng.random()
        rows.append({"sequence": mut, "pmic_pred": rng.uniform(-2, 1), "mic_ug_ml": 1.0, "Sa": sa, "Sb": sb, "toxicity": rng.choice([0.0, 0.2, 0.5, 0.8]), "G_pre": (sa ** 0.5) * (sb ** 0.5),
                     "amp_failed": False, "tox_failed": False})
        lin.append({"sequence": mut, "seed": seed, "positions": str(pos), "wt": seed[pos], "mut": mut[pos], "esm_logodds": 0.1, "n_mut": 1, "loop": 1})
    df = pd.DataFrame(rows)
    df["tox_flag"] = df["toxicity"] >= 0.38
    df.sort_values(["G_pre", "sequence"], ascending=[False, True]).to_csv(os.path.join(d, "round1_scored.csv"), index=False)
    pd.DataFrame(lin).to_csv(os.path.join(d, "loop1_candidates.csv"), index=False)
    return df


def test_score_v1_cheap_runs_only_the_cheap_stage_and_compares_with_the_saved_runs(tmp_path, monkeypatch, toy):
    from ampdesign.generators.vae import VAEParams, fit, save_vae
    rng = random.Random(1)
    toy.to_csv(tmp_path / "train.csv", index=False)
    train = toy["sequence"].tolist()
    p = VAEParams(hidden=32, emb=16, latent=8, batch_size=32)
    model, _ = fit(train, 25, p, device="cpu", log=lambda *_: None)
    vdir = tmp_path / "vae"
    vdir.mkdir()
    save_vae(model, str(vdir / "vae.pt"), p)
    vcfg = tmp_path / "vae_cfg.yaml"
    vcfg.write_text(yaml.safe_dump({"vae": {"path": str(vdir / "vae.pt"), "hidden": 32, "emb": 16, "latent": 8, "noise": 0.5}}), encoding="utf-8")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"data": {"train_csv": str(tmp_path / "train.csv"), "seq_col": "sequence", "y_col": "pMIC"}, "regressor": {}, "esm2": {"model": "x"}}), encoding="utf-8")
    v2_df = make_saved_arm(str(tmp_path / "v2"), set(train), train[:7], "v2", rng)
    rnd_df = make_saved_arm(str(tmp_path / "random"), set(train), train[7:20], "random", rng)

    sc = load_script("score_v1_cheap")
    monkeypatch.setattr(sc, "apply_env", lambda cfg: None)
    monkeypatch.setattr(sc, "load_regressor", lambda cfg: FakeReg())
    monkeypatch.setattr(sc.boundary, "set_regressor", lambda r: None)
    monkeypatch.setattr(sc, "Evaluator", FakeEvaluator)
    out = tmp_path / "out"
    arms = sc.main(["--config", str(cfg), "--vae-config", str(vcfg), "--v2-dir", str(tmp_path / "v2"), "--random-dir", str(tmp_path / "random"), "--out-dir", str(out), "--n", "40"])

    v1 = pd.read_csv(out / "v1_scored.csv")
    assert 0 < len(v1) <= 40 and v1["sequence"].is_unique and not set(v1["sequence"]) & set(train)                  # same rules as before: unique, none in TRAIN
    assert v1["G_pre"].is_monotonic_decreasing and np.allclose(v1["G_pre"], np.sqrt(v1["Sa"]) * np.sqrt(v1["Sb"]))
    assert np.allclose(v1["Sa"], 1 / (1 + v1["mic_ug_ml"])) and np.allclose(v1["pmic_pred"], FakeReg().predict(v1["sequence"].tolist()))
    for s, i in zip(v1["sequence"].head(5), v1["nn_identity"].head(5)):
        assert i == pytest.approx(nearest(s, train)[0])
    top = pd.read_csv(out / "v1_top20.csv")
    assert list(top["sequence"]) == list(v1["sequence"].head(20))
    a1 = arms["V1 (VAE, de novo)"]
    assert a1["distinct_sources_top"] is None and a1["top_n"] == min(20, len(v1)) and a1["pmic_pred_all"]["mean"] == pytest.approx(v1["pmic_pred"].mean())
    # V2 and random come from the saved files, not from a rerun
    for name, df in (("V2 (ESM2 edits, saved run)", v2_df), ("Random edits (saved run)", rnd_df)):
        a = arms[name]
        t = df.sort_values(["G_pre", "sequence"], ascending=[False, True]).head(20)
        assert a["n_candidates"] == len(df) and a["pmic_pred_top"]["mean"] == pytest.approx(t["pmic_pred"].mean()) and a["pmic_pred_top"]["median"] == pytest.approx(t["pmic_pred"].median())
        assert a["tox_flag_top"]["share"] == pytest.approx(t["tox_flag"].mean()) and a["top_sequences"] == t["sequence"].tolist()
        assert a["distinct_sources_top"] is not None and a["distinct_sources_top"] <= 20
    text = (out / "comparison.md").read_text(encoding="utf-8")
    assert "SAME regressor" in text and "no claim of V1 vs V2 vs random is supported" in text and "n/a (de novo, no seed)" in text
    res = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert set(res["arms"]) == set(arms) and res["tool_failures"] == {"macrel": 0, "toxinpred3": 0}
