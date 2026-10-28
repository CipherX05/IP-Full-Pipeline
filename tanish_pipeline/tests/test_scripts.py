"""The command-line scripts, run for real as subprocesses on toy data (fake peptides, tiny random ESM2, no LLMs)."""
import json, os, subprocess, sys
import pandas as pd, pytest, yaml

ROOT = os.path.join(os.path.dirname(__file__), "..")
SCRIPTS = os.path.join(ROOT, "scripts")


def run(script, *args, check=True):
    p = subprocess.run([sys.executable, os.path.join(SCRIPTS, script), *args], capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    if check and p.returncode != 0:
        raise AssertionError(f"{script} failed ({p.returncode})\n{p.stdout[-1500:]}\n{p.stderr[-3000:]}")
    return p


@pytest.fixture
def workdir(tmp_path, toy, tiny_dir):
    toy.to_csv(tmp_path / "all.csv", index=False)
    cfg = {
        "data": {"train_csv": str(tmp_path / "data" / "train.csv"), "test_csv": str(tmp_path / "data" / "test.csv"), "seq_col": "sequence", "y_col": "pMIC"},
        "regressor": {"featurizer": "composition", "custom": "", "estimator": "ETR", "path": str(tmp_path / "models" / "reg.joblib")},
        "vae": {"epochs": 2, "path": str(tmp_path / "models" / "vae.pt")},
        "esm2": {"model": tiny_dir, "device": "cpu", "use_finetuned": False, "finetuned_dir": str(tmp_path / "models" / "no_such_dir"), "n_sites": 3,
                 "k_per_site": 3, "seed_rule": "top_pmic", "n_seeds": 8, "seed_min_net_charge": 1, "seed_max_cys_fraction": 0.15, "seed_max_cys_count": 1},
        "loop": {"n_loops": 2, "n_candidates": 40, "n_keep": 5, "expensive_top_k": 15, "review_batch_size": 10, "finalist_check": "", "out_dir": str(tmp_path / "runs")},
        "tools": {"protparam": True, "macrel": {"enabled": False}, "toxinpred3": {"enabled": False}, "esmfold": False, "foldseek": {"enabled": False}},
        "llm": {"reviewers": {}, "chair": {}, "agent_written_scorer": False},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return tmp_path, str(path), cfg


def test_split_train_loop_v1_and_v2_end_to_end(workdir):
    tmp, cfg_path, cfg = workdir
    run("make_split.py", "--all", str(tmp / "all.csv"), "--out", str(tmp / "data"))
    assert len(pd.read_csv(tmp / "data" / "train.csv")) == 240 and len(pd.read_csv(tmp / "data" / "test.csv")) == 60

    out = run("train_regressor.py", "--config", cfg_path).stdout
    rep = json.loads(out[: out.rindex("}") + 1])
    assert rep["split"] == "random 80/20" and rep["featurizer"] == "composition" and "gap" in rep
    assert os.path.exists(cfg["regressor"]["path"] + ".report.json")

    run("train_vae.py", "--config", cfg_path)
    assert os.path.exists(cfg["vae"]["path"])

    run("run_loop.py", "--config", cfg_path, "--version", "v1", "--no-llm")
    v1 = tmp / "runs" / "v1"
    assert len(pd.read_csv(v1 / "loop1_top5.csv")) == 5 and len(pd.read_csv(v1 / "summary.csv")) == 2
    meta = json.loads((v1 / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["version"] == "v1" and meta["n_loops_done"] == 2 and meta["reviewers"] == []

    run("run_loop.py", "--config", cfg_path, "--version", "v2", "--no-llm")
    v2 = tmp / "runs" / "v2"
    s2 = pd.read_csv(v2 / "summary.csv")
    assert len(s2) == 2 and (s2["generated"] == 40).all()          # 8 seeds x (9 singles + 27 doubles) available: the target of 40 is met in both loops
    train = set(pd.read_csv(tmp / "data" / "train.csv")["sequence"])
    for f in ("loop1_top5.csv", "loop2_top5.csv"):
        assert not set(pd.read_csv(v2 / f)["sequence"]) & train
    for loop in (1, 2):                                            # lineage of every candidate, and the rules hold on the written files
        c = pd.read_csv(v2 / f"loop{loop}_candidates.csv")
        assert len(c) == 40 and list(c.columns)[:7] == ["sequence", "seed", "positions", "wt", "mut", "esm_logodds", "n_mut"] and not set(c["sequence"]) & train
        assert not c["positions"].astype(str).str.split(";").map(lambda ps: "0" in ps).any() and not c["mut"].str.contains("M|C").any()
    meta = json.loads((v2 / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["seed_filters"]["n_train"] == 240 and meta["seed_opts"]["min_net_charge"] == 1


def test_generate_v2_candidates_script_with_a_tiny_model(workdir):
    tmp, cfg_path, cfg = workdir
    run("make_split.py", "--all", str(tmp / "all.csv"), "--out", str(tmp / "data"))
    out = tmp / "v2out"
    p = run("generate_v2_candidates.py", "--config", cfg_path, "--out-dir", str(out), "--n-seeds", "4", "--n-target", "60", "--show", "3")
    assert "RULE CHECK: all rules hold" in p.stdout and "0 trainable parameters" in p.stdout
    c = pd.read_csv(out / "candidates.csv")
    assert list(c.columns) == ["sequence", "seed", "positions", "wt", "mut", "esm_logodds", "n_mut"] and len(c) == 60 and c["sequence"].is_unique
    assert set(c["n_mut"]) == {1, 2} and (c["n_mut"] == 1).sum() <= 36
    seeds = pd.read_csv(out / "seeds.csv")
    assert len(seeds) == 4 and set(c["seed"]) <= set(seeds["sequence"]) and (seeds["net_charge"] >= 1).all() and (seeds["cys_fraction"] <= 0.15).all()
    info = json.loads((out / "run_info.json").read_text(encoding="utf-8"))
    assert info["rule_violations"] == [] and info["trainable_parameters"] == 0 and info["seed_filters"]["n_train"] == 240
    assert info["generator_stats"]["target_reached"] is True and info["seconds_per_seed_mean"] >= 0


def test_run_loop_random_baseline_matches_the_v2_table_and_refuses_bad_use(workdir):
    tmp, cfg_path, cfg = workdir
    run("make_split.py", "--all", str(tmp / "all.csv"), "--out", str(tmp / "data"))
    run("train_regressor.py", "--config", cfg_path)
    cfg["loop"]["n_loops"] = 1
    cfg["loop"]["n_candidates"] = 100                                            # 8 seeds x 9 singles = 72: the rest are doubles
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    run("run_loop.py", "--config", cfg_path, "--version", "v2", "--no-llm")
    v2 = pd.read_csv(tmp / "runs" / "v2" / "loop1_candidates.csv")
    assert len(v2) == 100 and (v2["n_mut"] == 1).sum() == 72 and (v2["n_mut"] == 2).sum() == 28
    run("run_loop.py", "--config", cfg_path, "--version", "random", "--no-llm", "--match-candidates", str(tmp / "runs" / "v2" / "loop1_candidates.csv"))
    r = pd.read_csv(tmp / "runs" / "random" / "loop1_candidates.csv")
    assert list(r.columns) == list(v2.columns) and len(r) == 100 and r["sequence"].is_unique and set(r["seed"]) == set(v2["seed"])
    assert r.groupby(["seed", "n_mut"]).size().to_dict() == v2.groupby(["seed", "n_mut"]).size().to_dict()          # same seeds, same mix per seed
    assert not set(r["sequence"]) & set(pd.read_csv(tmp / "data" / "train.csv")["sequence"]) and r["sequence"].tolist() != v2["sequence"].tolist()
    meta = json.loads((tmp / "runs" / "random" / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["version"] == "random" and meta["n_loops_done"] == 1 and meta["seed_opts"]["max_cys_count"] == 1
    assert len(pd.read_csv(tmp / "runs" / "random" / "loop1_top5.csv")) == 5 and (tmp / "runs" / "random" / "setup_seconds.json").exists()
    p = run("run_loop.py", "--config", cfg_path, "--version", "random", "--no-llm", check=False)                      # no V2 table to match
    assert p.returncode != 0 and "--match-candidates" in p.stderr
    cfg["loop"]["n_loops"] = 2
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    p = run("run_loop.py", "--config", cfg_path, "--version", "random", "--no-llm", "--match-candidates", str(tmp / "runs" / "v2" / "loop1_candidates.csv"), check=False)
    assert p.returncode != 0 and "n_loops to 1" in p.stderr


def test_run_loop_refuses_a_different_featurizer_than_the_model_was_trained_with(workdir):
    tmp, cfg_path, cfg = workdir
    run("make_split.py", "--all", str(tmp / "all.csv"), "--out", str(tmp / "data"))
    run("train_regressor.py", "--config", cfg_path)
    cfg["regressor"]["featurizer"] = "esm2"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    p = run("run_loop.py", "--config", cfg_path, "--version", "v1", "--no-llm", check=False)
    assert p.returncode != 0 and "trained with featurizer 'composition'" in p.stderr


def test_config_with_non_ascii_comment_loads(workdir):
    tmp, cfg_path, cfg = workdir
    with open(cfg_path, "a", encoding="utf-8") as f:
        f.write("\n# note: ≥ 0.5 – “ok”\n")
    run("make_split.py", "--all", str(tmp / "all.csv"), "--out", str(tmp / "data"))
    run("train_regressor.py", "--config", cfg_path)


def _tiny_vae_cfg(cfg, tmp, **over):
    cfg["vae"] = {"path": str(tmp / "v1" / "vae.pt"), "epochs": None, "device": "cpu", "latent": 4, "hidden": 16, "emb": 8, "batch_size": 16, "max_epochs": 8, "anneal_epochs": 3,
                  "noise": 0.5, **over}
    cfg["data"]["test_csv"] = str(tmp / "data" / "this_file_does_not_exist.csv")          # the VAE scripts must never read the test file
    return cfg


def test_train_vae_searches_the_epochs_on_a_held_out_tenth_and_retrains_on_all_then_diagnostics_run(workdir):
    tmp, cfg_path, cfg = workdir
    run("make_split.py", "--all", str(tmp / "all.csv"), "--out", str(tmp / "data"))
    cfg = _tiny_vae_cfg(cfg, tmp)
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    p = run("train_vae.py", "--config", cfg_path)
    out = tmp / "v1"
    assert "TRAIN: 240 peptides" in p.stdout and "epochs chosen:" in p.stdout and "training time:" in p.stdout
    info = json.loads((out / "train_info.json").read_text(encoding="utf-8"))
    assert 3 <= info["epochs_chosen"] <= 8 and info["n_all"] == 240 and info["n_heldout"] == 24 and info["n_fit_for_selection"] == 216 and info["seconds_total"] > 0
    sel, fin = pd.read_csv(out / "history_select.csv"), pd.read_csv(out / "history_final.csv")
    assert len(sel) == 8 and "val_loss" in sel and len(fin) == info["epochs_chosen"] and "val_loss" not in fin
    train_seqs = set(pd.read_csv(tmp / "data" / "train.csv")["sequence"])
    assert set(info["heldout_sequences"]) <= train_seqs                                    # the held-out tenth is part of TRAIN, never the test file
    from ampdesign.generators.vae import load_vae
    model, saved = load_vae(cfg["vae"]["path"])
    assert model.arch["latent"] == 4 and saved["extra"]["epochs"] == info["epochs_chosen"] and saved["extra"]["n_train"] == 240

    q = run("vae_diagnostics.py", "--config", cfg_path, "--n", "30", "--show", "4")
    d = json.loads((out / "diagnostics.json").read_text(encoding="utf-8"))
    assert (out / "samples.csv").exists() and (out / "diagnostics.md").exists() and "random samples" in q.stdout
    assert {"raw_prior", "generator", "rules_check", "length", "composition", "net_charge", "nn_identity_to_train", "posterior_collapse"} <= set(d)
    rc = d["rules_check"]
    assert rc["unique"] and rc["none_in_train"] and rc["canonical"] and rc["length_ok"]
    s = pd.read_csv(out / "samples.csv")
    assert len(s) == rc["n"] and not set(s["sequence"]) & train_seqs and s["sequence"].is_unique
    assert d["raw_prior"]["n_drawn"] == 30 and 0 <= d["posterior_collapse"]["token_acc_posterior_mean"] <= 1


def test_train_vae_with_a_fixed_epoch_count_skips_the_search(workdir):
    tmp, cfg_path, cfg = workdir
    run("make_split.py", "--all", str(tmp / "all.csv"), "--out", str(tmp / "data"))
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(_tiny_vae_cfg(cfg, tmp, epochs=3), f)
    run("train_vae.py", "--config", cfg_path)
    out = tmp / "v1"
    info = json.loads((out / "train_info.json").read_text(encoding="utf-8"))
    assert info["epochs_chosen"] == 3 and info["epochs_fixed_by_config"] is True and not (out / "history_select.csv").exists() and len(pd.read_csv(out / "history_final.csv")) == 3


def test_train_vae_stops_instead_of_dropping_rows_when_a_sequence_is_outside_the_length_range(workdir):
    tmp, cfg_path, cfg = workdir
    run("make_split.py", "--all", str(tmp / "all.csv"), "--out", str(tmp / "data"))
    tr = pd.read_csv(tmp / "data" / "train.csv")
    tr.loc[0, "sequence"] = "ACD"
    tr.to_csv(tmp / "data" / "train.csv", index=False)
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(_tiny_vae_cfg(cfg, tmp), f)
    p = run("train_vae.py", "--config", cfg_path, check=False)
    assert p.returncode != 0 and "nothing is dropped automatically" in p.stderr and not os.path.exists(cfg["vae"]["path"])
