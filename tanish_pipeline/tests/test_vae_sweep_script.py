"""scripts/vae_sweep.py end to end on toy data and tiny models: the grid, the table, the selection (both outcomes) and the retrain + diagnostics of the selected configuration."""
import json, os, shutil, subprocess, sys

import pandas as pd
import pytest
import yaml

ROOT = os.path.join(os.path.dirname(__file__), "..")
SCRIPT = os.path.join(ROOT, "scripts", "vae_sweep.py")
PERMISSIVE = {"min_valid_fraction": 0.0, "max_composition_tv": 1.0, "max_length_ks": 1.0}
IMPOSSIBLE = {"min_valid_fraction": 1.5, "max_composition_tv": 1.0, "max_length_ks": 1.0}


def run(*args, check=True):
    p = subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    if check and p.returncode != 0:
        raise AssertionError(f"vae_sweep.py failed ({p.returncode})\n{p.stdout[-1500:]}\n{p.stderr[-2500:]}")
    return p


def write_cfg(path, tmp, rule, **data_extra):
    cfg = {"data": {"train_csv": str(tmp / "train.csv"), "seq_col": "sequence", "y_col": "pMIC", **data_extra},
           "vae": {"path": str(tmp / "unused" / "vae.pt"), "epochs": None, "device": "cpu", "latent": 4, "hidden": 16, "emb": 8, "batch_size": 32, "max_epochs": 6, "anneal_epochs": 2},
           "sweep": {"beta_max": [0.1, 1.0], "word_dropout": [0.0, 0.3], "held_out_decodes_per_source": 2, "sigmas": [0.0, 0.5], "n_prior_samples": 30, "sampling_seed": 1,
                     "selection": rule}}
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    return str(path)


@pytest.fixture(scope="module")
def swept(tmp_path_factory, toy_module):
    tmp = tmp_path_factory.mktemp("sweep")
    toy_module.to_csv(tmp / "train.csv", index=False)
    cfg = write_cfg(tmp / "config_ok.yaml", tmp, PERMISSIVE)
    out = tmp / "out"
    p = run("--config", cfg, "--out-dir", str(out), "--all")
    return tmp, cfg, out, p


@pytest.fixture(scope="module")
def toy_module():
    import random
    from ampdesign import AA
    rng = random.Random(0)
    rows, seen = [], set()
    while len(rows) < 120:
        s = "".join(rng.choice(AA) for _ in range(rng.randint(8, 30)))
        if s not in seen:
            seen.add(s)
            rows.append((s, rng.random()))
    return pd.DataFrame(rows, columns=["sequence", "pMIC"])


def test_all_runs_every_configuration_of_the_grid_in_order(swept):
    tmp, cfg, out, p = swept
    names = ["b0.1_wd0", "b0.1_wd0.3", "b1_wd0", "b1_wd0.3"]
    for n in names:
        d = out / n
        assert (d / "row.json").exists() and (d / "history_select.csv").exists(), n
        hist = pd.read_csv(d / "history_select.csv")
        assert len(hist) == 6 and "val_loss" in hist
    order = [l for l in p.stdout.splitlines() if l.startswith("=== beta_max")]
    assert order == ["=== beta_max 0.1, word_dropout 0: 120 TRAIN peptides, epoch search up to 6", "=== beta_max 0.1, word_dropout 0.3: 120 TRAIN peptides, epoch search up to 6",
                     "=== beta_max 1, word_dropout 0: 120 TRAIN peptides, epoch search up to 6", "=== beta_max 1, word_dropout 0.3: 120 TRAIN peptides, epoch search up to 6"]
    row = json.loads((out / "b0.1_wd0.3" / "row.json").read_text(encoding="utf-8"))
    assert row["beta_max"] == 0.1 and row["word_dropout"] == 0.3 and row["params"]["word_dropout"] == 0.3 and row["n_heldout"] == 12


def test_collect_with_a_qualifying_configuration_retrains_it_on_all_of_train_with_its_epoch_count_and_runs_the_diagnostics(swept):
    tmp, cfg, out, _ = swept
    p = run("--config", cfg, "--out-dir", str(out), "--collect")
    rows = {n: json.loads((out / n / "row.json").read_text(encoding="utf-8")) for n in ("b0.1_wd0", "b0.1_wd0.3", "b1_wd0", "b1_wd0.3")}
    want = max(rows, key=lambda n: (rows[n]["own_minus_other_sigma_0.5"], rows[n]["valid_fraction"]))          # the rule, recomputed here
    sel = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    assert sel["chosen"] == want and sel["chosen_epoch"] == rows[want]["epoch"] and all(c["qualifies"] for c in sel["configs"])
    s = out / "selected"
    scfg = yaml.safe_load((s / "config_selected.yaml").read_text(encoding="utf-8"))
    assert scfg["vae"]["epochs"] == rows[want]["epoch"] and scfg["vae"]["beta_max"] == rows[want]["beta_max"] and scfg["vae"]["word_dropout"] == rows[want]["word_dropout"]
    assert "test_csv" not in scfg["data"]
    info = json.loads((s / "train_info.json").read_text(encoding="utf-8"))
    assert info["epochs_chosen"] == rows[want]["epoch"] and info["epochs_fixed_by_config"] is True and info["n_all"] == 120               # trained on ALL of TRAIN
    assert (s / "vae.pt").exists() and (s / "history_final.csv").exists() and (s / "history_select.csv").exists()
    assert len(pd.read_csv(s / "history_final.csv")) == rows[want]["epoch"]
    d = json.loads((s / "diagnostics.json").read_text(encoding="utf-8"))
    assert d["rules_check"]["unique"] and d["rules_check"]["none_in_train"] and (s / "samples.csv").exists() and (s / "diagnostics.md").exists()
    table = pd.read_csv(out / "sweep_table.csv")
    assert len(table) == 4 and list(table["beta_max"]) == [0.1, 0.1, 1.0, 1.0] and list(table["word_dropout"]) == [0.0, 0.3, 0.0, 0.3]
    assert "selected:" in p.stdout and (out / "sweep_table.md").read_text(encoding="utf-8").count("| yes |") == 4


def test_collect_with_no_qualifying_configuration_changes_nothing(swept, tmp_path):
    tmp, cfg, out, _ = swept
    out2 = tmp_path / "out_none"
    shutil.copytree(out, out2, ignore=shutil.ignore_patterns("selected"))
    cfg2 = write_cfg(tmp_path / "config_none.yaml", tmp, IMPOSSIBLE)
    p = run("--config", cfg2, "--out-dir", str(out2), "--collect")
    sel = json.loads((out2 / "selection.json").read_text(encoding="utf-8"))
    assert sel["chosen"] is None and sel["chosen_epoch"] is None and not any(c["qualifies"] for c in sel["configs"])
    assert "NO configuration qualifies" in p.stdout and not (out2 / "selected").exists()
    assert all("valid" in c["fails"][0] for c in sel["configs"])


def test_a_config_that_names_a_test_file_is_refused(swept, tmp_path):
    tmp, _, _, _ = swept
    cfg = write_cfg(tmp_path / "config_bad.yaml", tmp, PERMISSIVE, test_csv="x/test.csv")
    p = run("--config", cfg, "--out-dir", str(tmp_path / "o"), "--run", "0.1", "0.0", check=False)
    assert p.returncode != 0 and "must not name a test file" in p.stderr
