"""scripts/run_apex.py with fake models: flags, no truncation, unit conversion and ensemble averaging against hand calculations, the two aggregates, row order and
duplicates, the torch batching path, and the whole CLI on a fake APEX directory (40 tiny pickled models). APEX itself is not needed here."""
import importlib.util, json, math, os, subprocess, sys, textwrap

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

ROOT = os.path.join(os.path.dirname(__file__), "..")
spec = importlib.util.spec_from_file_location("run_apex", os.path.join(ROOT, "scripts", "run_apex.py"))
ra = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ra)

STRAINS = ["E. coli A", "K. pneumoniae B", "E. coli Nissle", "S. aureus C", "B. fragilis D"]


def test_flags_cover_length_limits_non_standard_letters_and_empty():
    f = ra.flag_sequence
    assert f("A" * 8) == "ok" and f("A" * 50) == "ok" and f("acdefghik") == "ok"                    # limits are inclusive; lower case is upper-cased, not rejected
    assert f("A" * 7) == "too_short" and f("A" * 51) == "too_long"
    assert f("ACDEFGHIKX") == "non_standard" and f("ACDEFGHIKB") == "non_standard" and f("ACDEF GHIK") == "non_standard"
    assert f("AB") == "too_short;non_standard" and f("A" * 51 + "X") == "too_long;non_standard"
    assert f("") == "empty" and f("   ") == "empty" and f(None) == "empty" and f(float("nan")) == "empty"
    assert f("A" * 9, min_len=10) == "too_short" and f("A" * 9, max_len=8) == "too_long"


def test_unit_conversion_and_ensemble_average_against_hand_calculation():
    one = np.array([[6.0, 8.0, 0.0]])                                      # pred 6 -> MIC 1 uM -> pMIC 0; pred 8 -> 0.01 uM -> pMIC 2; pred 0 -> 1e6 uM -> pMIC -6
    pm, pa = ra.pmic_from_outputs([one])
    assert pm[0] == pytest.approx([0.0, 2.0, -6.0]) and pa[0] == pytest.approx(pm[0])                    # one model: pMIC = pred - 6, whichever way it is averaged
    pm, pa = ra.pmic_from_outputs([np.array([[6.0]]), np.array([[8.0]])])
    assert pm[0, 0] == pytest.approx(-math.log10((1.0 + 0.01) / 2))                                      # upstream: MICs averaged in uM, then -log10 (0.2967)
    assert pa[0, 0] == pytest.approx(1.0)                                                                 # mean of pred - 6, the other way
    with pytest.raises(ValueError):
        ra.pmic_from_outputs([])


def fake_outputs_fn(received):
    """Two 'models'. Strain j of a sequence of length L gets pred = 0.1 * L + 0.05 * j^2 (+ 0.1 for the second model; quadratic so that mean and median over strains differ), so the result depends on the whole sequence."""
    def fn(seqs):
        received.append(list(seqs))
        for extra in (0.0, 0.1):
            yield np.array([[0.1 * len(s) + 0.05 * j * j + extra for j in range(len(STRAINS))] for s in seqs])
    return fn


def test_score_table_keeps_every_row_flags_the_bad_ones_and_never_truncates():
    seqs = ["A" * 8, "K" * 50, "K" * 51, "A" * 7, "ACDEFGHIKX", None, "acdefghikl", "A" * 8]                # last = duplicate of the first
    received = []
    df, st = ra.score_table(seqs, STRAINS, fake_outputs_fn(received))
    assert len(df) == len(seqs) and list(df["apex_flag"]) == ["ok", "ok", "too_long", "too_short", "non_standard", "empty", "ok", "ok"]
    assert received == [sorted(["A" * 8, "K" * 50, "ACDEFGHIKL"])]                                        # one call, unique valid sequences only, full length (the 50-mer is intact), upper-cased
    pm_cols = [f"pmic_{s}" for s in STRAINS]
    bad = df["apex_flag"] != "ok"
    assert df.loc[bad, pm_cols + [ra.PRIMARY, ra.SECONDARY]].isna().all().all()                          # NaN, never a number, for every flagged row
    assert df.loc[~bad, pm_cols + [ra.PRIMARY, ra.SECONDARY]].notna().all().all()
    for i in (0, 1, 6, 7):                                                                                 # hand calculation for a 2-model ensemble
        L = len(seqs[i])
        exp = [-math.log10(np.mean([10.0 ** (6 - (0.1 * L + 0.05 * j * j + e)) for e in (0.0, 0.1)])) for j in range(len(STRAINS))]
        assert df.loc[i, pm_cols].to_numpy(float) == pytest.approx(exp)
        assert df.loc[i, ra.PRIMARY] == pytest.approx(np.mean(exp))                                        # PRIMARY: mean of all strains
        assert df.loc[i, ra.SECONDARY] == pytest.approx(np.mean([exp[0], exp[2]]))                         # SECONDARY: the two strains starting with 'E. coli'
    assert df.loc[0].drop("apex_flag").equals(df.loc[7].drop("apex_flag"))                                # duplicates get identical values
    assert st["ecoli_strains"] == ["E. coli A", "E. coli Nissle"] and st["n_valid_unique"] == 3 and st["max_abs_diff_mic_mean_vs_pred_mean"] > 0


def test_nothing_valid_means_no_model_call_and_all_nan():
    called = []
    df, st = ra.score_table(["AC", "A" * 60], STRAINS, lambda s: called.append(s) or iter(()))
    assert not called and df[ra.PRIMARY].isna().all() and list(df["apex_flag"]) == ["too_short", "too_long"]


class Tiny(nn.Module):
    """Stands in for AMP_model: output [n, 5] from the token ids, ReLU at the end like APEX."""
    def __init__(self, shift):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1) * shift)
        self.dp = nn.Dropout(0.5)

    def forward(self, x):
        n = (x > 2).sum(1, keepdim=True).float()
        return torch.relu(self.dp(n * 0.1 + self.w + torch.arange(5.0)[None, :] * 0.05))


def test_torch_path_batches_do_not_change_the_numbers_and_models_end_in_eval_on_cpu():
    ids = {c: i + 3 for i, c in enumerate("ACDEFGHIKLMNPQRSTVWY")}
    encode = lambda batch: np.array([[1] + [ids[c] for c in s] + [2] + [0] * (52 - len(s) - 2) for s in batch])
    seqs = [("ACDEFGHIK" * 6)[:n] for n in (8, 20, 33, 50, 9)]
    models = [Tiny(0.0), Tiny(0.3)]
    for m in models:
        m.train()                                                                                          # the function must switch dropout off itself
    a = [np.asarray(o) for o in ra.torch_outputs_fn(models, encode, torch.device("cpu"), 1)(seqs)]
    b = [np.asarray(o) for o in ra.torch_outputs_fn(models, encode, torch.device("cpu"), 3)(seqs)]
    assert len(a) == 2 and all(np.allclose(x, y) for x, y in zip(a, b)) and a[0].shape == (5, 5)
    assert a[0][3, 0] == pytest.approx(0.1 * 50) and a[1][3, 0] == pytest.approx(0.1 * 50 + 0.3, abs=1e-5)  # the 50-mer: all 50 residue tokens counted
    assert all(not m.training and next(m.parameters()).device.type == "cpu" for m in models)
    assert all(p.grad is None for m in models for p in m.parameters())


def make_fake_apex(path):
    os.makedirs(path / "trained_models")
    (path / "AMP_DL_model_twohead.py").write_text(textwrap.dedent("""
        import torch, torch.nn as nn
        class AMP_model(nn.Module):
            def __init__(self, shift):
                super().__init__(); self.w = nn.Parameter(torch.ones(1) * shift)
            def forward(self, x):
                return torch.relu((x > 2).sum(1, keepdim=True).float() * 0.1 + self.w + torch.arange(34.0)[None, :] * 0.01)
        """), encoding="utf-8")
    (path / "utils.py").write_text(textwrap.dedent("""
        import numpy as np
        def make_vocab():
            w = {'0': 0, '1': 1, '2': 2}
            for i, c in enumerate('ACDEFGHIKLMNPQRSTVWY'): w[c] = i + 3
            return w, {v: k for k, v in w.items()}
        def onehot_encoding(seq_list, max_len, word2idx):
            X = np.zeros((len(seq_list), max_len), dtype=int)
            for i, s in enumerate(seq_list):
                a = '1' + (s[:max_len - 2] if len(s) >= max_len - 2 else s) + '2'      # truncates at 50 like the original
                for j, c in enumerate(a[:max_len]): X[i, j] = word2idx.get(c, 0)
            return X, None, None
        """), encoding="utf-8")
    strains = [f"E. coli {i}" if i < 4 else f"Other {i}" for i in range(34)]
    (path / "predict.py").write_text(f"col = {strains!r}\nraise RuntimeError('predict.py must never be executed')\n", encoding="utf-8")
    keys = [f"cfg{i}" for i in range(8)]
    (path / "best_key_list").write_text("\n".join(keys) + "\n", encoding="utf-8")
    spec2 = importlib.util.spec_from_file_location("AMP_DL_model_twohead", path / "AMP_DL_model_twohead.py")   # same module name as APEX, so torch.save pickles the class under it
    mod = importlib.util.module_from_spec(spec2)
    sys.modules["AMP_DL_model_twohead"] = mod
    try:
        spec2.loader.exec_module(mod)
        for k in range(8):
            for r in range(5):
                torch.save(mod.AMP_model(0.1 * k), path / "trained_models" / f"trained_all_model_cfg{k}_ensemble_{r}")
    finally:
        del sys.modules["AMP_DL_model_twohead"]
    return strains


def test_cli_end_to_end_on_a_fake_apex_directory(tmp_path):
    strains = make_fake_apex(tmp_path / "apex")
    seqs = ["K" * 50, "A" * 8, "A" * 7, "K" * 51, "AAAAAAAAAB"]
    pd.DataFrame({"sequence": seqs, "pMIC": [1.0, 2.0, 3.0, 4.0, 5.0], "note": list("abcde")}).to_csv(tmp_path / "in.csv", index=False)
    out = tmp_path / "o" / "out.csv"
    p = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_apex.py"), "--input", str(tmp_path / "in.csv"), "--out", str(out), "--apex-dir", str(tmp_path / "apex"),
                        "--device", "cpu", "--batch-size", "2", "--config", str(tmp_path / "none.yaml")], capture_output=True, text=True, encoding="utf-8")
    assert p.returncode == 0, p.stderr[-800:]
    df = pd.read_csv(out)
    assert list(df["sequence"]) == seqs and list(df["note"]) == list("abcde") and list(df["pMIC"]) == [1.0, 2.0, 3.0, 4.0, 5.0]              # input columns unchanged, same order
    assert list(df["apex_flag"]) == ["ok", "ok", "too_short", "too_long", "non_standard"]
    assert df.loc[2:, "apex_primary"].isna().all() and df.loc[:1, "apex_primary"].notna().all()
    # model k: pred = 0.1 * L + 0.1 * k + 0.01 * j  ->  pMIC_j(model) = pred - 6; 40 models (5 repeats of each k); MICs averaged in uM
    for i, L in ((0, 50), (1, 8)):
        exp = [-math.log10(np.mean([10.0 ** (6 - (0.1 * L + 0.1 * k + 0.01 * j)) for k in range(8)])) for j in range(34)]
        assert df.loc[i, [f"pmic_{s}" for s in strains]].to_numpy(float) == pytest.approx(exp, abs=1e-5)
        assert df.loc[i, "apex_primary"] == pytest.approx(np.mean(exp), abs=1e-5) and df.loc[i, "apex_ecoli"] == pytest.approx(np.mean(exp[:4]), abs=1e-5)
    info = json.load(open(tmp_path / "o" / "out_run_info.json", encoding="utf-8"))
    assert info["n_rows"] == 5 and info["n_scored"] == 2 and info["n_flagged"] == 3 and info["n_models"] == 40 and len(info["model_sha1"]) == 40 and info["device"] == "cpu"


def test_cli_refuses_when_the_model_files_do_not_match_best_key_list(tmp_path):
    make_fake_apex(tmp_path / "apex")
    os.remove(tmp_path / "apex" / "trained_models" / "trained_all_model_cfg3_ensemble_2")
    pd.DataFrame({"sequence": ["A" * 10]}).to_csv(tmp_path / "in.csv", index=False)
    p = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_apex.py"), "--input", str(tmp_path / "in.csv"), "--out", str(tmp_path / "o.csv"), "--apex-dir", str(tmp_path / "apex"),
                        "--device", "cpu", "--config", str(tmp_path / "none.yaml")], capture_output=True, text=True, encoding="utf-8")
    assert p.returncode != 0 and "best_key_list" in p.stderr and not (tmp_path / "o.csv").exists()


def test_strain_names_are_read_without_running_predict_py(tmp_path):
    make_fake_apex(tmp_path / "apex")
    names = ra.strain_names(str(tmp_path / "apex"))
    assert len(names) == 34 and names[0] == "E. coli 0" and sum(n.startswith("E. coli") for n in names) == 4
