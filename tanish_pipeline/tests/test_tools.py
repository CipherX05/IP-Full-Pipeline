import os, re, subprocess
import numpy as np, pandas as pd, pytest
from ampdesign import tools


# ---------------------------------------------------------------- pLDDT
def test_mean_plddt_averages_only_existing_atoms():
    p = np.full((1, 2, 37), 0.1); m = np.zeros((1, 2, 37)); m[..., :5] = 1; p[..., :5] = 0.9
    assert tools.mean_plddt(p, m) == pytest.approx(90.0)
    assert p.mean() * 100 == pytest.approx(20.81, abs=0.01)     # the old plain mean over all 37 slots: 5 x 0.9 + 32 x 0.1, far from 90


def test_mean_plddt_without_mask_uses_the_ca_slot():
    p = np.zeros((1, 3, 37)); p[..., 1] = 0.8
    assert tools.mean_plddt(p) == pytest.approx(80.0)


def test_mean_plddt_leaves_a_percent_scale_alone():
    p = np.zeros((1, 2, 37)); m = np.zeros((1, 2, 37)); m[..., :4] = 1; p[..., :4] = 85.0
    assert tools.mean_plddt(p, m) == pytest.approx(85.0)


def test_esmfold_tool_plddt_and_pdb_on_a_tiny_random_model(tmp_path):
    """Exercises the tool's own call path (tokenizer -> forward -> masked pLDDT -> PDB file). Random weights: plumbing only."""
    torch = pytest.importorskip("torch"); tr = pytest.importorskip("transformers")
    try:
        tok = tr.AutoTokenizer.from_pretrained("facebook/esmfold_v1")      # tokenizer files only, a few KB
    except Exception:
        pytest.skip("esmfold_v1 tokenizer not available (offline)")
    trunk = {"num_blocks": 2, "sequence_state_dim": 64, "pairwise_state_dim": 16, "pairwise_head_width": 4, "position_bins": 4,
             "structure_module": {"sequence_dim": 384, "pairwise_dim": 128, "ipa_dim": 16, "resnet_dim": 128, "num_heads_ipa": 4,
                                  "num_qk_points": 4, "num_v_points": 8, "dropout_rate": 0.1, "num_blocks": 2, "num_transition_layers": 1,
                                  "num_resnet_blocks": 2, "num_angles": 7, "trans_scale_factor": 10, "epsilon": 1e-8, "inf": 1e5}}
    cfg = tr.EsmConfig(vocab_size=33, hidden_size=64, pad_token_id=1, num_hidden_layers=2, num_attention_heads=4, intermediate_size=37,
                       max_position_embeddings=512, is_folding_model=True,
                       esmfold_config={"trunk": trunk, "embed_aa": True, "bypass_lm": False, "lddt_head_hid_dim": 16},
                       vocab_list=list(tr.models.esm.configuration_esm.get_default_vocab_list()))
    torch.manual_seed(0)
    tool = tools.ESMFoldTool(device="cpu", pdb_dir=str(tmp_path / "pdb"))
    tool._model, tool.tok, tool._dev = tr.EsmForProteinFolding(cfg).eval(), tok, "cpu"
    seqs = ["KWKLFKKIGAVLKVL", "GIGKFLHSAK"]
    res = tool.run(seqs)
    assert list(res.index) == seqs and res["plddt"].between(0, 100).all()
    for s in seqs:
        text = (tmp_path / "pdb" / tools.pdb_filename(s)).read_text(encoding="utf-8")
        assert text.count(" CA ") == len(s)


# ---------------------------------------------------------------- external commands (subprocess and PATH lookup are faked)
def _done(cmd, code=0, err=""):
    return subprocess.CompletedProcess(cmd, code, "", err)


def test_command_tool_reads_the_probability_column(monkeypatch):
    monkeypatch.setattr(tools.shutil, "which", lambda exe: "/fake/" + exe)
    def fake_run(cmd, **kw):
        out = re.search(r"OUT=(\S+)", cmd).group(1)
        pd.DataFrame({"Sequence": ["AAKK", "GGLL"], "Prob": [0.9, 0.2]}).to_csv(os.path.join(out, "res.csv"), index=False)
        return _done(cmd)
    monkeypatch.setattr(tools.subprocess, "run", fake_run)
    t = tools.CommandTool("amp_prob", "tool IN={fasta} OUT={out}", "{out}/res.csv", "Sequence", "Prob")
    r = t.run(["GGLL", "AAKK", "WWWW"])
    assert r.loc["AAKK", "amp_prob"] == 0.9 and r.loc["GGLL", "amp_prob"] == 0.2 and np.isnan(r.loc["WWWW", "amp_prob"])


def test_command_tool_failure_carries_stderr(monkeypatch):
    monkeypatch.setattr(tools.shutil, "which", lambda exe: "/fake/" + exe)
    monkeypatch.setattr(tools.subprocess, "run", lambda cmd, **kw: _done(cmd, 2, "boom: bad flag"))
    t = tools.CommandTool("tox_prob", "tool {fasta} {out}", "{out}/x.csv", "Sequence", "Score")
    with pytest.raises(RuntimeError, match="boom: bad flag"):
        t.run(["AAKK"])


def test_command_tool_wrong_column_name_is_explained(monkeypatch):
    monkeypatch.setattr(tools.shutil, "which", lambda exe: "/fake/" + exe)
    def fake_run(cmd, **kw):
        out = re.search(r"OUT=(\S+)", cmd).group(1)
        pd.DataFrame({"seq": ["AAKK"], "p": [0.5]}).to_csv(os.path.join(out, "res.csv"), index=False)
        return _done(cmd)
    monkeypatch.setattr(tools.subprocess, "run", fake_run)
    t = tools.CommandTool("amp_prob", "tool OUT={out}", "{out}/res.csv", "Sequence", "Prob")
    with pytest.raises(RuntimeError, match="not in the output"):
        t.run(["AAKK"])


def test_command_tool_missing_program_gives_nan_not_an_error(monkeypatch):
    monkeypatch.setattr(tools.shutil, "which", lambda exe: None)
    r = tools.CommandTool("amp_prob", "nosuchtool {fasta}", "{out}/x", "Sequence", "Prob").run(["AAKK"])
    assert np.isnan(r.loc["AAKK", "amp_prob"])


# ---------------------------------------------------------------- Foldseek
A, B, C = "KKLLKKLLKK", "GIGKFLHSAK", "AAAAAAAAAA"


def _foldseek_setup(tmp_path, monkeypatch, hits_text, code=0, err=""):
    pdb, ref = tmp_path / "pdb", tmp_path / "ref"
    pdb.mkdir(); ref.mkdir()
    for s in (A, B):
        (pdb / tools.pdb_filename(s)).write_text("ATOM", encoding="utf-8")        # C has no structure on purpose
    seen = {}
    monkeypatch.setattr(tools.shutil, "which", lambda exe: "/fake/" + exe)
    def fake_run(cmd, **kw):
        seen["cmd"], seen["queries"] = cmd, sorted(os.listdir(cmd[2]))
        with open(cmd[4], "w", encoding="utf-8") as f:
            f.write(hits_text)
        return _done(cmd, code, err)
    monkeypatch.setattr(tools.subprocess, "run", fake_run)
    return tools.FoldseekTool(str(ref), str(pdb)), seen


def test_foldseek_takes_the_best_hit_per_candidate(tmp_path, monkeypatch):
    qa = tools.pdb_filename(A)[:-4]
    t, seen = _foldseek_setup(tmp_path, monkeypatch,
                              f"{qa}.pdb\tref1.pdb\t1e-3\t0.40\t0.20\t1\t1\n{qa}.pdb_A\tref2.pdb\t1e-5\t0.70\t0.30\t1\t1\n")
    r = t.run([A, B, C])
    assert r.loc[A, "fs_tm"] == pytest.approx(0.70) and r.loc[A, "fs_fident"] == pytest.approx(0.30)
    assert np.isnan(r.loc[B, "fs_tm"]) and np.isnan(r.loc[C, "fs_tm"])              # no hit / no structure -> NaN, never 0
    assert seen["queries"] == sorted(tools.pdb_filename(s) for s in (A, B))          # only the candidates with a structure are queried
    cmd = seen["cmd"]
    assert cmd[:2] == ["foldseek", "easy-search"] and cmd[3] == str(tmp_path / "ref")
    assert cmd[cmd.index("--format-output") + 1] == "query,target,evalue,alntmscore,fident,qcov,tcov"


def test_foldseek_no_hits_is_all_nan(tmp_path, monkeypatch):
    t, _ = _foldseek_setup(tmp_path, monkeypatch, "")
    assert t.run([A, B]).isna().all().all()


def test_foldseek_failure_carries_stderr(tmp_path, monkeypatch):
    t, _ = _foldseek_setup(tmp_path, monkeypatch, "", code=1, err="Error: database not found")
    with pytest.raises(RuntimeError, match="database not found"):
        t.run([A])


def test_foldseek_missing_program_or_target_gives_nan(tmp_path, monkeypatch):
    t, _ = _foldseek_setup(tmp_path, monkeypatch, "")
    monkeypatch.setattr(tools.shutil, "which", lambda exe: None)
    assert t.run([A]).isna().all().all()
    monkeypatch.setattr(tools.shutil, "which", lambda exe: "/fake/" + exe)
    assert tools.FoldseekTool(str(tmp_path / "missing"), str(tmp_path / "pdb")).run([A]).isna().all().all()


def test_pdb_filename_is_stable_and_distinct():
    assert tools.pdb_filename(A) == tools.pdb_filename(A) != tools.pdb_filename(B) and tools.pdb_filename(A).endswith(".pdb")
