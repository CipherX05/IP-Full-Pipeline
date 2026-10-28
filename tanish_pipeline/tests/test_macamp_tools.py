"""Module 1 tool wrappers of the MAC-AMP port with the external programs faked (subprocess), plus ProtParam and the Evaluator orchestration.
Real runs of the programs are in scripts/check_real_tools.py."""
import io
import json
import os
import re
import subprocess
import sys
import types
import numpy as np
import pandas as pd
import pytest
from ampdesign.macamp_port import boundary, evaluation_service as es
from ampdesign.macamp_port.evaluation_biopython import biopython_protein_analysis


def done(cmd, code=0, out="", err=""):
    return subprocess.CompletedProcess(cmd, code, out, err)


# ---------------------------------------------------------------- ProtParam summary (as build_peptide_json's "prop" source)
def test_protparam_summary():
    res = json.loads(biopython_protein_analysis(["GG", "KWKLFKKIGAVLKVL"]))["biopython_protein_analysis"]
    gg, k = res
    assert gg["sequence"] == "GG" and gg["molecular_weight"] == pytest.approx(132.1179, abs=1e-3)
    # fractions as upstream's get_amino_acids_percent() gave them (Biopython 1.88's property is in percent: 100.0)
    assert gg["amino_acids_percent"]["G"] == 1.0 and gg["amino_acids_percent"]["A"] == 0.0 and gg["flexibility"] == []   # 2 < the 9-residue window
    assert k["amino_acids_percent"]["K"] == pytest.approx(5 / 15) and sum(k["amino_acids_percent"].values()) == pytest.approx(1.0)
    assert set(gg) == {"sequence", "molecular_weight", "aromaticity", "instability_index", "flexibility", "isoelectric_point", "gravy",
                       "charge_at_pH_7.4", "secondary_structure_fraction", "amino_acids_percent"}
    assert k["charge_at_pH_7.4"] == pytest.approx(4.5449, abs=1e-3) and k["gravy"] == pytest.approx(0.54, abs=1e-6)
    assert 0 < len(k["flexibility"]) < 15                          # one value per 9-residue window (the exact count is Biopython's)


def test_protparam_error_record_for_a_bad_sequence():
    res = json.loads(biopython_protein_analysis(["A1A"]))["biopython_protein_analysis"]
    assert res[0]["sequence"] == "A1A" and "error" in res[0]


def test_protparam_accepts_a_string_argument_like_upstream():
    assert json.loads(biopython_protein_analysis("['GG']"))["biopython_protein_analysis"][0]["sequence"] == "GG"


# ---------------------------------------------------------------- Macrel
def test_macrel_in_process_path_uses_the_packaged_predictor(monkeypatch):
    seen = {}
    fake = types.ModuleType("ampdesign.macamp_port.predictor")
    fake.macrel_predictor = lambda seqs, model: (seen.update(seqs=list(seqs), model=model) or [0.25 * (i + 1) for i in range(len(seqs))])
    monkeypatch.setitem(sys.modules, "ampdesign.macamp_port.predictor", fake)
    monkeypatch.setattr(es.gzip, "open", lambda p, mode: io.BytesIO(b""))
    monkeypatch.setattr(es.pickle, "load", lambda f: "MODEL")
    monkeypatch.delenv("AMPTOOLS_PYTHON", raising=False)
    assert es.macrel_predict(["AAA", "KKK"]) == [0.25, 0.5]
    assert seen == {"seqs": ["AAA", "KKK"], "model": "MODEL"}


def test_macrel_venv_path_goes_through_the_runner(monkeypatch):
    calls = []
    def fake_run(cmd, **kw):
        calls.append((cmd, kw))
        return done(cmd, 0, json.dumps([0.9, 0.1]))
    monkeypatch.setattr(es.subprocess, "run", fake_run)
    out = es.macrel_predict(["AAA", "KKK"], python_exe="C:/venv/Scripts/python.exe")
    assert out == [0.9, 0.1]
    cmd, kw = calls[0]
    assert cmd[0] == "C:/venv/Scripts/python.exe" and cmd[1].endswith("_macrel_runner.py")
    assert json.loads(kw["input"]) == {"seqs": ["AAA", "KKK"], "model_path": es.DEFAULT_MACREL_MODEL}


def test_macrel_failure_returns_upstreams_json_string(monkeypatch):
    monkeypatch.setattr(es.subprocess, "run", lambda cmd, **kw: done(cmd, 1, "", "ValueError: node array from the pickle has an incompatible dtype"))
    out = es.macrel_predict(["AAA"], python_exe="x")
    assert isinstance(out, str) and "incompatible dtype" in json.loads(out)[0]["error"]


def test_macrel_string_argument_is_parsed_like_upstream(monkeypatch):
    monkeypatch.setattr(es.subprocess, "run", lambda cmd, **kw: done(cmd, 0, "[0.5]"))
    assert es.macrel_predict("['AAA']", python_exe="x") == [0.5]
    assert "error" in es.macrel_predict("not a list", python_exe="x")[0]


# ---------------------------------------------------------------- ToxinPred3
def fake_toxinpred(monkeypatch, scores, code=0, record=None):
    def fake_run(cmd, shell=False, check=False, cwd=None, env=None, **kw):
        if record is not None:
            record.update(cmd=cmd, cwd=cwd, env=env)
        m = re.search(r"-i (\S+) -o (\S+) -m (\d+) -t (\S+)", cmd)
        fa, out = m.group(1), m.group(2)
        if record is not None:
            record["fasta"] = open(fa).read()
        if code:
            raise subprocess.CalledProcessError(code, cmd, output="out", stderr="perl: command not found")
        pd.DataFrame({"Subject": [f"seq{i}" for i in range(len(scores))], "Hybrid Score": scores,
                      "Prediction": ["Toxin"] * len(scores)}).to_csv(out, index=False)
        return done(cmd)
    monkeypatch.setattr(es.subprocess, "run", fake_run)


def test_toxinpred3_uses_model_2_threshold_0_38_and_returns_hybrid_scores(monkeypatch, tmp_path):
    rec = {}
    fake_toxinpred(monkeypatch, [0.11, 0.62], record=rec)
    monkeypatch.setenv("TOXINPRED3_CMD", "C:/venv/Scripts/toxinpred3.exe")
    monkeypatch.setenv("AMP_TOOLS_PATH", "C:/perl/bin")
    out = es.toxinpred3_predict(["KWKLFKKIGAVLKVL", "GIGKFLHSAKKFGKAFVGEIMNS"])
    assert out == [0.11, 0.62]
    assert "toxinpred3.exe -i " in rec["cmd"] and "-m 2 -t 0.38" in rec["cmd"]
    assert rec["env"]["PATH"].startswith("C:/perl/bin" + os.pathsep)
    assert rec["cwd"] and os.path.abspath(rec["cwd"]) != os.path.abspath(os.getcwd())          # private temp folder, not the project folder
    assert "KLFKFFKDLLGKFLG" not in rec["fasta"]                                               # no dummy when every peptide has >= 10 residues


def test_toxinpred3_appends_the_standard_peptide_for_short_sequences(monkeypatch):
    rec = {}
    fake_toxinpred(monkeypatch, [0.3, 0.4, 0.5], record=rec)       # 2 peptides + the dummy's row
    out = es.toxinpred3_predict(["KWKLF", "KWKLFKKIGAVLKVL"])
    assert out == [0.3, 0.4]                                       # the dummy's score is dropped
    assert rec["fasta"].strip().endswith(">seq2\nKLFKFFKDLLGKFLG")


def test_toxinpred3_missing_rows_get_the_minus_one_fallback(monkeypatch):
    fake_toxinpred(monkeypatch, [0.3])
    assert es.toxinpred3_predict(["AAAAAAAAAA", "CCCCCCCCCC"]) == [0.3, -1.0]


def test_toxinpred3_failure_returns_upstreams_json_string(monkeypatch):
    fake_toxinpred(monkeypatch, [], code=1)
    out = es.toxinpred3_predict(["AAAAAAAAAA"])
    assert isinstance(out, str) and "toxinpred3_predict" in json.loads(out)


def test_toxinpred3_temp_files_are_removed(monkeypatch):
    seen = {}
    def fake_run(cmd, **kw):
        m = re.search(r"-i (\S+) -o (\S+)", cmd); seen.update(i=m.group(1), o=m.group(2))
        pd.DataFrame({"Hybrid Score": [0.2]}).to_csv(seen["o"], index=False)
        return done(cmd)
    monkeypatch.setattr(es.subprocess, "run", fake_run)
    es.toxinpred3_predict(["AAAAAAAAAA"])
    assert not os.path.exists(seen["i"]) and not os.path.exists(seen["o"])


# ---------------------------------------------------------------- OmegaFold (kept as an option)
def pdb_lines(bfactors):
    lines = []
    for i, b in enumerate(bfactors, start=1):
        lines.append("ATOM  %5d  CA  ALA A%4d    %8.3f%8.3f%8.3f%6.2f%6.2f           C  " % (i, i, float(i), 0.0, 0.0, 1.0, b))
    return "\n".join(lines) + "\nEND\n"


def test_extract_plddt_from_pdb_is_the_mean_b_factor(tmp_path):
    p = tmp_path / "a.pdb"
    p.write_text(pdb_lines([80.0, 90.0]))
    assert es.extract_plddt_from_pdb(str(p)) == pytest.approx(85.0)
    e = tmp_path / "empty.pdb"; e.write_text("END\n")
    assert es.extract_plddt_from_pdb(str(e)) == -1.0


def test_omegafold_predict_returns_plddt_on_a_0_1_scale(monkeypatch, tmp_path):
    cmds = []
    def fake_run(cmd, **kw):
        cmds.append(cmd)
        out_dir = cmd[-1]
        os.makedirs(out_dir, exist_ok=True)
        open(os.path.join(out_dir, "q.pdb"), "w").write(pdb_lines([80.0, 90.0] if "query_0" in cmd[-2] else [50.0]))
        return done(cmd)
    monkeypatch.setattr(es.subprocess, "run", fake_run)
    monkeypatch.setenv("OMEGAFOLD_EXE", "omegafold-x")
    out = es.omegafold_predict(["AAAA", "CCCC"], tmp_dir=str(tmp_path))
    assert out == [0.85, 0.5]                                       # round(mean b-factor / 100, 4)
    assert cmds[0][:3] == ["omegafold-x", "--model", "2"]


def test_omegafold_failure_gives_zero_like_upstream(monkeypatch, tmp_path):
    def boom(cmd, **kw): raise subprocess.CalledProcessError(2, cmd, output="o", stderr="CUDA out of memory")
    monkeypatch.setattr(es.subprocess, "run", boom)
    assert es.omegafold_predict(["AAAA"], tmp_dir=str(tmp_path)) == [0.0]


# ---------------------------------------------------------------- Foldseek
def test_wsl_path_translation():
    assert es._wsl_path(r"C:\Users\x\f.pdb") == "/mnt/c/Users/x/f.pdb"
    assert es._wsl_path("D:/data/ref") == "/mnt/d/data/ref"
    assert es._wsl_path("relative/p") == "relative/p" and es._wsl_path("--threads") == "--threads"


def test_foldseek_command_prefix(monkeypatch):
    monkeypatch.delenv("FOLDSEEK_WSL", raising=False); monkeypatch.delenv("FOLDSEEK_EXE", raising=False)
    assert es._foldseek_cmd(["easy-search", "a"]) == ["foldseek", "easy-search", "a"]
    monkeypatch.setenv("FOLDSEEK_WSL", "1"); monkeypatch.setenv("FOLDSEEK_EXE", "/home/u/foldseek/bin/foldseek")
    assert es._foldseek_cmd(["easy-search", r"C:\q.pdb", "--threads", "2"]) == [
        "wsl", "-d", "Ubuntu", "--", "/home/u/foldseek/bin/foldseek", "easy-search", "/mnt/c/q.pdb", "--threads", "2"]


def fake_foldseek(monkeypatch, tsv_by_query, code=0, record=None):
    def fake_run(cmd, **kw):
        if record is not None:
            record.append(cmd)
        if code:
            raise subprocess.CalledProcessError(code, cmd, output="", stderr="Error: database not found")
        qpdb, tsv = cmd[2], cmd[4]
        text = tsv_by_query(os.path.basename(qpdb))
        if text is not None:
            open(tsv, "w").write(text)
        return done(cmd)
    monkeypatch.setattr(es.subprocess, "run", fake_run)


def test_foldseek_compare_with_supplied_structures(monkeypatch, tmp_path):
    q0, q1, q2 = (tmp_path / f"q{i}.pdb" for i in range(3))
    q0.write_text("x"); q1.write_text("x")
    rec = []
    # query 0: top hit e=1e-6, tm 0.5, fident 0.4 -> 0.548 (see test_macamp_scores) ; query 1: no output file (no match) ; query 2: no structure
    fake_foldseek(monkeypatch, lambda name: "q0\tt1\t1e-06\t0.5\t0.4\t1\t1\nq0\tt2\t1\t0.1\t0.1\t1\t1\n" if name == "q0.pdb" else None, record=rec)
    monkeypatch.delenv("FOLDSEEK_WSL", raising=False)
    out = es.foldseek_compare(["AAAA", "CCCC", "DDDD"], str(tmp_path / "ref"), str(tmp_path / "tmp"), query_pdbs=[str(q0), str(q1), None])
    assert out == [0.548, 0.0, 0.0]
    cmd = rec[0]
    assert cmd[:2] == ["foldseek", "easy-search"] and cmd[3] == str(tmp_path / "ref")
    assert cmd[cmd.index("--format-output") + 1] == "query,target,evalue,alntmscore,fident,qcov,tcov"
    assert cmd[cmd.index("--exhaustive-search") + 1] == "1" and cmd[cmd.index("-s") + 1] == "12" and cmd[cmd.index("--prefilter-mode") + 1] == "1"
    assert len(rec) == 2                                             # no call for the sequence without a structure


def test_foldseek_compare_reads_inf_and_nan_as_upstream(monkeypatch, tmp_path):
    q = tmp_path / "q.pdb"; q.write_text("x")
    fake_foldseek(monkeypatch, lambda name: "q\tt\tinf\tnan\t\t1\t1\n")
    out = es.foldseek_compare(["AAAA"], "ref", str(tmp_path / "t"), query_pdbs=[str(q)])
    # evalue inf -> 1.0 ; tm nan -> 0.0 ; fident "" -> 0.0 :  e_bonus = (0 + 2) / 8 = 0.25 ;  0.10 * 1 (coverage) + 0.10 * 0.25 = 0.125
    assert out == [0.125]


def test_foldseek_failure_gives_zero_not_an_exception(monkeypatch, tmp_path):
    q = tmp_path / "q.pdb"; q.write_text("x")
    fake_foldseek(monkeypatch, lambda name: None, code=1)
    assert es.foldseek_compare(["AAAA"], "ref", str(tmp_path / "t"), query_pdbs=[str(q)]) == [0.0]


def test_foldseek_compare_without_supplied_structures_folds_with_omegafold(monkeypatch, tmp_path):
    seen = []
    def fake_run(cmd, **kw):
        seen.append(cmd[0])
        if cmd[0] == "omegafold":
            os.makedirs(cmd[-1], exist_ok=True); open(os.path.join(cmd[-1], "q.pdb"), "w").write("x")
        else:
            open(cmd[4], "w").write("q\tt\t1e-6\t2\t1\t1\t1\n")
        return done(cmd)
    monkeypatch.setattr(es.subprocess, "run", fake_run)
    monkeypatch.delenv("OMEGAFOLD_EXE", raising=False); monkeypatch.delenv("FOLDSEEK_WSL", raising=False); monkeypatch.delenv("FOLDSEEK_EXE", raising=False)
    out = es.foldseek_compare(["AAXA"], "ref", str(tmp_path / "t"))
    assert seen == ["omegafold", "foldseek"] and out == [1.0]
    assert open(os.path.join(str(tmp_path / "t"), "query_0.fa")).read() == ">query0\nAAGA\n"        # X -> G, as upstream


# ---------------------------------------------------------------- Evaluator
class FakeReg:
    def predict(self, seqs): return np.array([1.0 if s.startswith("K") else -1.0 for s in seqs])


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.setattr(boundary, "molecular_weight", lambda s: 2000.0)
    boundary.set_regressor(FakeReg())
    yield
    boundary.set_regressor(None)


def patch_tools(monkeypatch, **over):
    base = dict(toxinpred3_predict=lambda seqs: [0.1] * len(seqs), macrel_predict=lambda seqs, model_path=None: [0.8] * len(seqs),
                foldseek_compare=lambda seqs, ref_pdb_path, tmp_dir, query_pdbs=None: [0.3] * len(seqs),
                omegafold_predict=lambda seqs, tmp_dir: [0.7] * len(seqs))
    base.update(over)
    for k, v in base.items():
        monkeypatch.setattr(es, k, v)


def test_evaluator_needs_a_regressor():
    boundary.set_regressor(None)
    with pytest.raises(RuntimeError, match="regressor"):
        es.Evaluator()


def test_evaluator_run_and_parse(monkeypatch, tools, tmp_path):
    patch_tools(monkeypatch)
    ev = es.Evaluator(ref_pdb_path="ref", structure="omegafold", workspace_dir=str(tmp_path))
    outs = ev.get_evaluation_outputs_from_agent(["KKLLKKLLKK", "DDEEGGSSTT"])
    evaluation_result, phys, tox, amp, struct, sim, mic_score, mic_original = outs
    assert amp == [0.8, 0.8] and tox == [0.1, 0.1] and struct == [0.7, 0.7] and sim == [0.3, 0.3]
    # regressor says pMIC +1 / -1 ; MW 2000 : MIC = 10^-1 uM = 0.1 uM = 0.2 ug/mL ; 10 uM = 20 ug/mL ; Hill 1/1.2 and 1/21
    assert mic_original == pytest.approx([0.2, 20.0]) and list(mic_score) == pytest.approx([1 / 1.2, 1 / 21])
    peps = ev.parse_batch_evaluation(evaluation_result)
    assert set(peps[0]) == {"sequence", "physicochemical_propertie", "amp_score", "toxicity_score", "plddt_score", "similarity_score",
                            "mic_score", "mic_original"}
    assert peps[0]["sequence"] == "KKLLKKLLKK" and peps[1]["amp_score"] == 0.8 and peps[0]["physicochemical_propertie"]["sequence"] == "KKLLKKLLKK"


def test_a_tool_that_returns_a_json_string_counts_as_failed_not_as_characters(monkeypatch, tools, tmp_path):
    patch_tools(monkeypatch, toxinpred3_predict=lambda seqs: json.dumps({"toxinpred3_predict": []}),
                macrel_predict=lambda seqs, model_path=None: json.dumps([{"sequence": "x", "error": "boom"}]))
    ev = es.Evaluator(ref_pdb_path="ref", structure="omegafold", workspace_dir=str(tmp_path))
    cheap = ev.run_cheap_tools(["KKLLKKLLKK", "DDEEGGSSTT"])
    assert cheap["toxicity"] == [-1.0, -1.0] and cheap["antimicrobial_activity"] == [-1.0, -1.0]      # upstream's own fallback value


def test_a_raising_tool_gets_the_minus_one_fallback(monkeypatch, tools, tmp_path):
    def boom(*a, **k): raise FileNotFoundError("foldseek")
    patch_tools(monkeypatch, foldseek_compare=boom, omegafold_predict=boom)
    ev = es.Evaluator(ref_pdb_path="ref", structure="omegafold", workspace_dir=str(tmp_path))
    s = ev.run_structure_tools(["KKLLKKLLKK"])
    assert s["structure_prediction"] == [-1.0] and s["similarity_analysis"] == [-1.0]


def test_missing_template_folder_is_a_failed_foldseek_not_a_crash(monkeypatch, tools, tmp_path):
    patch_tools(monkeypatch)
    ev = es.Evaluator(ref_pdb_path=None, structure="omegafold", workspace_dir=str(tmp_path))
    assert ev.run_structure_tools(["KKLL"])["similarity_analysis"] == [-1.0]


def test_esmfold_structure_files_are_handed_to_foldseek(monkeypatch, tools, tmp_path):
    from ampdesign.macamp_port import esmfold_structure as ef
    monkeypatch.setattr(ef, "esmfold_predict", lambda seqs, tmp_dir: (
        [os.makedirs(os.path.dirname(ef.pdb_path(tmp_dir, i)), exist_ok=True) or open(ef.pdb_path(tmp_dir, i), "w").write("x") for i in range(len(seqs) - 1)],
        [0.8] * len(seqs))[1])
    got = {}
    patch_tools(monkeypatch, foldseek_compare=lambda seqs, ref_pdb_path, tmp_dir, query_pdbs=None: got.update(q=query_pdbs) or [0.2] * len(seqs))
    ev = es.Evaluator(ref_pdb_path="ref", structure="esmfold", workspace_dir=str(tmp_path))
    out = ev.run_structure_tools(["AAAA", "CCCC"])
    assert out["structure_prediction"] == [0.8, 0.8]
    assert got["q"][0].endswith(os.path.join("query_pdb_0", "query0.pdb")) and got["q"][1] is None      # the second one "failed" to write a file


# ---------------------------------------------------------------- the ESMFold thin version (tiny random model: plumbing only)
def test_esmfold_predict_on_a_tiny_random_model(tmp_path):
    torch = pytest.importorskip("torch"); tr = pytest.importorskip("transformers")
    try:
        tok = tr.AutoTokenizer.from_pretrained("facebook/esmfold_v1")
    except Exception:
        pytest.skip("esmfold_v1 tokenizer not available (offline)")
    from ampdesign.macamp_port import esmfold_structure as ef
    trunk = {"num_blocks": 2, "sequence_state_dim": 64, "pairwise_state_dim": 16, "pairwise_head_width": 4, "position_bins": 4,
             "structure_module": {"sequence_dim": 384, "pairwise_dim": 128, "ipa_dim": 16, "resnet_dim": 128, "num_heads_ipa": 4, "num_qk_points": 4,
                                  "num_v_points": 8, "dropout_rate": 0.1, "num_blocks": 2, "num_transition_layers": 1, "num_resnet_blocks": 2,
                                  "num_angles": 7, "trans_scale_factor": 10, "epsilon": 1e-8, "inf": 1e5}}
    cfg = tr.EsmConfig(vocab_size=33, hidden_size=64, pad_token_id=1, num_hidden_layers=2, num_attention_heads=4, intermediate_size=37,
                       max_position_embeddings=512, is_folding_model=True, esmfold_config={"trunk": trunk, "embed_aa": True, "bypass_lm": False,
                                                                                         "lddt_head_hid_dim": 16},
                       vocab_list=list(tr.models.esm.configuration_esm.get_default_vocab_list()))
    torch.manual_seed(0)
    ef._CACHE.clear(); ef._CACHE.update(tok=tok, model=tr.EsmForProteinFolding(cfg).eval(), dev="cpu")
    try:
        seqs = ["KWKLFKKIGAVLKVL", "GIGKFLHSAK"]
        out = ef.esmfold_predict(seqs, tmp_dir=str(tmp_path))
        assert len(out) == 2 and all(0.0 < v <= 1.0 for v in out)                     # 0-1 scale, 4 decimals
        assert all(round(v, 4) == v for v in out)
        files = ef.esmfold_pdb_files(str(tmp_path), 2)
        assert all(f and os.path.exists(f) for f in files) and open(files[0]).read().count(" CA ") == 15
    finally:
        ef._CACHE.clear()


# ---------------------------------------------------------------- real Macrel, only where AMPTOOLS_PYTHON names a venv that has it
VENV_PY = os.environ.get("AMPTOOLS_PYTHON")                     # no default path: the venv (macrel + scikit-learn 1.2.2) is set up by the user


@pytest.mark.skipif(not VENV_PY or not os.path.isfile(VENV_PY),
                    reason="AMPTOOLS_PYTHON is not set (or is not a file): set it to the python.exe of a venv with macrel and scikit-learn 1.2.2 to run the real-Macrel test")
def test_real_macrel_in_the_venv_gives_the_values_seen_when_it_was_set_up():
    seqs = ["KWKLFKKIGAVLKVL", "GIGKFLHSAKKFGKAFVGEIMNS", "FLPLLAGLAANFLPKIFCKITRKC", "DDEEGGSSTT", "RRIRRPRLPRPRVPRPRI"]
    out = es.macrel_predict(seqs, python_exe=VENV_PY)
    assert isinstance(out, list), out
    assert out == pytest.approx([0.9703, 1.0, 0.9703, 0.1386, 0.5545], abs=1e-3)
    assert out[0] > out[3]
