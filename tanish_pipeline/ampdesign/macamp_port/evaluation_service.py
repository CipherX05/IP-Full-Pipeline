# Ported from MAC-AMP (https://github.com/CLMFAP/MAC-AMP_v1, MIT licence, see LICENSE_MAC-AMP.txt in this folder).
# Source: Generation_Module/evaluation_service.py: foldseek_similarity_score, foldseek_compare, macrel_predict, extract_plddt_from_pdb,
#         omegafold_predict, toxinpred3_predict, predict_mic, predict_mic_score, class Evaluator (run_evaluation_tools,
#         get_evaluation_outputs_from_agent, parse_batch_evaluation), and the module-level Stage-0 compute_rewards with its helpers
#         clip01 / to01_from_m11 / safe_sigmoid / safe_pow.
#
# Changes (everything else, including every formula, constant and return convention, is unchanged):
#   1. Chinese comments, docstrings, error strings and log lines translated to English; [DEBUG] print() lines became logger.debug.
#   2. Imports are package-relative. torch is imported only where it is used (torch.jit.script is gone: the Stage-0 functions are plain
#      Python with the same arithmetic).
#   3. macrel_predict: imports the packaged predictor.py and AMP.pkl.gz instead of sys.path.append("test_macrel"). If AMPTOOLS_PYTHON is set
#      it runs predictor.py in that venv through _macrel_runner.py (scikit-learn 1.8 cannot load the pickled model; 1.2.2 can).
#   4. toxinpred3_predict: the command comes from TOXINPRED3_CMD (default "toxinpred3"), it runs in a private temp folder (the CLI writes
#      seq.aac, seq.dpc, ... into the current folder), AMP_TOOLS_PATH is added to PATH (the hybrid model calls perl), and the program's
#      stdout/stderr are captured so that a failure shows its own message (upstream let them go to the console).
#   5. omegafold_predict / foldseek_compare: executables come from OMEGAFOLD_EXE / FOLDSEEK_EXE. FOLDSEEK_WSL=1 runs Foldseek through WSL
#      (there is no Windows build) and translates C:\... paths to /mnt/c/... .
#   6. foldseek_compare has one new optional argument, query_pdbs: structures already predicted (e.g. by ESMFold). With None it behaves as
#      upstream and folds every query with OmegaFold itself.
#   7. predict_mic / predict_mic_score: the missing external `predict` module is replaced by our regressor through boundary.py; the
#      function bodies are otherwise upstream's. They work on log10 MIC in ug/mL (LOWER = better); the pMIC conversion is in boundary.py.
#   8. Evaluator: constructor reduced to what is used here (no RL reward switches, no ablation modes, no use_default_reward). It gained
#      run_cheap_tools / run_structure_tools (the same calls as run_evaluation_tools, split so the structure step can run on a shortlist)
#      and a check that a tool's return value is a list of numbers: upstream's tools return a JSON *string* when they fail, which would then be
#      indexed character by character; here that counts as the tool failing and gives upstream's own fallback value, -1.0.
#   9. Evaluator.compute_rewards (the harmonic-mean default reward with RL ablations) is not ported; only the module-level Stage-0
#      compute_rewards is.
import ast
import glob
import gzip
import json
import logging
import math
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

from . import boundary
from .evaluation_biopython import biopython_protein_analysis
from .mic_hill_mapping import hill_score_m0_1_a1_from_logmic

logger = logging.getLogger(__name__)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MACREL_MODEL = os.path.join(HERE, "data", "AMP.pkl.gz")


# ------------------------------------------------------------------ external programs (change 3, 4, 5)
def _tool_env() -> dict:
    env = dict(os.environ)
    extra = os.environ.get("AMP_TOOLS_PATH")
    if extra:
        env["PATH"] = extra + os.pathsep + env.get("PATH", "")
    return env


def _wsl_path(p: str) -> str:
    """C:\\Users\\x\\f -> /mnt/c/Users/x/f ; anything else is returned unchanged."""
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", str(p))
    if not m:
        return str(p)
    return "/mnt/" + m.group(1).lower() + "/" + m.group(2).replace("\\", "/")


def _foldseek_cmd(args: List[str]) -> List[str]:
    exe = os.environ.get("FOLDSEEK_EXE", "foldseek")
    if os.environ.get("FOLDSEEK_WSL"):
        return ["wsl", "-d", os.environ.get("FOLDSEEK_WSL_DISTRO", "Ubuntu"), "--", exe] + [_wsl_path(a) for a in args]
    return [exe] + list(args)


def _quote(exe: str) -> str:
    return f'"{exe}"' if " " in exe else exe


def foldseek_similarity_score(evalue: float,
                              alntmscore: float,
                              fident: float,   # 0..1 (easy-search prints a fraction)
                              qcov: float = None,  # 0..1, optional
                              tcov: float = None  # 0..1, optional
                              ) -> float:
    """
    Short-peptide-friendly combined score:
    - alntmscore: squashed with tanh so it does not saturate too early
    - fident: used directly (0..1)
    - evalue: log scale (the smaller, the closer to 1)
    - coverage: min(qcov, tcov), small weight so a local alignment cannot inflate the score
    """
    # 1) structure score (2.0 is taken as the reference point for "highly similar")
    score_norm = math.tanh(alntmscore) / math.tanh(2.0)   # about 0..1, still discriminates between 1 and 2
    score_norm = max(0.0, min(score_norm, 1.0))
    # 2) sequence identity (0..1), unchanged
    fident_norm = max(0.0, min(float(fident), 1.0))
    # 3) coverage (optional)
    if qcov is not None and tcov is not None:
        cov = max(0.0, min(min(float(qcov), float(tcov)), 1.0))
    else:
        cov = 1.0  # a missing column is not penalised
    # 4) e-value on a log scale: e <= 1e-6 gives ~1; e >= 1e+2 gives ~0
    if evalue is None or evalue <= 0:
        e_bonus = 1.0
    else:
        x = -math.log10(evalue)           # e=1e-6 -> 6, e=1 -> 0, e=100 -> -2
        e_bonus = (x + 2) / 8             # [-2, 6] -> [0, 1]
        e_bonus = max(0.0, min(e_bonus, 1.0))
    # 5) weights (short peptides: sequence identity counts for more)
    w_score, w_fident, w_cov, w_eval = 0.35, 0.45, 0.10, 0.10
    final = (w_score * score_norm +
             w_fident * fident_norm +
             w_cov * cov +
             w_eval * e_bonus)

    return round(final, 3)


def foldseek_compare(
    seqs: List[str],
    ref_pdb_path: str,
    tmp_dir: str = "tmp_foldseek",
    query_pdbs: Optional[List[Optional[str]]] = None,
) -> List[float]:
    """
    Predict the structure of every query with OmegaFold, then compare it with ref_pdb_path (a directory or a single PDB)
    using foldseek easy-search. Returns one similarity_score per query.
    query_pdbs (new, optional): one already-predicted PDB path per query (None = no structure); OmegaFold is then skipped.
    """
    if isinstance(seqs, str):
        try:
            seqs = ast.literal_eval(seqs)
        except (ValueError, SyntaxError):
            return [0.0]

    logger.debug("Function: foldseek_compare(easy-search), Input N=%d", len(seqs))
    os.makedirs(tmp_dir, exist_ok=True)

    def _clean_seq(s: str) -> str:
        s = s.strip().upper()
        return (s.replace("X", "G")
                 .replace("U", "C")
                 .replace("Z", "E")
                 .replace("J", "L")
                 .replace("B", "D")
                 .replace("O", "K"))

    results = []
    for idx, query_seq in enumerate(seqs):
        record = {
            'sequence': query_seq,
            'status': None,
            'result_file': None,
            'preview': None,
            'error': None,
            'top_hit': None,
            'score': None,     # will hold alntmscore
            'evalue': None,
            'fident': None,
            'similarity_score': None
        }

        if query_pdbs is not None:
            query_pdb = query_pdbs[idx]
            if not query_pdb or not os.path.exists(query_pdb):
                record['status'] = 'no_structure_generated'
                record['error'] = 'no structure file was supplied for this sequence'
                results.append(record)
                continue
        else:
            # Step 1: write a FASTA (unusual residues get a light replacement so that OmegaFold can run)
            fasta_path = os.path.join(tmp_dir, f"query_{idx}.fa")
            pdb_out_dir = os.path.join(tmp_dir, f"query_pdb_{idx}")
            os.makedirs(pdb_out_dir, exist_ok=True)
            cleaned = _clean_seq(query_seq)
            with open(fasta_path, 'w') as f:
                f.write(f">query{idx}\n{cleaned}\n")
            # Step 2: run OmegaFold to produce the query PDB
            try:
                _ = subprocess.run(
                    [os.environ.get("OMEGAFOLD_EXE", "omegafold"), "--model", "2", fasta_path, pdb_out_dir],
                    check=True,
                    capture_output=True,
                    text=True
                )
            except subprocess.CalledProcessError as e:
                logger.error("OmegaFold failed (idx=%s): %s", idx, query_seq)
                logger.error("stderr: %s", (e.stderr or "").strip()[:500])
                logger.error("stdout: %s", (e.stdout or "").strip()[:500])
                record['status'] = 'omegafold_failed'
                record['error'] = e.stderr or str(e)
                results.append(record)
                continue

            pdb_files = glob.glob(os.path.join(pdb_out_dir, "*.pdb"))
            if not pdb_files:
                record['status'] = 'no_structure_generated'
                record['error'] = 'OmegaFold did not generate any PDB structure file'
                results.append(record)
                continue
            query_pdb = pdb_files[0]
            # free GPU memory (optional)
            try:
                import torch
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            except Exception:
                pass
        # Step 3: foldseek easy-search (writes a TSV directly)
        tsv_path = os.path.join(tmp_dir, f"foldseek_result_{idx}.tsv")
        try:
            # ref_pdb_path can be a directory or a single PDB file
            proc = subprocess.run(
                _foldseek_cmd(["easy-search",
                               query_pdb,
                               ref_pdb_path,
                               tsv_path,
                               tmp_dir,
                               "--threads", "2",
                               "--format-output", "query,target,evalue,alntmscore,fident,qcov,tcov",
                               "--exhaustive-search", "1",
                               "-s", "12",
                               "--max-seqs", "10000",
                               "--prefilter-mode", "1"]),
                check=True,
                capture_output=True,
                text=True
            )
            if proc.stdout:
                logger.debug("[foldseek stdout idx=%s] %s", idx, proc.stdout[:2000])
            if proc.stderr:
                logger.debug("[foldseek stderr idx=%s] %s", idx, proc.stderr[:2000])
        except subprocess.CalledProcessError as e:
            logger.error("Foldseek easy-search failed (idx=%s): %s", idx, query_seq)
            logger.error("stderr: %s", (e.stderr or "").strip()[:2000])
            logger.error("stdout: %s", (e.stdout or "").strip()[:2000])
            record['status'] = 'foldseek_failed'
            record['error'] = e.stderr or str(e)
            results.append(record)
            continue
        # Step 4: parse the TSV (take the top-1 line)
        try:
            if (not os.path.exists(tsv_path)) or (os.path.getsize(tsv_path) == 0):
                record['status'] = 'no_match'
                record['result'] = 'No significant similarity found.'
                results.append(record)
                continue

            with open(tsv_path, 'r') as f:
                lines = [ln.strip() for ln in f.readlines() if ln.strip()]

            if not lines:
                record['status'] = 'no_match'
                record['result'] = 'No significant similarity found.'
                results.append(record)
                continue

            record['preview'] = lines[:5]
            cols = lines[0].split('\t')  # query, target, evalue, alntmscore, fident
            if len(cols) >= 5:
                record['top_hit'] = cols[1]
                record['evalue'] = float(cols[2]) if cols[2] not in ("", "inf", "nan") else 1.0
                record['score'] = float(cols[3]) if cols[3] not in ("", "inf", "nan") else 0.0
                record['fident'] = float(cols[4]) if cols[4] not in ("", "inf", "nan") else 0.0
                record['similarity_score'] = foldseek_similarity_score(
                    record['evalue'], record['score'], record['fident']
                )
                record['status'] = 'success'
                record['result_file'] = tsv_path
            else:
                record['status'] = 'success_partial'
                record['error'] = f'too few output columns, line content: {lines[0]}'
                record['result_file'] = tsv_path
        except Exception as e:
            record['status'] = 'success_partial'
            record['result_file'] = tsv_path
            record['error'] = f'failed to parse the TSV: {e}'
            logger.error('foldseek_compare(easy-search) parse failure: %s', e)
        results.append(record)

    similarity_scores = [r['similarity_score'] if r['similarity_score'] is not None else 0.0 for r in results]
    logger.debug('foldseek_compare(easy-search) result entries: %s', similarity_scores)
    return similarity_scores


# 3. Macrel antimicrobial-peptide prediction
def _macrel_via_subprocess(python_exe: str, seqs: List[str], model_path: str) -> List[float]:
    runner = os.path.join(HERE, "_macrel_runner.py")
    p = subprocess.run([python_exe, runner], input=json.dumps({"seqs": list(seqs), "model_path": model_path}),
                       capture_output=True, text=True, encoding="utf-8")
    if p.returncode != 0:
        raise RuntimeError(f"macrel runner failed (exit {p.returncode}): {(p.stderr or '').strip()[-800:]}")
    return json.loads(p.stdout)


def macrel_predict(seqs: List[str], model_path: str = DEFAULT_MACREL_MODEL, python_exe: Optional[str] = None) -> str:
    """
    Predict the AMP probability of several sequences with the Macrel model.
    Returns a list of floats; on failure (as upstream) a JSON string of per-sequence errors.
    """
    if isinstance(seqs, str):
        try:
            seqs = ast.literal_eval(seqs)
        except (ValueError, SyntaxError):
            return [{'error': f"cannot parse the string argument as a list: {seqs}"}]

    logger.debug("Function: macrel_predict, Input: %s", seqs)
    python_exe = python_exe or os.environ.get("AMPTOOLS_PYTHON")
    try:
        if python_exe:
            scores = _macrel_via_subprocess(python_exe, seqs, model_path)
        else:
            from .predictor import macrel_predictor
            model = pickle.load(gzip.open(model_path, 'rb'))
            scores = macrel_predictor(seqs, model)
        results = [{'sequence': seq, 'score': float(score)} for seq, score in zip(seqs, scores)]
        scores_list = [r['score'] if 'score' in r else -1.0 for r in results]
        logger.debug("Function: macrel_predict result entries: %s", scores_list)
        return scores_list
    except Exception as e:

        results = [{'sequence': seq, 'error': str(e)} for seq in seqs]
        return json.dumps(results)


def extract_plddt_from_pdb(pdb_file: str) -> float:
    """
    Mean pLDDT from a PDB file (assumes pLDDT is stored in the B-factor field).
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("predicted", pdb_file)
    b_factors = [
        atom.get_bfactor()
        for model in structure
        for chain in model
        for residue in chain
        for atom in residue
    ]
    if b_factors:
        return sum(b_factors) / len(b_factors)
    else:
        return -1.0  # could not obtain a valid pLDDT


# 4. OmegaFold structure prediction

def omegafold_predict(seqs: List[str], tmp_dir: str = "tmp_omegafold") -> str:
    """
    Predict several structures with OmegaFold and return the pLDDT of each (0-1; the PDB path is in the per-sequence record).
    On failure only the error is logged.
    """
    if isinstance(seqs, str):
        try:
            seqs = ast.literal_eval(seqs)
        except (ValueError, SyntaxError):
            return [{'error': f"cannot parse the string argument as a list: {seqs}"}]

    os.makedirs(tmp_dir, exist_ok=True)
    results = []

    for idx, seq in enumerate(seqs):
        fasta_path = os.path.join(tmp_dir, f"query_{idx}.fa")
        pdb_out_dir = os.path.join(tmp_dir, f"query_pdb_{idx}")

        with open(fasta_path, 'w') as f:
            f.write(f">query{idx}\n{seq}\n")

        command = [os.environ.get("OMEGAFOLD_EXE", "omegafold"), "--model", "2", fasta_path, pdb_out_dir]

        try:
            result = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True
            )
        except subprocess.CalledProcessError as e:
            logger.error("OmegaFold failed (sequence idx=%s): %s", idx, seq)
            logger.error("stderr: %s", e.stderr.strip())
            logger.error("stdout: %s", e.stdout.strip())
            results.append({'sequence': seq, 'error': f'OmegaFold failed with return code {e.returncode}'})
            continue
        except Exception as e:
            results.append({'sequence': seq, 'error': f'OmegaFold exception: {e}'})
            continue

        pdb_files = glob.glob(os.path.join(pdb_out_dir, "*.pdb"))
        if not pdb_files:
            results.append({'sequence': seq, 'error': 'No PDB file generated by OmegaFold'})
            continue

        pdb_file = pdb_files[0]
        plddt_score = extract_plddt_from_pdb(pdb_file)
        results.append({
            'sequence': seq,
            'pdb_file': pdb_file,
            'plddt': round(plddt_score / 100.0, 4)
        })
        try:
            import torch
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass

    plddts = [r['plddt'] if 'plddt' in r else 0.0 for r in results]
    logger.debug("Function: omegafold_predict result entries: %s", plddts)
    return plddts


# 5. ToxinPred3 toxicity prediction
def toxinpred3_predict(seqs: List[str], model: int = 2, threshold: float = 0.38) -> str:
    """
    Predict the toxicity of several sequences with the toxinpred3 command line. All sequences go into one FASTA file and are
    predicted in one batch. If an input sequence is too short, a standard long peptide is appended so that feature extraction does not fail.
    """
    if isinstance(seqs, str):
        try:
            seqs = ast.literal_eval(seqs)
        except (ValueError, SyntaxError):
            return [{'error': f"cannot parse the string argument as a list: {seqs}"}]

    logger.debug("Function: toxinpred3_predict, Input: %s", seqs)
    # If there are short sequences, append a standard peptide to avoid feature-extraction errors
    seqs_for_pred = list(seqs)
    need_dummy = any(len(seq) < 10 for seq in seqs)
    if need_dummy:
        seqs_for_pred.append("KLFKFFKDLLGKFLG")
    with tempfile.NamedTemporaryFile(mode='w', suffix='.fa', delete=False) as input_file:
        for i, s in enumerate(seqs_for_pred):
            input_file.write(f">seq{i}\n{s}\n")
        input_path = input_file.name
    with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as output_file:
        output_path = output_file.name
    try:
        cmd = f"{_quote(os.environ.get('TOXINPRED3_CMD', 'toxinpred3'))} -i {input_path} -o {output_path} -m {model} -t {threshold}"
        with tempfile.TemporaryDirectory(prefix="toxinpred3_") as workdir:
            subprocess.run(cmd, shell=True, check=True, cwd=workdir, env=_tool_env(), capture_output=True, text=True)
        df = pd.read_csv(output_path)
        results = []
        for i, seq in enumerate(seqs):
            # if the table has too few rows, return an empty dict
            if i < len(df):
                result = df.iloc[i].to_dict()
            else:
                result = {}
            result['sequence'] = seq
            results.append(result)
        scores = [r.get("Hybrid Score", -1.0) for r in results]
        logger.debug("Function: toxinpred3_predict result entries: %s", scores)
        return scores

    except Exception as e:
        logger.error("Command failed!")
        if hasattr(e, 'returncode'):
            logger.error("Return code: %s", e.returncode)
        if hasattr(e, 'cmd'):
            logger.error("Command: %s", e.cmd)
        if hasattr(e, 'stdout'):
            logger.error("stdout: %s", e.stdout)
        if hasattr(e, 'stderr'):
            logger.error("stderr: %s", e.stderr)
        results = [{'sequence': seq, 'error': str(e)} for seq in seqs]
        return json.dumps({"toxinpred3_predict": results})
    finally:
        os.remove(input_path)
        if os.path.exists(output_path):
            os.remove(output_path)


def predict_mic(sequences: List[str], mic_regression_root, default_sign) -> List[float]:
    """
    Predict log10(MIC) with the trained MIC model and return the MIC itself (ug/mL, LOWER = better).
    mic_regression_root: upstream passed the folder of its (missing) `predict` module; here it may be the regressor itself, or anything
    when a regressor was registered with boundary.set_regressor. The pMIC -> log10 MIC (ug/mL) conversion is boundary.py's.
    """
    try:
        log_mics = boundary.predict_log10_mic_ug_per_ml(sequences, regressor=mic_regression_root)
        logger.debug("log_mics: %s", log_mics)
        # (the old mapping of log10(MIC) in [-2, 4] to a [0, 1] score stays disabled, as upstream)
        # mic_scores = [(4.0 - min(max(m, -2.0), 4.0)) / 6.0 for m in log_mics]
        mic = [10**m for m in log_mics]
        logger.debug("Function: predict_mic result entries: %s", mic)
        return mic
    except Exception as e:
        logger.error("MIC model prediction failed: %s", e)
        return [0.0] * len(sequences)


def predict_mic_score(sequences: List[str], mic_regression_root, default_sign) -> List[float]:
    try:
        log_mics = boundary.predict_log10_mic_ug_per_ml(sequences, regressor=mic_regression_root)
        logger.debug("log_mics: %s", log_mics)

        mic_scores = hill_score_m0_1_a1_from_logmic(log_mics, default_sign)

        logger.debug("Function: predict_mic_score result entries: %s", mic_scores)
        return mic_scores
    except Exception as e:
        logger.error("MIC model prediction failed: %s", e)
        return [0.0] * len(sequences)


def _numbers_or_fail(name: str, value: Any, n: int) -> list:
    """Change 8: a tool that failed returns a JSON string / dict list instead of numbers. Treat that as the tool failing (upstream's own
    fallback value -1.0) instead of indexing the string."""
    ok = isinstance(value, (list, tuple, np.ndarray)) and len(value) == n and all(
        isinstance(v, (int, float, np.integer, np.floating)) for v in value)
    if not ok:
        logger.error("%s failed, its return value was not a list of %d numbers: %.200s", name, n, value)
        return [-1.0] * n
    return list(value)


class Evaluator():
    def __init__(
        self,
        mic_regression_root=None,
        default_sign=-1,
        workspace_dir=None,
        ref_pdb_path: Optional[str] = None,
        macrel_model_path: str = DEFAULT_MACREL_MODEL,
        structure: str = "esmfold",
    ):
        """structure: "esmfold" (our default, esmfold_structure.py) or "omegafold" (upstream's)."""
        self.mic_regression_root = mic_regression_root
        self.default_sign = default_sign
        self.workspace_dir = workspace_dir or tempfile.mkdtemp(prefix="macamp_eval_")
        self.ref_pdb_path = ref_pdb_path
        self.macrel_model_path = macrel_model_path
        self.structure = structure
        if structure not in ("esmfold", "omegafold"):
            raise ValueError("structure must be 'esmfold' or 'omegafold'")
        if boundary.get_regressor() is None and not hasattr(mic_regression_root, "predict"):
            raise RuntimeError("Evaluator needs a pMIC regressor: boundary.set_regressor(reg) or mic_regression_root=reg")

    # --- the cheap tools: run on every candidate
    def run_cheap_tools(self, sequences: List[str]) -> Dict:
        timings = {}
        n = len(sequences)
        try:
            start = time.time()
            phys_chem_results = json.loads(biopython_protein_analysis(seqs=sequences)).get("biopython_protein_analysis", [])
            timings['Biopython'] = time.time() - start
        except Exception as e:
            logger.warning("Biopython analysis failed: %s", e)
            phys_chem_results = [{"error": str(e)}] * n

        # --- Va: ToxinPred3.0 ---
        try:
            start = time.time()
            toxicity_results = _numbers_or_fail("toxinpred3_predict", toxinpred3_predict(seqs=sequences), n)
            timings['ToxinPred3'] = time.time() - start
        except Exception as e:
            logger.warning("ToxinPred3 prediction failed: %s", e)
            toxicity_results = [-1.0] * n

        try:
            start = time.time()
            antimicrobial_results = _numbers_or_fail(
                "macrel_predict", macrel_predict(seqs=sequences, model_path=self.macrel_model_path), n)
            timings['Macrel'] = time.time() - start
        except Exception as e:
            logger.warning("Macrel prediction failed: %s", e)
            antimicrobial_results = [-1.0] * n

        try:
            start = time.time()
            mic_score = predict_mic_score(sequences, self.mic_regression_root, self.default_sign)
            timings['MIC_Predict'] = time.time() - start
        except Exception as e:
            logger.warning("MIC prediction failed: %s", e)
            mic_score = [-1.0] * n

        try:
            start = time.time()
            mic_original = predict_mic(sequences, self.mic_regression_root, self.default_sign)
            timings['MIC_Predict'] = time.time() - start
        except Exception as e:
            logger.warning("MIC prediction failed: %s", e)
            mic_original = [-1.0] * n

        return {"physicochemical_properties": phys_chem_results, "toxicity": toxicity_results,
                "antimicrobial_activity": antimicrobial_results, "mic_score": mic_score, "mic_original": mic_original,
                "timings": timings}

    # --- the expensive tools: structure, then Foldseek against the template structures
    def run_structure_tools(self, sequences: List[str]) -> Dict:
        timings = {}
        n = len(sequences)
        tmp_foldseek = os.path.join(self.workspace_dir, "tmp_foldseek")
        tmp_structure = os.path.join(self.workspace_dir, "tmp_" + self.structure)
        query_pdbs = None

        # --- Vb: structure (OmegaFold upstream; ESMFold is our default) ---
        try:
            start = time.time()
            if self.structure == "omegafold":
                structure_results = omegafold_predict(seqs=sequences, tmp_dir=tmp_structure)
            else:
                from .esmfold_structure import esmfold_pdb_files, esmfold_predict
                structure_results = esmfold_predict(seqs=sequences, tmp_dir=tmp_structure)
                query_pdbs = esmfold_pdb_files(tmp_structure, n)
            structure_results = _numbers_or_fail(self.structure, structure_results, n)
            timings[self.structure] = time.time() - start
        except Exception as e:
            logger.warning("%s prediction failed: %s", self.structure, e)
            structure_results = [-1.0] * n

        try:
            start = time.time()
            if not self.ref_pdb_path:
                raise ValueError("ref_pdb_path (the template structures) was not given")
            similarity_results = _numbers_or_fail(
                "foldseek_compare",
                foldseek_compare(seqs=sequences, ref_pdb_path=self.ref_pdb_path, tmp_dir=tmp_foldseek, query_pdbs=query_pdbs), n)
            timings['Foldseek'] = time.time() - start
        except Exception as e:
            logger.warning("Foldseek comparison failed: %s", e)
            similarity_results = [-1.0] * n
        return {"structure_prediction": structure_results, "similarity_analysis": similarity_results, "timings": timings}

    def run_evaluation_tools(self, sequences: List[str]) -> Dict:
        logger.info("--- [Evaluation Agent]: Evaluation Start - %d Sequences ---", len(sequences))
        cheap = self.run_cheap_tools(sequences)
        struct = self.run_structure_tools(sequences)
        timings = {**cheap.pop("timings"), **struct.pop("timings")}
        combined_results = {
            "peptide_sequence": sequences,
            "physicochemical_properties": cheap["physicochemical_properties"],
            "toxicity": cheap["toxicity"],
            "antimicrobial_activity": cheap["antimicrobial_activity"],
            "structure_prediction": struct["structure_prediction"],
            "similarity_analysis": struct["similarity_analysis"],
            "mic_prediction": cheap["mic_score"],
            "mic_score": cheap["mic_score"],
            "mic_original": cheap["mic_original"]
        }
        logger.info("--- [Evaluation Agent]: Completed ---")
        return {"evaluation_result": combined_results, "timings": timings}

    def get_evaluation_outputs_from_agent(self, sequences: List[str]) -> Dict:
        final_message = self.run_evaluation_tools(sequences)
        evaluation_result = final_message["evaluation_result"]
        physicochemical_properties = evaluation_result["physicochemical_properties"]
        toxicity = evaluation_result["toxicity"]
        antimicrobial_activity = evaluation_result["antimicrobial_activity"]
        structure_prediction = evaluation_result["structure_prediction"]
        similarity_analysis = evaluation_result["similarity_analysis"]
        mic_score = evaluation_result["mic_score"]
        mic_original = evaluation_result["mic_original"]
        try:
            return evaluation_result, physicochemical_properties, toxicity, antimicrobial_activity, structure_prediction, similarity_analysis, mic_score, mic_original
        except json.JSONDecodeError:
            logger.error("could not parse the agent output JSON: %s", final_message)
            return {"evaluation_result": [], "timings": {}}

    def parse_batch_evaluation(self, evaluation_outputs: Dict) -> List[Dict]:
        result = evaluation_outputs
        peptides = []
        for i in range(len(result["peptide_sequence"])):
            peptides.append({
                "sequence": result["peptide_sequence"][i],
                "physicochemical_propertie": result["physicochemical_properties"][i],
                "amp_score": result["antimicrobial_activity"][i],
                "toxicity_score": result["toxicity"][i],
                "plddt_score": result["structure_prediction"][i],
                "similarity_score": result["similarity_analysis"][i],
                "mic_score": result["mic_score"][i],
                "mic_original": result["mic_original"][i]
            })
        return peptides


# ------------------------------------------------------------------ Stage-0 ranking score (module-level compute_rewards)
# Upstream decorated these with @torch.jit.script; the arithmetic is the same in plain Python.
def clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def to01_from_m11(x: float) -> float:
    return 0.5 * (x + 1.0)


def safe_sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def safe_pow(base: float, expv: float, eps: float) -> float:
    return math.pow(max(base, eps), expv)


def compute_rewards(Sa: float, Sb: float, Sc: float) -> float:
    # Stage 0: gate tuned further for stability and safety
    wa, wb = 0.5, 0.5
    eps = 1e-6
    G = safe_pow(Sa, wa, eps) * safe_pow(Sb, wb, eps)

    Sc01 = to01_from_m11(Sc)
    alpha, tau = 6.0, 0.52  # alpha controls stability, tau the boundary
    g = safe_sigmoid(alpha * (Sc01 - tau))

    r = G * g
    return clip01(r)
