"""Module 1, S and V tools. Every tool returns NaN columns (never made-up numbers) when it is not available.

ProtParam is implemented here with Biopython and is tested. Macrel 1.5, ToxinPred 3, the structure predictor and
Foldseek are wrappers that need the external program; their command lines and output columns are taken from
config (Foldseek: from the upstream MAC-AMP call) because they could not be run or checked here.
A tool that is enabled but fails (non-zero exit, unreadable output) raises with the program's stderr: it never
silently turns into an empty column.
"""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

log = logging.getLogger("ampdesign.tools")


class ProtParamTool:
    columns = ["charge_ph7", "gravy", "pI", "aromaticity", "instability", "mw", "length"]

    def run(self, seqs):
        rows = []
        for s in seqs:
            pa = ProteinAnalysis(s)
            rows.append({
                "charge_ph7": pa.charge_at_pH(7.0), "gravy": pa.gravy(), "pI": pa.isoelectric_point(),
                "aromaticity": pa.aromaticity(), "instability": pa.instability_index(),
                "mw": pa.molecular_weight(), "length": len(s)})
        return pd.DataFrame(rows, index=list(seqs))


class CommandTool:
    """Run an external program once on a FASTA of all candidates and read one probability column.

    cfg: command (template with {fasta} and {out}), out_file (name inside {out}; if the command writes
    a directory) or out_path, sep, seq_col, prob_col, name (the output column).
    """

    def __init__(self, name: str, command: str, out_path: str, seq_col: str, prob_col: str, sep: str = ",", exe: str | None = None):
        self.name, self.command, self.out_path = name, command, out_path
        self.seq_col, self.prob_col, self.sep = seq_col, prob_col, sep
        self.exe = exe or command.split()[0]

    def available(self) -> bool:
        return shutil.which(self.exe) is not None

    def run(self, seqs):
        seqs = list(seqs)
        if not self.available():
            log.warning("%s: '%s' not found; column left empty", self.name, self.exe)
            return pd.DataFrame({self.name: np.nan}, index=seqs)
        with tempfile.TemporaryDirectory() as tmp:
            fasta = os.path.join(tmp, "in.fa")
            with open(fasta, "w") as f:
                for i, s in enumerate(seqs):
                    f.write(f">p{i}\n{s}\n")
            cmd = self.command.format(fasta=fasta, out=tmp)
            _run(cmd, self.name, shell=True, cwd=tmp)
            path = self.out_path.format(out=tmp)
            if not os.path.exists(path):
                raise RuntimeError(f"{self.name}: expected output file {path} was not written by: {cmd}")
            df = pd.read_csv(path, sep=self.sep)
        for col in (self.seq_col, self.prob_col):
            if col not in df.columns:
                raise RuntimeError(f"{self.name}: column {col!r} not in the output; found {list(df.columns)}. Fix seq_col / prob_col in config.yaml")
        by_seq = dict(zip(df[self.seq_col].astype(str), df[self.prob_col].astype(float)))
        return pd.DataFrame({self.name: [by_seq.get(s, np.nan) for s in seqs]}, index=seqs)


def _run(cmd, name: str, **kw):
    """subprocess.run with check, raising RuntimeError that carries the program's stderr/stdout tail."""
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if p.returncode != 0:
        tail = ((p.stderr or "") + (p.stdout or "")).strip()[-1500:]
        raise RuntimeError(f"{name}: command failed (exit {p.returncode}): {cmd}\n{tail}")
    return p


def pdb_filename(seq: str) -> str:
    """Stable file name for a sequence's predicted structure (shared by ESMFoldTool and FoldseekTool)."""
    return hashlib.sha1(seq.encode()).hexdigest()[:16] + ".pdb"


def mean_plddt(plddt, atom_exists=None) -> float:
    """Mean pLDDT on a 0-100 scale from the HF ESMFold output.

    HF ESMFold returns plddt as (batch, L, 37) - one value per atom37 slot, on a 0-1 scale - so a plain mean would
    include atoms the residue does not have. With atom_exists (atom37_atom_exists) the mean is over existing atoms;
    without it, over the CA slot (index 1)."""
    p = np.asarray(plddt.detach().cpu().numpy() if hasattr(plddt, "detach") else plddt, dtype=float)
    if atom_exists is None:
        v = float(p[..., 1].mean())
    else:
        m = np.asarray(atom_exists.detach().cpu().numpy() if hasattr(atom_exists, "detach") else atom_exists, dtype=float)
        v = float((p * m).sum() / m.sum())
    return v * 100.0 if p.max() <= 1.0 else v


class ESMFoldTool:
    """Mean pLDDT from ESMFold (transformers). Slow: call it on the shortlist only.

    pdb_dir: also write each predicted structure there (needed by FoldseekTool).
    Needs the facebook/esmfold_v1 download (8.05 GB, fp32); never run end to end through this class (only its pLDDT/PDB code
    path, on a tiny random model)."""

    name = "plddt"

    def __init__(self, device: str | None = None, pdb_dir: str | None = None):
        self._model = None
        self.device = device
        self.pdb_dir = pdb_dir

    def available(self) -> bool:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            return True
        except Exception:
            return False

    def run(self, seqs):
        seqs = list(seqs)
        if not self.available():
            return pd.DataFrame({self.name: np.nan}, index=seqs)
        import torch

        if self._model is None:
            # shared loader: fp32 weights are 8 GB and do not fit an 8 GB GPU, so it uses an fp16 language model there (see esmfold_structure)
            from .macamp_port.esmfold_structure import load_esmfold
            self.tok, self._model, self._dev = load_esmfold(self.device)
        if self.pdb_dir:
            os.makedirs(self.pdb_dir, exist_ok=True)
        vals = []
        with torch.no_grad():
            for s in seqs:
                enc = self.tok([s], return_tensors="pt", add_special_tokens=False).to(self._dev)
                out = self._model(**enc)
                vals.append(mean_plddt(out.plddt, getattr(out, "atom37_atom_exists", None)))
                if self.pdb_dir:
                    with open(os.path.join(self.pdb_dir, pdb_filename(s)), "w", encoding="utf-8") as f:
                        f.write(self._model.output_to_pdb(out)[0])
        return pd.DataFrame({self.name: vals}, index=seqs)


class FoldseekTool:
    """Structural similarity of each candidate to a reference set, with `foldseek easy-search`.

    Reads the structures ESMFoldTool(pdb_dir=...) wrote, so list it AFTER ESMFoldTool and give both the same pdb_dir.
    target: a directory of reference PDB files (or a Foldseek database). Which reference set to use is OPEN.
    Columns: fs_tm = best alignment TM-score against the target, fs_fident = sequence identity of that hit.
    NaN means no structure file for the candidate, or Foldseek reported no hit (it is not turned into 0).
    The command line is the one the upstream MAC-AMP code uses; it was not run here (Foldseek is not installed).
    """

    columns = ["fs_tm", "fs_fident"]
    FORMAT = ["query", "target", "evalue", "alntmscore", "fident", "qcov", "tcov"]

    def __init__(self, target: str, pdb_dir: str, exe: str = "foldseek", threads: int = 2,
                 extra_args: tuple = ("--exhaustive-search", "1", "-s", "12", "--max-seqs", "10000", "--prefilter-mode", "1")):
        self.target, self.pdb_dir, self.exe, self.threads, self.extra = target, pdb_dir, exe, threads, list(extra_args)

    def available(self) -> bool:
        return shutil.which(self.exe) is not None and os.path.exists(self.target)

    def run(self, seqs):
        seqs = list(seqs)
        empty = pd.DataFrame({"fs_tm": np.nan, "fs_fident": np.nan}, index=seqs)
        if not self.available():
            log.warning("foldseek: '%s' or target '%s' not found; fs_tm left empty", self.exe, self.target)
            return empty
        have = {s: os.path.join(self.pdb_dir, pdb_filename(s)) for s in seqs}
        have = {s: p for s, p in have.items() if os.path.exists(p)}
        if not have:
            log.warning("foldseek: no structure files in %s; run the structure tool first", self.pdb_dir)
            return empty
        with tempfile.TemporaryDirectory() as tmp:
            qdir = os.path.join(tmp, "q")
            os.makedirs(qdir)
            for p in have.values():
                shutil.copy(p, qdir)
            out_tsv = os.path.join(tmp, "hits.tsv")
            cmd = [self.exe, "easy-search", qdir, self.target, out_tsv, os.path.join(tmp, "work"),
                   "--threads", str(self.threads), "--format-output", ",".join(self.FORMAT)] + self.extra
            _run(cmd, "foldseek", cwd=tmp)
            hits = (pd.read_csv(out_tsv, sep="\t", header=None, names=self.FORMAT)
                    if os.path.exists(out_tsv) and os.path.getsize(out_tsv) > 0 else pd.DataFrame(columns=self.FORMAT))
        res = empty.copy()
        for s in have:
            stem = pdb_filename(s)[:-4]
            h = hits[hits["query"].astype(str).str.contains(stem, regex=False)]
            h = h.dropna(subset=["alntmscore"])
            if len(h):
                best = h.loc[h["alntmscore"].astype(float).idxmax()]
                res.loc[s, "fs_tm"], res.loc[s, "fs_fident"] = float(best["alntmscore"]), float(best["fident"])
        return res


def collect(seqs, tools) -> pd.DataFrame:
    """Join the outputs of several tools into one table indexed by sequence."""
    seqs = list(seqs)
    out = pd.DataFrame(index=seqs)
    for t in tools:
        out = out.join(t.run(seqs))
    return out
