"""Pfeature descriptors as a regressor featurizer, with the settings from tool.ipynb (not new choices).

Use in config.yaml:
    regressor: {featurizer: custom, custom: "pfeature_features:make_paac_length_soc", estimator: ETR}
and tell Python where YOUR Pfeature package lives (the folder that CONTAINS the `Pfeature` package):
    set PFEATURE_PARENT=C:\\Users\\tanis\\OneDrive\\Documents\\Summer Sem 3\\IP\\tool
Without it, `Pfeature.pfeature` and then `pfeature` are tried on the normal import path.

Column order matters: Extra Trees draws its random splits by column index, so the same columns in another order give a
different R2 (about +-0.005 CV, +-0.01 test for PAAC + SOC + Length). `make_paac_length_soc` uses the order that reproduces the
recorded PAAC+SOC row (CV R2 0.5164, test 0.5143).

Pfeature quirks handled (see run_feature in tool.ipynb): its functions read a FASTA and write a CSV, drop temp files in the
CURRENT folder, leave sys.stdout redirected to a file, and on Windows raise PermissionError while cleaning up after the CSV
is already written. Each call therefore runs in a temp folder with stdout restored. The temp-folder switch changes the
process working directory for the duration of the call, so do not call this from several threads at once.
"""
from __future__ import annotations

import importlib
import os
import sys
import tempfile
from typing import Callable, Sequence

import numpy as np
import pandas as pd

# name -> (Pfeature function, extra arguments after the output path). Copied from DESCRIPTORS in tool.ipynb.
# Only paac, soc and length have been checked against stored feature files; the rest are the notebook's settings, not re-verified.
SETTINGS: dict[str, tuple[str, tuple]] = {
    "aac": ("aac_wp", ()), "dpc": ("dpc_wp", (1,)), "pcp": ("pcp_wp", ()), "paac": ("paac_wp", (1, 0.05)),
    "apaac": ("apaac_wp", (1, 0.05)), "ctd": ("ctd_wp", ()), "qos": ("qos_wp", (1, 0.1)), "rri": ("rri_wp", ()),
    "sep": ("sep_wp", ()), "spc": ("spc_wp", ()), "ser": ("ser_wp", ()), "atc": ("atc_wp", ()), "btc": ("btc_wp", ()),
    "ddr": ("ddr_wp", ()), "ctc": ("ctc_wp", ()), "soc": ("soc_wp", (1,)), "pri": ("pri_wp", ()),
}


def load_pfeature():
    """Import the Pfeature module: $PFEATURE_PARENT/Pfeature first, then Pfeature.pfeature, then pfeature."""
    parent = os.environ.get("PFEATURE_PARENT")
    if parent and parent not in sys.path:
        sys.path.insert(0, parent)
    importlib.invalidate_caches()
    errors = []
    for name in ("Pfeature.pfeature", "pfeature.pfeature", "pfeature"):
        try:
            mod = importlib.import_module(name)
        except ImportError as e:
            errors.append(f"{name}: {e}")
            continue
        if hasattr(mod, "paac_wp"):                    # on Windows `pfeature` can also match a plain folder named Pfeature (empty namespace package)
            return mod
        errors.append(f"{name}: imported, but it has no paac_wp ({getattr(mod, '__file__', None) or 'namespace package'})")
    raise ImportError("Pfeature not found (" + "; ".join(errors) + "). Set PFEATURE_PARENT to the folder that contains the Pfeature package.")


def run_pfeature(func: Callable, extra: tuple, seqs: Sequence[str]) -> pd.DataFrame:
    """Run one Pfeature whole-sequence function on seqs (in order) and return its table, one row per sequence."""
    with tempfile.TemporaryDirectory(prefix="pfeature_", ignore_cleanup_errors=True) as tmp:
        fasta, out = os.path.join(tmp, "in.fa"), os.path.join(tmp, "out.csv")
        with open(fasta, "w", encoding="utf-8") as f:
            for i, s in enumerate(seqs):
                f.write(f">s{i}\n{s}\n")
        cwd, real_stdout = os.getcwd(), sys.stdout
        os.chdir(tmp)                                  # Pfeature writes its temp files into the current folder
        try:
            try:
                func(fasta, out, *extra)
            except PermissionError:                    # Windows clean-up error after the CSV was written
                if not (os.path.exists(out) and os.path.getsize(out) > 0):
                    raise
        finally:
            leaked = sys.stdout
            sys.stdout = real_stdout
            if leaked is not real_stdout:
                try:
                    leaked.close()                     # releases the Windows lock on Pfeature's temp file
                except Exception:
                    pass
            os.chdir(cwd)
        if not os.path.exists(out) or os.path.getsize(out) == 0:
            raise RuntimeError(f"Pfeature function {getattr(func, '__name__', func)} wrote no output")
        df = pd.read_csv(out)
    if len(df) != len(seqs):
        raise RuntimeError(f"Pfeature function {getattr(func, '__name__', func)} returned {len(df)} rows for {len(seqs)} sequences")
    return df


class PfeatureFeaturizer:
    """list[str] -> 2-D array: the descriptors in the order given ('length' = residue count). Rows are cached per sequence."""

    def __init__(self, descriptors: Sequence[str], funcs: dict[str, Callable] | None = None):
        self.descriptors = [d.lower() for d in descriptors]
        unknown = [d for d in self.descriptors if d != "length" and d not in SETTINGS]
        if unknown:
            raise ValueError(f"unknown descriptors {unknown}; known: length, {', '.join(SETTINGS)}")
        self._funcs = funcs                             # tests inject fakes here; None = the real Pfeature, imported on first use
        self._cache: dict[str, np.ndarray] = {}

    def _func(self, name: str) -> Callable:
        if self._funcs is None:
            self._funcs = {}
            mod = load_pfeature()
            for n, (fn, _) in SETTINGS.items():
                if hasattr(mod, fn):
                    self._funcs[n] = getattr(mod, fn)
        if name not in self._funcs:
            raise ImportError(f"Pfeature has no function for descriptor {name!r}")
        return self._funcs[name]

    def __call__(self, seqs: Sequence[str]) -> np.ndarray:
        seqs = list(seqs)
        todo = list(dict.fromkeys(s for s in seqs if s not in self._cache))
        if todo:
            blocks = []
            for d in self.descriptors:
                if d == "length":
                    blocks.append(np.array([[len(s)] for s in todo], dtype=float))
                else:
                    blocks.append(run_pfeature(self._func(d), SETTINGS[d][1], todo).to_numpy(dtype=float))
            rows = np.hstack(blocks)
            self._cache.update(zip(todo, rows))
        return np.vstack([self._cache[s] for s in seqs])


def make_featurizer(descriptors: Sequence[str]) -> PfeatureFeaturizer:
    return PfeatureFeaturizer(descriptors)


def make_paac_length_soc() -> PfeatureFeaturizer:
    """PAAC (lambda 1, w 0.05) + Length + SOC (lag 1), in that column order: reproduces the recorded 'PAAC,SOC' Extra Trees row."""
    return PfeatureFeaturizer(("paac", "length", "soc"))


# Saloni's instruction (17 Nov 2026): "use all the features not just PAAC and SOC (compositional features, except TPC and ALLCOMP)".
# ALL_COMPOSITION is tool.ipynb's `base_features` list, verbatim and in its order: the 17 whole-sequence composition descriptors his
# feature-combination search used, plus `length` where he put it. It already excludes TPC and ALLCOMP (his search never used either), and
# the binary-profile functions (aab/aib/atb/btb/dpb/pcb) and aai / acr, which are not in his list. The ORDER is his, and it matters:
# Extra Trees draws its random splits by column index.
ALL_COMPOSITION = ("aac", "apaac", "ctd", "dpc", "paac", "pcp", "qos", "rri", "sep", "spc", "ser", "length",
                   "atc", "btc", "pri", "ddr", "ctc", "soc")


def make_all_composition() -> PfeatureFeaturizer:
    """All 17 composition descriptors + Length, in tool.ipynb's `base_features` order (TPC and ALLCOMP excluded, as instructed)."""
    return PfeatureFeaturizer(ALL_COMPOSITION)
