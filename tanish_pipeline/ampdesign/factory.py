"""Builds the pieces of a run from config.yaml (kept out of the scripts so it can be tested)."""
from __future__ import annotations

import logging
import os

from . import llm as L
from .features import build_featurizer, featurizer_spec, load_callable
from .regressor import PMICRegressor
from .tools import CommandTool, ESMFoldTool, FoldseekTool, ProtParamTool

log = logging.getLogger("ampdesign.factory")


def build_tools(t: dict, out_dir: str):
    """-> (cheap tools for all candidates, expensive tools for the shortlist) from the `tools:` block."""
    cheap = [ProtParamTool()] if t.get("protparam") else []
    for key in ("macrel", "toxinpred3"):
        c = t.get(key) or {}
        if c.get("enabled"):
            cheap.append(CommandTool(c["name"], c["command"], c["out_path"], c["seq_col"], c["prob_col"], c.get("sep", ",")))
    fs = t.get("foldseek") or {}
    if isinstance(fs, bool):  # older config: foldseek: false
        fs = {"enabled": fs}
    pdb_dir = os.path.join(out_dir, "structures")
    expensive = []
    if fs.get("enabled") and not t.get("esmfold"):
        raise ValueError("tools.foldseek needs tools.esmfold: true (Foldseek reads the predicted structures)")
    if t.get("esmfold"):
        expensive.append(ESMFoldTool(pdb_dir=pdb_dir if fs.get("enabled") else None))
    if fs.get("enabled"):
        if not fs.get("target"):
            raise ValueError("tools.foldseek.target must be a directory of reference PDB files (or a Foldseek database)")
        expensive.append(FoldseekTool(fs["target"], pdb_dir, exe=fs.get("exe", "foldseek"), threads=int(fs.get("threads", 2))))
    return cheap, expensive


def build_llms(llm_cfg: dict, no_llm: bool = False):
    """-> (reviewers dict, chair client or None, scorer-writing client or None)."""
    if no_llm:
        return {}, None, None
    reviewers = {k: L.from_config(v) for k, v in llm_cfg["reviewers"].items()}
    chair = L.from_config(llm_cfg["chair"])
    return reviewers, chair, (chair if llm_cfg.get("agent_written_scorer") else None)


def load_regressor(cfg: dict) -> PMICRegressor:
    """Load the trained regressor and refuse to run with a different featurizer than the one it was trained with."""
    reg_cfg, path = cfg["regressor"], cfg["regressor"]["path"]
    spec = featurizer_spec(reg_cfg, cfg["esm2"]["model"])
    saved = PMICRegressor.load_meta(path).get("featurizer")
    if saved is None:
        log.warning("%s has no featurizer record; cannot check that %r matches the training run", path, spec)
    elif saved != spec:
        raise ValueError(f"regressor was trained with featurizer {saved!r} but config.yaml now says {spec!r}. "
                         "Use the same featurizer, or retrain with scripts/train_regressor.py.")
    return PMICRegressor.load(path, build_featurizer(reg_cfg, cfg["esm2"]["model"]))


def load_independent(cfg: dict):
    """Optional finalist check: loop.finalist_check = 'module:function' (list[str] -> predicted pMIC, higher = more potent)."""
    spec = (cfg.get("loop") or {}).get("finalist_check")
    return load_callable(spec) if spec else None
