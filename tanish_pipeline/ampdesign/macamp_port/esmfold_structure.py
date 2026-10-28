"""OURS (not upstream code). Thin ESMFold stand-in for upstream's omegafold_predict.

Same call shape as omegafold_predict(seqs, tmp_dir): returns one pLDDT per sequence on the 0-1 scale the reviewer prompt expects
("plddt_score: number in [0,1]"), 0.0 for a sequence that failed, and writes the structure of sequence idx to
    <tmp_dir>/query_pdb_<idx>/query<idx>.pdb
exactly where omegafold_predict puts it, so foldseek_compare can use the same files.

pLDDT: HF ESMFold gives one value per atom37 slot per residue. The mean is taken over the atoms that exist (atom37_atom_exists), then put on a
0-1 scale and rounded to 4 decimals as upstream does (round(plddt / 100, 4)). See ampdesign.tools.mean_plddt.
"""
from __future__ import annotations

import logging
import os
from typing import List, Optional

from ..tools import mean_plddt

logger = logging.getLogger(__name__)
_CACHE: dict = {}
MODEL_NAME = "facebook/esmfold_v1"


def load_esmfold(device: Optional[str] = None):
    """-> (tokenizer, model, device); loaded once per process.

    The weights file is 8.05 GB (fp32; it needs about 8 GB of CPU RAM while loading) and is downloaded the first time. fp32 does not fit an
    8 GB GPU, so on CUDA the language model is converted to fp16 (the trunk stays fp32), as in the ESMFold README; pLDDT then differs slightly
    from a pure fp32 run. If the GPU still runs out of memory the model is reloaded in fp32 on the CPU."""
    if "model" not in _CACHE:
        import torch
        from transformers import AutoTokenizer, EsmForProteinFolding

        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = EsmForProteinFolding.from_pretrained(MODEL_NAME, low_cpu_mem_usage=True).eval()
        if dev == "cuda":
            try:
                model.esm = model.esm.half()
                model = model.to("cuda")
            except torch.cuda.OutOfMemoryError:
                logger.warning("ESMFold does not fit on the GPU even with an fp16 language model; using the CPU in fp32")
                del model
                torch.cuda.empty_cache()
                dev = "cpu"
                model = EsmForProteinFolding.from_pretrained(MODEL_NAME, low_cpu_mem_usage=True).eval()
        _CACHE.update(tok=tok, model=model, dev=dev)
    return _CACHE["tok"], _CACHE["model"], _CACHE["dev"]


def pdb_path(tmp_dir: str, idx: int) -> str:
    return os.path.join(tmp_dir, f"query_pdb_{idx}", f"query{idx}.pdb")


def esmfold_pdb_files(tmp_dir: str, n: int) -> List[Optional[str]]:
    """Paths of the structures esmfold_predict wrote (None where there is none)."""
    return [pdb_path(tmp_dir, i) if os.path.exists(pdb_path(tmp_dir, i)) else None for i in range(n)]


def esmfold_predict(seqs: List[str], tmp_dir: str = "tmp_esmfold") -> List[float]:
    import torch

    os.makedirs(tmp_dir, exist_ok=True)
    tok, model, dev = load_esmfold()
    plddts: List[float] = []
    for idx, seq in enumerate(seqs):
        try:
            out_dir = os.path.dirname(pdb_path(tmp_dir, idx))
            os.makedirs(out_dir, exist_ok=True)
            with torch.no_grad():
                enc = tok([seq], return_tensors="pt", add_special_tokens=False).to(dev)
                out = model(**enc)
                with open(pdb_path(tmp_dir, idx), "w", encoding="utf-8") as f:
                    f.write(model.output_to_pdb(out)[0])
                plddts.append(round(mean_plddt(out.plddt, getattr(out, "atom37_atom_exists", None)) / 100.0, 4))
        except Exception as e:                      # upstream: a failed sequence gets 0.0
            logger.error("ESMFold failed for idx=%s (%s): %s", idx, seq, e)
            plddts.append(0.0)
        if dev == "cuda":
            torch.cuda.empty_cache()
    logger.debug("Function: esmfold_predict result entries: %s", plddts)
    return plddts
