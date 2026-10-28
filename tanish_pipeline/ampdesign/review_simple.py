"""PARKED, our earlier simplified version of module 2 (kept under this name; the MAC-AMP port in macamp_port/ replaces it for new work).

Module 2: AI-simulated peer review with two LLMs (Qwen reviewers, Gemini Area Chair).

Kept from MAC-AMP: reviewers with different roles, four dimensions (EFF, SAFE, STRUCT, ORIG), an Area Chair
that merges them and discounts disagreement with gamma = clip(1 - 0.6 * D, 0.6, 1.0).
Simplified: the paper's tag/confidence/sign bookkeeping is replaced by 1-5 scores per dimension, and D is the
mean spread (max - min) / 4 across reviewers. Because of this the meta score is NOT the paper's meta score.
With only two reviewers D can only be 0 to 1 in steps; treat it as a rough flag.
"""
from __future__ import annotations

import math

import numpy as np

DIMS = ["EFF", "SAFE", "STRUCT", "ORIG"]

DIM_TEXT = ("EFF: likely antibacterial efficacy (predicted pMIC, AMP probability). "
            "SAFE: low toxicity and hemolysis risk. STRUCT: plausible, stable structure and sound physicochemical profile. "
            "ORIG: not a trivial copy of known peptides (see nearest-training similarity).")

COLUMN_TEXT = ("Columns: pmic_pred = predicted pMIC = negative log MIC, so HIGHER = MORE POTENT (a high pMIC means a LOW MIC); "
               "amp_prob = AMP probability (0-1, higher is better); tox_prob = toxicity probability (0-1, lower is better); "
               "plddt = mean predicted-structure confidence (0-100, higher is better); "
               "fs_tm = best structural TM-score against a reference set (0-1, higher = structurally closer to the references); "
               "charge_ph7 and gravy = physicochemical values; nn_identity = identity to the closest training peptide "
               "(0-1, higher = less original). A column that is missing was not measured.")

REVIEWER_FOCUS = {
    "efficacy": "You are a reviewer who concentrates on efficacy (EFF) and structure (STRUCT), but still score all four dimensions.",
    "safety": "You are a reviewer who concentrates on safety (SAFE) and originality (ORIG), but still score all four dimensions.",
}


def reviewer_system(focus: str) -> str:
    return (f"{REVIEWER_FOCUS.get(focus, focus)} You review candidate antimicrobial peptides using only the numbers given. "
            f"{DIM_TEXT} {COLUMN_TEXT} Score each dimension from 1 (poor) to 5 (excellent). Do not invent measurements. "
            'Reply with JSON only: a list of {"id": int, "EFF": 1-5, "SAFE": 1-5, "STRUCT": 1-5, "ORIG": 1-5, "comment": "one sentence"}.')


def format_batch(rows: list[dict], cols: list[str]) -> str:
    lines = []
    for i, r in enumerate(rows):
        vals = ", ".join(f"{c}={r[c]:.3g}" for c in cols if c in r and r[c] is not None and not _isnan(r[c]))
        lines.append(f'id={i} sequence={r["sequence"]} {vals}')
    return "Candidates:\n" + "\n".join(lines)


def _isnan(x) -> bool:
    try:
        return math.isnan(float(x))
    except (TypeError, ValueError):
        return False


def parse_scores(obj, n: int) -> np.ndarray:
    """-> array (n, 4) of 1-5 scores; NaN where missing or out of range."""
    out = np.full((n, len(DIMS)), np.nan)
    if not isinstance(obj, list):
        return out
    for item in obj:
        try:
            i = int(item["id"])
        except (KeyError, TypeError, ValueError):
            continue
        if not 0 <= i < n:
            continue
        for k, d in enumerate(DIMS):
            try:
                v = float(item[d])
            except (KeyError, TypeError, ValueError):
                continue
            if 1.0 <= v <= 5.0:
                out[i, k] = v
    return out


def review_batches(clients: dict, rows: list[dict], cols: list[str], batch_size: int = 10) -> dict:
    """clients: {focus: client}. Returns {focus: array (len(rows), 4)}. Calls = ceil(n/batch) per reviewer."""
    result = {}
    for focus, client in clients.items():
        arr = np.full((len(rows), len(DIMS)), np.nan)
        sysmsg = reviewer_system(focus)
        for s in range(0, len(rows), batch_size):
            chunk = rows[s:s + batch_size]
            try:
                arr[s:s + len(chunk)] = parse_scores(client.chat_json(sysmsg, format_batch(chunk, cols)), len(chunk))
            except Exception:  # a failed batch stays NaN; it is never filled in
                pass
        result[focus] = arr
    return result


def area_chair(reviews: dict) -> dict:
    """Merge reviewer arrays. meta in [0, 1]; also returns D (disagreement) and gamma per candidate."""
    stack = np.stack(list(reviews.values()))  # (reviewers, n, 4)
    with np.errstate(all="ignore"):
        mean_dim = np.nanmean(stack, axis=0)                       # (n, 4)
        spread = (np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0)) / 4.0
        D = np.nanmean(spread, axis=1)
        gamma = np.clip(1.0 - 0.6 * np.nan_to_num(D), 0.6, 1.0)
        meta = gamma * np.nanmean(mean_dim, axis=1) / 5.0
    n_scored = np.sum(~np.isnan(stack).all(axis=2), axis=0)         # reviewers that scored each candidate
    return {"meta": meta, "D": D, "gamma": gamma, "n_reviewers": n_scored, "dims": mean_dim}


def meta_review_text(chair_client, rows: list[dict], meta: np.ndarray, top: int = 5) -> str:
    """Area Chair LLM writes a short summary for the log. It does not change any score."""
    order = np.argsort(-np.nan_to_num(meta, nan=-1))[:top]
    body = "\n".join(f'{rows[i]["sequence"]} meta={meta[i]:.2f}' for i in order)
    return chair_client.chat("You are the Area Chair. In 4 short lines summarise strengths and concerns of the top candidates. Use only the data given.", body)
