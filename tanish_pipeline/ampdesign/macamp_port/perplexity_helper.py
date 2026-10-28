# Ported from MAC-AMP (https://github.com/CLMFAP/MAC-AMP_v1, MIT licence, see LICENSE_MAC-AMP.txt in this folder).
# Source: Generation_Module/utils/perplexity_helper.py: compute_dim_score, extract_model_block, replace_scores_in_perplexity
#         (and the constants DIM_NAME_MAP, SCORE_TOKEN_MAP, TAG_RE, _SECTION_HEAD_RE, _fmt_score).
# Changes:
#   - Chinese comments, docstrings and warnings translated to English; the sample block under __main__ (Chinese text) is not copied.
#   - compute_dim_score / replace_scores_in_perplexity took `amp_generator_root` and read <root>/utils/prompt/CoreWordList.json
#     (the Chinese-labelled file). They now take `core_word_list_path` (default: the packaged CoreWordList_en.json, which has the same weights).
# Where it is used: upstream applied it only to Perplexity's replies (the reviewer writes [Score_*] itself; for Perplexity the score was
# recomputed from the tags as sum(weight * p)). For the Ollama/Qwen reviewers upstream applies nothing. Here it is OPT-IN (LLMWrapper rescore=True).
import json
import logging
import os
import re
import pathlib
from typing import Tuple

logger = logging.getLogger(__name__)

DEFAULT_CORE_WORD_LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompt", "CoreWordList_en.json")

# Dimension name map (label in the report -> dimension group name in the JSON)
DIM_NAME_MAP = {
    "EFF": "Eff",
    "Safe": "Safe",
    "DevStruct": "DevStruct",
    "Orig": "Orig",
}

# Score placeholder name of each dimension (what is replaced in the report)
SCORE_TOKEN_MAP = {
    "EFF": "Score_EFF",
    "Safe": "Score_Safe",
    "DevStruct": "Score_DS",
    "Orig": "Score_Orig",
}

# Regex for one tag: (core=xxx, state=yyy, p=0.85)
TAG_RE = re.compile(
    r"\(core=([a-zA-Z0-9_]+)\s*,\s*state=([a-zA-Z0-9_]+)\s*,\s*p=([0-9.]+)\)"
)


def _fmt_score(x: float) -> str:
    """Format a score as +0.123 (three decimals)."""
    return f"{x:+.3f}"


def compute_dim_score(dim_key: str, tag_list_text: str, core_word_list_path=None) -> float:
    """
    Given a dimension (EFF/Safe/DevStruct/Orig) and the raw text inside its [Tags: ...],
    parse (core, state, p) and add up weight * p.
    """
    CORE_PATH = pathlib.Path(core_word_list_path or DEFAULT_CORE_WORD_LIST)

    # read the weight table
    WEIGHTS = json.loads(CORE_PATH.read_text(encoding="utf-8"))
    dim_json_key = DIM_NAME_MAP[dim_key]
    score = 0.0
    unknowns = []
    for core, state, p_str in TAG_RE.findall(tag_list_text):
        p = float(p_str)
        weights_table = WEIGHTS[dim_json_key]["weights"]
        if core in weights_table and state in weights_table[core]:
            score += weights_table[core][state] * p
        else:
            unknowns.append((core, state))
    # warn (do not stop) about unknown core/state, to locate missing or misspelled vocabulary entries
    if unknowns:
        logger.warning("core/state not found in the weight table for dimension %s: %s", dim_key, unknowns)
    return score


_SECTION_HEAD_RE = re.compile(
    r'(?m)^\s*\[(?:EFF|Safe|DevStruct|Orig)\s*(?:[:：])?\]',
    re.IGNORECASE
)


def extract_model_block(report_text: str) -> Tuple[str, int, int]:
    if not report_text:
        return "", 0, 0
    m = _SECTION_HEAD_RE.search(report_text)
    start = m.start() if m else 0   # fall back to the whole text if there is no match
    end = len(report_text)
    return report_text[start:end], start, end


def replace_scores_in_perplexity(report_text: str, core_word_list_path=None) -> tuple:
    """
    For one model's block:
      1) parse the [Tags: ...] of the four dimensions
      2) add up p-weighted weights to get the score
      3) replace the matching [Score_XXX: ...] value
    Returns (corrected full text, {dim: score}).
    """
    block, s, e = extract_model_block(report_text)
    block_new = block
    results = {}

    # dimension by dimension
    for dim in ("EFF", "Safe", "DevStruct", "Orig"):
        # find the [Tags: ...] of this dimension, searching only inside its own block
        dim_re = re.compile(rf"\[{dim}:\][\s\S]*?\[Tags:\s*(.*?)\]", re.IGNORECASE)
        m = dim_re.search(block_new)
        if not m:
            logger.warning("no [Tags: ...] found for %s in the block.", dim)
            continue
        tags_text = m.group(1)
        score = compute_dim_score(dim, tags_text, core_word_list_path)
        results[dim] = score

        # replace the [Score_XXX: ...] value of this dimension (first occurrence only)
        token = SCORE_TOKEN_MAP[dim]
        score_re = re.compile(rf"\[{re.escape(token)}:\s*([^\]]*)\]")
        rep = f"[{token}: {_fmt_score(score)}]"
        block_new = score_re.sub(rep, block_new, count=1)

    # put the block back into the whole report
    fixed_text = report_text[:s] + block_new + report_text[e:]
    return fixed_text, results
