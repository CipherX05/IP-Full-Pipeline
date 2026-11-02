# Ported from MAC-AMP (https://github.com/CLMFAP/MAC-AMP_v1, MIT licence, see LICENSE_MAC-AMP.txt in this folder).
# Source: Generation_Module/discussion_agents.py: _extract_text, LLMWrapper (generate_response, call_ollama, call_genai), ExpertAgent,
#         MetaReviewAgent, build_peptide_json, _load_prompt, _load_default_empty_evaluation, _make_local_triplet,
#         build_agents_by_experiment, run_pipeline.
#
# Changes (everything else, including the Area Chair retry loop, the prompt strings sent to the models and the score parsing, is unchanged):
#   1. Chinese comments / log lines translated to English. The emoji print() lines became logger calls (an emoji in print() raises
#      UnicodeEncodeError when stdout is a Windows pipe with cp1252). The full-width colon in the Area Chair input "[<agent>]：<text>" is KEPT:
#      it is data sent to the model.
#   2. Not ported: the OpenAI and Perplexity branches and the experiments that need them (baseline_api, qwen_reviewers_gpt5_ac,
#      api_reviewers_qwen_ac), the cost tracker, the torch device attribute, and the drift word lists (INDEPENDENT_REVIEWER_AGENT_PLUS/MINUS.txt
#      are not in the repo). Prompts are the English ones (_en.txt), read as UTF-8; upstream loaded the Chinese files.
#   3. NEW experiments (upstream has none of them):
#        "qwen_gemini_reviewers_gemini_ac": TWO reviewers (Qwen through Ollama, Gemini) + Gemini Area Chair. This is our setup. With 2 reviewers the
#            disagreement penalty can never apply (it needs >= 3 scoring reviewers), so MetaScore is the plain mean of the two reviewers' scores
#            and the Area Chair only writes the comments. The Area Chair prompt still says "three independent reviewers" (prompt text is unchanged).
#        "qwen_reviewers_gemini_ac": three Qwen reviewers (one model sampled three times, not independent) + Gemini Area Chair. The penalty can
#            apply here, driven by the [Dist] groups in the Area Chair's text: if the Area Chair call fails there are no groups and no penalty.
#   4. Gemini: upstream used google.generativeai and gemini-2.5-pro, with the key read once at import (a placeholder string counted as set).
#      Here the key is read at call time from GOOGLE_API_KEY or GEMINI_API_KEY (missing = the same "did not provide a comment" reply),
#      the model name is a parameter (env GEMINI_MODEL; default gemini-2.5-flash, because with the key we tested, on 25-26 Oct 2026,
#      gemini-2.5-pro answered 404 "no longer available to new users", the 3.1 pro models 429 quota exceeded, and gemini-3.5-flash answered a
#      one-word test but then 503 "high demand" on 6 of 6 Area Chair attempts; gemini-2.5-flash answered every call), and
#      google.generativeai is used if it is installed, otherwise the newer google.genai (the one installed here).
#      Same system prompt, same 3 attempts, same 10 s waits.
#   5. Ollama (native /api/chat, as upstream). Added, because the prompts do not fit otherwise:
#        - options.num_ctx (default 16384): the two prompts are ~5k and ~7k tokens and Ollama's default context is 4096, which silently cuts
#          the prompt. Upstream never sets it.
#        - a `think` flag in local_options (default False here; None = server default). A thinking model such as qwen3.5 spends num_predict on
#          its reasoning; with 1024 tokens the answer came back EMPTY in a real test (see DEFAULT_LOCAL_OPTIONS).
#        - strip_think(): <think>...</think> blocks (and an unclosed trailing <think>) are removed from the reply BEFORE anything parses it.
#          Upstream does not do this.
#   6. LLMWrapper(rescore=True) recomputes [Score_*] from the reviewer's own tags (perplexity_helper.replace_scores_in_perplexity), which
#      upstream did only for Perplexity. Default False = upstream behaviour for Ollama.
#   7. run_pipeline gained `diagnostics` (a dict that is filled with how many reviewers scored each dimension, gamma, the Dist groups, whether
#      the final line parsed and after how many attempts) and `agents_override` (reviewers/chair built by the caller, so one set of wrappers can
#      serve many batches and tests can inject fakes). With both left at None it behaves exactly as upstream and returns the same three values.
#      Its default experiment is "qwen_gemini_reviewers_gemini_ac" instead of upstream's "baseline_api" (not ported).
#   8. is_failed_reply(): True for the fixed "did not provide a comment" replies of both wrappers, so a caller can tell a real Area Chair /
#      reviewer text from a failure (upstream feeds the failure text on as if it were a review).
#   9. DEVIATION (27 Oct 2026, Tanish): a missing Foldseek similarity is sent to the reviewers as the string SIM_NOT_AVAILABLE
#      ("foldseek_similarity: not available") in sim_score instead of null. With Foldseek not installed every similarity was null, and the
#      reviewers misread that (Gemini scored Orig +0.83 as "low homology"; Qwen claimed "high similarity"). A number is passed through unchanged,
#      so with Foldseek present the reviewer input is byte-for-byte what upstream builds. The other null fields are still null.
#  10. DEVIATION (27 Oct 2026, Tanish): two edits to prompt/INDEPENDENT_REVIEWER_AGENT_en.txt, nothing else in it (checked by a test against the
#      upstream file): (a) line 141 said "the free-text Chinese comment", an upstream translation leftover that made Gemini write its comments
#      in Chinese; the word is now "English". (b) New general provision 4: when sim_score is "foldseek_similarity: not available", do not infer
#      the similarity, and score Orig only from batch diversity and low-complexity / k-mer evidence. AREA_CHAIR_AGENT_en.txt and
#      CoreWordList_en.json are still byte-identical to upstream.
#  11. DEVIATION (2 Nov 2026, Tanish; OFF unless run_pipeline(retry_unparsed=True), which macamp.retry_unparsed_review switches on): one retry for a
#      local (Ollama) reviewer whose reply has NO parsed [Score_*] tag at all, i.e. free text instead of the four-line format (seen in the three-loop
#      run: all 20 Qwen replies of one loop were summaries of the data, Sc was 0.0 and nothing flagged it). The retry repeats the same request with
#      FORMAT_REMINDER appended to the user message (the data) and keeps the second reply if it has at least one parsed score, otherwise the first. Upstream
#      has no retry and feeds whatever comes back to the Area Chair. The reply of a FAILED call ("did not provide a comment") is not retried (the wrapper
#      already tried three times), and a Gemini reply is not retried (a free-text Gemini reply is not what happened, and a retry costs a daily request).
#      diagnostics["format_check"] records, per reviewer, how many scores the first reply had, whether it was retried and whether the retry recovered it.
#      scored_dims() counts the parsed scores with upstream's own _extract_score_from_text, so "parsed" means exactly what the Area Chair arithmetic uses.
import json
import logging
import os
import re
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional

import requests

from .area_chair_calculate_helper import _extract_score_from_text, compute_metacore_all, compute_meta_score, format_area_meta_with_scores
from .perplexity_helper import replace_scores_in_perplexity

logger = logging.getLogger(__name__)

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT_DIR = os.path.join(HERE, "prompt")

# =============================================================================
# Configuration: Ollama / Gemini
# =============================================================================
# Ollama service (start it with `ollama serve` if it is not already running)
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")   # see header change 4: not upstream's gemini-2.5-pro

# upstream: {"temperature": 0.7, "top_p": 0.9, "num_predict": 1024}; num_ctx and think are ours (change 5).
# think=False because of a real test on this PC (25 Oct 2026, qwen3.5:9b, 5 peptides): with the server's default thinking and num_predict 1024
# all 3 attempts came back with an empty answer (131 s, the thinking used the whole budget); with think=False the reviewer answered in 14 s
# in the exact four-line format.
DEFAULT_LOCAL_OPTIONS = {"temperature": 0.7, "top_p": 0.9, "num_predict": 1024, "num_ctx": 16384, "think": False}
DEFAULT_LOCAL_MODELS = {"llama": os.getenv("OLLAMA_LLAMA_TAG", "llama3.1:8b"),
                        "qwen": os.getenv("OLLAMA_QWEN_TAG", "qwen3.5:9b")}

# what the reviewers see in sim_score when the similarity could not be computed (header change 9; the reviewer prompt's provision 4 names it)
SIM_NOT_AVAILABLE = "foldseek_similarity: not available"

_THINK_CLOSED = re.compile(r"<think>.*?</think>", re.S | re.I)
_THINK_OPEN = re.compile(r"<think>.*$", re.S | re.I)


# =============================================================================
# Helper functions
# =============================================================================
def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks, and a trailing <think> that was never closed (reply cut off while thinking)."""
    if not text:
        return ""
    text = _THINK_CLOSED.sub("", text)
    text = _THINK_OPEN.sub("", text)
    return text.strip()


def is_failed_reply(text: Optional[str]) -> bool:
    """True when `text` is one of the wrappers' fixed failure replies ("... did not provide a comment ...") or empty."""
    return not (text or "").strip() or "did not provide a comment" in (text or "")[:120]


SCORE_DIMS = ("EFF", "Safe", "DevStruct", "Orig")

# appended to the data (the user message) when a local reviewer's reply had no parsed score and is asked once more (header change 11)
FORMAT_REMINDER = ("\n\nREMINDER: your previous reply did not follow the required output format. Do not summarise, restructure or comment on the data. "
                   "Reply with exactly the four review lines [EFF:], [Safe:], [DevStruct:], [Orig:] in the required format, each with its score tag "
                   "[Score_EFF: x], [Score_Safe: x], [Score_DS: x], [Score_Orig: x].")


def scored_dims(text: Optional[str]) -> int:
    """How many of the four dimensions (EFF, Safe, DevStruct, Orig) have a parsed [Score_*] tag in a reviewer's reply: 0 for free text or a failed call.
    Uses upstream's own parser, so 'parsed' is exactly what the Area Chair arithmetic counts as a responder."""
    if not text:
        return 0
    return sum(_extract_score_from_text(text, d) is not None for d in SCORE_DIMS)


def _is_local_reviewer(agent) -> bool:
    """True for a reviewer that runs through Ollama (the only kind that gets the format retry)."""
    return str(getattr(getattr(agent, "model", None), "name", "")).lower().startswith("ollama")


def _api_key() -> Optional[str]:
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or None


def _extract_text(resp) -> str:
    """Extract plain text from a Gemini SDK response."""
    if not resp or not getattr(resp, "candidates", None):
        return ""
    texts = []
    for c in resp.candidates:
        if hasattr(c, "content") and getattr(c.content, "parts", None):
            for p in c.content.parts:
                t = getattr(p, "text", None)
                if t:
                    texts.append(t)
    return "\n".join(texts).strip()


def _genai_generate(model_name: str, system_prompt: str, prompt: str, api_key: str) -> str:
    """One Gemini call. google.generativeai (upstream's SDK) if installed, else google.genai."""
    try:
        import google.generativeai as genai
    except ImportError:
        genai = None
    if genai is not None:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(model_name=model_name, system_instruction=system_prompt)
        return _extract_text(model.generate_content(contents=prompt))
    from google import genai as genai_new
    client = genai_new.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=model_name, contents=prompt,
        config=genai_new.types.GenerateContentConfig(system_instruction=system_prompt))
    return (getattr(resp, "text", None) or "").strip()


# =============================================================================
# LLMWrapper: one wrapper for genai / ollama
# =============================================================================
class LLMWrapper:
    """
    name: 'genai' | 'ollama'   ('openai' and 'perplexity' are not ported)
    - remote: Google's API
    - local: the Ollama HTTP chat interface (/api/chat)
    """
    def __init__(
        self,
        name: str,
        system_prompt: str,
        max_tokens: int,
        amp_generator_root: Optional[str] = None,
        # Ollama branch only:
        local_ollama_model: Optional[str] = None,
        ollama_host: Optional[str] = None,
        local_options: Optional[Dict[str, Any]] = None,
        # ours:
        rescore: bool = False,
        gemini_model: Optional[str] = None,
    ):
        self.name = name.lower()
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self.amp_generator_root = amp_generator_root
        self.rescore = rescore
        self.gemini_model = gemini_model or GEMINI_MODEL

        # for Ollama
        self.local_ollama_model = local_ollama_model  # e.g. 'qwen3.5:9b'
        self.ollama_host = ollama_host or OLLAMA_HOST
        self.local_options = local_options or {
            "temperature": 0.7,
            "top_p": 0.9,
            "num_predict": max_tokens or 512,
            "num_ctx": DEFAULT_LOCAL_OPTIONS["num_ctx"],
        }

    def generate_response(self, prompt: str, meta: Optional[Dict[str, Any]] = None) -> str:
        if self.name == "genai":
            return self.call_genai(prompt, meta=meta)
        elif self.name in ("ollama", "ollama-llama", "ollama-qwen"):
            return self.call_ollama(prompt, meta=meta)
        else:
            raise ValueError(f"Unknown model: {self.name} (only 'genai' and 'ollama' are ported)")

    # ---------------- Ollama (local) ----------------
    def call_ollama(self, prompt: str, meta: Optional[Dict[str, Any]] = None) -> str:
        model = self.local_ollama_model or os.getenv("OLLAMA_DEFAULT_MODEL", DEFAULT_LOCAL_MODELS["qwen"])
        url = f"{self.ollama_host}/api/chat"
        options = {
            "temperature": float(self.local_options.get("temperature", 0.7)),
            "top_p": float(self.local_options.get("top_p", 0.9)),
            # Ollama controls the generation length with num_predict
            "num_predict": int(self.local_options.get("num_predict", self.max_tokens or 512)),
        }
        if self.local_options.get("num_ctx"):
            options["num_ctx"] = int(self.local_options["num_ctx"])
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": self.system_prompt or "You are a helpful assistant."},
                {"role": "user",   "content": prompt},
            ],
            "stream": False,
            "options": options,
        }
        if self.local_options.get("think") is not None:
            payload["think"] = bool(self.local_options["think"])
        for attempt in range(3):
            try:
                r = requests.post(url, json=payload, timeout=600)
                r.raise_for_status()
                data = r.json()
                content = ""
                if isinstance(data, dict) and "message" in data:
                    content = data["message"].get("content", "") or ""
                content = strip_think(content)
                if content.strip():
                    return self._maybe_rescore(content.strip())
                why = " (it only produced thinking: raise num_predict or set think=False)" if (
                    isinstance(data, dict) and data.get("message", {}).get("thinking")) else ""
                logger.warning("[Ollama] Attempt %d returned empty content%s. Retrying...", attempt + 1, why)
                time.sleep(2)
            except Exception as e:
                logger.error("[Ollama] Attempt %d failed: %s", attempt + 1, e)
                time.sleep(2)
        return "Local (Ollama) model did not provide a comment"

    # ---------------- Google GenAI ----------------
    def call_genai(self, prompt: str, meta: Optional[Dict[str, Any]] = None) -> str:
        key = _api_key()
        if not key:
            logger.error("[GenAI] GOOGLE_API_KEY / GEMINI_API_KEY is not set")
            return "GenAI did not provide a comment (missing GOOGLE_API_KEY)"
        for attempt in range(3):
            try:
                text = strip_think(_genai_generate(self.gemini_model, self.system_prompt, prompt, key))
                if text:
                    return self._maybe_rescore(text)
                logger.warning("[GenAI] Attempt %d returned no text. Retrying in 10s...", attempt + 1)
                time.sleep(10)
            except Exception as e:
                logger.error("[GenAI] Attempt %d failed with error: %s", attempt + 1, e)
                time.sleep(10)
        return "GenAI did not provide a comment"

    def _maybe_rescore(self, text: str) -> str:
        if not self.rescore:
            return text
        fixed, _results = replace_scores_in_perplexity(text)
        return (fixed or "").strip()


# =============================================================================
# Agents
# =============================================================================
class ExpertAgent:
    def __init__(self, name: str, model: LLMWrapper):
        self.name = name
        self.model = model
    def generate_response(self, prompt: str, meta: Optional[Dict[str, Any]] = None) -> str:
        return self.model.generate_response(prompt, meta=meta)

class MetaReviewAgent:
    def __init__(self, model: LLMWrapper):
        self.model = model
    def synthesize_and_score(self, evaluations: Dict[str, str], meta: Optional[Dict[str, Any]] = None) -> str:
        prompt = ""
        for agent, opinion in evaluations.items():
            prompt += f"[{agent}]：{opinion}\n"
        return self.model.generate_response(prompt, meta=meta)

# =============================================================================
# Data and prompts
# =============================================================================
def build_peptide_json(peptides_info):
    def _to_number(x):
        if x is None:
            return None
        try:
            return float(x)
        except Exception:
            return None

    def _sim(x):
        v = _to_number(x)
        return SIM_NOT_AVAILABLE if v is None or v != v else v          # None or NaN -> explicit text (header change 9)

    def _prop_to_string(v):
        if v is None:
            return ""
        if isinstance(v, dict):
            return "; ".join(f"{k}={v[k]}" for k in v)
        if isinstance(v, (list, tuple, set)):
            return "; ".join(map(str, v))
        return str(v)

    n = len(peptides_info)
    out = {
        "id": [f"X{i+1}" for i in range(n)],
        "seq": [],
        "amp_score": [],
        "mic_value": [],
        "plddt_score": [],
        "toxicity_score": [],
        "sim_score": [],
        "prop": [],
    }
    for p in peptides_info:
        out["seq"].append(p.get("sequence"))
        out["amp_score"].append(_to_number(p.get("amp_score")))
        out["mic_value"].append(_to_number(p.get("mic_original")))
        out["plddt_score"].append(_to_number(p.get("plddt_score")))
        out["toxicity_score"].append(_to_number(p.get("toxicity_score")))
        out["sim_score"].append(_sim(p.get("similarity_score")))
        out["prop"].append(_prop_to_string(p.get("physicochemical_propertie")))

    json_str = json.dumps(out, ensure_ascii=False)
    gemini_content = [{"role": "user", "parts": [{"text": json_str}]}]
    return out, json_str, gemini_content

def file_to_string(filename):
    with open(filename, 'r', encoding='utf-8') as file:
        return file.read()

def _load_prompt(amp_generator_root=None, drift=''):
    """The English prompts (upstream loaded the Chinese files from <root>/utils/prompt/). Copied unchanged into ./prompt."""
    if drift:
        raise ValueError("drift word lists (INDEPENDENT_REVIEWER_AGENT_PLUS/MINUS.txt) are not in the upstream repo")
    INDEPENDENT_REVIEWER_AGENT = file_to_string(os.path.join(PROMPT_DIR, "INDEPENDENT_REVIEWER_AGENT_en.txt"))
    AREA_CHAIR_AGENT = file_to_string(os.path.join(PROMPT_DIR, "AREA_CHAIR_AGENT_en.txt"))
    return INDEPENDENT_REVIEWER_AGENT, AREA_CHAIR_AGENT

def _load_default_empty_evaluation():
    return '''[EFF:][comment]None[Tags: None][notes]None[Dist: (0)] [Num: 1]
[Safe:][comment]None[Tags: None][notes]None[Dist: (0)] [Num: 1]
[DevStruct:][comment]None[Tags: None][notes]None[Dist: (0)] [Num: 1]
[Orig:][comment]None[Tags: None][notes]None[Dist: (0)] [Num: 1]
'''

def _make_local_triplet(base_label: str, make_wrapper_fn):
    """
    Build the three local reviewers: <base_label> 1/2/3,
    e.g. base_label='Qwen' -> {'Qwen 1': ExpertAgent(...), ...}
    The three reviewers share one LLMWrapper (so the model is not loaded twice).
    """
    shared = make_wrapper_fn()
    return OrderedDict([
        (f"{base_label} 1", ExpertAgent(f"{base_label} 1", shared)),
        (f"{base_label} 2", ExpertAgent(f"{base_label} 2", shared)),
        (f"{base_label} 3", ExpertAgent(f"{base_label} 3", shared)),
    ])

# =============================================================================
# Build the reviewers / Area Chair of an experiment
# =============================================================================
def build_agents_by_experiment(
    experiment: str,
    INDEPENDENT_REVIEWER_AGENT: str,
    AREA_CHAIR_AGENT: str,
    amp_generator_root: Optional[str] = None,
    local_models: Optional[Dict[str, str]] = None,
    ollama_host: Optional[str] = None,
    local_options: Optional[Dict[str, Any]] = None,
    rescore: bool = False,
    gemini_model: Optional[str] = None,
):
    """
    Returns: (agents_dict, meta_reviewer_agent)

    - all_llama_local:            reviewers Llama 1 / 2 / 3, Llama Area Chair
    - all_qwen_local:             reviewers Qwen 1 / 2 / 3, Qwen Area Chair
    - qwen_reviewers_gemini_ac:   reviewers Qwen 1 / 2 / 3 (Ollama), Gemini Area Chair   (NEW)
    - qwen_gemini_reviewers_gemini_ac:  reviewers Qwen (Ollama) and Gemini, Gemini Area Chair   (NEW, our setup; 2 reviewers = no penalty)
    """
    local_models = {**DEFAULT_LOCAL_MODELS, **(local_models or {})}
    local_options = local_options or dict(DEFAULT_LOCAL_OPTIONS)
    ollama_host = ollama_host or OLLAMA_HOST

    def _local(role_prompt, max_tokens, tag, do_rescore=False):
        return LLMWrapper(
            "ollama", role_prompt, max_tokens, amp_generator_root,
            local_ollama_model=local_models[tag], ollama_host=ollama_host, local_options=local_options,
            rescore=do_rescore,
        )

    # local reviewer / local AC
    def _local_llama_reviewer():
        return _local(INDEPENDENT_REVIEWER_AGENT, 512, "llama", rescore)

    def _local_qwen_reviewer():
        return _local(INDEPENDENT_REVIEWER_AGENT, 512, "qwen", rescore)

    def _ac_local_llama():
        return _local(AREA_CHAIR_AGENT, 2048, "llama")

    def _ac_local_qwen():
        return _local(AREA_CHAIR_AGENT, 2048, "qwen")

    def _ac_gemini():
        return LLMWrapper("genai", AREA_CHAIR_AGENT, 2048, amp_generator_root, gemini_model=gemini_model)

    def _gemini_reviewer():
        return LLMWrapper("genai", INDEPENDENT_REVIEWER_AGENT, 512, amp_generator_root, gemini_model=gemini_model, rescore=rescore)

    experiment = (experiment or "qwen_gemini_reviewers_gemini_ac").lower()

    if experiment == "qwen_gemini_reviewers_gemini_ac":
        agents = OrderedDict([
            ("Qwen", ExpertAgent("Qwen", _local_qwen_reviewer())),
            ("Gemini", ExpertAgent("Gemini", _gemini_reviewer())),
        ])
        meta_reviewer = MetaReviewAgent(_ac_gemini())

    elif experiment == "all_llama_local":
        agents = _make_local_triplet("Llama", _local_llama_reviewer)
        meta_reviewer = MetaReviewAgent(_ac_local_llama())

    elif experiment == "all_qwen_local":
        agents = _make_local_triplet("Qwen", _local_qwen_reviewer)
        meta_reviewer = MetaReviewAgent(_ac_local_qwen())

    elif experiment == "qwen_reviewers_gemini_ac":
        agents = _make_local_triplet("Qwen", _local_qwen_reviewer)
        meta_reviewer = MetaReviewAgent(_ac_gemini())

    else:
        raise ValueError(f"Unknown or not-ported experiment mode: {experiment}")

    return agents, meta_reviewer

# =============================================================================
# Main flow
# =============================================================================
def run_pipeline(
    peptides_info: List[Dict],
    amp_generator_root: Optional[str] = None,
    skip_agents: Optional[List[str]] = None,
    meta: Optional[Dict[str, Any]] = None,
    drift_wordlist: str = '',
    experiment: str = "qwen_gemini_reviewers_gemini_ac",
    local_models: Optional[Dict[str, str]] = None,
    ollama_host: Optional[str] = None,
    local_options: Optional[Dict[str, Any]] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
    rescore: bool = False,
    gemini_model: Optional[str] = None,
    agents_override=None,
    retry_unparsed: bool = False,
):
    """
    - experiment: 'all_llama_local' | 'all_qwen_local' | 'qwen_reviewers_gemini_ac' | 'qwen_gemini_reviewers_gemini_ac'
    - local_models: {'llama': 'llama3.1:8b', 'qwen': 'qwen3.5:9b'}
    - ollama_host: 'http://localhost:11434'
    - local_options: {'temperature': 0.7, 'top_p': 0.9, 'num_predict': 1024, 'num_ctx': 16384, 'think': None}
    - diagnostics: optional dict, filled in place (change 7)
    - agents_override: (agents, meta_reviewer) built by the caller (tests, or to reuse the same wrappers for many batches)
    - retry_unparsed: header change 11 (default False = upstream behaviour)
    Returns (critical_comments, critical_score, evaluations) as upstream.
    """
    meta = dict(meta or {})
    skip_agents = list(skip_agents or [])
    if len(skip_agents) == 3:
        return "None", 0.0, {}

    if agents_override is not None:
        agents, meta_reviewer = agents_override
    else:
        INDEPENDENT_REVIEWER_AGENT, AREA_CHAIR_AGENT = _load_prompt(amp_generator_root=amp_generator_root, drift=drift_wordlist)

        # build the agents
        agents, meta_reviewer = build_agents_by_experiment(
            experiment=experiment,
            INDEPENDENT_REVIEWER_AGENT=INDEPENDENT_REVIEWER_AGENT,
            AREA_CHAIR_AGENT=AREA_CHAIR_AGENT,
            amp_generator_root=amp_generator_root,
            local_models=local_models,
            ollama_host=ollama_host,
            local_options=local_options,
            rescore=rescore,
            gemini_model=gemini_model,
        )

    # === compatibility with the old skip names (GenAI/Perplexity/OpenAI) ===
    legacy_order = ["GenAI", "Perplexity", "OpenAI"]
    agent_name_list = list(agents.keys())
    if set(legacy_order).issubset(set(agent_name_list)):
        # the experiment still uses the old three-vendor names: no mapping needed
        normalized_skips = set(skip_agents or [])
    else:
        # the experiment uses local names (Llama i / Qwen i): map the old names to reviewer 1/2/3 in order
        map_legacy = {
            legacy_order[i]: agent_name_list[i]
            for i in range(min(3, len(agent_name_list)))
        }
        normalized_skips = set(map_legacy.get(s, s) for s in (skip_agents or []))

    _, json_str, _ = build_peptide_json(peptides_info)

    # Area Chair label (logging only)
    ac_label_map = {
        "all_llama_local": "Llama AC",
        "all_qwen_local": "Qwen AC",
        "qwen_reviewers_gemini_ac": "Gemini AC",
        "qwen_gemini_reviewers_gemini_ac": "Gemini AC",
    }
    ac_label = ac_label_map.get((experiment or "").lower(), "MetaReviewer")

    # three reviewers, independently
    evaluations = {}
    format_check = {}
    for name, agent in agents.items():
        info = {**meta, "agent": name}
        if name in normalized_skips:
            logger.info("%s: skipped", name)
            evaluations[name] = _load_default_empty_evaluation()
        else:
            logger.info("%s: evaluating", name)
            text = agent.generate_response(json_str, meta=info)
            n0 = scored_dims(text)
            fc = {"first_scored_dims": n0, "retried": False, "recovered": False}
            if retry_unparsed and n0 == 0 and not is_failed_reply(text) and _is_local_reviewer(agent):     # header change 11
                logger.warning("%s: reply has no parsed [Score_*] tag (free text?); asking once more with a format reminder", name)
                text2 = agent.generate_response(json_str + FORMAT_REMINDER, meta={**info, "retry": 1})
                n1 = scored_dims(text2)
                fc.update(retried=True, retry_scored_dims=n1, recovered=n1 > 0)
                if n1 > 0:
                    text = text2
            evaluations[name] = text
            format_check[name] = fc
            logger.info("[%s]:\n%s", name, evaluations[name])

    # Area Chair: aggregate and score
    max_retry = 3
    info = {**meta, "agent": ac_label}
    parse_ok = False
    raw_ac = ""
    critical_comments, critical_score = "", None
    for attempt in range(max_retry):
        meta_review_output = meta_reviewer.synthesize_and_score(evaluations, meta=info)
        logger.info("%s\n%s", ac_label, meta_review_output)
        raw_ac = meta_review_output

        meta_review_output = format_area_meta_with_scores(evaluations, meta_review_output)
        lines = meta_review_output.strip().split("\n")
        critical_comments = "".join(lines[:-1])

        try:
            m = re.search(r"(?mi)^\[MetaScore:\s*([+-]?\d+(?:\.\d+)?)\]\s*$", lines[-1])
            critical_score = float(m.group(1))
            parse_ok = True
            break
        except Exception as e:
            logger.warning("attempt %d: parsing failed: %s", attempt + 1, e)
            critical_score = None
            if attempt == max_retry - 1:
                critical_score = 0.0

    logger.info("Meta review: %s | score %s", critical_comments, critical_score)
    if diagnostics is not None:
        per_dim = compute_metacore_all(evaluations, raw_ac)
        overall, comps = compute_meta_score(per_dim)
        diagnostics.update({
            "parse_ok": parse_ok, "attempts": attempt + 1, "ac_raw": raw_ac, "ac_formatted": meta_review_output, "format_check": format_check,
            "per_dim": per_dim, "components": comps, "overall": overall,
            "responders": {d: per_dim[d]["debug"]["num_responders"] for d in per_dim},
            "gamma": {d: per_dim[d]["debug"]["gamma"] for d in per_dim},
            "penalty_applied": any(per_dim[d]["debug"]["num_responders"] >= 3 and per_dim[d]["debug"]["gamma"] < 1.0 for d in per_dim),
        })
    return critical_comments, critical_score, evaluations
