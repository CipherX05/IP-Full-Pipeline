"""LLM wrappers (Ollama, Gemini), the reviewer/Area Chair agents and run_pipeline of the MAC-AMP port, with every network call mocked."""
import hashlib
import json
import os
import sys
import types
import pytest
from ampdesign.macamp_port import discussion_agents as da
from test_macamp_area_chair import AREA, REVIEWERS, chair, rev


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(da.time, "sleep", lambda s: None)


# ---------------------------------------------------------------- strip_think
@pytest.mark.parametrize("raw, clean", [
    ("<think>plan the answer</think>\nanswer", "answer"),
    ("<think>a</think><think>b</think>x", "x"),
    ("answer only", "answer only"),
    ("<think>never closed because num_predict ran out", ""),
    ("kept<think>never closed", "kept"),
    ("<THINK>upper</THINK>ok", "ok"),
    ("<think>multi\nline\n[EFF:] not an answer</think>\n[EFF:][comment]c", "[EFF:][comment]c"),
    ("", ""),
])
def test_strip_think(raw, clean):
    assert da.strip_think(raw) == clean


# ---------------------------------------------------------------- Ollama
class Resp:
    def __init__(self, content="", thinking=None, status=200):
        self._d = {"message": {"role": "assistant", "content": content, **({"thinking": thinking} if thinking else {})}}
        self.status = status
    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")
    def json(self): return self._d


@pytest.fixture
def posts(monkeypatch):
    calls = []
    queue = []
    def fake_post(url, json=None, timeout=None, **kw):
        calls.append({"url": url, "json": json, "timeout": timeout})
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
    monkeypatch.setattr(da.requests, "post", fake_post)
    return calls, queue


def test_ollama_request_has_the_upstream_shape(posts):
    calls, queue = posts
    queue.append(Resp("  hello  "))
    w = da.LLMWrapper("ollama", "SYSTEM", 512, local_ollama_model="qwen3.5:9b", ollama_host="http://h:11434",
                      local_options={"temperature": 0.7, "top_p": 0.9, "num_predict": 1024, "num_ctx": 16384})
    assert w.generate_response("USER") == "hello"
    c = calls[0]
    assert c["url"] == "http://h:11434/api/chat" and c["timeout"] == 600
    p = c["json"]
    assert p["model"] == "qwen3.5:9b" and p["stream"] is False
    assert p["messages"] == [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "USER"}]
    assert p["options"] == {"temperature": 0.7, "top_p": 0.9, "num_predict": 1024, "num_ctx": 16384}
    assert "think" not in p                                      # server default unless asked


def test_ollama_think_flag_is_sent_only_when_set(posts):
    calls, queue = posts
    queue.extend([Resp("a"), Resp("b")])
    da.LLMWrapper("ollama", "S", 512, local_options={"think": False}).generate_response("u")
    da.LLMWrapper("ollama", "S", 512, local_options={"think": True}).generate_response("u")
    assert calls[0]["json"]["think"] is False and calls[1]["json"]["think"] is True


def test_the_qwen_experiment_turns_thinking_off_by_default(posts):
    calls, queue = posts
    queue.append(Resp("ok"))
    r, a = da._load_prompt()
    agents, _ = da.build_agents_by_experiment("qwen_reviewers_gemini_ac", r, a)
    next(iter(agents.values())).generate_response("u")
    assert calls[0]["json"]["think"] is False and calls[0]["json"]["options"]["num_ctx"] == 16384


def test_ollama_default_options_include_the_context_window(posts):
    calls, queue = posts
    queue.append(Resp("a"))
    da.LLMWrapper("ollama", "S", 512).generate_response("u")
    assert calls[0]["json"]["options"]["num_ctx"] == da.DEFAULT_LOCAL_OPTIONS["num_ctx"] == 16384
    assert calls[0]["json"]["options"]["num_predict"] == 512        # max_tokens when no local_options (upstream)


def test_ollama_strips_think_blocks_before_returning(posts):
    calls, queue = posts
    queue.append(Resp("<think>I should score EFF first</think>\n[EFF:][comment]c[Tags: none][Score_EFF: +0.100][notes]none"))
    out = da.LLMWrapper("ollama", "S", 512).generate_response("u")
    assert out.startswith("[EFF:]") and "think" not in out


def test_ollama_retries_on_empty_reply_and_on_errors(posts):
    calls, queue = posts
    queue.extend([Resp("<think>only thinking, then cut off"), RuntimeError("connection refused"), Resp("finally")])
    assert da.LLMWrapper("ollama", "S", 512).generate_response("u") == "finally"
    assert len(calls) == 3


def test_ollama_gives_upstreams_fallback_text_after_three_failures(posts):
    calls, queue = posts
    queue.extend([Resp(""), Resp("", thinking="long reasoning"), RuntimeError("boom")])
    assert da.LLMWrapper("ollama", "S", 512).generate_response("u") == "Local (Ollama) model did not provide a comment"
    assert len(calls) == 3


def test_ollama_rescore_option_recomputes_the_score_from_the_tags(posts):
    calls, queue = posts
    text = ("[EFF:][comment]c[Tags: (core=mic_band, state=low, p=1.00) | (core=amp_likelihood, state=high, p=0.85)][Score_EFF: +9.999][notes]none\n"
            "[Safe:][comment]c[Tags: none][Score_Safe: +5.000][notes]none\n"
            "[DevStruct:][comment]c[Tags: (core=plddt, state=high, p=0.60)][Score_DS: +0.100][notes]none\n"
            "[Orig:][comment]c[Tags: (core=foldseek_similarity, state=high, p=1.00)][Score_Orig: +0.700][notes]none")
    queue.extend([Resp(text), Resp(text)])
    as_is = da.LLMWrapper("ollama", "S", 512).generate_response("u")
    fixed = da.LLMWrapper("ollama", "S", 512, rescore=True).generate_response("u")
    assert "[Score_EFF: +9.999]" in as_is                           # default = upstream behaviour for Ollama: nothing is recomputed
    assert "[Score_EFF: +0.670]" in fixed                           # 0.50 * 1.00 + 0.20 * 0.85
    assert "[Score_DS: +0.240]" in fixed                            # 0.40 * 0.60
    assert "[Score_Orig: -0.400]" in fixed                          # -0.40 * 1.00
    assert "[Score_Safe: +0.000]" in fixed                          # no tags -> 0 (the core lookup finds nothing)


def test_unported_backends_are_refused():
    for name in ("openai", "perplexity"):
        with pytest.raises(ValueError, match="only 'genai' and 'ollama'"):
            da.LLMWrapper(name, "S", 512).generate_response("u")


# ---------------------------------------------------------------- Gemini
class Part:  # google.generativeai response shape
    def __init__(self, text): self.text = text
class Cand:
    def __init__(self, text): self.content = types.SimpleNamespace(parts=[Part(text)])
class GResp:
    def __init__(self, text): self.candidates = [Cand(text)] if text else []


def install_fake_legacy_sdk(monkeypatch, replies):
    log = {"configure": [], "models": [], "calls": []}
    class Model:
        def __init__(self, model_name, system_instruction=None): log["models"].append((model_name, system_instruction))
        def generate_content(self, contents):
            log["calls"].append(contents)
            r = replies.pop(0)
            if isinstance(r, Exception):
                raise r
            return GResp(r)
    mod = types.ModuleType("google.generativeai")
    mod.configure = lambda api_key: log["configure"].append(api_key)
    mod.GenerativeModel = Model
    monkeypatch.setitem(sys.modules, "google.generativeai", mod)
    return log


def test_gemini_without_a_key_returns_upstreams_missing_key_reply(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False); monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    out = da.LLMWrapper("genai", "S", 2048).generate_response("u")
    assert out == "GenAI did not provide a comment (missing GOOGLE_API_KEY)"


def test_gemini_call_with_the_legacy_sdk(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False); monkeypatch.setenv("GEMINI_API_KEY", "k-test")
    log = install_fake_legacy_sdk(monkeypatch, ["<think>x</think>chair text"])
    out = da.LLMWrapper("genai", "AC PROMPT", 2048).generate_response("batch text")
    assert out == "chair text"
    assert log["configure"] == ["k-test"] and log["models"] == [(da.GEMINI_MODEL, "AC PROMPT")] and log["calls"] == ["batch text"]


def test_gemini_model_name_is_a_parameter(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "k")
    log = install_fake_legacy_sdk(monkeypatch, ["ok"])
    da.LLMWrapper("genai", "S", 2048, gemini_model="gemini-2.5-flash").generate_response("u")
    assert log["models"][0][0] == "gemini-2.5-flash"


def test_gemini_retries_then_gives_up_with_upstreams_text(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "k")
    log = install_fake_legacy_sdk(monkeypatch, ["", RuntimeError("quota"), ""])
    assert da.LLMWrapper("genai", "S", 2048).generate_response("u") == "GenAI did not provide a comment"
    assert len(log["calls"]) == 3
    log = install_fake_legacy_sdk(monkeypatch, [RuntimeError("quota"), "second try works"])
    assert da.LLMWrapper("genai", "S", 2048).generate_response("u") == "second try works"


def test_gemini_new_sdk_is_used_when_the_legacy_one_is_missing(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "k-new")
    monkeypatch.setitem(sys.modules, "google.generativeai", None)           # makes `import google.generativeai` raise ImportError
    seen = {}
    class Models:
        def generate_content(self, model, contents, config):
            seen.update(model=model, contents=contents, system=config.system_instruction)
            return types.SimpleNamespace(text="  from the new sdk  ")
    mod = types.ModuleType("google.genai")
    mod.Client = lambda api_key: (seen.update(key=api_key), types.SimpleNamespace(models=Models()))[1]
    mod.types = types.SimpleNamespace(GenerateContentConfig=lambda system_instruction: types.SimpleNamespace(system_instruction=system_instruction))
    monkeypatch.setitem(sys.modules, "google.genai", mod)
    monkeypatch.setattr(sys.modules["google"], "genai", mod, raising=False)
    assert da.LLMWrapper("genai", "AC", 2048).generate_response("u") == "from the new sdk"
    assert seen == {"key": "k-new", "model": da.GEMINI_MODEL, "contents": "u", "system": "AC"}


# ---------------------------------------------------------------- agents and the experiment builder
def test_the_qwen_reviewers_gemini_ac_experiment():
    r, a = da._load_prompt()
    agents, chair_agent = da.build_agents_by_experiment("qwen_reviewers_gemini_ac", r, a)
    assert list(agents) == ["Qwen 1", "Qwen 2", "Qwen 3"]
    shared = {id(x.model) for x in agents.values()}
    assert len(shared) == 1                                             # one wrapper, as upstream's triplet
    w = next(iter(agents.values())).model
    assert w.name == "ollama" and w.local_ollama_model == "qwen3.5:9b" and w.system_prompt == r
    assert chair_agent.model.name == "genai" and chair_agent.model.system_prompt == a


def test_the_two_reviewer_experiment_is_the_default_and_uses_qwen_and_gemini_as_reviewers():
    import inspect
    assert inspect.signature(da.run_pipeline).parameters["experiment"].default == "qwen_gemini_reviewers_gemini_ac"
    r, a = da._load_prompt()
    agents, chair_agent = da.build_agents_by_experiment("qwen_gemini_reviewers_gemini_ac", r, a, rescore=True, gemini_model="gemini-x")
    assert list(agents) == ["Qwen", "Gemini"]
    q, g = agents["Qwen"].model, agents["Gemini"].model
    assert q.name == "ollama" and q.local_ollama_model == "qwen3.5:9b" and q.system_prompt == r and q.rescore is True
    assert g.name == "genai" and g.system_prompt == r and g.gemini_model == "gemini-x" and g.rescore is True      # Gemini reviews with the REVIEWER prompt
    assert chair_agent.model.name == "genai" and chair_agent.model.system_prompt == a and chair_agent.model.gemini_model == "gemini-x"
    assert g is not chair_agent.model


def test_the_default_gemini_model_is_the_one_that_answered_for_our_key():
    # gemini-2.5-pro (upstream's) returned 404 "no longer available to new users" for it on 25 Oct 2026; gemini-2.5-flash answered every call
    assert da.GEMINI_MODEL == os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def test_gemini_reviewer_output_is_rescored_from_its_own_tags(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "k")
    text = ("[EFF:][comment]c[Tags: (core=mic_band, state=low, p=1.00) | (core=amp_likelihood, state=high, p=0.85)][Score_EFF: +9.999][notes]none\n"
            "[Safe:][comment]c[Tags: none][Score_Safe: +5.000][notes]none\n"
            "[DevStruct:][comment]c[Tags: (core=plddt, state=high, p=0.60)][Score_DS: +0.100][notes]none\n"
            "[Orig:][comment]c[Tags: (core=foldseek_similarity, state=high, p=1.00)][Score_Orig: +0.700][notes]none")
    install_fake_legacy_sdk(monkeypatch, [text, text])
    assert "[Score_EFF: +9.999]" in da.LLMWrapper("genai", "S", 512).generate_response("u")
    assert "[Score_EFF: +0.670]" in da.LLMWrapper("genai", "S", 512, rescore=True).generate_response("u")


@pytest.mark.parametrize("text, failed", [
    ("GenAI did not provide a comment", True), ("GenAI did not provide a comment (missing GOOGLE_API_KEY)", True),
    ("Local (Ollama) model did not provide a comment", True), ("", True), (None, True), ("   ", True),
    ("[EFF:][comment]c[Tags: none][Score_EFF: +0.100][notes]none", False)])
def test_is_failed_reply(text, failed):
    assert da.is_failed_reply(text) is failed


def test_unported_experiments_raise():
    r, a = da._load_prompt()
    for exp in ("baseline_api", "qwen_reviewers_gpt5_ac", "api_reviewers_qwen_ac", "nonsense"):
        with pytest.raises(ValueError):
            da.build_agents_by_experiment(exp, r, a)


def test_meta_review_agent_builds_the_chair_input_like_upstream():
    seen = {}
    class W:
        def generate_response(self, prompt, meta=None): seen["p"] = prompt; return "ok"
    da.MetaReviewAgent(W()).synthesize_and_score({"Qwen 1": "A", "Qwen 2": "B"})
    assert seen["p"] == "[Qwen 1]：A\n[Qwen 2]：B\n"                      # note the full-width colon, kept from upstream


# ---------------------------------------------------------------- build_peptide_json
def test_build_peptide_json():
    info = [{"sequence": "KKLL", "amp_score": 0.7, "mic_original": 12.0, "plddt_score": "0.8", "toxicity_score": None, "similarity_score": "oops",
             "physicochemical_propertie": {"gravy": 0.1, "instability_index": 15.0}},
            {"sequence": "GG", "physicochemical_propertie": ["a", "b"]}]
    out, js, gem = da.build_peptide_json(info)
    assert out["id"] == ["X1", "X2"] and out["seq"] == ["KKLL", "GG"]
    assert out["amp_score"] == [0.7, None] and out["mic_value"] == [12.0, None] and out["plddt_score"] == [0.8, None]
    assert out["toxicity_score"] == [None, None]
    assert out["sim_score"] == [da.SIM_NOT_AVAILABLE, da.SIM_NOT_AVAILABLE]          # unreadable ("oops") and absent: explicit text, not null
    assert out["prop"] == ["gravy=0.1; instability_index=15.0", "a; b"]
    assert json.loads(js) == out and "null" in js and gem[0]["parts"][0]["text"] == js       # the other missing fields are still null


def test_a_missing_similarity_is_sent_as_explicit_text_and_a_number_passes_through_unchanged():
    assert da.SIM_NOT_AVAILABLE == "foldseek_similarity: not available"
    info = [{"sequence": "A", "similarity_score": 0.37}, {"sequence": "B", "similarity_score": None}, {"sequence": "C"},
            {"sequence": "D", "similarity_score": float("nan")}, {"sequence": "E", "similarity_score": "0.5"}, {"sequence": "F", "similarity_score": 0.0}]
    out, js, _ = da.build_peptide_json(info)
    assert out["sim_score"] == [0.37, da.SIM_NOT_AVAILABLE, da.SIM_NOT_AVAILABLE, da.SIM_NOT_AVAILABLE, 0.5, 0.0]     # 0.0 is a real value
    json.loads(js)                                                                    # still valid JSON (no bare NaN)
    # with Foldseek present the reviewer input is exactly what upstream builds (numbers only)
    out2, js2, _ = da.build_peptide_json([{"sequence": "A", "similarity_score": 0.37}, {"sequence": "B", "similarity_score": 0.12}])
    assert out2["sim_score"] == [0.37, 0.12] and da.SIM_NOT_AVAILABLE not in js2


def test_the_reviewers_receive_the_not_available_text_through_run_pipeline():
    peps = [dict(PEPS[0], similarity_score=None), dict(PEPS[0], sequence="RRLLRRLLRR", similarity_score=0.3)]
    agents = agents_for([REVIEWERS["Qwen 1"], REVIEWERS["Qwen 2"], REVIEWERS["Qwen 3"]], [AREA])
    da.run_pipeline(peps, agents_override=agents)
    sent = json.loads(agents[0]["Qwen 1"].prompts[0])
    assert sent["sim_score"] == [da.SIM_NOT_AVAILABLE, 0.3]


# ---------------------------------------------------------------- prompts are the upstream files, unchanged
UP = os.path.join(os.path.dirname(__file__), "..", "..", "MAC-AMP_v1-main", "Generation_Module")


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


@pytest.mark.skipif(not os.path.isdir(UP), reason="MAC-AMP clone not next to the project")
def test_copied_assets_are_byte_identical_to_upstream():
    here = os.path.join(os.path.dirname(da.__file__))
    # the reviewer prompt is NOT in this list any more: it has two documented edits (next test)
    pairs = [(os.path.join(here, "prompt", f), os.path.join(UP, "utils", "prompt", f)) for f in ("AREA_CHAIR_AGENT_en.txt", "CoreWordList_en.json")]
    pairs.append((os.path.join(here, "data", "AMP.pkl.gz"), os.path.join(UP, "macrel_predictor", "AMP.pkl.gz")))
    for ours, theirs in pairs:
        assert md5(ours) == md5(theirs), ours


# the two documented deviations of the reviewer prompt (header change 10 of discussion_agents.py), spelled out so a silent change is caught
PROVISION_ANCHOR = ("3. Only use the current batch input fields: id / seq / amp_score / mic_value / plddt_score / toxicity_score / sim_score / prop; "
                    "prop[i] is the single-line physicochemical summary string for the sequence. do not use wet-lab experiments or external sources.\n\n")
PROVISION_4 = ('4. When an entry of sim_score is "foldseek_similarity: not available" (the similarity step did not run or failed for that peptide), '
               'do not infer or estimate its similarity from the sequence or from any other field, and score Orig only from batch diversity '
               'and low-complexity / k-mer evidence.\n\n')


@pytest.mark.skipif(not os.path.isdir(UP), reason="MAC-AMP clone not next to the project")
def test_the_reviewer_prompt_differs_from_upstream_only_by_the_two_documented_edits():
    name = "INDEPENDENT_REVIEWER_AGENT_en.txt"
    lf = lambda s: s.replace("\r\n", "\n")          # a Windows checkout with core.autocrlf=true gives CRLF; .gitattributes pins LF, this makes the test independent of it anyway
    upstream = lf(open(os.path.join(UP, "utils", "prompt", name), encoding="utf-8", newline="").read())
    expected = upstream.replace("free-text Chinese comment", "free-text English comment")
    assert expected.count(PROVISION_ANCHOR) == 1
    expected = expected.replace(PROVISION_ANCHOR, PROVISION_ANCHOR + PROVISION_4)
    ours = lf(open(os.path.join(os.path.dirname(da.__file__), "prompt", name), encoding="utf-8", newline="").read())
    assert ours == expected


def test_the_reviewer_prompt_no_longer_asks_for_chinese_and_names_the_not_available_text():
    r, _ = da._load_prompt()
    assert "Chinese" not in r and "free-text English comment" in r
    assert PROVISION_4.strip() in r and da.SIM_NOT_AVAILABLE in r


def test_the_mic_unit_line_of_the_reviewer_prompt_is_unchanged():
    # We feed the converted MIC (ug/mL) instead of editing this line.
    r, _ = da._load_prompt()
    assert "original MIC predicted values (unit: μg/mL, smaller values indicate better performance" in r


# ---------------------------------------------------------------- run_pipeline with fake agents
class FixedAgent:
    def __init__(self, text): self.text, self.prompts = text, []
    def generate_response(self, prompt, meta=None):
        self.prompts.append(prompt)
        return self.text


class FixedChair:
    def __init__(self, *texts): self.texts, self.calls = list(texts), []
    def synthesize_and_score(self, evaluations, meta=None):
        self.calls.append(dict(evaluations))
        return self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]


PEPS = [{"sequence": "KKLLKKLLKK", "amp_score": 0.9, "mic_original": 5.0, "plddt_score": 0.8, "toxicity_score": 0.1, "similarity_score": 0.2,
         "physicochemical_propertie": {"gravy": 0.1}}]


def agents_for(texts, chair_texts):
    names = ["Qwen 1", "Qwen 2", "Qwen 3"]
    return {n: FixedAgent(t) for n, t in zip(names, texts)}, FixedChair(*chair_texts)


def test_run_pipeline_hand_checked_score_and_diagnostics():
    agents = agents_for([REVIEWERS["Qwen 1"], REVIEWERS["Qwen 2"], REVIEWERS["Qwen 3"]], [AREA])
    diag = {}
    comments, score, evals = da.run_pipeline(PEPS, skip_agents=[], agents_override=agents, diagnostics=diag)
    assert score == pytest.approx(0.21)                               # see test_macamp_area_chair: 0.36 + 0.2 + 0.28 + 0 over 4
    assert list(evals) == ["Qwen 1", "Qwen 2", "Qwen 3"] and "[MetaScore_EFF: +0.360]" in comments
    assert diag["parse_ok"] and diag["attempts"] == 1 and diag["responders"] == {"EFF": 3, "Safe": 3, "DevStruct": 3, "Orig": 3}
    assert diag["gamma"]["EFF"] == pytest.approx(0.6) and diag["penalty_applied"] is True
    # every reviewer got the same batch JSON
    sent = json.loads(agents[0]["Qwen 1"].prompts[0])
    assert sent["id"] == ["X1"] and sent["seq"] == ["KKLLKKLLKK"] and sent["mic_value"] == [5.0] and sent["prop"] == ["gravy=0.1"]
    assert agents[0]["Qwen 2"].prompts == agents[0]["Qwen 1"].prompts


def test_run_pipeline_with_two_scoring_reviewers_applies_no_penalty():
    agents = agents_for([REVIEWERS["Qwen 1"], REVIEWERS["Qwen 2"], "Local (Ollama) model did not provide a comment"], [AREA])
    diag = {}
    _, score, _ = da.run_pipeline(PEPS, agents_override=agents, diagnostics=diag)
    assert score == pytest.approx(0.20) and diag["penalty_applied"] is False
    assert diag["responders"]["EFF"] == 2 and diag["gamma"] == {"EFF": 1.0, "Safe": 1.0, "DevStruct": 1.0, "Orig": 1.0}


def test_two_reviewers_get_no_penalty_even_when_the_chair_reports_strong_disagreement():
    """Our setup (Qwen + Gemini): AREA is the same chair text that gives gamma = 0.6 with three reviewers (score 0.21)."""
    agents = ({"Qwen": FixedAgent(REVIEWERS["Qwen 1"]), "Gemini": FixedAgent(REVIEWERS["Qwen 2"])}, FixedChair(AREA))
    diag = {}
    _, score, _ = da.run_pipeline(PEPS, agents_override=agents, diagnostics=diag)
    assert score == pytest.approx(0.20)                                     # plain mean of the two reviewers: the review is not disagreement-aware
    assert diag["penalty_applied"] is False and diag["responders"] == {"EFF": 2, "Safe": 2, "DevStruct": 2, "Orig": 2}
    assert diag["gamma"] == {"EFF": 1.0, "Safe": 1.0, "DevStruct": 1.0, "Orig": 1.0}


def test_a_failed_area_chair_silently_removes_the_penalty_even_with_three_reviewers():
    """Found in the first real run (gemini-2.5-pro answered 404 three times): the failure text has no [Dist] groups, so no penalty, and the
    run still returns a score (here 0.30 = the unpenalised mean, instead of 0.21)."""
    agents = agents_for([REVIEWERS["Qwen 1"], REVIEWERS["Qwen 2"], REVIEWERS["Qwen 3"]], ["GenAI did not provide a comment"])
    diag = {}
    comments, score, _ = da.run_pipeline(PEPS, agents_override=agents, diagnostics=diag)
    assert score == pytest.approx(0.30) and diag["penalty_applied"] is False and diag["parse_ok"] is True
    assert da.is_failed_reply(diag["ac_raw"]) and comments.startswith("GenAI did not provide a comment")


def test_run_pipeline_skip_agents_maps_the_old_names_to_reviewer_positions():
    agents = agents_for([REVIEWERS["Qwen 1"], REVIEWERS["Qwen 2"], REVIEWERS["Qwen 3"]], [AREA])
    diag = {}
    _, score, evals = da.run_pipeline(PEPS, skip_agents=["GenAI"], agents_override=agents, diagnostics=diag)
    assert agents[0]["Qwen 1"].prompts == [] and evals["Qwen 1"] == da._load_default_empty_evaluation()      # "GenAI" = reviewer 1
    assert diag["responders"]["EFF"] == 2
    assert da.run_pipeline(PEPS, skip_agents=["GenAI", "Perplexity", "OpenAI"], agents_override=agents) == ("None", 0.0, {})


def test_run_pipeline_retries_the_chair_and_falls_back_to_zero():
    bad = AREA + "[MetaScore: +0.500]\nsome trailing line\n"          # an earlier MetaScore tag: the LAST line is not a MetaScore line
    agents = agents_for([REVIEWERS["Qwen 1"]] * 3, [bad])
    diag = {}
    comments, score, _ = da.run_pipeline(PEPS, agents_override=agents, diagnostics=diag)
    assert score == 0.0 and diag["parse_ok"] is False and diag["attempts"] == 3
    assert len(agents[1].calls) == 3                                   # the Area Chair was asked 3 times (upstream max_retry)


def test_run_pipeline_parses_the_overall_tag_with_a_sign():
    agents = agents_for([rev(-.5, -.5, -.5, -.5)] * 3, [chair("none", "none", "none", "none")])
    _, score, _ = da.run_pipeline(PEPS, agents_override=agents)
    assert score == pytest.approx(-0.5)


def test_run_pipeline_full_path_with_mocked_ollama_and_gemini(monkeypatch, posts):
    """No agents_override: the real builder, three Qwen calls through mocked requests.post, the chair through the fake Gemini SDK."""
    calls, queue = posts
    queue.extend([Resp(rev(.6, .2, .4, .0)), Resp("<think>hm</think>" + rev(.3, .1, .2, -.2)), Resp(rev(.9, .3, .6, .2))])
    monkeypatch.setenv("GOOGLE_API_KEY", "k")
    log = install_fake_legacy_sdk(monkeypatch, [AREA])
    diag = {}
    comments, score, evals = da.run_pipeline(PEPS, experiment="qwen_reviewers_gemini_ac", diagnostics=diag)
    assert score == pytest.approx(0.21) and len(calls) == 3
    assert all(c["json"]["messages"][0]["content"].startswith("<Agent Definition>") for c in calls)      # the reviewer prompt is the system message
    assert calls[0]["json"]["messages"][1]["content"] == json.dumps(da.build_peptide_json(PEPS)[0], ensure_ascii=False)
    assert log["models"][0][1].startswith("<Agent Definition>") and log["calls"][0].startswith("[Qwen 1]：")
