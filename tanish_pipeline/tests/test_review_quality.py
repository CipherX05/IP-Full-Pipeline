"""Review-quality guard (2 Nov 2026): a reply with no parsed [Score_*] counts as a failed call, a Qwen reply that is free text gets ONE retry with a format reminder, and
more than 20% unparsed reviews of one reviewer in a loop (or Sc exactly 0.0 for every batch) stops the arm with the files kept. All with fake agents: no LLM is called."""
import importlib.util
import json
import os
import types

import numpy as np
import pandas as pd
import pytest

from ampdesign import macamp_round as mr
from ampdesign.loop import run_loop
from ampdesign.macamp_port import boundary, discussion_agents as da
from ampdesign.review_quality import ReviewMonitor, ReviewQualityError, reply_status
from test_macamp_area_chair import AREA, chair, rev
from test_macamp_round import Gen, Reg, evaluator, make_seqs, run, train_df      # noqa: F401  (evaluator is a fixture)

FREE_TEXT = "Based on the data provided, it appears you have a list of protein sequences ... I have parsed and structured the information into a table below."
FAILED = "Local (Ollama) model did not provide a comment"
GOOD = rev(.4, .2, .3, .1)


# ------------------------------------------------------------------ scored_dims / reply_status
def test_scored_dims_counts_the_parsed_score_tags_with_upstreams_parser():
    assert da.scored_dims(GOOD) == 4 and da.scored_dims(FREE_TEXT) == 0 and da.scored_dims("") == 0 and da.scored_dims(None) == 0
    assert da.scored_dims("[EFF:][comment]x[Tags: none][Score_EFF: +0.5][notes]none\n") == 1
    assert da.scored_dims("[DevStruct:][Score_DevStruct: -0.2] and [Score_Safe: 0.1]") == 2                         # the DS / DevStruct alias is read like upstream reads it
    assert da.scored_dims("[Score_EFF: high]") == 0                                                                   # a tag without a number is not a score


def test_reply_status_separates_a_failed_call_free_text_partial_and_complete():
    assert reply_status(GOOD) == "ok" and reply_status(FREE_TEXT) == "no_score" and reply_status(FAILED) == "no_reply"
    assert reply_status("GenAI did not provide a comment") == "no_reply" and reply_status("") == "no_reply" and reply_status(None) == "no_reply"
    assert reply_status("[EFF:][comment]x[Tags: none][Score_EFF: +0.5][notes]none\n") == "partial"


# ------------------------------------------------------------------ the retry in run_pipeline
class Scripted:
    """A reviewer whose replies are scripted; `kind` is the name of its wrapper ('ollama' = a local reviewer)."""
    def __init__(self, kind, *texts):
        self.model, self.texts, self.prompts = types.SimpleNamespace(name=kind), list(texts), []
    def generate_response(self, prompt, meta=None):
        self.prompts.append((prompt, dict(meta or {})))
        return self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]


class OneChair:
    def __init__(self): self.seen = []
    def synthesize_and_score(self, evaluations, meta=None):
        self.seen.append(dict(evaluations))
        return chair("none", "none", "none", "none")


PEPS = [{"sequence": "KKLLKKLLKK", "amp_score": 0.9, "mic_original": 5.0, "plddt_score": 0.8, "toxicity_score": 0.1, "similarity_score": 0.2, "physicochemical_propertie": {"gravy": 0.1}}]


def pipeline(qwen, gem=None, **kw):
    diag, ch = {}, OneChair()
    agents = ({"Qwen": qwen, "Gemini": gem or Scripted("genai", GOOD)}, ch)
    out = da.run_pipeline(PEPS, agents_override=agents, diagnostics=diag, **kw)
    return out, diag, ch


def test_free_text_from_a_local_reviewer_is_retried_once_with_the_reminder_and_the_second_reply_is_used():
    qwen = Scripted("ollama", FREE_TEXT, GOOD)
    (_, score, evals), diag, ch = pipeline(qwen, retry_unparsed=True)
    assert len(qwen.prompts) == 2 and evals["Qwen"] == GOOD and ch.seen[0]["Qwen"] == GOOD                       # the Area Chair sees the recovered review
    first, second = qwen.prompts[0][0], qwen.prompts[1][0]
    assert da.FORMAT_REMINDER not in first and second == first + da.FORMAT_REMINDER                                # same data, plus the reminder
    assert json.loads(first)["seq"] == ["KKLLKKLLKK"] and qwen.prompts[1][1].get("retry") == 1 and "retry" not in qwen.prompts[0][1]
    assert diag["format_check"]["Qwen"] == {"first_scored_dims": 0, "retried": True, "retry_scored_dims": 4, "recovered": True}
    assert diag["format_check"]["Gemini"] == {"first_scored_dims": 4, "retried": False, "recovered": False}
    assert diag["responders"] == {"EFF": 2, "Safe": 2, "DevStruct": 2, "Orig": 2} and score == pytest.approx(0.25)    # both reviewers gave GOOD: the mean of its four scores
    assert da.scored_dims(evals["Qwen"]) == 4


def test_if_the_retry_is_also_free_text_it_is_not_retried_again_and_not_recovered():
    qwen = Scripted("ollama", FREE_TEXT, "Sorry, here is a summary instead.")
    (_, _, evals), diag, _ = pipeline(qwen, retry_unparsed=True)
    assert len(qwen.prompts) == 2                                                                                  # exactly one retry
    assert evals["Qwen"] == FREE_TEXT                                                                              # no score in either: the first reply is kept
    assert diag["format_check"]["Qwen"] == {"first_scored_dims": 0, "retried": True, "retry_scored_dims": 0, "recovered": False}
    assert diag["responders"] == {"EFF": 1, "Safe": 1, "DevStruct": 1, "Orig": 1}                                  # only Gemini scored


def test_the_retry_is_off_by_default_so_the_pipeline_is_upstream():
    qwen = Scripted("ollama", FREE_TEXT, GOOD)
    (_, _, evals), diag, _ = pipeline(qwen)
    assert len(qwen.prompts) == 1 and evals["Qwen"] == FREE_TEXT and diag["format_check"]["Qwen"]["retried"] is False


@pytest.mark.parametrize("first", [FAILED, "", rev(.1, .1, .1, .1), "[EFF:][comment]x[Tags: none][Score_EFF: +0.5][notes]none\n"])
def test_nothing_is_retried_for_a_failed_call_a_complete_reply_or_a_partial_one(first):
    qwen = Scripted("ollama", first, GOOD)
    pipeline(qwen, retry_unparsed=True)
    assert len(qwen.prompts) == 1


def test_a_gemini_reviewer_is_never_retried_even_with_free_text():
    gem = Scripted("genai", FREE_TEXT, GOOD)
    (_, _, evals), diag, _ = pipeline(Scripted("ollama", GOOD), gem, retry_unparsed=True)
    assert len(gem.prompts) == 1 and evals["Gemini"] == FREE_TEXT and diag["format_check"]["Gemini"]["retried"] is False


def test_a_real_ollama_wrapper_counts_as_a_local_reviewer(monkeypatch):
    calls = []
    def fake_post(url, json=None, timeout=None, **kw):
        calls.append(json["messages"][1]["content"])
        text = FREE_TEXT if len(calls) == 1 else GOOD
        class R:
            def raise_for_status(self): pass
            def json(self): return {"message": {"content": text}}
        return R()
    monkeypatch.setattr(da.requests, "post", fake_post)
    qwen = da.ExpertAgent("Qwen", da.LLMWrapper("ollama", "system", 512, local_ollama_model="qwen3.5:9b", local_options=dict(da.DEFAULT_LOCAL_OPTIONS)))
    (_, _, evals), diag, _ = pipeline(qwen, retry_unparsed=True)
    assert len(calls) == 2 and calls[1] == calls[0] + da.FORMAT_REMINDER and evals["Qwen"] == GOOD.strip() and diag["format_check"]["Qwen"]["recovered"] is True        # the wrapper strips the reply


# ------------------------------------------------------------------ ReviewMonitor
def mon(planned=20, share=0.20, enforce=True):
    return ReviewMonitor(planned=planned, max_share=share, enforce=enforce)


def test_exactly_twenty_percent_is_allowed_and_one_more_stops():
    m = mon()
    for _ in range(4):
        m.add_review({"Qwen": FREE_TEXT, "Gemini": GOOD})
    m.check(1, 1)                                                                                                  # 4 of 20 planned = 20.0%: not MORE than 20%
    m.add_review({"Qwen": FREE_TEXT, "Gemini": GOOD})
    with pytest.raises(ReviewQualityError) as e:
        m.check(1, 2)
    i = e.value.info
    assert (i["kind"], i["reviewer"], i["unparsed"], i["reviews_planned"], i["loop"]) == ("unparsed_share", "Qwen", 5, 20, 1) and "Qwen" in str(e.value)


def test_a_failed_call_counts_like_free_text_and_a_partial_reply_does_not():
    m = mon(planned=10)
    m.add_review({"Gemini": FAILED, "Qwen": "[EFF:][comment]x[Tags: none][Score_EFF: +0.5][notes]none\n"})
    m.add_review({"Gemini": FREE_TEXT, "Qwen": GOOD})
    assert m.unparsed("Gemini") == 2 and m.unparsed("Qwen") == 0 and m.counts["Gemini"]["no_reply"] == 1 and m.counts["Gemini"]["no_score"] == 1 and m.counts["Qwen"]["partial"] == 1
    with pytest.raises(ReviewQualityError) as e:                                                                   # 2 of 10 = 20%: ok; a third stops, and it is Gemini that is named
        m.add_review({"Gemini": FAILED, "Qwen": GOOD}); m.check(1)
    assert e.value.info["reviewer"] == "Gemini"


def test_the_share_is_taken_over_the_planned_reviews_so_the_stop_comes_early():
    m = mon(planned=20)
    for _ in range(5):                                                                                             # 5 reviews done of 20, all unparsed: the loop can no longer end within 20%
        m.add_review({"Qwen": FREE_TEXT})
    with pytest.raises(ReviewQualityError):
        m.check(2, 0)


def test_each_reviewer_is_judged_on_its_own_count():
    m = mon(planned=20)
    for _ in range(3):
        m.add_review({"Qwen": FREE_TEXT, "Gemini": FAILED})
    m.check(1, 0)                                                                                                  # 3 each: fine; they are not added together
    assert m.over_limit() == []


def test_without_enforcement_it_only_counts():
    m = mon(planned=2, enforce=False)
    for _ in range(2):
        m.add_review({"Qwen": FREE_TEXT})
    m.check(1, 0); m.check_sc(1, [0.0, 0.0])
    assert m.summary()["Qwen"]["unparsed"] == 2 and m.summary()["Qwen"]["unparsed_share_of_planned"] == 1.0


def test_sc_exactly_zero_for_every_batch_stops_but_one_nonzero_batch_does_not():
    with pytest.raises(ReviewQualityError) as e:
        mon().check_sc(3, [0.0, -0.0, 0.0])
    assert e.value.info["kind"] == "sc_all_zero" and e.value.info["loop"] == 3 and e.value.info["batches"] == 3
    mon().check_sc(3, [0.0, 1e-12, 0.0]); mon().check_sc(3, [0.0, 0.0, -0.3]); mon().check_sc(3, [])


@pytest.mark.parametrize("bad", [-0.1, 1.0, 1.5])
def test_the_share_limit_must_be_in_zero_to_one(bad):
    with pytest.raises(ValueError):
        ReviewMonitor(planned=10, max_share=bad)


def test_retried_and_recovered_are_counted_from_format_check():
    m = mon()
    m.add_review({"Qwen": GOOD}, {"Qwen": {"retried": True, "recovered": True}})
    m.add_review({"Qwen": FREE_TEXT}, {"Qwen": {"retried": True, "recovered": False}})
    assert (m.counts["Qwen"]["retried"], m.counts["Qwen"]["recovered"], m.unparsed("Qwen")) == (2, 1, 1)


# ------------------------------------------------------------------ inside a round
def scripted_pipeline(evals_for_call, sc_for_call=lambda k: 0.2, record=None):
    """run_pipeline stand-in: call k returns evals_for_call(k) and Sc sc_for_call(k). One call = one review (batches are reviewed review_repeats times)."""
    calls = []
    def fn(chunk, skip_agents=None, experiment=None, diagnostics=None, agents_override=None, meta=None, **kw):
        k = len(calls); calls.append(k)
        if record is not None:
            record.append(kw)
        if diagnostics is not None:
            diagnostics.update(parse_ok=True, responders={"EFF": 1}, gamma={"EFF": 1.0}, penalty_applied=False, components={"EFF": 0.0}, ac_raw="raw", ac_formatted="f")
        return "c", sc_for_call(k), evals_for_call(k)
    fn.calls = calls
    return fn


def big_round(evaluator, tmp_path, pl, **kw):
    """100 candidates all shortlisted: 10 batches x 2 reviews = 20 reviews per reviewer (so 20% = 4 reviews)."""
    return run(evaluator, tmp_path, make_seqs(100), expensive_top_k=100, review_repeats=2, run_pipeline_fn=pl, **kw)


def qwen_free_text_on(calls):
    return lambda k: {"Qwen": FREE_TEXT if k in calls else GOOD, "Gemini": GOOD}


def test_four_unparsed_reviews_of_twenty_pass_and_are_counted_as_failed_calls(evaluator, tmp_path):
    (short, top), _ = big_round(evaluator, tmp_path, scripted_pipeline(qwen_free_text_on({0, 5, 9, 13})), review_guard=True)
    out = tmp_path / "out"
    assert len(top) == 5 and (out / "round1_summary.json").exists()
    q = json.load(open(out / "round1_review_quality.json"))
    assert q["stopped"] is None and q["reviewers"]["Qwen"]["no_score"] == 4 and q["reviewers"]["Qwen"]["unparsed"] == 4 and q["reviewers"]["Gemini"]["unparsed"] == 0
    assert q["reviews_planned_per_reviewer"] == 20 and q["review_guard"] is True
    b0 = json.load(open(out / "round1_batch0.json"))                                                               # calls 0 and 1 = batch 0: call 0 was free text
    assert b0["repeats"][0]["reviewers_failed"] == ["Qwen"] and b0["repeats"][0]["reviewers_unparsed"] == ["Qwen"] and b0["repeats"][0]["reviewers_no_reply"] == []
    assert b0["repeats"][1]["reviewers_failed"] == [] and b0["reviewers_failed"] == ["Qwen"] and b0["repeats"][0]["scored_dims"] == {"Qwen": 0, "Gemini": 4}
    s = json.load(open(out / "round1_summary.json"))
    assert s["review_format"]["Qwen"]["unparsed"] == 4 and s["review_settings"]["review_guard"] is True and s["llm_failures"]["batches_with_failed_reviewer"] == 4


def test_a_fifth_unparsed_review_stops_the_arm_and_keeps_the_files_written(evaluator, tmp_path):
    logs = []
    with pytest.raises(ReviewQualityError) as e:
        big_round(evaluator, tmp_path, scripted_pipeline(qwen_free_text_on({0, 1, 2, 3, 4})), review_guard=True, log=logs.append)
    out = tmp_path / "out"
    assert e.value.info["kind"] == "unparsed_share" and e.value.info["reviewer"] == "Qwen"
    # calls 0-4 are free text; the check runs after each batch, so it fires after batch 2 (calls 4 and 5): 5 unparsed
    assert sorted(p.name for p in out.glob("round1_batch*.json")) == ["round1_batch0.json", "round1_batch1.json", "round1_batch2.json"]
    assert (out / "round1_scored.csv").exists() and (out / "round1_review_quality.json").exists()
    assert not (out / "round1_shortlist.csv").exists() and not (out / "round1_summary.json").exists() and not list(out.glob("round1_top*.csv"))
    q = json.load(open(out / "round1_review_quality.json"))
    assert q["stopped"]["kind"] == "unparsed_share" and q["stopped"]["after_batch"] == 2 and q["stopped"]["unparsed"] == 5 and "Qwen" in q["stopped"]["message"]
    assert any(m.startswith("STOP round 1") for m in logs)


def test_an_unparsed_review_in_the_very_last_batch_also_stops(evaluator, tmp_path):
    with pytest.raises(ReviewQualityError) as e:
        big_round(evaluator, tmp_path, scripted_pipeline(qwen_free_text_on({2, 6, 10, 14, 19})), review_guard=True)    # the 5th is call 19 = batch 9
    assert e.value.info["unparsed"] == 5 and len(list((tmp_path / "out").glob("round1_batch*.json"))) == 10 and not (tmp_path / "out" / "round1_summary.json").exists()


def test_a_dead_gemini_reviewer_stops_the_arm_too(evaluator, tmp_path):
    ev = lambda k: {"Qwen": GOOD, "Gemini": "GenAI did not provide a comment"}
    with pytest.raises(ReviewQualityError) as e:
        big_round(evaluator, tmp_path, scripted_pipeline(ev), review_guard=True)
    assert e.value.info["reviewer"] == "Gemini" and e.value.info["no_reply"] == 6 and e.value.info["no_score"] == 0         # 6 of 20 after batch 2


def test_sc_zero_for_every_batch_stops_after_all_batches(evaluator, tmp_path):
    with pytest.raises(ReviewQualityError) as e:
        big_round(evaluator, tmp_path, scripted_pipeline(lambda k: {"Qwen": GOOD, "Gemini": GOOD}, lambda k: 0.0), review_guard=True)
    assert e.value.info["kind"] == "sc_all_zero" and len(list((tmp_path / "out").glob("round1_batch*.json"))) == 10
    q = json.load(open(tmp_path / "out" / "round1_review_quality.json"))
    assert q["stopped"]["kind"] == "sc_all_zero" and not (tmp_path / "out" / "round1_summary.json").exists()
    big_round(evaluator, tmp_path / "ok", scripted_pipeline(lambda k: {"Qwen": GOOD, "Gemini": GOOD}, lambda k: 0.0 if k < 19 else 0.01), review_guard=True)   # one batch is not 0.0: runs


def test_with_the_guard_off_nothing_is_raised_and_unparsed_replies_are_not_failed_calls(evaluator, tmp_path):
    (_, top), _ = big_round(evaluator, tmp_path, scripted_pipeline(lambda k: {"Qwen": FREE_TEXT, "Gemini": GOOD}, lambda k: 0.0), review_guard=False)
    assert len(top) == 5
    b0 = json.load(open(tmp_path / "out" / "round1_batch0.json"))
    assert b0["reviewers_failed"] == [] and b0["reviewers_unparsed"] == ["Qwen"]                                   # recorded, not counted as failed (the previous behaviour)
    q = json.load(open(tmp_path / "out" / "round1_review_quality.json"))
    assert q["review_guard"] is False and q["reviewers"]["Qwen"]["unparsed"] == 20 and q["stopped"] is None


def test_the_retry_flag_reaches_the_pipeline_only_when_it_is_on(evaluator, tmp_path):
    seen = []
    run(evaluator, tmp_path / "off", make_seqs(10), expensive_top_k=10, run_pipeline_fn=scripted_pipeline(lambda k: {"Qwen": GOOD}, record=seen))
    run(evaluator, tmp_path / "on", make_seqs(10), expensive_top_k=10, retry_unparsed=True, run_pipeline_fn=scripted_pipeline(lambda k: {"Qwen": GOOD}, record=seen))
    assert seen == [{}, {"retry_unparsed": True}]


def test_retries_are_counted_per_loop_through_the_real_run_pipeline(evaluator, tmp_path):
    class Cycle:
        def __init__(self, kind, *texts): self.model, self.texts, self.calls = types.SimpleNamespace(name=kind), list(texts), 0
        def generate_response(self, prompt, meta=None):
            t = self.texts[self.calls % len(self.texts)]
            self.calls += 1
            return t
    class Chair:
        def synthesize_and_score(self, evaluations, meta=None): return chair("none", "none", "none", "none")
    qwen = Cycle("ollama", FREE_TEXT, GOOD, FREE_TEXT, FREE_TEXT, GOOD)         # review 1: retry recovers; review 2: retry fails; review 3: fine
    gem = Cycle("genai", GOOD)
    (_, _), _ = run(evaluator, tmp_path, make_seqs(10), expensive_top_k=10, review_repeats=3, review_guard=False, retry_unparsed=True,
                    run_pipeline_fn=da.run_pipeline, agents=({"Qwen": qwen, "Gemini": gem}, Chair()))
    assert qwen.calls == 5                                                       # 3 reviews + 2 retries
    q = json.load(open(tmp_path / "out" / "round1_review_quality.json"))["reviewers"]["Qwen"]
    assert (q["reviews"], q["retried"], q["recovered"], q["ok"], q["no_score"]) == (3, 2, 1, 2, 1)
    j = json.load(open(tmp_path / "out" / "round1_batch0.json"))
    assert [r["format_check"]["Qwen"]["recovered"] for r in j["repeats"]] == [True, False, False] and j["reviewers_retried"] == ["Qwen"]


# ------------------------------------------------------------------ the loop and the script
def test_the_loop_documents_the_finished_loops_when_a_round_stops_it(tmp_path):
    def round_fn(cands, loop):
        if loop == 2:
            raise ReviewQualityError("review quality, loop 2: boom", {"kind": "unparsed_share", "loop": 2})
        top = pd.DataFrame({"sequence": cands[:2], "pmic_pred": [0.1, 0.2], "nn_identity": [0.5, 0.6], "r": [0.3, 0.4]})
        return top, top
    with pytest.raises(ReviewQualityError):
        run_loop(version="v1", generator=Gen(), regressor=Reg(), cheap_tools=[], expensive_tools=[], reviewers={}, chair=None, train_df=train_df(["AAAAAAAA", "CCCCCCCCC"]),
                 out_dir=str(tmp_path), n_loops=3, n_candidates=10, n_keep=2, round_fn=round_fn, log=lambda *_: None)
    s = pd.read_csv(tmp_path / "summary.csv")
    meta = json.load(open(tmp_path / "run_meta.json"))
    assert len(s) == 1 and meta["n_loops_done"] == 1 and meta["n_loops_requested"] == 3
    assert meta["stopped"]["loop"] == 2 and meta["stopped"]["kind"] == "unparsed_share" and "boom" in meta["stopped"]["message"] and any("STOPPED" in m for m in meta["messages"])


def test_a_finished_loop_has_no_stop_in_its_run_meta(tmp_path):
    def round_fn(cands, loop):
        top = pd.DataFrame({"sequence": cands[:2], "pmic_pred": [0.1, 0.2], "nn_identity": [0.5, 0.6], "r": [0.3, 0.4]})
        return top, top
    run_loop(version="v1", generator=Gen(), regressor=Reg(), cheap_tools=[], expensive_tools=[], reviewers={}, chair=None, train_df=train_df(["AAAAAAAA", "CCCCCCCCC"]),
             out_dir=str(tmp_path), n_loops=2, n_candidates=10, n_keep=2, round_fn=round_fn, log=lambda *_: None)
    assert json.load(open(tmp_path / "run_meta.json"))["stopped"] is None and len(pd.read_csv(tmp_path / "summary.csv")) == 2


def load_script(name):
    root = os.path.join(os.path.dirname(__file__), "..")
    spec = importlib.util.spec_from_file_location(name + "_script", os.path.join(root, "scripts", name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_run_loop_script_records_a_stop_and_lets_other_errors_through(tmp_path):
    rl = load_script("run_loop")
    assert rl.STOP_EXIT_CODE == 3 and rl.STOP_FILE == "STOPPED_review_quality.json"
    assert rl.run_and_record_stop(lambda: None, str(tmp_path), "v1") is None and not (tmp_path / rl.STOP_FILE).exists()
    def stop():
        raise ReviewQualityError("review quality, loop 3: Sc is exactly 0.0", {"kind": "sc_all_zero", "loop": 3})
    got = rl.run_and_record_stop(stop, str(tmp_path), "v1")
    f = json.load(open(tmp_path / rl.STOP_FILE))
    assert got == f and f["version"] == "v1" and f["kind"] == "sc_all_zero" and f["loop"] == 3 and "exactly 0.0" in f["message"] and "time" in f
    def crash():
        raise RuntimeError("something else")
    with pytest.raises(RuntimeError, match="something else"):
        rl.run_and_record_stop(crash, str(tmp_path / "x"), "v2")


def test_round_fn_from_config_passes_the_new_settings_and_a_missing_key_means_off(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(mr, "build_template_structures", lambda df, out_dir, n, structure: str(tmp_path / "refs"))
    monkeypatch.setattr(mr, "Evaluator", lambda **kw: "EV")
    monkeypatch.setattr(mr, "make_round_fn", lambda **kw: seen.update(kw) or "RF")
    base = {"structure": "esmfold", "n_templates": 10, "review_batch_size": 10, "experiment": "e", "qwen_tag": "q", "gemini_model": "g", "rescore_reviewer_scores": True}
    mr.round_fn_from_config({"loop": {"n_keep": 20, "expensive_top_k": 100}, "macamp": dict(base)}, train_df(["AAAAAAAA"]), Reg(), str(tmp_path / "o"))
    assert (seen["retry_unparsed"], seen["review_guard"], seen["max_unparsed_share"], seen["max_per_root"], seen["max_per_nn"]) == (False, False, 0.20, None, None)
    mr.round_fn_from_config({"loop": {"n_keep": 20, "expensive_top_k": 100}, "macamp": {**base, "retry_unparsed_review": True, "review_guard": True, "max_unparsed_share": 0.1,
                                                                                         "max_per_root": 3, "max_per_nn": 2}}, train_df(["AAAAAAAA"]), Reg(), str(tmp_path / "o"))
    assert (seen["retry_unparsed"], seen["review_guard"], seen["max_unparsed_share"], seen["max_per_root"], seen["max_per_nn"]) == (True, True, 0.1, 3, 2)
    boundary.set_regressor(None)


def test_the_project_config_turns_the_guard_and_the_retry_on_and_both_caps_off():
    from ampdesign.config import load_config
    m = load_config(os.path.join(os.path.dirname(__file__), "..", "config.yaml"))["macamp"]
    assert m["retry_unparsed_review"] is True and m["review_guard"] is True and m["max_unparsed_share"] == 0.20 and m["max_per_root"] is None and m["max_per_nn"] is None
