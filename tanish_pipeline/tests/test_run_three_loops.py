"""scripts/run_three_loops.py: the preflight (one call, key never leaks, any failure stops), the per-loop Gemini failure counts and the 20% mark, status detection, the config overrides."""
import importlib.util, json, os

import pytest
import yaml

ROOT = os.path.join(os.path.dirname(__file__), "..")
spec = importlib.util.spec_from_file_location("run_three_loops", os.path.join(ROOT, "scripts", "run_three_loops.py"))
r3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r3)

KEY = "not-a-real-key-for-tests-0123456789abcdef"


def test_preflight_ok_makes_exactly_one_call_with_the_configured_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", KEY); monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    calls = []
    out = r3.preflight("gemini-test-model", generate=lambda model, system, prompt, key: calls.append((model, key)) or "OK")
    assert out["ok"] and out["model"] == "gemini-test-model" and out["reply"] == "OK" and calls == [("gemini-test-model", KEY)]
    assert KEY not in json.dumps(out)


@pytest.mark.parametrize("status", ["429 RESOURCE_EXHAUSTED", "503 UNAVAILABLE", "404 NOT_FOUND"])
def test_preflight_failure_is_reported_and_the_key_is_scrubbed_from_the_error(monkeypatch, status):
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    def boom(model, system, prompt, key):
        raise RuntimeError(f"{status} for https://example/v1beta/models/{model}:generateContent?key={key}")
    out = r3.preflight("m", generate=boom)
    assert not out["ok"] and status in out["error"] and out["error_type"] == "RuntimeError"
    assert KEY not in json.dumps(out) and "<key>" in out["error"]


def test_preflight_without_a_key_or_with_an_empty_answer_fails_without_calling_or_retrying(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False); monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    calls = []
    out = r3.preflight("m", generate=lambda *a: calls.append(a) or "OK")
    assert not out["ok"] and out["key_in_environment"] is False and calls == []                  # not even tried
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    n = []
    out = r3.preflight("m", generate=lambda *a: n.append(1) or "  ")
    assert not out["ok"] and "no text" in out["error"] and len(n) == 1                          # one attempt only


def write_batch(d, loop, b, repeats):
    """repeats: list of (gemini_reviewer_failed, qwen_failed, chair_failed)."""
    reps = [{"reviewers_failed": (["Gemini"] if g else []) + (["Qwen"] if q else []), "area_chair_failed": c} for g, q, c in repeats]
    json.dump({"batch": b, "repeats": reps, "reviewers_failed": [], "area_chair_failed": False}, open(os.path.join(d, f"round{loop}_batch{b}.json"), "w", encoding="utf-8"))


def test_loop_stats_count_calls_per_review_and_mark_only_above_20_percent(tmp_path):
    d = str(tmp_path)
    for b in range(10):                                                         # 10 batches x 2 reviews = 20 reviews = 40 Gemini calls
        write_batch(d, 1, b, [(False, False, False)] * 2)
    s = r3.loop_llm_stats(d, 1)
    assert (s["batches"], s["reviews"], s["gemini_calls"], s["gemini_failed"], s["qwen_calls"]) == (10, 20, 40, 0, 20) and not s["marked"]
    write_batch(d, 1, 0, [(True, False, True), (True, True, True)])             # 4 failed Gemini calls (2 reviewer + 2 chair) and 1 Qwen failure
    for b in range(1, 4):
        write_batch(d, 1, b, [(True, False, True), (False, False, False)])      # +2 each = 6 -> 10 in all
    s = r3.loop_llm_stats(d, 1)
    assert s["gemini_failed"] == 10 and s["gemini_reviewer_failed"] == 5 and s["area_chair_failed"] == 5 and s["qwen_failed"] == 1
    assert s["gemini_failure_share"] == pytest.approx(0.25) and s["marked"]
    write_batch(d, 1, 3, [(False, False, False)] * 2)                           # 8 of 40 = exactly 20%: NOT more than 20%
    s = r3.loop_llm_stats(d, 1)
    assert s["gemini_failed"] == 8 and s["gemini_failure_share"] == pytest.approx(0.20) and not s["marked"]
    write_batch(d, 1, 4, [(True, False, False), (False, False, False)])         # 9 of 40 = 22.5%: marked
    assert r3.loop_llm_stats(d, 1)["marked"]


def test_single_review_records_without_repeats_are_counted_too(tmp_path):
    json.dump({"batch": 0, "reviewers_failed": ["Gemini"], "area_chair_failed": True}, open(tmp_path / "round1_batch0.json", "w", encoding="utf-8"))
    s = r3.loop_llm_stats(str(tmp_path), 1)
    assert (s["reviews"], s["gemini_calls"], s["gemini_failed"]) == (1, 2, 2) and s["marked"]
    assert r3.loop_llm_stats(str(tmp_path), 2)["gemini_calls"] == 0 and not r3.loop_llm_stats(str(tmp_path), 2)["marked"]


def test_status_of_the_loops_waiting_running_done(tmp_path):
    d = str(tmp_path)
    (tmp_path / "round1_summary.json").write_text("{}")
    write_batch(d, 2, 0, [(False, False, False)])
    st = r3.version_status(d)
    assert [x["status"] for x in st] == ["done", "running", "waiting"]


def test_build_config_overrides_only_the_run_settings(tmp_path):
    base = {"data": {"train_csv": "x"}, "loop": {"n_loops": 9, "n_candidates": 5, "n_keep": 2, "out_dir": "runs/run1", "keep_me": 1},
            "macamp": {"review_repeats": 1, "gemini_model": "gemini-x", "experiment": "qwen_gemini_reviewers_gemini_ac", "tox_filter": True, "env": {}},
            "vae": {"path": "runs/v1_sweep/selected/vae.pt", "word_dropout": 0.3}, "esm2": {"seed_rule": "diverse_potent", "n_seeds": 100}}
    p = tmp_path / "base.yaml"
    p.write_text(yaml.safe_dump(base), encoding="utf-8")
    cfg = r3.build_config(str(p), str(tmp_path / "root"))
    assert cfg["loop"]["n_loops"] == 3 and cfg["loop"]["n_candidates"] == 1000 and cfg["loop"]["n_keep"] == 20 and cfg["loop"]["expensive_top_k"] == 100 and cfg["loop"]["keep_me"] == 1
    assert cfg["loop"]["out_dir"] == os.path.abspath(str(tmp_path / "root" / "arms"))
    assert cfg["macamp"]["review_repeats"] == 2 and cfg["macamp"]["tox_filter"] is False and cfg["macamp"]["batch_shuffle_seed"] == 42 and cfg["macamp"]["rescore_reviewer_scores"] is True
    assert cfg["macamp"]["gemini_model"] == "gemini-x" and cfg["macamp"]["experiment"] == "qwen_gemini_reviewers_gemini_ac" and cfg["macamp"]["env"]["TOXINPRED3_CMD"].endswith("toxinpred3.exe")
    assert cfg["vae"] == base["vae"] and cfg["esm2"] == base["esm2"]                                          # generators untouched
    # the FINAL dataset and the regressor retrained on it (15 Nov 2026); the old model was trained on the old split and would be contaminated
    assert cfg["regressor"]["path"].endswith("pmic_split_all_composition_etr.joblib") and cfg["data"]["seq_col"] == "Sequence"
    assert cfg["regressor"]["custom"] == "pfeature_features:make_all_composition"      # Saloni, 17 Nov 2026: all compositional features
    assert "pMIC_split_Model_Datasets" in cfg["data"]["train_csv"] and "pMIC_split_Model_Datasets" in cfg["data"]["test_csv"]


def test_a_failed_preflight_stops_with_exit_code_2_and_starts_no_loop(tmp_path, monkeypatch):
    base = {"data": {}, "loop": {}, "macamp": {"gemini_model": "gemini-x"}}
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
    monkeypatch.setattr(r3, "preflight", lambda model: {"ok": False, "model": model, "error": "429 RESOURCE_EXHAUSTED"})
    monkeypatch.setattr(r3.subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("a loop was started")))
    rc = r3.main(["--out-root", str(tmp_path / "root"), "--base-config", str(tmp_path / "base.yaml")])
    assert rc == 2
    assert json.load(open(tmp_path / "root" / "preflight.json", encoding="utf-8"))["error"] == "429 RESOURCE_EXHAUSTED"
    assert "preflight failed" in json.load(open(tmp_path / "root" / "progress.json", encoding="utf-8"))["phase"] and not (tmp_path / "root" / "arms").exists()


# ------------------------------------------------------------------ 2 Nov 2026: reviews with no parsed score, Qwen retries, a stopped arm
from test_macamp_area_chair import rev                                                   # noqa: E402

GOOD, FREE, FAILED = rev(.4, .2, .3, .1), "Based on the data provided, here is a table of the sequences.", "GenAI did not provide a comment"


def write_review(d, loop, b, repeats):
    """repeats: list of (qwen_text, gemini_text, qwen_format_check); the files are shaped like the ones macamp_round writes."""
    reps = [{"reviewers_failed": [], "area_chair_failed": False, "reviewer_outputs": {"Qwen": q, "Gemini": g}, "format_check": {"Qwen": fc}} for q, g, fc in repeats]
    json.dump({"batch": b, "repeats": reps}, open(os.path.join(d, f"round{loop}_batch{b}.json"), "w", encoding="utf-8"))


def test_loop_stats_count_reviews_with_no_parsed_score_per_reviewer_from_the_replies(tmp_path):
    d = str(tmp_path)
    ok = (GOOD, GOOD, {"retried": False, "recovered": False})
    write_review(d, 1, 0, [(FREE, GOOD, {"retried": True, "recovered": False}), (FREE, FAILED, {"retried": True, "recovered": True})])      # Qwen 2 unparsed (2 retries, 1 recovered), Gemini 1 failed call
    write_review(d, 1, 1, [ok, ok])
    s = r3.loop_llm_stats(d, 1)
    q, g = s["reviewers"]["Qwen"], s["reviewers"]["Gemini"]
    assert (q["reviews"], q["unparsed"], q["no_score"], q["no_reply"], q["retried"], q["recovered"]) == (4, 2, 2, 0, 2, 1)
    assert (g["reviews"], g["unparsed"], g["no_reply"], g["no_score"]) == (4, 1, 1, 0) and q["unparsed_share"] == pytest.approx(0.5) and s["unparsed_over_limit"] is True


def test_the_unparsed_limit_in_the_progress_file_is_more_than_twenty_percent(tmp_path):
    d = str(tmp_path)
    ok = (GOOD, GOOD, {})
    for b in range(10):
        write_review(d, 1, b, [ok, ok])                                                                  # 20 reviews, all fine
    write_review(d, 1, 0, [(FREE, GOOD, {}), (FREE, GOOD, {})]); write_review(d, 1, 1, [(FREE, GOOD, {}), (FREE, GOOD, {})])   # 4 of 20 = exactly 20%
    assert r3.loop_llm_stats(d, 1)["reviewers"]["Qwen"]["unparsed_share"] == pytest.approx(0.2) and r3.loop_llm_stats(d, 1)["unparsed_over_limit"] is False
    write_review(d, 1, 2, [(FREE, GOOD, {}), ok])                                                        # 5 of 20
    assert r3.loop_llm_stats(d, 1)["unparsed_over_limit"] is True


def test_batch_files_written_before_the_guard_have_no_reviewer_outputs_and_still_work(tmp_path):
    write_batch(str(tmp_path), 1, 0, [(True, False, True)])                                               # the old shape: only the failed-reviewer lists
    s = r3.loop_llm_stats(str(tmp_path), 1)
    assert s["reviewers"] == {} and s["unparsed_over_limit"] is False and s["gemini_failed"] == 2


def test_progress_file_shows_unparsed_counts_and_a_stop_reason(tmp_path):
    write_review(str(tmp_path), 1, 0, [(FREE, GOOD, {"retried": True, "recovered": False})] * 2)
    state = {"phase": "running", "stopped_arms": {"v1": "review quality, loop 1: reviewer Qwen has 6 of the 20 reviews with no parsed score"},
             "versions": {"v1": {"status": "STOPPED (review quality)", "returncode": 3, "loops": r3.version_status(str(tmp_path)), "stop_reason": {"message": "review quality, loop 1: boom"}}}}
    os.makedirs(tmp_path / "root")
    r3.write_progress(str(tmp_path / "root"), state)
    md = open(tmp_path / "root" / "progress.md", encoding="utf-8").read()
    assert "v1 STOPPED by the review-quality guard" in md and "reviewer Qwen has 6 of the 20" in md and "review quality, loop 1: boom" in md
    assert "reviews with no parsed score / retried / recovered by the retry: Qwen 2 of 2 / 2 / 0; Gemini 0 of 2 / 0 / 0" in md and "above the 20% limit" in md
    assert json.load(open(tmp_path / "root" / "progress.json", encoding="utf-8"))["versions"]["v1"]["stop_reason"]["message"] == "review quality, loop 1: boom"


class FakeProc:
    """Stands in for run_loop.py: finishes at once with the exit code chosen for its version; the stopped arm leaves its stop file, as run_loop.py does."""
    codes, launched = {}, []
    def __init__(self, args, **kw):
        v = args[args.index("--version") + 1]
        FakeProc.launched.append(v)
        self.returncode = FakeProc.codes[v]
        if self.returncode == 3:
            out = os.path.join(os.path.dirname(kw["stdout"].name), v)
            json.dump({"version": v, "message": "review quality, loop 3: Sc is exactly 0.0 for all 10 batches", "kind": "sc_all_zero", "loop": 3}, open(os.path.join(out, "STOPPED_review_quality.json"), "w", encoding="utf-8"))
    def poll(self):
        return self.returncode


def run_main(tmp_path, monkeypatch, codes):
    base = {"data": {}, "loop": {}, "macamp": {"gemini_model": "gemini-x"}}
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
    (tmp_path / "reg.joblib").write_bytes(b"model")
    FakeProc.codes, FakeProc.launched = codes, []
    monkeypatch.setattr(r3, "preflight", lambda model: {"ok": True, "model": model})
    monkeypatch.setattr(r3, "REGRESSOR", str(tmp_path / "reg.joblib"))
    monkeypatch.setattr(r3.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(r3.time, "sleep", lambda s: None)
    rc = r3.main(["--out-root", str(tmp_path / "root"), "--base-config", str(tmp_path / "base.yaml")])
    return rc, json.load(open(tmp_path / "root" / "progress.json", encoding="utf-8"))


def test_a_stopped_arm_is_recorded_with_its_reason_and_the_other_arm_still_runs(tmp_path, monkeypatch):
    rc, state = run_main(tmp_path, monkeypatch, {"v1": 3, "v2": 0})
    assert rc == 0 and FakeProc.launched == ["v1", "v2"] and state["phase"] == "done"
    v1, v2 = state["versions"]["v1"], state["versions"]["v2"]
    assert v1["status"] == "STOPPED (review quality)" and v1["returncode"] == 3 and "exactly 0.0" in v1["stop_reason"]["message"] and v1["stop_reason"]["kind"] == "sc_all_zero"
    assert v2["status"] == "finished" and "stop_reason" not in v2
    assert list(state["stopped_arms"]) == ["v1"] and "exactly 0.0" in state["stopped_arms"]["v1"]
    assert "v1 STOPPED by the review-quality guard" in open(tmp_path / "root" / "progress.md", encoding="utf-8").read()


def test_other_non_zero_exit_codes_are_still_a_crash_and_do_not_look_like_a_stop(tmp_path, monkeypatch):
    rc, state = run_main(tmp_path, monkeypatch, {"v1": 1, "v2": 3})
    assert FakeProc.launched == ["v1", "v2"] and state["versions"]["v1"]["status"] == "CRASHED" and "stop_reason" not in state["versions"]["v1"]
    assert state["versions"]["v2"]["status"] == "STOPPED (review quality)" and list(state["stopped_arms"]) == ["v2"]


def test_the_stop_exit_code_is_the_one_run_loop_uses():
    spec_rl = importlib.util.spec_from_file_location("run_loop_script", os.path.join(ROOT, "scripts", "run_loop.py"))
    m = importlib.util.module_from_spec(spec_rl)
    spec_rl.loader.exec_module(m)
    assert (r3.STOP_EXIT_CODE, r3.STOP_FILE) == (m.STOP_EXIT_CODE, m.STOP_FILE) == (3, "STOPPED_review_quality.json")


def test_the_run_config_carries_the_guard_and_the_retry_from_the_project_config(tmp_path):
    base = {"data": {}, "loop": {}, "macamp": {"retry_unparsed_review": True, "review_guard": True, "max_unparsed_share": 0.2, "max_per_root": None, "max_per_nn": None}}
    (tmp_path / "b.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
    m = r3.build_config(str(tmp_path / "b.yaml"), str(tmp_path / "r"))["macamp"]
    assert m["retry_unparsed_review"] is True and m["review_guard"] is True and m["max_unparsed_share"] == 0.2 and m["max_per_root"] is None and m["max_per_nn"] is None
