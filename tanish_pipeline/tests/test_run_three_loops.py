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
    assert cfg["regressor"]["path"].endswith("repro_paac_soc_etr.joblib") and cfg["data"]["seq_col"] == "Sequence"


def test_a_failed_preflight_stops_with_exit_code_2_and_starts_no_loop(tmp_path, monkeypatch):
    base = {"data": {}, "loop": {}, "macamp": {"gemini_model": "gemini-x"}}
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
    monkeypatch.setattr(r3, "preflight", lambda model: {"ok": False, "model": model, "error": "429 RESOURCE_EXHAUSTED"})
    monkeypatch.setattr(r3.subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("a loop was started")))
    rc = r3.main(["--out-root", str(tmp_path / "root"), "--base-config", str(tmp_path / "base.yaml")])
    assert rc == 2
    assert json.load(open(tmp_path / "root" / "preflight.json", encoding="utf-8"))["error"] == "429 RESOURCE_EXHAUSTED"
    assert "preflight failed" in json.load(open(tmp_path / "root" / "progress.json", encoding="utf-8"))["phase"] and not (tmp_path / "root" / "arms").exists()
