"""Preflight, then V1 and V2 for 3 loops each, one after the other, with a progress file. Usage:
    python scripts/run_three_loops.py --out-root runs/v1_v2_3loops [--base-config config.yaml] [--preflight-only]
1. Writes <out-root>/config_run.yaml = the project config.yaml with ONLY run-specific overrides (data and regressor paths, loop.n_loops 3, out_dir, macamp.review_repeats 2, tool paths).
   Everything else (selected V1 model, V2 seed rule and filters, reviewers, rescoring, shuffle seed 42, tox_filter off) is the config as it is.
2. PREFLIGHT: ONE tiny real call to the configured Gemini model (macamp.gemini_model) with the key from the environment, through the same function the reviewers use
   (macamp_port.discussion_agents._genai_generate; one attempt, no retry). Any failure (no key, 429, 503, 404, empty answer, anything) writes preflight.json and STOPS with exit code 2:
   no loop is started and nothing falls back to a Qwen-only set-up. The key is never printed or written (error text is scrubbed of it).
3. Runs scripts/run_loop.py --macamp for V1 and then V2 (separate out dirs <out-root>/arms/v1 and /v2, logs next to them) and keeps <out-root>/progress.json and progress.md up to date
   every 30 s: per loop the batches done, the Gemini calls and how many failed (a call = one Gemini reviewer answer or one Area Chair answer of one review; a batch is reviewed
   `review_repeats` times, so a full loop has 10 x 2 x 2 = 40 Gemini calls and 20 Qwen calls). A loop in which MORE than 20% of the Gemini calls failed is marked, and the run continues.
4. (2 Nov 2026) Review quality: the progress file also shows, per loop and reviewer, how many reviews had no parsed score and how many Qwen retries were made and recovered
   (macamp.retry_unparsed_review, macamp.review_guard). If the guard stops an ARM (scripts/run_loop.py exits with code 3 and writes arms/<v>/STOPPED_review_quality.json), the arm is
   shown as STOPPED with the reason in progress.json / progress.md and the OTHER arm carries on. Any other non-zero exit code is still shown as CRASHED.
Nothing here changes a setting between loops or after a result."""
import argparse, glob, hashlib, json, os, re, subprocess, sys, threading, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import yaml
from ampdesign.config import load_config
from ampdesign.review_quality import reply_status

FAIL_LIMIT = 0.20
STOP_EXIT_CODE, STOP_FILE = 3, "STOPPED_review_quality.json"        # = scripts/run_loop.py
N_LOOPS = 3
# FINAL dataset (pMIC_split_Model_Datasets, given by Tanish on 15 Nov 2026: 3,068 TRAIN / 767 TEST) and the regressor retrained on it

# (configs/pmic_split_paac_soc_etr.yaml, same recipe: PAAC + Length + SOC + Extra Trees). The earlier model
# (runs/v2_vs_random/models/repro_paac_soc_etr.joblib) was trained on the OLD 1,580 / 395 split and must NOT be used with this one:
# 256 of the 767 new TEST peptides (33.4%) were in the old TRAIN set, so its test score would be contaminated.
# Saloni, 17 Nov 2026: use ALL the compositional features, not just PAAC and SOC (TPC and ALLCOMP excluded).
# configs/pmic_split_all_composition_etr.yaml: the 17 descriptors of tool.ipynb's base_features + Length, 1,190 columns.
# It does NOT qualify either (gap 0.0691 against the 0.02 rule); it is used because it is the instructed feature set.
REGRESSOR = r"C:\Users\tanis\OneDrive\Documents\Summer Sem 3\IP\Full Pipeline\tanish_pipeline\models\pmic_split_all_composition_etr.joblib"
DATA = {"train_csv": "C:/Users/tanis/OneDrive/Documents/Summer Sem 3/IP/Full Pipeline/pMIC_split_Model_Datasets/Extracellular_Natural_TRAIN.csv",
        "test_csv": "C:/Users/tanis/OneDrive/Documents/Summer Sem 3/IP/Full Pipeline/pMIC_split_Model_Datasets/Extracellular_Natural_TEST.csv", "seq_col": "Sequence", "y_col": "pMIC"}
TOOL_ENV = {"AMPTOOLS_PYTHON": r"C:\Users\tanis\tools\venv_amp_tools\Scripts\python.exe", "TOXINPRED3_CMD": r"C:\Users\tanis\tools\venv_amp_tools\Scripts\toxinpred3.exe",
            "AMP_TOOLS_PATH": r"C:\Users\tanis\tools\shims", "PFEATURE_PARENT": r"C:\Users\tanis\OneDrive\Documents\Summer Sem 3\IP\tool"}


def build_config(base_path: str, out_root: str) -> dict:
    cfg = load_config(base_path)
    cfg["data"] = dict(DATA)
    cfg["regressor"] = {"featurizer": "custom", "custom": "pfeature_features:make_all_composition", "estimator": "ETR", "path": REGRESSOR}
    cfg["loop"].update({"n_loops": N_LOOPS, "n_candidates": 1000, "n_keep": 20, "expensive_top_k": 100, "review_batch_size": 10, "finalist_check": "",
                        "out_dir": os.path.abspath(os.path.join(out_root, "arms"))})
    cfg["macamp"].update({"review_repeats": 2, "tox_filter": False, "batch_shuffle_seed": 42, "rescore_reviewer_scores": True})
    cfg["macamp"]["env"] = dict(TOOL_ENV)
    return cfg


def scrub(text: str, key) -> str:
    """The error text with the API key (if it appears at all) replaced."""
    text = str(text)
    return text.replace(key, "<key>") if key else text


def preflight(model: str, generate=None) -> dict:
    """One tiny real Gemini call; returns a dict with ok, model, seconds, and either the reply or the (scrubbed) error. Never raises."""
    if generate is None:
        from ampdesign.macamp_port.discussion_agents import _genai_generate as generate
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    out = {"model": model, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "key_in_environment": bool(key)}
    if not key:
        return {**out, "ok": False, "error": "no GOOGLE_API_KEY / GEMINI_API_KEY in the environment of this process (open a new terminal if it was set after this one started)"}
    t = time.time()
    try:
        text = (generate(model, "You are a connectivity test.", "Reply with the single word OK.", key) or "").strip()
    except Exception as e:
        return {**out, "ok": False, "seconds": round(time.time() - t, 1), "error_type": type(e).__name__, "error": scrub(e, key)[:600]}
    if not text:
        return {**out, "ok": False, "seconds": round(time.time() - t, 1), "error": "the call returned no text"}
    return {**out, "ok": True, "seconds": round(time.time() - t, 1), "reply": scrub(text, key)[:80]}


def loop_llm_stats(out_dir: str, loop: int, limit: float = FAIL_LIMIT) -> dict:
    """Gemini and Qwen call counts of one loop from its batch jsons (round<loop>_batch<b>.json). A review = one pass of the reviewers and the Area Chair over one batch;
    Gemini calls = 2 per review (the Gemini reviewer and the Area Chair), Qwen calls = 1 per review.
    `reviewers`: per reviewer the reviews with NO parsed score (a failed call, or free text), counted from the reviewers' own replies (so also for batch files written
    before the review guard existed), the Qwen retries made and the retries that recovered a score (format_check, written since 2 Nov 2026), and the unparsed share.
    `unparsed_over_limit` is True if any reviewer's unparsed share of the reviews counted so far is above `limit`."""
    files = glob.glob(os.path.join(out_dir, f"round{loop}_batch*.json"))
    reviews = g_rev = chair = q_rev = 0
    per = {}
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        for r in (d.get("repeats") or [d]):
            reviews += 1
            failed = r.get("reviewers_failed") or []
            g_rev += "Gemini" in failed
            q_rev += "Qwen" in failed
            chair += bool(r.get("area_chair_failed"))
            for name, text in (r.get("reviewer_outputs") or {}).items():
                c = per.setdefault(name, {"reviews": 0, "unparsed": 0, "no_reply": 0, "no_score": 0, "retried": 0, "recovered": 0})
                c["reviews"] += 1
                st = reply_status(text)
                c["no_reply"] += st == "no_reply"
                c["no_score"] += st == "no_score"
                c["unparsed"] += st in ("no_reply", "no_score")
                fc = (r.get("format_check") or {}).get(name) or {}
                c["retried"] += bool(fc.get("retried"))
                c["recovered"] += bool(fc.get("recovered"))
    for c in per.values():
        c["unparsed_share"] = c["unparsed"] / c["reviews"] if c["reviews"] else 0.0
    calls, bad = 2 * reviews, g_rev + chair
    share = bad / calls if calls else 0.0
    return {"batches": len(files), "reviews": reviews, "gemini_calls": calls, "gemini_reviewer_failed": g_rev, "area_chair_failed": chair, "gemini_failed": bad,
            "gemini_failure_share": share, "marked": bool(calls and share > limit), "qwen_calls": reviews, "qwen_failed": q_rev,
            "reviewers": per, "unparsed_over_limit": any(c["unparsed_share"] > limit + 1e-9 for c in per.values())}


def version_status(out_dir: str, n_loops: int = N_LOOPS) -> list:
    rows = []
    for L in range(1, n_loops + 1):
        s = loop_llm_stats(out_dir, L)
        done = os.path.exists(os.path.join(out_dir, f"round{L}_summary.json"))
        started = done or s["batches"] > 0 or os.path.exists(os.path.join(out_dir, f"loop{L}_candidates.csv")) or os.path.exists(os.path.join(out_dir, f"round{L}_scored.csv"))
        rows.append({"loop": L, "status": "done" if done else ("running" if started else "waiting"), **s})
    return rows


def write_progress(out_root: str, state: dict):
    state = {**state, "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(out_root, "progress.json"), "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    lines = [f"# Progress ({state['updated']}) phase: {state['phase']}", ""]
    for v, why in (state.get("stopped_arms") or {}).items():
        lines.append(f"**{v} STOPPED by the review-quality guard:** {why}")
    if state.get("stopped_arms"):
        lines.append("")
    for v, info in state.get("versions", {}).items():
        lines.append(f"## {v}: {info['status']}" + (f" (exit code {info['returncode']})" if info.get("returncode") is not None else ""))
        for r in info.get("loops", []):
            mark = "  <<< MARKED: more than 20% of the Gemini calls of this loop failed" if r["marked"] else ""
            lines.append(f"- loop {r['loop']}: {r['status']}; batches {r['batches']}/10; Gemini calls {r['gemini_calls']}, failed {r['gemini_failed']} "
                         f"({100 * r['gemini_failure_share']:.0f}%: reviewer {r['gemini_reviewer_failed']}, chair {r['area_chair_failed']}); Qwen failed {r['qwen_failed']} of {r['qwen_calls']}{mark}")
            if r.get("reviewers"):
                lines.append("  reviews with no parsed score / retried / recovered by the retry: " + "; ".join(
                    f"{n} {c['unparsed']} of {c['reviews']} / {c['retried']} / {c['recovered']}" for n, c in r["reviewers"].items())
                    + ("  <<< a reviewer is above the 20% limit" if r.get("unparsed_over_limit") else ""))
        if info.get("stop_reason"):
            lines.append(f"  **ARM STOPPED by the review-quality guard** (files already written are kept): {info['stop_reason'].get('message')}")
        if info.get("log_tail"):
            lines.append("  last log lines: " + " | ".join(info["log_tail"]))
        lines.append("")
    with open(os.path.join(out_root, "progress.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def tail(path: str, n: int = 2) -> list:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return [re.sub(r"\s+", " ", l).strip()[:200] for l in f.read().splitlines()[-n:] if l.strip()]
    except OSError:
        return []


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True); ap.add_argument("--base-config", default=os.path.join(os.path.dirname(__file__), "..", "config.yaml"))
    ap.add_argument("--preflight-only", action="store_true"); a = ap.parse_args(argv)
    out_root = os.path.abspath(a.out_root)
    os.makedirs(out_root, exist_ok=True)
    cfg = build_config(a.base_config, out_root)
    cfg_path = os.path.join(out_root, "config_run.yaml")
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    pre = preflight(cfg["macamp"]["gemini_model"])
    with open(os.path.join(out_root, "preflight.json"), "w", encoding="utf-8") as f:
        json.dump(pre, f, indent=2)
    print("preflight:", json.dumps(pre))
    if not pre["ok"]:
        print("PREFLIGHT FAILED: no loop was started.")
        write_progress(out_root, {"phase": "stopped: preflight failed", "preflight": pre, "versions": {}})
        return 2
    if a.preflight_only:
        return 0
    sha = hashlib.sha1(open(REGRESSOR, "rb").read()).hexdigest()
    with open(os.path.join(out_root, "regressor_sha1.txt"), "w", encoding="utf-8") as f:
        f.write(f"{sha}  {REGRESSOR}  (before the loops)\n")
    state = {"phase": "running", "preflight": pre, "config": cfg_path, "versions": {v: {"status": "waiting", "loops": [], "returncode": None} for v in ("v1", "v2")}}
    write_progress(out_root, state)
    for v in ("v1", "v2"):
        out_dir = os.path.join(cfg["loop"]["out_dir"], v)
        os.makedirs(out_dir, exist_ok=True)
        log_path = os.path.join(cfg["loop"]["out_dir"], f"{v}.log")
        info = state["versions"][v]
        info["status"] = "running"
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(__file__), "run_loop.py"), "--config", cfg_path, "--version", v, "--macamp"],
                                    stdout=log, stderr=subprocess.STDOUT, cwd=os.path.join(os.path.dirname(__file__), ".."), env={**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"})
            while proc.poll() is None:
                info["loops"], info["log_tail"] = version_status(out_dir), tail(log_path)
                write_progress(out_root, state)
                time.sleep(30)
        info["returncode"] = proc.returncode
        info["status"] = "finished" if proc.returncode == 0 else ("STOPPED (review quality)" if proc.returncode == STOP_EXIT_CODE else "CRASHED")
        if proc.returncode == STOP_EXIT_CODE:                       # the reason goes to the progress file; the next arm still runs
            try:
                info["stop_reason"] = json.load(open(os.path.join(out_dir, STOP_FILE), encoding="utf-8"))
            except (OSError, ValueError):
                info["stop_reason"] = {"message": f"exit code {STOP_EXIT_CODE} but {STOP_FILE} could not be read"}
            state.setdefault("stopped_arms", {})[v] = info["stop_reason"].get("message")
        info["loops"], info["log_tail"] = version_status(out_dir), tail(log_path)
        write_progress(out_root, state)
    sha2 = hashlib.sha1(open(REGRESSOR, "rb").read()).hexdigest()
    with open(os.path.join(out_root, "regressor_sha1.txt"), "a", encoding="utf-8") as f:
        f.write(f"{sha2}  {REGRESSOR}  (after the loops; unchanged: {sha == sha2})\n")
    state["phase"] = "done"
    write_progress(out_root, state)
    return 0


if __name__ == "__main__":
    sys.exit(main())
