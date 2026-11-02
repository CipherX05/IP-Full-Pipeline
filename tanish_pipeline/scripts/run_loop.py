"""Run the closed loop. Usage: python scripts/run_loop.py --config config.yaml --version v1|v2|random [--no-llm] [--macamp] [--match-candidates FILE]
Needs: trained regressor (train_regressor.py); v1 needs models/vae.pt; v2 and random need ESM2 (frozen: nothing here trains or fine-tunes it).
LLMs are optional: with --no-llm the loop runs on regressor + tools + the default scorer only.
--macamp: steps 3-6 of the loop are done by the MAC-AMP port (macamp_round: Macrel, ToxinPred 3, regressor -> Sa, ESMFold, reviewers, Stage-0 score r),
          configured by the macamp: and loop: blocks. Without it the loop uses our earlier simplified scorer and reviewers.
--version random: the BASELINE for v2. It needs --match-candidates FILE, a v2 loop1_candidates.csv: the baseline then uses the same seeds and, per
          seed, the same number of single and double mutants as that file, with random sites and residues (generators/esm_lm.py, RandomEditGenerator).
          One loop only (the plan is the v2 table of loop 1).
Outputs are computational candidates: nothing has been synthesised or tested."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
from ampdesign.config import load_config
from ampdesign.data import load_table
from ampdesign.factory import build_llms, build_tools, load_independent, load_regressor
from ampdesign.loop import run_loop, seed_options_from_config
from ampdesign.macamp_round import apply_env, round_fn_from_config
from ampdesign.review_quality import ReviewQualityError

STOP_EXIT_CODE = 3          # the arm was stopped by the review-quality guard (macamp.review_guard); scripts/run_three_loops.py reads this code
STOP_FILE = "STOPPED_review_quality.json"


def run_and_record_stop(run, out_dir, version):
    """Call run(). If the review-quality guard stops the arm (ReviewQualityError), the files already written stay, the reason is written to
    <out_dir>/STOPPED_review_quality.json (read by scripts/run_three_loops.py for its progress file) and returned; otherwise None."""
    try:
        run()
    except ReviewQualityError as e:
        stopped = {"version": version, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "message": str(e), **e.info}
        with open(os.path.join(out_dir, STOP_FILE), "w", encoding="utf-8") as f:
            json.dump(stopped, f, indent=2)
        print(f"ARM STOPPED (review quality): {e}", flush=True)
        return stopped
    return None


def build_generator(version, cfg, match_candidates=None):
    if version == "v1":
        from ampdesign.generators.vae import VAEGenerator, VAEParams, load_vae
        model, _ = load_vae(cfg["vae"]["path"])
        return VAEGenerator.from_params(model, VAEParams.from_config(cfg["vae"]))        # sampling settings (temperature, noise sigma, near_fraction) from the config
    from ampdesign.generators.esm_lm import ESM2Scorer, RandomEditGenerator, SeedGuidedGenerator, SiteRules
    e = cfg["esm2"]
    # ESM2 is frozen: a fine-tuned copy is used only if esm2.use_finetuned is true (default false; nothing in this project fine-tunes it)
    path = e["finetuned_dir"] if e.get("use_finetuned", False) and os.path.isdir(e.get("finetuned_dir") or "") else e["model"]
    scorer, rules = ESM2Scorer(path, device=e.get("device")), SiteRules.from_config(e)
    if version == "random":
        if not match_candidates:
            raise SystemExit("--version random needs --match-candidates FILE (the loop1_candidates.csv of a v2 run)")
        return RandomEditGenerator(scorer, pd.read_csv(match_candidates), rules, random_state=int(e.get("random_baseline_seed", 42)))
    return SeedGuidedGenerator(scorer, rules)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--version", required=True, choices=["v1", "v2", "random"]); ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--macamp", action="store_true"); ap.add_argument("--match-candidates", default=None); a = ap.parse_args()
    cfg = load_config(a.config); d = cfg["data"]; lp = cfg["loop"]
    if a.version == "random" and lp["n_loops"] != 1:
        raise SystemExit("the random baseline matches the v2 table of loop 1: set loop.n_loops to 1")
    apply_env(cfg)                                  # tool paths from macamp.env (e.g. PFEATURE_PARENT for the regressor's featurizer); never an API key
    train = load_table(d["train_csv"], d["seq_col"], d["y_col"])
    out_dir = os.path.join(lp["out_dir"], a.version)
    os.makedirs(out_dir, exist_ok=True)
    setup = {}
    t = time.time(); reg = load_regressor(cfg); setup["load_regressor"] = round(time.time() - t, 1)
    t = time.time(); gen = build_generator(a.version, cfg, a.match_candidates); setup["load_generator"] = round(time.time() - t, 1)
    reviewers, chair, scorer_llm = build_llms(cfg["llm"], a.no_llm)
    cheap, expensive = build_tools(cfg["tools"], out_dir)
    round_fn = None
    if a.macamp:
        round_fn, s2 = round_fn_from_config(cfg, train, reg, out_dir, review=not a.no_llm)
        setup.update(s2)
    stopped = run_and_record_stop(
        lambda: run_loop(version=a.version, generator=gen, regressor=reg, cheap_tools=cheap, expensive_tools=expensive, reviewers=reviewers, chair=chair,
                         train_df=train, out_dir=out_dir, n_loops=lp["n_loops"], n_candidates=lp["n_candidates"], n_keep=lp["n_keep"],
                         expensive_top_k=lp["expensive_top_k"], batch_size=lp["review_batch_size"], scorer_llm=scorer_llm,
                         seed_rule=cfg["esm2"]["seed_rule"], n_seeds=cfg["esm2"]["n_seeds"],
                         seed_opts=seed_options_from_config(cfg["esm2"]), independent=load_independent(cfg), round_fn=round_fn), out_dir, a.version)
    with open(os.path.join(out_dir, "setup_seconds.json"), "w", encoding="utf-8") as f:
        json.dump(setup, f, indent=2)
    if stopped:
        sys.exit(STOP_EXIT_CODE)
