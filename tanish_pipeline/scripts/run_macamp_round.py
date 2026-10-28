"""One MAC-AMP round (module 1 + module 2 + Stage-0 ranking) on a file of candidate sequences.
Usage:  python scripts/run_macamp_round.py --config config.yaml --candidates candidates.csv [--out-dir runs/macamp] [--no-llm]
        candidates.csv needs a `sequence` column. (The generators are parked, so candidates come from a file.)
Needs: a trained regressor (train_regressor.py), the tools set up as described in check_real_tools.py, Ollama with the Qwen tag, and for the
Area Chair a Gemini key in GOOGLE_API_KEY or GEMINI_API_KEY. --no-llm skips module 2: candidates are then ranked by G = sqrt(Sa * Sb) alone.
Nothing here has been run end to end on real LLMs together with all tools; see CLAUDE.md for what was checked."""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
from ampdesign.config import load_config
from ampdesign.data import load_table
from ampdesign.factory import load_regressor
from ampdesign.macamp_port import boundary
from ampdesign.macamp_port.discussion_agents import DEFAULT_LOCAL_OPTIONS
from ampdesign.macamp_port.evaluation_service import Evaluator
from ampdesign.macamp_round import build_template_structures, run_macamp_round

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config.yaml"); ap.add_argument("--candidates", required=True)
    ap.add_argument("--out-dir", default=None); ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--n-keep", type=int, default=None); ap.add_argument("--top-k", type=int, default=None); a = ap.parse_args()
    cfg = load_config(a.config); m = cfg["macamp"]; lp = cfg["loop"]; d = cfg["data"]
    for k, v in (m.get("env") or {}).items():
        os.environ.setdefault(k, str(v))
    out_dir = a.out_dir or os.path.join(lp["out_dir"], "macamp")
    os.makedirs(out_dir, exist_ok=True)
    train = load_table(d["train_csv"], d["seq_col"], d["y_col"])
    cands = pd.read_csv(a.candidates)["sequence"].astype(str).str.strip().str.upper().tolist()
    reg = load_regressor(cfg); boundary.set_regressor(reg)
    ref = os.path.join(out_dir, "ref_pdbs")
    if not os.path.exists(os.path.join(ref, "templates.csv")):
        ref = build_template_structures(train, out_dir, n=m["n_templates"], structure=m["structure"])
    ev = Evaluator(ref_pdb_path=ref, structure=m["structure"], workspace_dir=os.path.join(out_dir, "workspace"))
    opts = {**DEFAULT_LOCAL_OPTIONS, **(m.get("ollama") or {})}
    short, top = run_macamp_round(
        cands, evaluator=ev, regressor=reg, train_df=train, out_dir=out_dir, n_keep=a.n_keep or lp["n_keep"],
        expensive_top_k=a.top_k or lp["expensive_top_k"], batch_size=m["review_batch_size"], review=not a.no_llm, experiment=m["experiment"],
        local_models={"qwen": m["qwen_tag"]}, local_options=opts, gemini_model=m["gemini_model"], rescore=m["rescore_reviewer_scores"],
        batch_seed=m.get("batch_shuffle_seed", 42), tox_flag_threshold=m.get("tox_flag_threshold", 0.38), tox_filter=bool(m.get("tox_filter", False)),
        review_repeats=int(m.get("review_repeats", 1)))
    cols = [c for c in ("rank", "sequence", "pmic_pred", "mic_ug_ml", "Sa", "Sb", "toxicity", "tox_flag", "plddt", "similarity", "batch", "Sc", "g", "r") if c in top]
    print(top[cols].to_string(index=False))
