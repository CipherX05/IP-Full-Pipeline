"""V1 (VAE) candidates through the CHEAP tools and the regressor only, and the side-by-side with V2 and the random baseline. Usage:
    python scripts/score_v1_cheap.py --config runs/v2_vs_random/config_run.yaml --vae-config runs/v1_sweep/selected/config_selected.yaml \
        --v2-dir runs/v2_vs_random/arms/v2 --random-dir runs/v2_vs_random/arms/random --out-dir runs/v1_cheap [--bins-json runs/regressor_by_identity/bins.json]
No LLM and no ESMFold: only the cheap stage of the MAC-AMP round (ProtParam, ToxinPred 3, Macrel Sb, the regressor -> MIC -> Sa) runs on the V1 candidates.
V1 candidates: 1,000 prior samples of the VAE in --vae-config (valid, unique, not in TRAIN; the same rules and the same seed as scripts/vae_diagnostics.py, so they are
the samples.csv of that run). V2 and the random baseline are NOT rerun: their numbers are taken from the saved round1_scored.csv / loop1_candidates.csv.
Ranking for the top 20: G = sqrt(Sa) * sqrt(Sb) (no review step). Selection (Sa comes from the regressor) and evaluation (pmic_pred) use the SAME regressor.
Writes v1_scored.csv, v1_top20.csv, comparison.json, comparison.md into --out-dir. All sequences are computational candidates; nothing has been synthesised or tested."""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
import torch
from ampdesign.analysis import BIN_LABELS, arm_summary
from ampdesign.config import load_config
from ampdesign.data import load_table
from ampdesign.factory import load_regressor
from ampdesign.generators.vae import VAEGenerator, VAEParams, load_vae
from ampdesign.macamp_port import boundary
from ampdesign.macamp_port.evaluation_service import Evaluator
from ampdesign.macamp_round import _G, apply_env, tox_flag
from ampdesign.similarity import nearest


def with_nn(df: pd.DataFrame, train_seqs: list) -> pd.DataFrame:
    nn = [nearest(s, train_seqs) for s in df["sequence"]]
    return df.assign(nn_identity=[x[0] for x in nn], nn_seq=[x[1] for x in nn])


def load_saved_arm(d: str, train_seqs: list) -> pd.DataFrame:
    scored = pd.read_csv(os.path.join(d, "round1_scored.csv"))                       # all 1,000 candidates with pmic_pred, Sa, Sb, toxicity, tox_flag, G_pre
    lin = pd.read_csv(os.path.join(d, "loop1_candidates.csv")).drop_duplicates("sequence").set_index("sequence")["seed"]
    return with_nn(scored.assign(source=scored["sequence"].map(lin)), train_seqs)


def f3(v) -> str:
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"


def table(arms: dict) -> str:
    names = list(arms)
    def row(label, fn):
        return "| " + label + " | " + " | ".join(fn(arms[n]) for n in names) + " |\n"
    head = "| quantity | " + " | ".join(names) + " |\n|---|" + "--:|" * len(names) + "\n"
    t = head
    t += row("candidates", lambda s: str(s["n_candidates"]))
    t += row("distinct sources (seeds): top 20 / all", lambda s: "n/a (de novo, no seed)" if s["distinct_sources_top"] is None else f"{s['distinct_sources_top']} / {s['distinct_sources_all']}")
    t += row("distinct nearest-TRAIN peptides: top 20 / all", lambda s: f"{s['distinct_nn_train_peptides_top']} / {s['distinct_nn_train_peptides_all']}")
    t += row("pmic_pred, top 20: mean / median", lambda s: f"{f3(s['pmic_pred_top']['mean'])} / {f3(s['pmic_pred_top']['median'])}")
    t += row("pmic_pred, all 1,000: mean / median", lambda s: f"{f3(s['pmic_pred_all']['mean'])} / {f3(s['pmic_pred_all']['median'])}")
    t += row("Sa, Sb: mean over all 1,000", lambda s: f"{f3(s['Sa_mean_all'])} / {f3(s['Sb_mean_all'])}")
    t += row("tox_flag (ToxinPred 3 >= 0.38): top 20", lambda s: f"{s['tox_flag_top']['flagged']} of {s['tox_flag_top']['with_value']} ({f3(s['tox_flag_top']['share'])})")
    t += row("tox_flag: all 1,000", lambda s: f"{s['tox_flag_all']['flagged']} of {s['tox_flag_all']['with_value']} ({f3(s['tox_flag_all']['share'])})")
    t += row("nearest-TRAIN identity, top 20: min / median / max", lambda s: f"{f3(s['nn_identity_top']['min'])} / {f3(s['nn_identity_top']['median'])} / {f3(s['nn_identity_top']['max'])}")
    t += row("nearest-TRAIN identity, all 1,000: min / q25 / median / q75 / max",
             lambda s: " / ".join(f3(s["nn_identity_all"][k]) for k in ("min", "q25", "median", "q75", "max")))
    for lab in BIN_LABELS:
        t += row(f"share of all 1,000 with nearest-TRAIN identity {lab}", lambda s, lab=lab: f3(s["bin_share_all"][lab]))
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="runs/v2_vs_random/config_run.yaml"); ap.add_argument("--vae-config", required=True)
    ap.add_argument("--v2-dir", default="runs/v2_vs_random/arms/v2"); ap.add_argument("--random-dir", default="runs/v2_vs_random/arms/random")
    ap.add_argument("--out-dir", default="runs/v1_cheap"); ap.add_argument("--bins-json", default=None); ap.add_argument("--n", type=int, default=1000); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    apply_env(cfg)                                              # tool paths (AMPTOOLS_PYTHON, TOXINPRED3_CMD, AMP_TOOLS_PATH, PFEATURE_PARENT); never an API key
    os.makedirs(a.out_dir, exist_ok=True)
    d = cfg["data"]
    train_seqs = load_table(d["train_csv"], d["seq_col"], d["y_col"])["sequence"].tolist()
    vcfg = load_config(a.vae_config)["vae"]
    model, _ = load_vae(vcfg["path"])
    gen = VAEGenerator.from_params(model, VAEParams.from_config(vcfg))
    torch.manual_seed(a.seed + 1)                               # the same seed as scripts/vae_diagnostics.py uses for the generated set
    cands = gen.generate(a.n, known=set(train_seqs))
    same = None
    samples_csv = os.path.join(os.path.dirname(vcfg["path"]), "samples.csv")
    if os.path.exists(samples_csv):
        same = pd.read_csv(samples_csv)["sequence"].tolist() == cands
    print(f"{len(cands)} V1 candidates generated; identical (same order) to {samples_csv}: {same}", flush=True)

    # cheap stage of the MAC-AMP round, nothing else (no structure, no LLM)
    reg = load_regressor(cfg)
    boundary.set_regressor(reg)
    ev = Evaluator(ref_pdb_path=os.path.join(a.out_dir, "unused_ref"), structure="esmfold", workspace_dir=os.path.join(a.out_dir, "workspace"))
    cheap = ev.run_cheap_tools(cands)
    df = pd.DataFrame({"sequence": cands, "pmic_pred": np.asarray(reg.predict(cands), float), "mic_ug_ml": cheap["mic_original"], "Sa": np.asarray(cheap["mic_score"], float),
                       "Sb": np.asarray(cheap["antimicrobial_activity"], float), "toxicity": cheap["toxicity"]})
    df["G_pre"] = [_G(x, y) for x, y in zip(df["Sa"], df["Sb"])]
    df["tox_failed"], df["amp_failed"] = df["toxicity"] == -1.0, df["Sb"] == -1.0
    df["tox_flag"] = tox_flag(df["toxicity"], 0.38)
    df = with_nn(df, train_seqs).sort_values(["G_pre", "sequence"], ascending=[False, True], kind="stable").reset_index(drop=True)
    df.to_csv(os.path.join(a.out_dir, "v1_scored.csv"), index=False)
    df.head(20).to_csv(os.path.join(a.out_dir, "v1_top20.csv"), index=False)
    print(f"cheap tools done: Macrel failed {int(df['amp_failed'].sum())}, ToxinPred 3 failed {int(df['tox_failed'].sum())}, timings {cheap.get('timings')}", flush=True)

    arms = {"V1 (VAE, de novo)": arm_summary(df.assign(source=None)), "V2 (ESM2 edits, saved run)": arm_summary(load_saved_arm(a.v2_dir, train_seqs)),
            "Random edits (saved run)": arm_summary(load_saved_arm(a.random_dir, train_seqs))}
    ver = os.path.join(os.path.dirname(a.v2_dir.rstrip("/\\")), "..", "summary", "verification.json")        # runs/v2_vs_random/summary/verification.json: the G-alone numbers found earlier
    check = None
    if os.path.exists(ver):
        old = json.load(open(ver, encoding="utf-8"))["top20_by_G_alone"]
        check = {k: abs(old[k2]["pmic_pred_mean"] - arms[n]["pmic_pred_top"]["mean"]) < 1e-9 and abs(old[k2]["tox_flag_fraction"] - arms[n]["tox_flag_top"]["share"]) < 1e-9
                 for k, k2, n in (("v2", "v2", "V2 (ESM2 edits, saved run)"), ("random", "random", "Random edits (saved run)"))}
        print("V2 / random top-20-by-G numbers equal the ones found earlier (verification.json):", check)
    text = "# V1, V2 and random-edit candidates ranked by G = sqrt(Sa) * sqrt(Sb) (cheap tools and the regressor only)\n\n" + table(arms)
    if a.bins_json and os.path.exists(a.bins_json):
        bins = {r["bin"]: r for r in json.load(open(a.bins_json, encoding="utf-8"))["bins"]}
        text += "\n## Where the candidates lie on the scale on which the regressor's reliability was measured (TEST file, same bins)\n\n| nearest-TRAIN identity | TEST peptides | regressor R2 | RMSE | V1 share | V2 share | random share |\n|---|--:|--:|--:|--:|--:|--:|\n"
        for lab in BIN_LABELS:
            b = bins[lab]
            text += f"| {lab} | {b['n']}{' (too few)' if b['small'] else ''} | {f3(b['r2'])} | {f3(b['rmse'])} | " + " | ".join(f3(arms[n]['bin_share_all'][lab]) for n in arms) + " |\n"
        text += f"\nAll 395 TEST peptides: R2 {f3(bins['all']['r2'])}, RMSE {f3(bins['all']['rmse'])}.\n"
    text += ("\nSelection (Sa, and so G) and evaluation (pmic_pred) use the SAME regressor. No review step, no structure step and no independent predictor was used, so "
             "these rankings and means are not evidence about activity, and no claim of V1 vs V2 vs random is supported.\n")
    with open(os.path.join(a.out_dir, "comparison.md"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(a.out_dir, "comparison.json"), "w", encoding="utf-8") as f:
        json.dump({"arms": arms, "v1_identical_to_diagnostics_samples": same, "earlier_numbers_reproduced": check, "tool_failures": {"macrel": int(df["amp_failed"].sum()), "toxinpred3": int(df["tox_failed"].sum())}}, f, indent=2, default=str)
    print(text)
    return arms


if __name__ == "__main__":
    main()
