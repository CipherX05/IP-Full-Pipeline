"""Sample the trained V1 VAE and compare the samples with the TRAIN peptides. Usage:
    python scripts/vae_diagnostics.py --config config.yaml [--out-dir DIR] [--n 1000] [--show 15] [--seed 42]
Writes into --out-dir (default: the folder of vae.path): samples.csv (the generator's output), diagnostics.json, diagnostics.md. Prints a random subset of the samples.
Only the TRAIN file is read, no LLM is called, no model is trained. The samples are computational candidates: nothing has been synthesised or tested.

Two samplings, both from the prior (loop 1):
  A. n raw draws without deduplication or TRAIN filter: validity, memorisation (exact TRAIN copies), uniqueness
  B. generator.generate(n, known=TRAIN): the n sequences that would enter a loop (valid, unique, not in TRAIN): nearest-TRAIN identity, length, composition, net charge
Posterior collapse: reconstruction accuracy and KL per epoch (from history_final.csv), active latent units, and the token accuracy with the posterior mean vs a random prior z."""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
import torch
from ampdesign.config import load_config
from ampdesign.data import load_table
from ampdesign.generators import vae_diagnostics as D
from ampdesign.generators.vae import PAD, VAEGenerator, VAEParams, encode, evaluate, load_vae, split_holdout, token_accuracy_with_random_z


def md_table(rows: list[dict], fmt="{:.3f}") -> str:
    if not rows:
        return ""
    cols = list(rows[0])
    cell = lambda v: fmt.format(v) if isinstance(v, float) else str(v)
    return "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n" + "\n".join("| " + " | ".join(cell(r[c]) for c in cols) + " |" for r in rows) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config.yaml"); ap.add_argument("--out-dir", default=None)
    ap.add_argument("--n", type=int, default=1000); ap.add_argument("--show", type=int, default=15); ap.add_argument("--seed", type=int, default=42); a = ap.parse_args()
    cfg = load_config(a.config); v = cfg["vae"]
    p = VAEParams.from_config(v)
    out_dir = a.out_dir or os.path.dirname(v["path"]) or "."
    os.makedirs(out_dir, exist_ok=True)
    tr = load_table(cfg["data"]["train_csv"], cfg["data"]["seq_col"], cfg["data"]["y_col"])      # TRAIN only
    train = tr["sequence"].tolist()
    train_set = set(train)
    model, saved = load_vae(v["path"])
    gen = VAEGenerator.from_params(model, p)
    out = {"n_train": len(train), "n_samples": a.n, "sampling_seed": a.seed, "params": p.__dict__}

    # A. raw prior draws: validity, memorisation, uniqueness
    torch.manual_seed(a.seed)
    out["raw_prior"] = D.raw_prior_diagnostics(gen, train_set, a.n)
    # B. the generator's output
    torch.manual_seed(a.seed + 1)
    samples = gen.generate(a.n, known=train_set)
    out["generator"] = {k: gen.last_stats[k] for k in ("n_target", "n_kept", "target_reached", "n_raw", "n_invalid_length", "n_noncanonical", "n_valid", "n_in_known", "n_duplicate", "rounds", "seconds")}
    pd.DataFrame({"sequence": samples, "length": [len(s) for s in samples], "net_charge": [D.net_charge(s) for s in samples]}).to_csv(os.path.join(out_dir, "samples.csv"), index=False)
    out["rules_check"] = {"n": len(samples), "unique": len(set(samples)) == len(samples), "none_in_train": not (set(samples) & train_set),
                          "canonical": all(set(s) <= set("ACDEFGHIKLMNPQRSTVWY") for s in samples), "length_ok": all(p.min_len <= len(s) <= p.max_len for s in samples)}
    out["length"] = D.length_comparison(samples, train)
    out["composition"] = D.composition_difference(samples, train)
    out["net_charge"] = D.charge_comparison(samples, train)
    out["nn_identity_to_train"] = D.nn_identity_summary(samples, train)
    # context: what a natural peptide that is not in the fitting part looks like (the 10% held out for the epoch search vs the other 90%)
    fit_part, held = split_holdout(train, p)
    out["nn_identity_context_heldout_vs_rest_of_train"] = D.nn_identity_summary(held, fit_part)

    # context (added after the first real run, because the identity numbers need a reference; no setting changed, the samples above are unchanged)
    out["context_nn_identity_iid_residues_with_train_length_and_composition"] = D.nn_identity_summary(D.iid_baseline(train, a.n, seed=a.seed), train)
    out["context_nn_identity_vae_samples_shuffled_within_sequence"] = D.nn_identity_summary(D.shuffle_within(samples, seed=a.seed), train)
    stand_in = [train[i] for i in np.random.RandomState(a.seed).choice(len(train), size=min(100, len(train)), replace=False)]
    out["perturbed_decode_check"] = {"what": "100 random TRAIN peptides stand in for winners (no real winners exist yet)",
                                     **D.perturbed_decode_check(gen, stand_in, [0.0, p.noise, 1.0, None], seed=a.seed)}

    # posterior collapse
    hist = pd.read_csv(os.path.join(out_dir, "history_final.csv"))
    hist_sel_path = os.path.join(out_dir, "history_select.csv")
    data = encode(train, p.max_len)
    final = evaluate(model, data, p.beta_max, active_unit_threshold=p.active_unit_threshold)
    acc_prior = token_accuracy_with_random_z(model, data, seed=a.seed)
    out["posterior_collapse"] = D.posterior_collapse_check(final["kl"], final["active_units"], final["token_acc"], acc_prior, p.latent)
    out["posterior_collapse"]["final_model_on_train"] = final
    keep = sorted(set([1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100, int(hist['epoch'].max())]) & set(hist["epoch"]))
    cols = ["epoch", "beta", "train_rec", "train_kl", "train_token_acc", "train_active_units"]
    out["history_final_every"] = hist[hist["epoch"].isin(keep)][cols].to_dict("records")
    if os.path.exists(hist_sel_path):
        hs = pd.read_csv(hist_sel_path)
        keep_s = sorted(set([1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, int(hs['epoch'].max())]) & set(hs["epoch"]))
        out["history_select_every"] = hs[hs["epoch"].isin(keep_s)][["epoch", "beta", "train_rec", "train_kl", "train_token_acc", "val_rec", "val_kl", "val_loss", "val_token_acc", "val_active_units"]].to_dict("records")
        out["epoch_search_best_val_loss_epoch"] = int(hs.loc[hs[hs["epoch"] >= p.anneal_epochs]["val_loss"].idxmin(), "epoch"])
    with open(os.path.join(out_dir, "diagnostics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    # ---- print + markdown
    rng = np.random.RandomState(a.seed)
    pick = rng.choice(len(samples), size=min(a.show, len(samples)), replace=False)
    lines = [f"# V1 VAE: {a.n} samples compared with the {len(train)} TRAIN peptides (computational candidates)\n"]
    lines.append(f"## {len(pick)} random samples (of {len(samples)}; length, net charge)\n")
    lines.append(md_table([{"sequence": samples[i], "length": len(samples[i]), "net_charge": D.net_charge(samples[i])} for i in pick]))
    r = out["raw_prior"]
    lines.append("## Memorisation, uniqueness, validity (A: raw prior draws)\n")
    lines.append(md_table([{"drawn": r["n_drawn"], "valid (len, canonical)": r["n_valid"], "valid fraction": r["valid_fraction"], "too short": r["n_too_short"], "too long": r["n_too_long"],
                            "exact TRAIN copies": r["n_exact_train_copies"], "copy fraction of valid": r["copy_fraction_of_valid"], "unique valid": r["n_unique_valid"],
                            "unique fraction of valid": r["unique_fraction_of_valid"], "unique valid not in TRAIN": r["n_unique_valid_not_in_train"]}], "{:.4f}"))
    g = out["generator"]
    lines.append(f"Generator output (B): {g['n_kept']} of {g['n_target']} sequences in {g['rounds']} round(s) ({g['seconds']:.1f} s); drawn {g['n_raw']}, invalid length {g['n_invalid_length']}, "
                 f"exact copies of TRAIN {g['n_in_known']}, duplicates {g['n_duplicate']}. Rules check: {out['rules_check']}\n")
    lines.append("## Nearest-TRAIN identity (our identity; 1.0 = identical)\n")
    ni, ctx = out["nn_identity_to_train"], out["nn_identity_context_heldout_vs_rest_of_train"]
    lines.append(md_table([{"set": "VAE samples", **{k: ni[k] for k in ("n", "min", "q25", "median", "mean", "q75", "max", "fraction_ge_0.8", "fraction_ge_0.9")}},
                           {"set": "context: held-out 10% of TRAIN vs the other 90%", **{k: ctx[k] for k in ("n", "min", "q25", "median", "mean", "q75", "max", "fraction_ge_0.8", "fraction_ge_0.9")}}]))
    iid, shf = out["context_nn_identity_iid_residues_with_train_length_and_composition"], out["context_nn_identity_vae_samples_shuffled_within_sequence"]
    lines.append("Reference points for the identity numbers (not VAE output): random peptides with TRAIN's lengths and pooled composition, and the VAE samples with their residues shuffled:\n")
    lines.append(md_table([{"set": "iid residues, TRAIN lengths and composition", **{k: iid[k] for k in ("n", "min", "q25", "median", "mean", "q75", "max", "fraction_ge_0.8")}},
                           {"set": "VAE samples, residues shuffled within each sequence", **{k: shf[k] for k in ("n", "min", "q25", "median", "mean", "q75", "max", "fraction_ge_0.8")}}]))
    pd_ = out["perturbed_decode_check"]
    lines.append("Perturbed-decode mode (loop 2+), 100 random TRAIN peptides as stand-in winners: identity of the decoded sequence to its own source vs to another source:\n")
    lines.append(md_table([{"z": k.replace("sigma_", "mu + sigma ").replace("prior", "prior (no source)"), "own source, median": v["identity_to_own_source"]["median"], "own source, mean": v["identity_to_own_source"]["mean"],
                            "other source, mean": v["identity_to_other_source"]["mean"], "own >= 0.5": v["fraction_own_ge_0.5"], "identical to source": v["fraction_identical_to_source"],
                            "own higher than other": v["fraction_own_higher_than_other"], "composition cosine, own": v["composition_cosine_to_own_source"]["mean"],
                            "composition cosine, other": v["composition_cosine_to_other_source"]["mean"]} for k, v in pd_.items() if k != "what"]))
    lines.append("## Length\n")
    L = out["length"]
    lines.append(md_table([{"set": "VAE samples", **{k: L["samples"][k] for k in ("n", "min", "q25", "median", "mean", "sd", "q75", "max")}},
                           {"set": "TRAIN", **{k: L["train"][k] for k in ("n", "min", "q25", "median", "mean", "sd", "q75", "max")}}]) + f"KS statistic (samples vs TRAIN): {'n/a' if L['ks_statistic'] is None else format(L['ks_statistic'], '.3f')}\n")
    lines.append("## Amino-acid composition (pooled frequencies)\n")
    C = out["composition"]
    lines.append(f"Total variation distance {C['total_variation']:.4f}; largest differences (samples - TRAIN): " + ", ".join(f"{aa} {d:+.4f}" for aa, d in C["largest"]) + "\n")
    lines.append(md_table([{"aa": aa, "samples": C["per_residue"][aa]["samples"], "TRAIN": C["per_residue"][aa]["train"], "difference": C["per_residue"][aa]["difference"]} for aa in C["per_residue"]], "{:.4f}"))
    lines.append("## Net charge (K + R - D - E)\n")
    Q = out["net_charge"]
    lines.append(md_table([{"set": "VAE samples", **{k: Q["samples"][k] for k in ("n", "min", "q25", "median", "mean", "sd", "q75", "max")}, "fraction >= 1": Q["fraction_charge_ge_1"]["samples"]},
                           {"set": "TRAIN", **{k: Q["train"][k] for k in ("n", "min", "q25", "median", "mean", "sd", "q75", "max")}, "fraction >= 1": Q["fraction_charge_ge_1"]["train"]}]) + f"KS statistic: {'n/a' if Q['ks_statistic'] is None else format(Q['ks_statistic'], '.3f')}\n")
    pc = out["posterior_collapse"]
    lines.append("## Posterior collapse check (final model)\n")
    lines.append(md_table([{"KL per sequence (nats)": pc["kl_per_sequence"], "active units": f"{pc['active_units']}/{pc['latent']}", "token acc, posterior mean": pc["token_acc_posterior_mean"],
                            "token acc, random prior z": pc["token_acc_random_prior_z"], "gap": pc["acc_gap"], "indicators triggered": ", ".join(pc["collapse_indicators_triggered"]) or "none"}]))
    lines.append("Final-model training history (one row per listed epoch; rec/KL in nats per sequence, token accuracy with z = posterior mean):\n")
    lines.append(md_table(out["history_final_every"]))
    if "history_select_every" in out:
        lines.append("Epoch-search history (training on 90%, held-out 10%):\n")
        lines.append(md_table(out["history_select_every"]))
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "diagnostics.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
