"""Latent sweep for the V1 VAE: one configuration (beta_max, word_dropout) at a time, evaluated on TRAIN only.

For a configuration the epoch is chosen exactly as in vae.select_and_train (10% of TRAIN held out, the epoch after the annealing with the lowest held-out loss
rec + beta_max * KL); the model AT THAT EPOCH (trained on the other 90%, so it has never seen the held-out peptides) is then evaluated:
  held-out peptides (the same split as the first V1 run):
    * decodes of z = mu(source) (sigma 0) and z = mu + sigma * N(0, I) (sigma 0.5): mean identity to the OWN source vs to a different source
      (`decodes_per_source` decodes per source, each compared with its own source and with a randomly chosen other source)
    * token accuracy with the posterior mean
  prior samples (1,000): % valid, nearest-TRAIN identity median, length KS, composition total variation, net-charge KS, all against ALL of TRAIN.
No test file, no LLM, no pipeline result is involved.

select_config applies the selection rule that was fixed before the sweep was run: among configurations with >= min_valid_fraction valid prior samples,
composition total variation <= max_composition_tv and length KS <= max_length_ks, take the one with the largest (own-source identity at sigma 0.5 minus
other-source identity at sigma 0.5); if none qualifies it returns None (and the caller changes nothing). A tie goes to the larger valid fraction.
"""
from __future__ import annotations

import time
from dataclasses import asdict

import torch

from . import vae_diagnostics as D
from .vae import SeqVAE, VAEGenerator, VAEParams, choose_epochs, encode, evaluate, fit, split_holdout

CRITERION_KEY = "own_minus_other_sigma_0.5"


def config_name(beta_max: float, word_dropout: float) -> str:
    return f"b{beta_max:g}_wd{word_dropout:g}"


def run_config(train, params: VAEParams, sweep: dict, device: str | None = None, log=print) -> tuple[dict, list[dict], SeqVAE]:
    """-> (row of numbers, epoch-search history, the model at the chosen epoch). `sweep` has held_out_decodes_per_source, sigmas, n_prior_samples, sampling_seed."""
    t0 = time.time()
    train = list(train)
    fit_seqs, held = split_holdout(train, params)
    best = {"loss": float("inf"), "epoch": None, "state": None}

    def keep_best(epoch, model, row):                                           # the same rule as choose_epochs: after the annealing, lowest held-out loss, earlier epoch on a tie
        if epoch >= params.anneal_epochs and row["val_loss"] < best["loss"]:
            best.update(loss=row["val_loss"], epoch=epoch, state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    model, hist = fit(fit_seqs, params.max_epochs, params, val_seqs=held, device=device, log=log, on_epoch=keep_best)
    epoch = choose_epochs(hist, params.anneal_epochs)
    assert epoch == best["epoch"], (epoch, best["epoch"])
    dev = next(model.parameters()).device
    m = SeqVAE(**model.arch)
    m.load_state_dict(best["state"])
    m = m.to(dev).eval()

    ev = evaluate(m, encode(held, params.max_len).to(dev), params.beta_max, active_unit_threshold=params.active_unit_threshold)
    gen = VAEGenerator.from_params(m, params)
    pdc = D.perturbed_decode_check(gen, held, list(sweep["sigmas"]), seed=int(sweep["sampling_seed"]), repeats=int(sweep["held_out_decodes_per_source"]))
    pm = D.prior_sample_metrics(gen, train, int(sweep["n_prior_samples"]), seed=int(sweep["sampling_seed"]))
    s0, s5 = pdc["sigma_0"], pdc["sigma_0.5"]
    row = {"beta_max": params.beta_max, "word_dropout": params.word_dropout, "epoch": epoch, "heldout_loss": ev["loss"], "heldout_rec": ev["rec"], "heldout_kl": ev["kl"],
           "heldout_token_acc": ev["token_acc"], "n_heldout": len(held), "decodes_per_source": int(sweep["held_out_decodes_per_source"]),
           "own_sigma_0": s0["identity_to_own_source"]["mean"], "other_sigma_0": s0["identity_to_other_source"]["mean"],
           "own_minus_other_sigma_0": s0["own_minus_other"]["mean"], "own_minus_other_sigma_0_se": s0["own_minus_other"]["se"],
           "own_sigma_0.5": s5["identity_to_own_source"]["mean"], "other_sigma_0.5": s5["identity_to_other_source"]["mean"],
           CRITERION_KEY: s5["own_minus_other"]["mean"], CRITERION_KEY + "_se": s5["own_minus_other"]["se"],
           "valid_fraction": pm["valid_fraction"], "nn_identity_median": pm["nn_identity_median"], "length_ks": pm["length_ks"], "composition_tv": pm["composition_tv"],
           "charge_ks": pm["charge_ks"], "n_samples": pm["n_samples"], "exact_train_copies_in_raw_valid": pm["raw_prior"]["n_exact_train_copies"],
           "seconds": time.time() - t0, "params": asdict(params)}
    return row, hist, m


def select_config(rows: list[dict], min_valid_fraction: float = 0.90, max_composition_tv: float = 0.05, max_length_ks: float = 0.10) -> tuple[dict | None, list[dict]]:
    """(chosen row or None, the qualifying rows). The rule is fixed in the sweep config before any run; see the module docstring."""
    qualifying = [r for r in rows if r["valid_fraction"] >= min_valid_fraction and r["composition_tv"] <= max_composition_tv and r["length_ks"] <= max_length_ks]
    if not qualifying:
        return None, []
    return max(qualifying, key=lambda r: (r[CRITERION_KEY], r["valid_fraction"])), qualifying
