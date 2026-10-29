"""Diagnostics for the V1 VAE: how its samples compare with the TRAIN peptides, and whether the latent is used (posterior collapse).
Pure functions on lists of sequences / one history row, so each can be checked by hand. Used by scripts/vae_diagnostics.py.

Definitions (ours, stated in the report):
  memorisation   fraction of the VALID raw prior draws (length 5-50, canonical) that are exact copies of a TRAIN peptide
  uniqueness     fraction of the valid raw prior draws that are distinct sequences
  nearest-TRAIN identity   ampdesign.similarity.identity (global alignment, match 1 / mismatch 0 / gap -1, divided by the longer length), best over TRAIN
  net charge     K + R - D - E (the same simple definition as the seed filter in loop.py; His and the termini are ignored)
  composition    amino-acid frequencies pooled over all residues; difference = total variation distance 0.5 * sum |p_samples - p_train|
Posterior-collapse indicators (thresholds are placeholders): KL per sequence below `min_kl` nats, no active latent dimension, or teacher-forced token
accuracy with the posterior mean no better than with a random prior z by more than `min_acc_gap`.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp

from .. import AA
from ..similarity import identity, nearest


def net_charge(seq: str) -> int:
    return seq.count("K") + seq.count("R") - seq.count("D") - seq.count("E")


def summarize(x) -> dict:
    x = np.asarray(list(x), dtype=float)
    if not len(x):
        return {"n": 0, "min": None, "q25": None, "median": None, "mean": None, "sd": None, "q75": None, "max": None}
    return {"n": int(len(x)), "min": float(x.min()), "q25": float(np.quantile(x, .25)), "median": float(np.median(x)), "mean": float(x.mean()),
            "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0, "q75": float(np.quantile(x, .75)), "max": float(x.max())}


def length_comparison(samples, train) -> dict:
    a, b = [len(s) for s in samples], [len(s) for s in train]
    return {"samples": summarize(a), "train": summarize(b), "ks_statistic": float(ks_2samp(a, b).statistic) if a and b else None}


def charge_comparison(samples, train) -> dict:
    a, b = [net_charge(s) for s in samples], [net_charge(s) for s in train]
    return {"samples": summarize(a), "train": summarize(b), "fraction_charge_ge_1": {"samples": float(np.mean([c >= 1 for c in a])) if a else None,
            "train": float(np.mean([c >= 1 for c in b])) if b else None}, "ks_statistic": float(ks_2samp(a, b).statistic) if a and b else None}


def composition(seqs) -> dict:
    total = sum(len(s) for s in seqs)
    counts = {a: sum(s.count(a) for s in seqs) for a in AA}
    return {a: counts[a] / total for a in AA} if total else {a: 0.0 for a in AA}


def composition_difference(samples, train, top: int = 5) -> dict:
    p, q = composition(samples), composition(train)
    diff = {a: p[a] - q[a] for a in AA}
    largest = sorted(AA, key=lambda a: -abs(diff[a]))[:top]
    return {"total_variation": 0.5 * sum(abs(v) for v in diff.values()), "max_abs_difference": max(abs(v) for v in diff.values()),
            "per_residue": {a: {"samples": p[a], "train": q[a], "difference": diff[a]} for a in AA}, "largest": [(a, diff[a]) for a in largest]}


def nn_identity_summary(seqs, reference) -> dict:
    ids = [nearest(s, reference)[0] for s in seqs]
    d = summarize(ids)
    d.update({"fraction_ge_0.9": float(np.mean([i >= 0.9 for i in ids])) if ids else None, "fraction_ge_0.8": float(np.mean([i >= 0.8 for i in ids])) if ids else None,
              "fraction_equal_1": float(np.mean([i >= 1.0 for i in ids])) if ids else None})
    return d


def raw_prior_diagnostics(generator, train_set, n: int = 1000) -> dict:
    """Draw n raw decodes from the prior (no deduplication, no TRAIN filter) and measure validity, memorisation and uniqueness."""
    train_set = set(train_set)
    raw = generator.sample_prior_raw(n)
    valid = [s for s in raw if generator.is_valid(s)]
    copies = [s for s in valid if s in train_set]
    uniq = set(valid)
    return {"n_drawn": len(raw), "n_valid": len(valid), "valid_fraction": len(valid) / len(raw) if raw else None,
            "n_exact_train_copies": len(copies), "copy_fraction_of_valid": len(copies) / len(valid) if valid else None,
            "n_unique_valid": len(uniq), "unique_fraction_of_valid": len(uniq) / len(valid) if valid else None,
            "n_unique_valid_not_in_train": len(uniq - train_set), "n_too_short": sum(1 for s in raw if len(s) < generator.min_len),
            "n_too_long": sum(1 for s in raw if len(s) > generator.max_len)}


def posterior_collapse_check(kl: float, active_units: int, acc_posterior: float, acc_prior_z: float, latent: int,
                             min_kl: float = 1.0, min_acc_gap: float = 0.02) -> dict:
    """Collapse indicators for the final model, from its KL per sequence (nats), active latent dimensions, and token accuracy with the posterior mean vs with
    a random prior z. Any indicator True means the latent is (nearly) ignored."""
    flags = {"kl_below_min": kl < min_kl, "no_active_unit": active_units == 0, "z_not_used_by_decoder": (acc_posterior - acc_prior_z) < min_acc_gap}
    return {"kl_per_sequence": kl, "active_units": active_units, "latent": latent, "token_acc_posterior_mean": acc_posterior, "token_acc_random_prior_z": acc_prior_z,
            "acc_gap": acc_posterior - acc_prior_z, "thresholds": {"min_kl": min_kl, "min_acc_gap": min_acc_gap}, "flags": flags,
            "collapse_indicators_triggered": [k for k, v in flags.items() if v]}


# ---------------------------------------------------------------------------------------------------------------- context checks (added after the first real run)
def iid_baseline(train, n: int, seed: int = 0) -> list[str]:
    """n random peptides with lengths drawn from the TRAIN lengths and residues drawn independently from the pooled TRAIN composition. A reference for how low
    the nearest-TRAIN identity is for sequences that have only TRAIN's length and composition and nothing else of TRAIN's order."""
    rng = np.random.RandomState(seed)
    comp = composition(train)
    p = np.array([comp[a] for a in AA])
    lens = rng.choice([len(s) for s in train], size=n)
    return ["".join(rng.choice(list(AA), size=int(L), p=p / p.sum())) for L in lens]


def shuffle_within(seqs, seed: int = 0) -> list[str]:
    """Each sequence with its residues shuffled: keeps length and composition of every sample, destroys the order."""
    rng = np.random.RandomState(seed)
    return ["".join(rng.permutation(list(s))) for s in seqs]


def composition_cosine(a: str, b: str) -> float:
    """Cosine similarity of the two sequences' amino-acid count vectors (1.0 = same proportions; 0.0 for an empty sequence)."""
    u, v = np.array([a.count(x) for x in AA], float), np.array([b.count(x) for x in AA], float)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    return float(u @ v / (nu * nv)) if nu and nv else 0.0


def perturbed_decode_check(generator, sources, sigmas, seed: int = 0, repeats: int = 1) -> dict:
    """Sanity check of the perturbed-decode mode (loop 2+) with stand-in winners: each source peptide is encoded to its posterior mean mu, z = mu + sigma * N(0, I)
    is decoded (`repeats` decodes per source and sigma), and every decoded sequence is compared with ITS source and with a different, randomly chosen source
    (control). sigma=None decodes z from the prior (no information about the source). identity = ampdesign.similarity.identity.
    own_minus_other: the mean over sources of (mean identity to the own source - mean identity to the control source), with its standard error over sources.
    With repeats=1 the draws are the same as in the first version of this function."""
    import torch
    from .vae import encode
    rng = np.random.RandomState(seed)
    n = len(sources)
    src = [j // repeats for j in range(n * repeats)]                           # source index of every decode
    other = [(i + 1 + rng.randint(n - 1)) % n for i in src]                    # a different source for every decode
    x = encode(list(sources), generator.m.max_len).to(generator.dev)
    with torch.no_grad():
        mu, _ = generator.m.encode(x)
    mu = mu.repeat_interleave(repeats, dim=0)
    own_src = [sources[i] for i in src]
    out = {}
    for sg in sigmas:
        torch.manual_seed(seed)
        z = torch.randn_like(mu) if sg is None else mu + sg * torch.randn_like(mu)
        dec = generator.m.sample_from_z(z, generator.temp)
        own = [identity(d, s) if d else 0.0 for d, s in zip(dec, own_src)]
        ctrl = [identity(d, sources[j]) if d else 0.0 for d, j in zip(dec, other)]
        cos_own = [composition_cosine(d, s) for d, s in zip(dec, own_src)]
        cos_ctrl = [composition_cosine(d, sources[j]) for d, j in zip(dec, other)]
        per_source = np.array(own).reshape(n, repeats).mean(1) - np.array(ctrl).reshape(n, repeats).mean(1)
        out["prior" if sg is None else f"sigma_{sg:g}"] = {
            "n": n, "decodes": len(dec), "own_minus_other": {"mean": float(per_source.mean()), "se": float(per_source.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")},
            "identity_to_own_source": summarize(own), "identity_to_other_source": summarize(ctrl),
            "composition_cosine_to_own_source": summarize(cos_own), "composition_cosine_to_other_source": summarize(cos_ctrl),
            "fraction_identical_to_source": float(np.mean([d == s for d, s in zip(dec, own_src)])), "fraction_own_ge_0.5": float(np.mean([i >= 0.5 for i in own])),
            "fraction_own_higher_than_other": float(np.mean([a > b for a, b in zip(own, ctrl)]))}
    return out


def prior_sample_metrics(generator, train, n: int = 1000, seed: int = 42, return_samples: bool = False) -> dict:
    """The prior-sample numbers of the existing diagnostics (scripts/vae_diagnostics.py), in one call: n raw prior draws for the valid fraction, memorisation and
    uniqueness, then generator.generate(n, known=TRAIN) (valid, unique, not in TRAIN) compared with ALL of `train`: nearest-TRAIN identity, length KS,
    composition total variation, net-charge KS. Seeds: `seed` for the raw draws, `seed + 1` for the generated set (as in the script)."""
    import torch
    train = list(train)
    train_set = set(train)
    torch.manual_seed(seed)
    raw = raw_prior_diagnostics(generator, train_set, n)
    torch.manual_seed(seed + 1)
    samples = generator.generate(n, known=train_set)
    ni = nn_identity_summary(samples, train)
    out = {"valid_fraction": raw["valid_fraction"], "raw_prior": raw, "n_samples": len(samples), "nn_identity": ni,
           "nn_identity_median": ni["median"], "length_ks": length_comparison(samples, train)["ks_statistic"],
           "composition_tv": composition_difference(samples, train)["total_variation"], "charge_ks": charge_comparison(samples, train)["ks_statistic"]}
    if return_samples:
        out["samples"] = samples
    return out
