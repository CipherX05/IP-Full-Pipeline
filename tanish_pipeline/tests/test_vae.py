"""V1: the sequence VAE (ampdesign/generators/vae.py) and its diagnostics, on tiny random models. Checks plumbing, the epoch selection, the filters and the
hand-computable statistics; says nothing about how good a VAE trained on the real TRAIN file is."""
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from ampdesign import AA
from ampdesign.generators import vae as V
from ampdesign.generators import vae_diagnostics as D
from ampdesign.generators.vae import (PAD, SeqVAE, VAEGenerator, VAEParams, beta_at, check_training_sequences, choose_epochs, decode, encode, evaluate, fit,
                                      load_vae, save_vae, select_and_train, split_holdout, token_accuracy_with_random_z, train_vae)

TINY = dict(hidden=16, emb=8, latent=4, max_len=12, batch_size=16, max_epochs=10, anneal_epochs=4)


def tiny_model(seed=0):
    torch.manual_seed(seed)
    return SeqVAE(hidden=16, latent=4, emb=8, max_len=12).eval()


def short_seqs(n=40, seed=0):
    rng = np.random.RandomState(seed)
    out = []
    while len(out) < n:
        s = "".join(rng.choice(list(AA), size=rng.randint(5, 13)))
        if s not in out:
            out.append(s)
    return out


class ScriptedGen(VAEGenerator):
    """A generator whose raw draws are scripted, so every counter can be checked exactly."""
    def __init__(self, prior=None, near=None, **kw):
        super().__init__(tiny_model(), min_len=5, max_len=12, **kw)
        self.prior, self.near, self.asked = prior or [], near or [], []

    def sample_prior_raw(self, n):
        self.asked.append(("prior", n))
        return list(self.prior)

    def sample_near_raw(self, winners, n):
        self.asked.append(("near", n))
        return list(self.near)


# ---------------------------------------------------------------- the pieces of the model
def test_encode_decode_roundtrip():
    x = encode(["ACDK", "GG"], 10)
    assert decode(x[0]) == "ACDK" and decode(x[1]) == "GG"


def test_params_defaults_are_the_specified_values_and_from_config_ignores_none_and_unknown_keys():
    p = VAEParams()
    assert (p.latent, p.holdout, p.min_len, p.max_len) == (32, 0.10, 5, 50)
    q = VAEParams.from_config({"latent": 16, "noise": None, "not_a_param": 3, "anneal_epochs": 7})
    assert q.latent == 16 and q.noise == p.noise and q.anneal_epochs == 7
    assert VAEParams.from_config(None) == p


def test_the_architecture_is_embedding_bigru_encoder_and_gru_decoder_with_latent_32():
    m = SeqVAE()
    assert isinstance(m.emb, torch.nn.Embedding) and m.enc.bidirectional and not m.dec.bidirectional and m.mu.out_features == 32 == m.logvar.out_features
    x = encode(short_seqs(5), 50)
    mu, logvar = m.encode(x)
    assert mu.shape == (5, 32) and logvar.shape == (5, 32) and m.decode_train(mu, x).shape == (5, 51, len(V.VOCAB))


def test_kl_annealing_is_linear_up_to_beta_max_and_then_flat():
    p = VAEParams(beta_max=0.8, anneal_epochs=4)
    assert [round(beta_at(e, p), 6) for e in range(7)] == [0.2, 0.4, 0.6, 0.8, 0.8, 0.8, 0.8]
    assert beta_at(0, VAEParams(beta_max=1.0, anneal_epochs=1)) == 1.0


# ---------------------------------------------------------------- evaluate() by hand
def test_evaluate_matches_a_direct_computation():
    m = tiny_model(1)
    data = encode(short_seqs(7, 3), 12)
    ev = evaluate(m, data, beta=0.5, batch_size=3)                          # a batch size that does not divide 7
    with torch.no_grad():
        mu, logvar = m.encode(data)
        logits = m.decode_train(mu, data)
        rec = F.cross_entropy(logits.reshape(-1, logits.size(-1)), data.reshape(-1), ignore_index=PAD, reduction="sum").item() / 7
        kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum()).item() / 7
        mask = data != PAD
        acc = ((logits.argmax(-1) == data) & mask).sum().item() / mask.sum().item()
        active = int((mu.var(dim=0, unbiased=False) > 0.01).sum())
    assert ev["rec"] == pytest.approx(rec, rel=1e-4) and ev["kl"] == pytest.approx(kl, rel=1e-4) and ev["loss"] == pytest.approx(rec + 0.5 * kl, rel=1e-4)
    assert ev["token_acc"] == pytest.approx(acc) and ev["active_units"] == active


def test_active_units_count_the_latent_dimensions_whose_mean_varies(monkeypatch):
    m = tiny_model()
    data = encode(short_seqs(6), 12)
    mu = torch.zeros(6, 4)
    mu[:, 1] = torch.arange(6.0)                       # varies
    mu[:, 3] = torch.tensor([0., 0., 0., 0., 0., 0.1])   # variance 0.0014 < 0.01 : not active
    monkeypatch.setattr(m, "encode", lambda x: (mu[:len(x)], torch.zeros(len(x), 4)))
    assert evaluate(m, data, 1.0, batch_size=6)["active_units"] == 1
    assert evaluate(m, data, 1.0, batch_size=6, active_unit_threshold=0.001)["active_units"] == 2


def test_token_accuracy_with_a_random_prior_z_is_deterministic_and_a_probability():
    m = tiny_model()
    data = encode(short_seqs(10), 12)
    a, b = token_accuracy_with_random_z(m, data, seed=3), token_accuracy_with_random_z(m, data, seed=3)
    assert a == b and 0.0 <= a <= 1.0


# ---------------------------------------------------------------- training, holdout, epoch choice
def test_training_reduces_the_loss_and_records_one_row_per_epoch():
    seqs = ["ACDEFGHIK", "KKLLKKLLK", "GGSGGSGGS"] * 20
    p = VAEParams(**{**TINY, "lr": 3e-3, "anneal_epochs": 5})
    model, hist = fit(seqs, 40, p, val_seqs=["ACDEFGHIK", "GGSGGSGGS"], device="cpu", log=lambda *_: None)
    assert [h["epoch"] for h in hist] == list(range(1, 41)) and not model.training
    assert hist[-1]["train_rec"] < 0.5 * hist[0]["train_rec"] and hist[-1]["train_token_acc"] > 0.8
    assert {"beta", "batch_rec", "batch_kl", "train_rec", "train_kl", "train_loss", "train_token_acc", "train_active_units", "val_loss", "val_token_acc"} <= set(hist[0])
    assert [round(h["beta"], 6) for h in hist[:6]] == [0.2, 0.4, 0.6, 0.8, 1.0, 1.0]
    _, hist2 = fit(seqs, 3, p, device="cpu", log=lambda *_: None)
    assert not any(k.startswith("val_") for k in hist2[0])                      # no held-out data -> no val columns


def test_training_is_reproducible_with_the_same_seed():
    seqs = short_seqs(32)
    p = VAEParams(**TINY)
    m1, h1 = fit(seqs, 3, p, device="cpu", log=lambda *_: None)
    m2, h2 = fit(seqs, 3, p, device="cpu", log=lambda *_: None)
    assert h1 == h2 and all(torch.equal(a, b) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))


def test_split_holdout_is_a_deterministic_disjoint_partition_with_10_percent_held_out():
    seqs = short_seqs(40)
    p = VAEParams(**TINY)
    fit_part, held = split_holdout(seqs, p)
    assert len(held) == 4 and len(fit_part) == 36 and not set(fit_part) & set(held) and set(fit_part) | set(held) == set(seqs)
    assert split_holdout(seqs, p) == (fit_part, held)
    assert split_holdout(seqs, VAEParams(**{**TINY, "seed": 7}))[1] != held
    assert len(split_holdout(short_seqs(1580, 1), VAEParams())[1]) == 158          # the real size: 10% of 1,580


def test_choose_epochs_uses_only_epochs_after_the_annealing_and_breaks_ties_to_the_earlier_one():
    hist = [{"epoch": e, "val_loss": v} for e, v in enumerate([5.0, 1.0, 4.0, 3.5, 3.0, 3.0, 3.2, 3.1], start=1)]      # epoch 2 is lowest but beta < beta_max
    assert choose_epochs(hist, anneal_epochs=4) == 5                       # epochs 5 and 6 tie at 3.0 -> the earlier
    assert choose_epochs(hist, anneal_epochs=1) == 2
    with pytest.raises(ValueError):
        choose_epochs(hist, anneal_epochs=9)
    with pytest.raises(ValueError):
        choose_epochs([{"epoch": 5, "train_loss": 1.0}], anneal_epochs=2)         # no held-out loss


def test_select_and_train_holds_out_only_to_choose_the_epochs_and_retrains_on_all(monkeypatch):
    seqs = short_seqs(60)
    p = VAEParams(**TINY)
    calls = []
    real_fit = V.fit

    def spy(train_seqs, epochs, params=p, val_seqs=None, device=None, log=print):
        calls.append({"n": len(train_seqs), "epochs": epochs, "train": set(train_seqs), "val": set(val_seqs or [])})
        return real_fit(train_seqs, epochs, params, val_seqs=val_seqs, device=device, log=log)

    monkeypatch.setattr(V, "fit", spy)
    model, info = select_and_train(seqs, p, device="cpu", log=lambda *_: None)
    assert len(calls) == 2
    first, second = calls
    assert first["n"] == 54 and len(first["val"]) == 6 and not first["train"] & first["val"] and first["epochs"] == p.max_epochs      # 90% / 10%, up to max_epochs
    assert second["train"] == set(seqs) and second["val"] == set()                                                                # ALL of TRAIN, no held-out part
    assert second["epochs"] == info["epochs_chosen"] and p.anneal_epochs <= info["epochs_chosen"] <= p.max_epochs
    assert len(info["history_select"]) == p.max_epochs and len(info["history_final"]) == info["epochs_chosen"]
    assert "val_loss" in info["history_select"][0] and "val_loss" not in info["history_final"][0]
    assert set(info["heldout_sequences"]) == first["val"] and info["n_all"] == 60 and info["n_heldout"] == 6 and not model.training


def test_the_older_train_vae_signature_still_trains_a_fixed_number_of_epochs():
    m = train_vae(short_seqs(32), epochs=3, batch_size=16, max_len=12, log=lambda *_: None, device="cpu")
    assert isinstance(m, SeqVAE) and m.max_len == 12


def test_check_training_sequences_counts_without_dropping():
    c = check_training_sequences(["ACDEF", "AC", "A" * 60, "ACXEF", "KKKKK"], VAEParams())
    assert c == {"n": 5, "min": 2, "max": 60, "median": 5.0, "n_noncanonical": 1, "n_outside_length": 2}


def test_checkpoint_roundtrip_and_the_older_state_dict_only_format(tmp_path):
    m = tiny_model(2)
    save_vae(m, str(tmp_path / "a.pt"), VAEParams(**TINY), extra={"epochs": 3})
    m2, info = load_vae(str(tmp_path / "a.pt"))
    assert m2.arch == m.arch and info["extra"]["epochs"] == 3 and info["params"]["latent"] == 4 and not m2.training
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), m2.state_dict().values()))
    old = SeqVAE()
    torch.save(old.state_dict(), str(tmp_path / "old.pt"))
    m3, info3 = load_vae(str(tmp_path / "old.pt"))
    assert m3.arch == old.arch and info3["params"] is None


# ---------------------------------------------------------------- sampling and filters
def test_generator_counts_every_draw_and_what_removed_it():
    prior = ["ACDEF", "ACDEF", "GGGGGG", "AC", "A" * 20, "ACDXF", "KKKKK", "LLLLLL"]
    g = ScriptedGen(prior=prior)
    out = g.generate(3, known={"GGGGGG"})
    assert out == ["ACDEF", "KKKKK", "LLLLLL"]
    st = g.last_stats
    assert (st["n_raw"], st["n_invalid_length"], st["n_noncanonical"], st["n_valid"], st["n_in_known"], st["n_duplicate"], st["n_kept"]) == (8, 2, 1, 5, 1, 1, 3)
    assert st["n_raw_prior"] == 8 and st["n_raw_near"] == 0 and st["rounds"] == 1 and st["target_reached"] is True


def test_generator_stops_when_nothing_valid_comes_out():
    g = ScriptedGen(prior=["A", "C" * 40])
    assert g.generate(5, max_rounds=4) == [] and g.last_stats["rounds"] == 4 and g.last_stats["target_reached"] is False and g.last_stats["n_invalid_length"] == 8


def test_generator_output_on_a_random_tiny_vae_obeys_the_filters():
    torch.manual_seed(0)
    g = VAEGenerator(tiny_model(), min_len=5, max_len=12)
    known = set(g.sample_prior(8))
    out = g.generate(30, known=known)
    assert 0 < len(out) <= 30 and len(set(out)) == len(out) and not set(out) & known
    assert all(5 <= len(s) <= 12 and set(s) <= set(AA) for s in out)
    st = g.last_stats
    assert st["n_raw"] == st["n_invalid_length"] + st["n_noncanonical"] + st["n_valid"] and st["n_kept"] == len(out)


def test_no_v2_edit_rules_apply_to_a_de_novo_sample():
    """Met, Cys and a first residue are all allowed: the VAE is not an editor."""
    g = ScriptedGen(prior=["MCCMC", "CMKLV"])
    assert g.generate(2) == ["MCCMC", "CMKLV"]


def test_winners_are_used_only_when_given_and_a_share_of_the_draws_is_perturbed_decodes():
    g = ScriptedGen(prior=["ACDEF"], near=["KKKKK"], near_fraction=0.5)
    out = g.generate(1, winners=["ACDEFGH", "KLMNPQR"])
    assert g.asked[0] == ("near", int(1 * 0.5 * 2) + 8) and g.asked[1] == ("prior", 1 * 2 + 8)
    assert out == ["KKKKK"] and g.last_stats["n_raw_near"] == 1 and g.last_stats["n_winners_used"] == 2
    h = ScriptedGen(prior=["ACDEF"], near=["KKKKK"])
    h.generate(1)
    assert [a[0] for a in h.asked] == ["prior"] and h.last_stats["n_raw_near"] == 0 and h.last_stats["near_fraction"] == 0.0
    k = ScriptedGen(prior=["ACDEF"], near=["KKKKK"])
    k.generate(1, winners=["ACDXF", "A" * 40, "KKKKK"])                          # non-canonical and too long for the model are not encodable
    assert k.last_stats["n_winners_used"] == 1


def test_perturbed_decodes_are_the_winners_latent_mean_plus_gaussian_noise_of_the_configured_sigma(monkeypatch):
    g = VAEGenerator(tiny_model(), noise=0.5, min_len=5, max_len=12)
    mus = torch.tensor([[0.0] * 4, [10.0] * 4, [20.0] * 4])
    monkeypatch.setattr(g.m, "encode", lambda x: (mus[:len(x)], torch.zeros(len(x), 4)))
    torch.manual_seed(0)
    z = g.latent_near(["ACDEF", "GHIKL", "MNPQR"], 3000)
    resid = z - torch.round(z / 10) * 10
    assert set(torch.round(z / 10).unique().tolist()) == {0.0, 1.0, 2.0}                 # all three winners are used
    assert abs(resid.mean().item()) < 0.03 and resid.std().item() == pytest.approx(0.5, abs=0.03)
    g0 = VAEGenerator(tiny_model(), noise=0.0)
    monkeypatch.setattr(g0.m, "encode", lambda x: (mus[:len(x)], torch.zeros(len(x), 4)))
    assert set(torch.round(g0.latent_near(["ACDEF", "GHIKL", "MNPQR"], 50)[:, 0]).tolist()) <= {0.0, 10.0, 20.0}
    z0 = g0.latent_near(["ACDEF", "GHIKL", "MNPQR"], 50)
    assert torch.all((z0 == 0) | (z0 == 10) | (z0 == 20))                                  # sigma 0: exactly the winners' means


def test_a_vae_trained_on_a_few_sequences_reproduces_them_from_their_own_latent_codes():
    seqs = ["ACDEFGHIK", "KKLLKKLLK", "GGSGGSGGS"] * 20
    p = VAEParams(**{**TINY, "lr": 3e-3, "anneal_epochs": 5, "max_epochs": 60, "beta_max": 0.1})
    model, _ = fit(seqs, 150, p, device="cpu", log=lambda *_: None)
    g = VAEGenerator(model, temperature=0.05, noise=0.0, min_len=5, max_len=12)
    torch.manual_seed(0)
    near = g.sample_near(["ACDEFGHIK"], 20)
    assert near and sum(s == "ACDEFGHIK" for s in near) >= 0.7 * len(near)           # perturbed decodes (sigma 0) around a winner decode that winner


# ---------------------------------------------------------------- diagnostics, hand-checked
def test_net_charge_matches_the_definition_used_for_the_seed_filter():
    from ampdesign.loop import net_charge
    for s in ("KKR", "DE", "KDEAA", "AAAA", "RRKDE"):
        assert D.net_charge(s) == net_charge(s)
    assert (D.net_charge("KKR"), D.net_charge("DE"), D.net_charge("KDEAA")) == (3, -2, -1)


def test_length_charge_and_composition_comparisons_against_hand_values():
    L = D.length_comparison(["AAAAA", "AAAAAAA"], ["AAAAAA"])
    assert L["samples"]["mean"] == 6 and L["train"]["median"] == 6 and L["ks_statistic"] == pytest.approx(0.5)
    Q = D.charge_comparison(["KKR", "DE"], ["KDEAA", "KKKKK", "AAAAA"])
    assert Q["samples"]["mean"] == 0.5 and Q["train"]["mean"] == pytest.approx((-1 + 5 + 0) / 3) and Q["fraction_charge_ge_1"] == {"samples": 0.5, "train": pytest.approx(1 / 3)}
    C = D.composition_difference(["AAAC"], ["AACC"], top=2)
    assert C["total_variation"] == pytest.approx(0.25) and C["max_abs_difference"] == pytest.approx(0.25)
    assert C["per_residue"]["A"]["difference"] == pytest.approx(0.25) and C["per_residue"]["C"]["difference"] == pytest.approx(-0.25) and C["largest"][0][0] == "A"
    assert sum(D.composition(["AACDE"]).values()) == pytest.approx(1.0)
    assert D.composition_difference(["ACDEFGHIK"], ["ACDEFGHIK"])["total_variation"] == 0


def test_nearest_train_identity_summary():
    s = D.nn_identity_summary(["AAAAA", "AAAAC"], ["AAAAA", "CCCCC"])
    assert s["max"] == 1.0 and s["min"] == pytest.approx(0.8) and s["fraction_equal_1"] == 0.5 and s["fraction_ge_0.9"] == 0.5 and s["fraction_ge_0.8"] == 1.0
    assert D.summarize([])["n"] == 0


def test_raw_prior_diagnostics_measure_validity_memorisation_and_uniqueness():
    g = ScriptedGen(prior=["ACDEF", "ACDEF", "GGGGG", "AC", "ACDEF", "A" * 30])
    r = D.raw_prior_diagnostics(g, {"GGGGG", "KKKKK"}, n=6)
    assert r["n_drawn"] == 6 and r["n_valid"] == 4 and r["valid_fraction"] == pytest.approx(4 / 6) and r["n_too_short"] == 1 and r["n_too_long"] == 1
    assert r["n_exact_train_copies"] == 1 and r["copy_fraction_of_valid"] == 0.25 and r["n_unique_valid"] == 2 and r["unique_fraction_of_valid"] == 0.5
    assert r["n_unique_valid_not_in_train"] == 1


def test_posterior_collapse_indicators():
    healthy = D.posterior_collapse_check(kl=15.0, active_units=20, acc_posterior=0.8, acc_prior_z=0.3, latent=32)
    assert healthy["collapse_indicators_triggered"] == [] and healthy["acc_gap"] == pytest.approx(0.5)
    collapsed = D.posterior_collapse_check(kl=0.2, active_units=0, acc_posterior=0.41, acc_prior_z=0.40, latent=32)
    assert set(collapsed["collapse_indicators_triggered"]) == {"kl_below_min", "no_active_unit", "z_not_used_by_decoder"}
    only_kl = D.posterior_collapse_check(kl=0.5, active_units=3, acc_posterior=0.9, acc_prior_z=0.3, latent=32)
    assert only_kl["collapse_indicators_triggered"] == ["kl_below_min"]
    assert D.posterior_collapse_check(kl=0.5, active_units=3, acc_posterior=0.9, acc_prior_z=0.3, latent=32, min_kl=0.4)["collapse_indicators_triggered"] == []


# ---------------------------------------------------------------- the old end-to-end check, kept
def test_vae_trains_and_generates(toy):
    seqs = toy.sequence.tolist()
    m = train_vae(seqs, epochs=25, batch_size=64, max_len=50, log=lambda *_: None)
    g = VAEGenerator(m)
    out = g.generate(40, known=set(seqs))
    assert 0 < len(out) <= 40 and len(set(out)) == len(out) and not set(out) & set(seqs)
    assert all(set(s) <= set("ACDEFGHIKLMNPQRSTVWY") and 5 <= len(s) <= 50 for s in out)
    near = g.sample_near(seqs[:5], 20); assert all(isinstance(s, str) for s in near)
    assert g.last_stats["n_kept"] == len(out) and g.last_stats["n_raw"] >= len(out)


# ---------------------------------------------------------------- context checks added after the first real run
def test_iid_baseline_has_train_lengths_and_composition_and_shuffling_keeps_each_sequences_composition():
    train = ["AAAAAAAAAA", "AAAAAAAAAK", "KKKKKKKKKK"] * 30
    base = D.iid_baseline(train, 400, seed=1)
    assert len(base) == 400 and {len(s) for s in base} == {10} and set("".join(base)) <= {"A", "K"}
    comp = D.composition(base)
    assert comp["A"] == pytest.approx(D.composition(train)["A"], abs=0.03)
    assert D.iid_baseline(train, 5, seed=1) == D.iid_baseline(train, 5, seed=1) and D.iid_baseline(train, 5, seed=2) != D.iid_baseline(train, 5, seed=1)
    shuffled = D.shuffle_within(["ACDEFGH", "KKLLMMN"], seed=0)
    assert [sorted(s) for s in shuffled] == [sorted("ACDEFGH"), sorted("KKLLMMN")] and shuffled != ["ACDEFGH", "KKLLMMN"]


def test_perturbed_decode_check_compares_each_decode_with_its_own_source_and_with_another_source(monkeypatch):
    sources = ["ACDEFGHIK", "KKLLKKLLK", "GGSGGSGGS", "WWYYWWYYW"]
    g = VAEGenerator(tiny_model(), min_len=5, max_len=12)
    monkeypatch.setattr(g.m, "sample_from_z", lambda z, t: list(sources))                      # a decoder that reproduces every source perfectly
    r = D.perturbed_decode_check(g, sources, [0.0, 0.5, None], seed=0)
    assert set(r) == {"sigma_0", "sigma_0.5", "prior"}
    for v in r.values():
        assert v["identity_to_own_source"]["mean"] == 1.0 and v["fraction_identical_to_source"] == 1.0 and v["fraction_own_higher_than_other"] == 1.0
        assert v["identity_to_other_source"]["mean"] < 0.5
        assert v["composition_cosine_to_own_source"]["mean"] == pytest.approx(1.0) and v["composition_cosine_to_other_source"]["mean"] < 0.9
    monkeypatch.setattr(g.m, "sample_from_z", lambda z, t: [""] * len(sources))                # nothing usable decoded
    e = D.perturbed_decode_check(g, sources, [0.5], seed=0)["sigma_0.5"]
    assert e["identity_to_own_source"]["mean"] == 0.0 and e["fraction_identical_to_source"] == 0.0 and e["fraction_own_higher_than_other"] == 0.0


def test_composition_cosine_by_hand():
    assert D.composition_cosine("AACC", "AACC") == pytest.approx(1.0) and D.composition_cosine("AACC", "AAAACCCC") == pytest.approx(1.0)
    assert D.composition_cosine("AAAA", "CCCC") == 0.0 and D.composition_cosine("", "AAAA") == 0.0
    assert D.composition_cosine("AAC", "AC") == pytest.approx((2 * 1 + 1 * 1) / (math.sqrt(5) * math.sqrt(2)))
