"""V1 latent sweep: word dropout, the per-epoch snapshot, repeated decodes, one configuration end to end on tiny data, and the selection rule that was fixed
before the real sweep was run. Tiny random models: plumbing and rules only."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ampdesign import AA
from ampdesign.generators import vae as V
from ampdesign.generators import vae_diagnostics as D
from ampdesign.generators import vae_sweep as SW
from ampdesign.generators.vae import (PAD, UNK, SeqVAE, VAEGenerator, VAEParams, choose_epochs, decode, encode, evaluate, fit, load_vae, save_vae)

TINY = dict(hidden=16, emb=8, latent=4, max_len=12, batch_size=16, max_epochs=10, anneal_epochs=4)
SWEEP = {"held_out_decodes_per_source": 2, "sigmas": [0.0, 0.5], "n_prior_samples": 30, "sampling_seed": 0}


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


def inputs_seen_by_the_decoder(model, z, x, p):
    seen = []
    h = model.emb.register_forward_hook(lambda m, i, o: seen.append(i[0].clone()))
    model.decode_train(z, x, p)
    h.remove()
    return seen[-1]


# ---------------------------------------------------------------- word dropout
def test_word_dropout_replaces_decoder_inputs_by_unk_but_never_the_start_token_or_padding():
    torch.manual_seed(0)
    m = SeqVAE(hidden=16, latent=4, emb=8, max_len=12, use_unk=True)
    x = encode(short_seqs(200, 5), 12)
    z = torch.zeros(len(x), 4)
    orig = torch.cat([torch.full((len(x), 1), V.BOS), x[:, :-1]], dim=1)
    eligible = (orig != PAD) & (orig != V.BOS)
    all_dropped = inputs_seen_by_the_decoder(m, z, x, 1.0)
    assert torch.equal(all_dropped[eligible], torch.full((int(eligible.sum()),), UNK)) and torch.equal(all_dropped[~eligible], orig[~eligible])
    some = inputs_seen_by_the_decoder(m, z, x, 0.3)
    frac = ((some == UNK) & eligible).sum().item() / eligible.sum().item()
    assert frac == pytest.approx(0.3, abs=0.03) and torch.equal(some[~eligible], orig[~eligible]) and not (some[eligible] == UNK).all()
    state = torch.get_rng_state()
    none = inputs_seen_by_the_decoder(m, z, x, 0.0)
    assert torch.equal(none, orig) and torch.equal(torch.get_rng_state(), state)                # p = 0 changes nothing and draws no random numbers


def test_word_dropout_needs_the_unknown_token_and_the_evaluation_never_uses_it():
    with pytest.raises(ValueError):
        tiny_model().decode_train(torch.zeros(2, 4), encode(short_seqs(2), 12), 0.5)
    m = SeqVAE(hidden=16, latent=4, emb=8, max_len=12, use_unk=True).eval()
    d = encode(short_seqs(6), 12)
    assert evaluate(m, d, 1.0) == evaluate(m, d, 1.0)                                           # deterministic: no dropout in the evaluation


def test_the_unknown_token_exists_only_when_word_dropout_is_on_and_the_old_vocabulary_is_unchanged():
    seqs = short_seqs(32)
    off, _ = fit(seqs, 1, VAEParams(**TINY), device="cpu", log=lambda *_: None)
    on, _ = fit(seqs, 1, VAEParams(**TINY, word_dropout=0.3), device="cpu", log=lambda *_: None)
    assert off.emb.num_embeddings == off.out.out_features == len(V.VOCAB) == 23 and off.arch["use_unk"] is False
    assert on.emb.num_embeddings == on.out.out_features == 24 and on.arch["use_unk"] is True
    assert VAEParams.from_config({"word_dropout": 0.3}).word_dropout == 0.3 and VAEParams().word_dropout == 0.0


def test_the_unknown_token_is_skipped_by_decode_and_never_sampled_and_checkpoints_round_trip(tmp_path):
    assert decode([3, UNK, 4, V.EOS]) == "AC"
    torch.manual_seed(0)
    m = SeqVAE(hidden=16, latent=4, emb=8, max_len=12, use_unk=True).eval()
    with torch.no_grad():
        m.out.bias[UNK] = 1e3                                                                   # would win every step if it were not masked
    out = m.sample_from_z(torch.randn(40, 4))
    assert sum(len(s) > 0 for s in out) >= 30
    save_vae(m, str(tmp_path / "u.pt"), VAEParams(**TINY, word_dropout=0.3))
    m2, _ = load_vae(str(tmp_path / "u.pt"))
    assert m2.use_unk is True and m2.emb.num_embeddings == 24 and all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), m2.state_dict().values()))
    old_arch = {k: v for k, v in tiny_model().arch.items() if k != "use_unk"}                  # a checkpoint written before word dropout existed
    torch.save({"state_dict": tiny_model().state_dict(), "arch": old_arch, "params": None, "extra": {}}, str(tmp_path / "old.pt"))
    assert load_vae(str(tmp_path / "old.pt"))[0].use_unk is False


def test_fit_calls_on_epoch_after_every_epoch_with_the_epoch_number_and_its_row():
    seen = []
    _, hist = fit(short_seqs(32), 4, VAEParams(**TINY), val_seqs=short_seqs(8, 1), device="cpu", log=lambda *_: None,
                  on_epoch=lambda ep, model, row: seen.append((ep, row["val_loss"], isinstance(model, SeqVAE))))
    assert [s[0] for s in seen] == [1, 2, 3, 4] and [s[1] for s in seen] == [h["val_loss"] for h in hist] and all(s[2] for s in seen)


# ---------------------------------------------------------------- repeated decodes and the own - other difference
def test_perturbed_decode_check_with_repeats_counts_decodes_and_reports_the_difference_and_its_se(monkeypatch):
    sources = ["AAAAAAAAA", "CCCCCCCCC", "DDDDDDDDD", "EEEEEEEEE"]                              # different sources have identity 0 with each other
    g = VAEGenerator(tiny_model(), min_len=5, max_len=12)
    monkeypatch.setattr(g.m, "sample_from_z", lambda z, t: [sources[i // 3] for i in range(len(z))])      # a perfect decoder, 3 decodes per source
    r = D.perturbed_decode_check(g, sources, [0.0, 0.5], seed=0, repeats=3)["sigma_0.5"]
    assert r["n"] == 4 and r["decodes"] == 12 and r["identity_to_own_source"]["mean"] == 1.0 and r["identity_to_other_source"]["mean"] == 0.0
    assert r["own_minus_other"]["mean"] == 1.0 and r["own_minus_other"]["se"] == 0.0 and r["fraction_identical_to_source"] == 1.0
    monkeypatch.setattr(g.m, "sample_from_z", lambda z, t: [""] * len(z))
    assert D.perturbed_decode_check(g, sources, [0.5], seed=0, repeats=3)["sigma_0.5"]["own_minus_other"]["mean"] == 0.0
    # perfect for two sources, empty for the other two: per-source differences 1, 1, 0, 0 -> mean 0.5, se = sd / sqrt(4)
    monkeypatch.setattr(g.m, "sample_from_z", lambda z, t: [sources[i // 3] if i // 3 < 2 else "" for i in range(len(z))])
    h = D.perturbed_decode_check(g, sources, [0.5], seed=0, repeats=3)["sigma_0.5"]["own_minus_other"]
    assert h["mean"] == pytest.approx(0.5) and h["se"] == pytest.approx(np.std([1, 1, 0, 0], ddof=1) / 2)


def test_repeats_equal_to_one_gives_the_same_draws_as_the_first_version_of_the_check(monkeypatch):
    sources = short_seqs(12, 2)
    g = VAEGenerator(tiny_model(), min_len=5, max_len=12)
    a = D.perturbed_decode_check(g, sources, [0.5], seed=3)
    b = D.perturbed_decode_check(g, sources, [0.5], seed=3, repeats=1)
    assert a == b and a["sigma_0.5"]["decodes"] == 12


# ---------------------------------------------------------------- one sweep configuration, on tiny data
def test_run_config_chooses_the_epoch_like_the_normal_search_and_evaluates_the_model_at_that_epoch():
    seqs = short_seqs(60, 3)
    p = VAEParams(**{**TINY, "max_epochs": 8, "anneal_epochs": 3, "beta_max": 0.5, "word_dropout": 0.3})
    row, hist, best = SW.run_config(seqs, p, SWEEP, device="cpu", log=lambda *_: None)
    assert len(hist) == 8 and 3 <= row["epoch"] <= 8 and row["epoch"] == choose_epochs(hist, 3)
    assert row["heldout_loss"] == pytest.approx(hist[row["epoch"] - 1]["val_loss"], rel=1e-4)       # the evaluated model IS the model at the chosen epoch
    assert row["n_heldout"] == 6 and row["beta_max"] == 0.5 and row["word_dropout"] == 0.3 and best.use_unk and not best.training
    for k in ("own_sigma_0", "other_sigma_0", "own_sigma_0.5", "other_sigma_0.5", SW.CRITERION_KEY, SW.CRITERION_KEY + "_se", "heldout_token_acc", "valid_fraction",
              "nn_identity_median", "length_ks", "composition_tv", "charge_ks"):
        assert k in row and row[k] == row[k], k
    assert row[SW.CRITERION_KEY] == pytest.approx(row["own_sigma_0.5"] - row["other_sigma_0.5"], abs=1e-9)
    row2, _, _ = SW.run_config(seqs, p, SWEEP, device="cpu", log=lambda *_: None)
    assert {k: v for k, v in row.items() if k != "seconds"} == {k: v for k, v in row2.items() if k != "seconds"}          # reproducible


def test_the_snapshot_is_the_model_of_the_chosen_epoch_and_an_epoch_before_the_annealing_ends_is_never_chosen(monkeypatch):
    """A fake fit whose weights change every epoch (out.bias == the epoch number) and whose epoch 1 has the lowest held-out loss of all: the lowest after the
    annealing (anneal_epochs = 3) is epoch 5, and the evaluated model must be the one from epoch 5, not the first and not the last."""
    losses = [0.1, 9.0, 8.0, 7.0, 3.0, 6.0, 5.0, 4.0]

    def fake_fit(train_seqs, epochs, params, val_seqs=None, device=None, log=print, on_epoch=None):
        torch.manual_seed(0)
        model = SeqVAE(params.hidden, params.latent, params.emb, params.max_len, use_unk=params.word_dropout > 0)
        hist = []
        for ep in range(1, epochs + 1):
            with torch.no_grad():
                model.out.bias.fill_(float(ep))
            row = {"epoch": ep, "val_loss": losses[ep - 1]}
            hist.append(row)
            on_epoch(ep, model, row)
        return model.eval(), hist

    monkeypatch.setattr(SW, "fit", fake_fit)
    p = VAEParams(**{**TINY, "max_epochs": 8, "anneal_epochs": 3, "word_dropout": 0.3})
    row, hist, best = SW.run_config(short_seqs(60, 3), p, SWEEP, device="cpu", log=lambda *_: None)
    assert row["epoch"] == 5 and choose_epochs(hist, 3) == 5
    assert torch.all(best.out.bias == 5.0)


def test_training_applies_the_configured_word_dropout_and_the_evaluation_never_does(monkeypatch):
    seen = []
    real = SeqVAE.decode_train

    def spy(self, z, x, word_dropout=0.0):
        seen.append(word_dropout)
        return real(self, z, x, word_dropout)

    monkeypatch.setattr(SeqVAE, "decode_train", spy)
    fit(short_seqs(32), 2, VAEParams(**TINY, word_dropout=0.3), val_seqs=short_seqs(8, 1), device="cpu", log=lambda *_: None)
    assert set(seen) == {0.3, 0.0} and seen.count(0.3) > 0 and seen.count(0.0) > 0                # training batches use 0.3, the train / held-out evaluation uses 0.0
    seen.clear()
    fit(short_seqs(32), 2, VAEParams(**TINY), device="cpu", log=lambda *_: None)
    assert set(seen) == {0.0}


def test_prior_sample_metrics_on_a_tiny_vae_have_the_expected_ranges():
    train = short_seqs(40, 4)
    g = VAEGenerator(tiny_model(), min_len=5, max_len=12)
    m = D.prior_sample_metrics(g, train, n=30, seed=1, return_samples=True)
    assert 0.0 <= m["valid_fraction"] <= 1.0 and len(m["samples"]) == m["n_samples"] <= 30 and not set(m["samples"]) & set(train)
    assert 0.0 <= m["length_ks"] <= 1.0 and 0.0 <= m["composition_tv"] <= 1.0 and 0.0 <= m["charge_ks"] <= 1.0 and 0.0 <= m["nn_identity_median"] <= 1.0
    assert D.prior_sample_metrics(g, train, n=30, seed=1)["valid_fraction"] == m["valid_fraction"]                       # seeded


# ---------------------------------------------------------------- the selection rule, fixed before the sweep
def _row(valid, tv, ks, crit, name=""):
    return {"valid_fraction": valid, "composition_tv": tv, "length_ks": ks, SW.CRITERION_KEY: crit, "name": name}


def test_selection_rule_thresholds_are_inclusive_and_the_criterion_is_taken_only_among_qualifiers():
    rows = [_row(0.90, 0.05, 0.10, 0.010, "exactly on every limit"), _row(0.95, 0.04, 0.05, 0.020, "better"), _row(0.899, 0.03, 0.05, 0.900, "best criterion but 89.9% valid"),
            _row(0.99, 0.0501, 0.05, 0.800, "tv just above"), _row(0.99, 0.03, 0.1001, 0.700, "ks just above")]
    chosen, qual = SW.select_config(rows)
    assert chosen["name"] == "better" and [r["name"] for r in qual] == ["exactly on every limit", "better"]
    assert SW.select_config(rows[:1])[0]["name"] == "exactly on every limit"                    # the limits themselves qualify (>= 90%, <= 0.05, <= 0.10)
    assert SW.select_config(rows[2:]) == (None, [])                                              # nothing qualifies -> None, the caller changes nothing
    tie = [_row(0.92, 0.04, 0.05, 0.02, "less valid"), _row(0.97, 0.04, 0.05, 0.02, "more valid")]
    assert SW.select_config(tie)[0]["name"] == "more valid"
    assert SW.select_config(rows, min_valid_fraction=0.80)[0]["name"] == "best criterion but 89.9% valid"
    assert SW.config_name(0.1, 0.0) == "b0.1_wd0" and SW.config_name(1.0, 0.3) == "b1_wd0.3"
