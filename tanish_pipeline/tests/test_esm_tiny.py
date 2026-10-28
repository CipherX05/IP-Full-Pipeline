"""Exercise the ESM2 code paths with a tiny randomly initialised model (no download). Checks shapes, indexing and plumbing,
NOT biological quality: random weights say nothing about real ESM2 behaviour."""
import numpy as np, pytest
torch = pytest.importorskip("torch"); tr = pytest.importorskip("transformers")
from ampdesign import AA

# the tiny_dir fixture (random tiny ESM2 on disk) lives in conftest.py


def test_logprobs_match_single_masking(tiny_dir):
    from ampdesign.generators.esm_lm import ESM2Scorer
    sc = ESM2Scorer(tiny_dir, device="cpu"); seq = "ACDKLM"
    lp = sc.logprobs(seq); assert lp.shape == (6, 20)
    tok, model = sc.tok, sc.model
    for i in (0, 3, 5):
        ids = tok(seq, return_tensors="pt")["input_ids"]; ids[0, i + 1] = tok.mask_token_id
        with torch.no_grad(): full = torch.log_softmax(model(input_ids=ids).logits[0, i + 1], -1)
        assert np.allclose(full[sc.aa_ids].numpy(), lp[i], atol=1e-5)


def test_generator_with_tiny_model(tiny_dir):
    from ampdesign.generators.esm_lm import ESM2Scorer, SeedGuidedGenerator, SiteRules, rule_violations
    seed = "ACDKLMNPQR"
    g = SeedGuidedGenerator(ESM2Scorer(tiny_dir, device="cpu"))
    out = g.generate([seed], known={seed})
    assert len(out) == 9 and (out["n_mut"] == 1).all() and all(len(s) == 10 and set(s) <= set(AA) for s in out["sequence"])
    assert rule_violations(out, SiteRules(), known={seed}) == []                      # no position 0, no Met, no Cys, no duplicates
    big = g.generate([seed], known={seed}, n_target=1000)                             # singles, then every double of the seed
    assert len(big) == 9 + 27 and big["sequence"].is_unique and rule_violations(big, SiteRules(), known={seed}) == []


def test_esm2_is_frozen_and_generation_does_not_change_it(tiny_dir):
    import hashlib
    from ampdesign.generators.esm_lm import ESM2Scorer, SeedGuidedGenerator
    sc = ESM2Scorer(tiny_dir, device="cpu")
    assert not sc.model.training and all(not p.requires_grad for p in sc.model.parameters())
    digest = lambda: hashlib.sha1(b"".join(p.detach().numpy().tobytes() for p in sc.model.parameters())).hexdigest()
    before = digest()
    SeedGuidedGenerator(sc).generate(["ACDKLMNPQR", "GIGKFLHSAKK"], known=(), n_target=100)
    assert digest() == before and all(p.grad is None for p in sc.model.parameters())


def test_embedding_featurizer_tiny(tiny_dir):
    from ampdesign.regressor import EmbeddingFeaturizer
    f = EmbeddingFeaturizer(tiny_dir, device="cpu"); X = f(["ACDK", "ACDKLMNPQR"])
    assert X.shape == (2, 32) and np.isfinite(X).all()


def test_random_baseline_with_the_tiny_model_matches_v2_and_leaves_the_model_unchanged(tiny_dir):
    import hashlib
    from ampdesign.generators.esm_lm import ESM2Scorer, RandomEditGenerator, SeedGuidedGenerator, SiteRules, plan_from_candidates, rule_violations
    sc = ESM2Scorer(tiny_dir, device="cpu"); seeds = ["ACDKLMNPQR", "GIGKFLHSAKKC"]
    digest = lambda: hashlib.sha1(b"".join(p.detach().numpy().tobytes() for p in sc.model.parameters())).hexdigest()
    before = digest()
    v2 = SeedGuidedGenerator(sc).generate(seeds, known=seeds, n_target=30)
    rnd = RandomEditGenerator(sc, v2, random_state=0).generate(seeds, known=seeds)
    assert len(rnd) == len(v2) == 30 and plan_from_candidates(rnd) == plan_from_candidates(v2)
    assert rule_violations(rnd, SiteRules(), known=seeds) == [] and rnd["esm_logodds"].notna().all()
    assert digest() == before and all(p.grad is None for p in sc.model.parameters())
