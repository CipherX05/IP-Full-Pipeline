"""The random-edit baseline for V2 (ampdesign/generators/esm_lm.py: RandomEditGenerator) with a FAKE ESM2. It must have the same seeds, the same budget
and the same per-seed mix of single and double mutants as a V2 table, obey the same rules, and differ only in how sites and residues are chosen."""
import numpy as np
import pandas as pd
import pytest

from ampdesign import AA
from ampdesign.generators.esm_lm import (LINEAGE_COLUMNS, RandomEditGenerator, SeedGuidedGenerator, SiteRules, log_odds, plan_from_candidates, rule_violations)
from test_generators_logic import SEEDS, FakeScorer, fake_logprobs


def v2_table(n_target=120):
    return SeedGuidedGenerator(FakeScorer()).generate(SEEDS, known=SEEDS, n_target=n_target)


def test_plan_from_candidates_counts_singles_and_doubles_per_seed_in_order():
    t = pd.DataFrame({"seed": ["B", "A", "B", "A", "A"], "n_mut": [1, 1, 2, 2, 1]})
    assert plan_from_candidates(t) == {"B": (1, 1), "A": (2, 1)} and list(plan_from_candidates(t)) == ["B", "A"]
    with pytest.raises(ValueError):
        plan_from_candidates(pd.DataFrame({"seed": ["A"], "n_mut": [3]}))


def test_the_same_seeds_budget_and_per_seed_mix_as_v2():
    v2 = v2_table()
    assert (v2["n_mut"] == 2).any() and (v2["n_mut"] == 1).any()
    g = RandomEditGenerator(FakeScorer(), v2, random_state=1)
    df = g.generate(SEEDS, known=SEEDS)
    assert list(df.columns) == LINEAGE_COLUMNS and len(df) == len(v2)
    assert plan_from_candidates(df) == plan_from_candidates(v2)                          # per seed: the same number of singles and of doubles
    assert df["n_mut"].value_counts().to_dict() == v2["n_mut"].value_counts().to_dict()
    assert set(df["seed"]) == set(v2["seed"]) and g.last_stats["target_reached"] is True
    assert g.last_stats["singles_kept"] == (v2["n_mut"] == 1).sum() and g.last_stats["doubles_added"] == (v2["n_mut"] == 2).sum()
    assert (df.iloc[:int((df["n_mut"] == 1).sum())]["n_mut"] == 1).all()                  # singles first, then doubles, as V2
    assert df["sequence"].tolist() != v2["sequence"].tolist()                             # and the edits themselves are different


def test_obeys_every_rule_and_has_no_duplicates_known_or_seed_sequences():
    v2 = v2_table()
    known = set(SEEDS) | set(v2["sequence"].head(15))                                    # pretend some V2 sequences are TRAIN peptides
    df = RandomEditGenerator(FakeScorer(), v2, random_state=3).generate(SEEDS, known=known)
    assert len(df) == len(v2)
    assert rule_violations(df, SiteRules(), known=known) == []
    assert df["sequence"].is_unique and not set(df["sequence"]) & known
    for r in df.itertuples():                                                            # the rules again, written out
        pos = [int(p) for p in r.positions.split(";")]
        assert len(r.sequence) == len(r.seed) and set(r.sequence) <= set(AA)
        assert 0 not in pos and not set(r.mut.split(";")) & {"M", "C"} and "C" not in r.wt.split(";") and r.sequence.count("C") == r.seed.count("C")
        assert all(r.seed[p] != m for p, m in zip(pos, r.mut.split(";")))
        assert len(set(pos)) == r.n_mut


def test_sequences_in_train_or_seen_are_never_drawn():
    """The known set is built from the generator's own first draws, so a run that ignored `known` would reproduce them."""
    v2 = v2_table()
    first = RandomEditGenerator(FakeScorer(), v2, random_state=7).generate(SEEDS, known=SEEDS)
    known = set(SEEDS) | set(first["sequence"].head(40)) | set(first["sequence"].tail(10))
    g = RandomEditGenerator(FakeScorer(), v2, random_state=7)
    second = g.generate(SEEDS, known=known)
    assert len(second) == len(first) and not set(second["sequence"]) & known
    assert g.last_stats["singles_dropped_known"] + g.last_stats["doubles_dropped_known_or_duplicate"] >= 1
    assert plan_from_candidates(second) == plan_from_candidates(v2)                      # redrawn, so the budget and the mix are still met


def test_esm_logodds_are_computed_like_v2_and_the_scorer_runs_once_per_seed():
    v2 = v2_table()
    sc = FakeScorer()
    df = RandomEditGenerator(sc, v2, random_state=4).generate(SEEDS, known=SEEDS)
    assert sorted(sc.calls) == sorted(set(v2["seed"]))
    for r in df.itertuples():
        lo = log_odds(r.seed, fake_logprobs(r.seed))
        want = sum(lo[int(p), AA.index(m)] for p, m in zip(r.positions.split(";"), r.mut.split(";")))      # a double = the sum of its singles
        assert r.esm_logodds == pytest.approx(want)


def test_the_logodds_do_not_influence_which_edits_are_drawn():
    """Two scorers with opposite opinions give the same edits; only the esm_logodds column differs."""
    v2 = v2_table()
    a = RandomEditGenerator(FakeScorer(), v2, random_state=9).generate(SEEDS, known=SEEDS)
    b = RandomEditGenerator(FakeScorer(lambda s: -fake_logprobs(s)), v2, random_state=9).generate(SEEDS, known=SEEDS)
    assert a["sequence"].tolist() == b["sequence"].tolist() and not np.allclose(a["esm_logodds"], b["esm_logodds"])


def test_sites_and_residues_are_uniform_over_the_allowed_ones():
    seed = "KLAKLAKKLAKLAKCKLAKLAKKLAKLAK"                                              # 29 residues, one Cys at 14
    allowed_sites = [i for i in range(1, len(seed)) if seed[i] != "C"]                   # 27 sites
    df = RandomEditGenerator(FakeScorer(), {seed: (0, 600)}, random_state=0).generate([seed], known={seed})
    assert len(df) == 600 and (df["n_mut"] == 2).all()
    sites = pd.Series([int(p) for ps in df["positions"] for p in ps.split(";")]).value_counts()
    muts = pd.Series([m for ms in df["mut"] for m in ms.split(";")]).value_counts()
    assert set(sites.index) == set(allowed_sites)                                        # never position 0, never the Cys, every other site is used
    exp_site = 1200 / len(allowed_sites)
    assert sites.min() > 0.5 * exp_site and sites.max() < 1.5 * exp_site
    alphabet = [a for a in AA if a not in "MC"]
    assert set(muts.index) == set(alphabet) and "M" not in muts and "C" not in muts
    exp_aa = 1200 / len(alphabet)                                                         # a little fewer of the residues the seed already has (they cannot replace themselves)
    assert muts.min() > 0.5 * exp_aa and muts.max() < 1.5 * exp_aa


def test_deterministic_and_a_seeds_draws_do_not_depend_on_the_other_seeds():
    v2 = v2_table()
    a = RandomEditGenerator(FakeScorer(), v2, random_state=5).generate(SEEDS, known=SEEDS)
    b = RandomEditGenerator(FakeScorer(), v2, random_state=5).generate(SEEDS, known=SEEDS)
    pd.testing.assert_frame_equal(a, b)
    c = RandomEditGenerator(FakeScorer(), v2, random_state=6).generate(SEEDS, known=SEEDS)
    assert a["sequence"].tolist() != c["sequence"].tolist()
    plan = plan_from_candidates(v2)
    one = RandomEditGenerator(FakeScorer(), {SEEDS[1]: plan[SEEDS[1]]}, random_state=5).generate([SEEDS[1]], known=SEEDS)
    pd.testing.assert_frame_equal(a[a["seed"] == SEEDS[1]].reset_index(drop=True), one.reset_index(drop=True))


def test_insists_on_the_same_seeds_and_gives_nothing_to_seeds_without_a_plan():
    v2 = v2_table()
    with pytest.raises(ValueError, match="SAME seeds"):
        RandomEditGenerator(FakeScorer(), v2).generate(SEEDS[:3], known=SEEDS)
    g = RandomEditGenerator(FakeScorer(), {SEEDS[0]: (3, 1)}, random_state=0)
    df = g.generate(SEEDS[:2], known=SEEDS)                                              # SEEDS[1] has no plan: no candidates
    assert set(df["seed"]) == {SEEDS[0]} and len(df) == 4 and g.last_stats["seeds_not_in_plan"] == 1


def test_reports_a_shortfall_instead_of_looping_forever():
    g = RandomEditGenerator(FakeScorer(), {"AKC": (30, 5)}, random_state=0)             # only position 1 may be edited: 17 singles exist, no double
    df = g.generate(["AKC"], known=())
    assert len(df) == 17 and df["sequence"].is_unique
    st = g.last_stats
    assert st["target_reached"] is False and st["shortfall_singles"] == 13 and st["shortfall_doubles"] == 5


def test_skips_noncanonical_seeds_like_v2():
    g = RandomEditGenerator(FakeScorer(), {SEEDS[0]: (3, 0), "KLLKXLLKK": (3, 0)}, random_state=0)
    df = g.generate(["KLLKXLLKK", SEEDS[0]], known=())
    assert set(df["seed"]) == {SEEDS[0]} and g.last_stats["seeds_skipped_noncanonical"] == 1


def test_a_seed_with_a_cys_never_gets_an_edit_there_and_the_cys_count_is_kept():
    cys_seeds = [s for s in SEEDS if "C" in s]
    v2 = SeedGuidedGenerator(FakeScorer()).generate(cys_seeds, known=cys_seeds, n_target=60)
    df = RandomEditGenerator(FakeScorer(), v2, random_state=2).generate(cys_seeds, known=cys_seeds)
    assert len(df) == len(v2) and (df["sequence"].str.count("C") == df["seed"].str.count("C")).all()
    for r in df.itertuples():
        assert not {i for i, c in enumerate(r.seed) if c == "C"} & {int(p) for p in r.positions.split(";")}


def test_a_swap_is_redrawn_and_never_returned():
    """Seed KFW has two editable sites (1 and 2) and 17 residues at each: 289 doubles, one of which (F>W, W>F) is a swap with the seed's composition."""
    seed = "KFW"
    on = RandomEditGenerator(FakeScorer(), {seed: (0, 288)}, random_state=0)
    df = on.generate([seed], known={seed})
    assert len(df) == 288 and df["sequence"].is_unique and "KWF" not in set(df["sequence"])
    assert on.last_stats["dropped_same_composition"] >= 1 and on.last_stats["target_reached"] is True
    assert all(sorted(s) != sorted(seed) for s in df["sequence"])
    assert rule_violations(df, SiteRules(), known={seed}) == []
    off = RandomEditGenerator(FakeScorer(), {seed: (0, 289)}, SiteRules(drop_same_composition=False), random_state=0).generate([seed], known={seed})
    assert len(off) == 289 and "KWF" in set(off["sequence"])                            # with the rule off the swap is one of the 289
    short = RandomEditGenerator(FakeScorer(), {seed: (0, 289)}, random_state=0)
    d = short.generate([seed], known={seed})
    assert len(d) == 288 and short.last_stats["shortfall_doubles"] == 1                  # asking for all 289 with the rule on falls one short
