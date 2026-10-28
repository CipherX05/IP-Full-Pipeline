"""V2 generator (ampdesign/generators/esm_lm.py) with a FAKE ESM2: the rules, the lineage columns, de-duplication and the double-mutant top-up."""
import zlib

import numpy as np
import pandas as pd
import pytest

from ampdesign import AA
from ampdesign.generators.esm_lm import (LINEAGE_COLUMNS, SeedGuidedGenerator, SiteRules, log_odds, propose_doubles, propose_singles, rule_violations)


def fake_logprobs(seq):
    """Deterministic, sequence-dependent log-probabilities (L, 20): a Dirichlet draw seeded by the sequence."""
    rng = np.random.default_rng(zlib.crc32(seq.encode()))
    return np.log(rng.dirichlet(np.ones(20), size=len(seq)))


class FakeScorer:
    def __init__(self, fn=fake_logprobs):
        self.fn, self.calls = fn, []

    def logprobs(self, s):
        self.calls.append(s)
        return self.fn(s)


def rand_seq(rng, lo=8, hi=30):
    return "".join(rng.choice(list(AA)) for _ in range(int(rng.integers(lo, hi + 1))))


SEEDS = ["KLLKKLLKKLLKKLAG", "GIGKFLHSAKKFGKAFAGEIMNS", "RRWRRWNRFNRRRCRA", "FLPIIASVAAKVFSKIFCAISKKC", "WFKFFKKFFKKWKAV"]


def test_log_odds_original_is_zero():
    seq = "ACDEFGHIK"
    lo = log_odds(seq, fake_logprobs(seq))
    assert all(abs(lo[i, AA.index(c)]) < 1e-12 for i, c in enumerate(seq))


# ---------------------------------------------------------------- propose_singles: the site rule
def brute_force(seq, lo, rules):
    """The rule written the slow, obvious way."""
    best = {}
    for i in range(len(seq)):
        if rules.protect_position_0 and i == 0:
            continue
        if rules.protect_wt_cys and seq[i] == "C":
            continue
        opts = [(lo[i, AA.index(a)], -AA.index(a), a) for a in AA if a != seq[i] and a not in rules.banned]
        if opts:
            best[i] = sorted(opts, reverse=True)
    sites = sorted(best, key=lambda i: (-best[i][0][0], i))[:rules.n_sites]
    return [(i, [o[2] for o in best[i][:rules.k_per_site]]) for i in sites]


def test_singles_follow_the_site_rule_on_many_random_seeds():
    rng = np.random.default_rng(1)
    rules = SiteRules()
    for _ in range(40):
        seq = rand_seq(rng)
        lo = log_odds(seq, fake_logprobs(seq))
        got = propose_singles(seq, lo, rules)
        assert len(got) == 9 and len({g["pos"] for g in got}) == 3
        assert all(g["pos"] != 0 and g["mut"] not in "MC" and g["mut"] != g["wt"] == seq[g["pos"]] for g in got)
        want = brute_force(seq, lo, rules)
        by_site = {}
        for g in got:
            by_site.setdefault(g["pos"], []).append(g["mut"])
        assert [(i, by_site[i]) for i in by_site] == want                      # same sites, same order, same top-3 substitutions per site
        assert all(abs(g["logodds"] - lo[g["pos"], AA.index(g["mut"])]) < 1e-12 for g in got)


def test_position_0_met_and_cys_are_never_used_even_when_they_are_the_best_options():
    seq = "AKLVGSTRDE"
    lo = np.full((len(seq), 20), -5.0)
    lo[0, :] = 9.0                                    # position 0 looks irresistible
    lo[:, AA.index("M")] = 8.0                        # so does Met everywhere
    lo[:, AA.index("C")] = 7.0                        # and Cys
    lo[3, AA.index("W")] = -1.0
    got = propose_singles(seq, lo, SiteRules())
    assert all(g["pos"] != 0 and g["mut"] not in ("M", "C") for g in got)
    assert got[0]["pos"] == 3 and got[0]["mut"] == "W"                            # the only allowed option with a decent gain comes first
    # with the protections switched off the same matrix does use position 0 and Met
    off = propose_singles(seq, lo, SiteRules(protect_position_0=False, exclude_met=False, exclude_cys=False))
    assert 0 in {g["pos"] for g in off} and "M" in {g["mut"] for g in off} and "C" in {g["mut"] for g in off}


def test_flags_are_independent_and_n_sites_k_are_respected():
    seq = "AKLVGSTRDEFHNQ"
    lo = log_odds(seq, fake_logprobs(seq))
    assert "C" in {g["mut"] for g in propose_singles(seq, lo, SiteRules(n_sites=10, k_per_site=19, exclude_cys=False))}
    assert "M" in {g["mut"] for g in propose_singles(seq, lo, SiteRules(n_sites=10, k_per_site=19, exclude_met=False))}
    r = SiteRules(n_sites=2, k_per_site=4)
    got = propose_singles(seq, lo, r)
    assert len(got) == 8 and len({g["pos"] for g in got}) == 2


def test_short_seeds_have_fewer_sites_not_errors():
    lo2 = log_odds("AK", fake_logprobs("AK"))
    got = propose_singles("AK", lo2, SiteRules())
    assert {g["pos"] for g in got} == {1} and len(got) == 3                       # only position 1 may be edited, 3 substitutions
    assert propose_singles("A", log_odds("A", fake_logprobs("A")), SiteRules()) == []
    assert len(propose_singles("AKL", log_odds("AKL", fake_logprobs("AKL")), SiteRules())) == 6          # 2 editable sites x 3


def test_gain_is_not_required_to_be_positive():
    seq = "AKLVGSTRDE"
    lo = np.full((len(seq), 20), -3.0)
    lo[np.arange(len(seq)), [AA.index(c) for c in seq]] = 0.0
    got = propose_singles(seq, lo, SiteRules())
    assert len(got) == 9 and all(g["logodds"] == -3.0 for g in got)               # chosen anyway (documented placeholder: no min_logodds)


# ---------------------------------------------------------------- propose_doubles
def test_doubles_pair_singles_at_different_sites_only():
    seq = "AKLVGSTRDEFHNQ"
    singles = propose_singles(seq, log_odds(seq, fake_logprobs(seq)), SiteRules())
    d = propose_doubles(singles)
    assert len(d) == 27                                                            # C(9,2) = 36 pairs minus 3 sites x C(3,2) same-site pairs
    for x, y, tot in d:
        assert x["pos"] < y["pos"] and tot == pytest.approx(x["logodds"] + y["logodds"])


# ---------------------------------------------------------------- generate: singles, lineage, rules
def test_generate_singles_have_complete_lineage_and_obey_every_rule():
    sc = FakeScorer()
    g = SeedGuidedGenerator(sc)
    df = g.generate(SEEDS, known=set(SEEDS))
    assert list(df.columns) == LINEAGE_COLUMNS == ["sequence", "seed", "positions", "wt", "mut", "esm_logodds", "n_mut"]
    assert (df["n_mut"] == 1).all() and 0 < len(df) <= 9 * len(SEEDS) and df.groupby("seed").size().max() <= 9
    assert rule_violations(df, SiteRules(), known=SEEDS) == []
    for r in df.itertuples():
        pos = int(r.positions)
        lo = log_odds(r.seed, fake_logprobs(r.seed))
        assert r.esm_logodds == pytest.approx(lo[pos, AA.index(r.mut)]) and r.wt == r.seed[pos]
        assert len(r.sequence) == len(r.seed) and set(r.sequence) <= set(AA)
    assert sorted(sc.calls) == sorted(SEEDS)                                       # each seed scored exactly once


def test_generate_is_deterministic():
    a = SeedGuidedGenerator(FakeScorer()).generate(SEEDS, known=(), n_target=100)
    b = SeedGuidedGenerator(FakeScorer()).generate(SEEDS, known=(), n_target=100)
    pd.testing.assert_frame_equal(a, b)


def scripted(bonus):
    """A scorer that adds `bonus[(pos, aa)]` log-odds to a flat background, for every sequence: lets a test force particular picks."""
    def fn(seq):
        lp = np.full((len(seq), 20), np.log(1 / 20))
        for (p, a), v in bonus.items():
            if p < len(seq):
                lp[p, AA.index(a)] += v
        return lp
    return fn


def test_duplicates_known_and_repeated_seeds_are_dropped_and_counted():
    bonus = {(3, "W"): 5.0, (5, "F"): 4.0, (7, "Y"): 3.0}                           # forces the same picks for every seed: sites 3, 5, 7
    t1, t2 = "AKLAGSTRDEFHNQ", "AKLYGSTRDEFHNQ"                                    # differ only at position 3
    w = "AKLWGSTRDEFHNQ"                                                           # t1 and t2 both turn into this when position 3 becomes W
    # (1) a mutant is dropped when it equals another seed, and a seed listed twice is scored once
    sc = FakeScorer(scripted(bonus))
    df = SeedGuidedGenerator(sc).generate([t1, w, t1], known=())
    assert w not in set(df["sequence"]) and t1 not in set(df["sequence"])
    assert df["sequence"].is_unique and sc.calls.count(t1) == 1
    # (2) two different seeds that produce the same mutant: it appears once
    g2 = SeedGuidedGenerator(FakeScorer(scripted(bonus)))
    df2 = g2.generate([t1, t2], known=())
    assert (df2["sequence"] == w).sum() == 1 and df2["sequence"].is_unique
    assert g2.last_stats["singles_dropped_duplicate"] >= 1
    # (3) anything in `known` (TRAIN / seen earlier) is dropped and counted
    g3 = SeedGuidedGenerator(FakeScorer(scripted(bonus)))
    df3 = g3.generate([t1, t2], known={w})
    assert w not in set(df3["sequence"]) and g3.last_stats["singles_dropped_known"] >= 1


def test_noncanonical_seeds_are_skipped_not_fatal():
    g = SeedGuidedGenerator(FakeScorer())
    df = g.generate(["KLLKXLLKK", SEEDS[0]], known=())
    assert set(df["seed"]) == {SEEDS[0]} and g.last_stats["seeds_skipped_noncanonical"] == 1


# ---------------------------------------------------------------- generate: double mutants top-up
def test_doubles_are_added_only_when_the_target_is_not_reached_and_stop_at_the_target():
    base = SeedGuidedGenerator(FakeScorer()).generate(SEEDS, known=SEEDS)           # singles only
    n1 = len(base)
    same = SeedGuidedGenerator(FakeScorer()).generate(SEEDS, known=SEEDS, n_target=n1)
    assert len(same) == n1 and (same["n_mut"] == 1).all()                            # target already met by the singles: no double
    g = SeedGuidedGenerator(FakeScorer())
    df = g.generate(SEEDS, known=SEEDS, n_target=n1 + 30)
    assert len(df) == n1 + 30 and (df["n_mut"] == 1).sum() == n1 and (df["n_mut"] == 2).sum() == 30
    assert g.last_stats["doubles_added"] == 30 and g.last_stats["target_reached"] is True
    assert df.iloc[:n1]["n_mut"].eq(1).all()                                         # singles first, then doubles


def test_doubles_have_two_different_ascending_sites_summed_logodds_and_come_best_first():
    g = SeedGuidedGenerator(FakeScorer())
    df = g.generate(SEEDS, known=SEEDS, n_target=10_000)                             # more than exists: everything is added
    dbl = df[df["n_mut"] == 2]
    assert len(dbl) > 0
    for r in dbl.itertuples():
        p = [int(x) for x in r.positions.split(";")]
        m = r.mut.split(";")
        lo = log_odds(r.seed, fake_logprobs(r.seed))
        assert p[0] < p[1] and r.wt.split(";") == [r.seed[p[0]], r.seed[p[1]]]
        assert r.esm_logodds == pytest.approx(lo[p[0], AA.index(m[0])] + lo[p[1], AA.index(m[1])])
    assert dbl["esm_logodds"].is_monotonic_decreasing                                # best summed log-odds first, across seeds
    assert rule_violations(df, SiteRules(), known=SEEDS) == []


def test_when_no_more_mutants_exist_the_generator_stops_short_and_says_so():
    g = SeedGuidedGenerator(FakeScorer())
    df = g.generate([SEEDS[0]], known={SEEDS[0]}, n_target=1000)
    assert len(df) == 9 + 27 and g.last_stats["target_reached"] is False             # 9 singles + 27 doubles of one seed, nothing else is left
    assert g.last_stats["doubles_added"] == 27 and g.last_stats["n_candidates"] == 36


def test_known_sequences_are_also_skipped_among_the_doubles():
    base = SeedGuidedGenerator(FakeScorer()).generate([SEEDS[0]], known={SEEDS[0]}, n_target=1000)
    some = set(base[base["n_mut"] == 2]["sequence"].head(5)) | set(base[base["n_mut"] == 1]["sequence"].head(2))
    g = SeedGuidedGenerator(FakeScorer())
    df = g.generate([SEEDS[0]], known={SEEDS[0]} | some, n_target=1000)
    assert not set(df["sequence"]) & some and len(df) == 36 - 7
    assert g.last_stats["doubles_dropped_known_or_duplicate"] == 5


def test_singles_beyond_the_target_are_cut_in_seed_order():
    df = SeedGuidedGenerator(FakeScorer()).generate(SEEDS, known=SEEDS, n_target=12)
    assert len(df) == 12 and list(dict.fromkeys(df["seed"])) == SEEDS[:2]            # the first seeds keep their candidates, later seeds none


# ---------------------------------------------------------------- a Cys in the seed is never edited (so Cys is neither added nor removed)
def test_a_position_where_the_seed_has_cys_is_never_edited_even_when_it_is_the_best_site():
    seq = "AKLCGSTRDE"                                   # Cys at position 3
    lo = np.full((len(seq), 20), -5.0)
    lo[3, AA.index("W")] = 9.0                          # by far the best edit is at the Cys position
    lo[5, AA.index("F")] = 1.0
    got = propose_singles(seq, lo, SiteRules())
    assert 3 not in {g["pos"] for g in got} and got[0]["pos"] == 5 and len(got) == 9
    off = propose_singles(seq, lo, SiteRules(protect_wt_cys=False))                    # the flag is what protects it
    assert off[0]["pos"] == 3 and off[0]["mut"] == "W"


def test_generation_never_adds_or_removes_a_cys():
    cys_seeds = [s for s in SEEDS if "C" in s]
    assert len(cys_seeds) == 2
    df = SeedGuidedGenerator(FakeScorer()).generate(SEEDS, known=SEEDS, n_target=10_000)
    assert len(df) > 0 and (df["n_mut"] == 2).any()
    assert all(r.sequence.count("C") == r.seed.count("C") for r in df.itertuples())
    assert not df["mut"].str.contains("C").any() and not df["wt"].str.contains("C").any()
    for r in df[df["seed"].isin(cys_seeds)].itertuples():                               # the positions of the seed's Cys are untouched
        cys_at = {i for i, c in enumerate(r.seed) if c == "C"}
        assert not cys_at & {int(p) for p in r.positions.split(";")}
    assert rule_violations(df, SiteRules(), known=SEEDS) == []


def test_a_seed_with_only_cys_and_position_0_left_has_no_site():
    assert propose_singles("ACC", log_odds("ACC", fake_logprobs("ACC")), SiteRules()) == []


# ---------------------------------------------------------------- the independent rule checker really detects violations
def _row(seed, pos, mut, **kw):
    s = list(seed)
    for p, m in zip(pos, mut):
        s[p] = m
    r = {"sequence": "".join(s), "seed": seed, "positions": ";".join(map(str, pos)), "wt": ";".join(seed[p] for p in pos), "mut": ";".join(mut),
         "esm_logodds": 0.1, "n_mut": len(pos)}
    r.update(kw)
    return r


@pytest.mark.parametrize("row, text", [
    (_row("AKLVGST", [0], ["R"]), "position 0"),
    (_row("AKLVGST", [2], ["M"]), "Met"),
    (_row("AKLVGST", [2], ["C"]), "substitutes to Cys"),
    (_row("ACLVGST", [1], ["R"]), "wild type is Cys"),
    (_row("AKLVGST", [2], ["X"]), "non-canonical"),
    (_row("AKLVGST", [2], ["L"], sequence="AKLVGST"), "no-op"),
    (_row("AKLVGST", [2], ["R"], wt="K"), "wt column"),
    (_row("AKLVGST", [2], ["R"], sequence="AKRVGSTT"), "length changed"),
    (_row("AKLVGST", [2], ["R"], sequence="AKRVGSA"), "does not equal"),
    (_row("AKLVGST", [2], ["R"], n_mut=2), "inconsistent"),
])
def test_rule_violations_detects_each_rule(row, text):
    bad = rule_violations(pd.DataFrame([row], columns=LINEAGE_COLUMNS), SiteRules())
    assert any(text in b for b in bad), bad


def test_rule_violations_detects_duplicates_and_known_and_accepts_clean_rows():
    ok = _row("AKLVGST", [2], ["R"])
    assert rule_violations(pd.DataFrame([ok], columns=LINEAGE_COLUMNS), SiteRules()) == []
    assert any("duplicate" in b for b in rule_violations(pd.DataFrame([ok, ok], columns=LINEAGE_COLUMNS), SiteRules()))
    assert any("already known" in b for b in rule_violations(pd.DataFrame([ok], columns=LINEAGE_COLUMNS), SiteRules(), known={ok["sequence"]}))
    # switching a protection off makes the same row legal
    r0 = _row("AKLVGST", [0], ["R"])
    assert rule_violations(pd.DataFrame([r0], columns=LINEAGE_COLUMNS), SiteRules(protect_position_0=False)) == []


def test_site_rules_from_config_uses_defaults_for_missing_keys():
    assert SiteRules.from_config({}) == SiteRules()
    r = SiteRules.from_config({"n_sites": 2, "k_per_site": 4, "exclude_cys": False})
    assert (r.n_sites, r.k_per_site, r.exclude_cys, r.exclude_met, r.protect_position_0) == (2, 4, False, True, True)
    assert SiteRules().protect_wt_cys is True and SiteRules.from_config({"protect_wt_cys": False}).protect_wt_cys is False


# ---------------------------------------------------------------- a candidate with the seed's amino-acid composition (a swap) is dropped
SWAP_SEED = "AKLFGWTRDEFHNQ"                                  # F at position 3, W at position 5
SWAP_BONUS = {(3, "W"): 5.0, (5, "F"): 4.0, (7, "Y"): 3.0}   # sites 3, 5, 7 are chosen; the double (3 F>W, 5 W>F) exchanges two residues


def _swap_rows(df):
    return df[df.apply(lambda r: sorted(r.sequence) == sorted(r.seed), axis=1)]


def test_a_swap_double_is_dropped_and_the_next_best_double_takes_its_place():
    off = SeedGuidedGenerator(FakeScorer(scripted(SWAP_BONUS)), SiteRules(drop_same_composition=False)).generate([SWAP_SEED], known=[SWAP_SEED], n_target=9 + 20)
    swaps = _swap_rows(off)
    assert len(swaps) == 1 and swaps.iloc[0]["positions"] == "3;5" and swaps.iloc[0]["mut"] == "W;F"          # without the rule the swap is the best double
    assert off.iloc[9]["sequence"] == swaps.iloc[0]["sequence"]
    g = SeedGuidedGenerator(FakeScorer(scripted(SWAP_BONUS)))
    on = g.generate([SWAP_SEED], known=[SWAP_SEED], n_target=9 + 20)
    assert len(_swap_rows(on)) == 0 and len(on) == 29                      # the target is still met: the next doubles fill the gap
    assert g.last_stats["dropped_same_composition"] == 1 and g.last_stats["doubles_added"] == 20 and g.last_stats["doubles_dropped_known_or_duplicate"] == 0
    assert swaps.iloc[0]["sequence"] not in set(on["sequence"])
    assert rule_violations(on, SiteRules(), known=[SWAP_SEED]) == []
    everything = g.generate([SWAP_SEED], known=[SWAP_SEED], n_target=1000)
    assert len(everything) == 9 + 26 and g.last_stats["dropped_same_composition"] == 1      # 27 doubles exist, one of them is the swap


def test_singles_never_have_the_seeds_composition_and_the_default_keeps_the_rule_on():
    df = SeedGuidedGenerator(FakeScorer()).generate(SEEDS, known=SEEDS, n_target=10_000)
    assert len(_swap_rows(df)) == 0
    assert SiteRules().drop_same_composition is True and SiteRules.from_config({}).drop_same_composition is True
    assert SiteRules.from_config({"drop_same_composition": False}).drop_same_composition is False


def test_rule_violations_flags_a_candidate_with_the_seeds_composition():
    row = _row(SWAP_SEED, [3, 5], ["W", "F"])
    bad = rule_violations(pd.DataFrame([row], columns=LINEAGE_COLUMNS), SiteRules())
    assert any("same amino-acid composition" in b for b in bad), bad
    assert rule_violations(pd.DataFrame([row], columns=LINEAGE_COLUMNS), SiteRules(drop_same_composition=False)) == []
