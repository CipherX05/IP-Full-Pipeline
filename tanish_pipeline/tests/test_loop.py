import json, os
import numpy as np, pandas as pd
from ampdesign import AA
from ampdesign import loop as loop_mod
from ampdesign.data import random_split
from ampdesign.generators.esm_lm import LINEAGE_COLUMNS, _row as _lineage_row
from ampdesign.loop import run_loop, pick_seeds, rank_seeds, seed_filters, seed_options_from_config, select_seeds
from ampdesign.regressor import PMICRegressor, CompositionFeaturizer
from ampdesign.tools import ProtParamTool
import random
import pytest


class FakeV1:
    def __init__(self): self.calls = []; self.rng = random.Random(1)
    def generate(self, n_target, winners=None, known=None):
        self.calls.append((n_target, list(winners or []), len(known or ())))
        base = winners or ["KKLLKKLLKK"]
        out = []
        while len(out) < n_target:
            s = list(self.rng.choice(base)); s[self.rng.randrange(len(s))] = self.rng.choice(AA); out.append("".join(s))
        return out + list(known or [])[:5]               # includes known peptides on purpose: the loop must drop them


class FakeV2:
    """Stands in for SeedGuidedGenerator (same interface): single mutants at positions 1 and 3 to K / R / L / W, with the real lineage columns.
    Drops what is in `known`, de-duplicates, cuts at n_target. `calls` records what the loop asked for."""
    def __init__(self):
        self.calls, self.last_stats = [], {}

    @property
    def seeds(self):
        return [c["seeds"] for c in self.calls]

    def generate(self, seeds, known=(), n_target=None):
        self.calls.append({"seeds": list(seeds), "n_target": n_target, "known": len(known)})
        known, have, rows = set(known), set(), []
        for s in seeds:
            for a in "KRLW":
                for i in (1, 3):
                    if s[i] == a:
                        continue
                    row = _lineage_row(s, [{"pos": i, "wt": s[i], "mut": a, "logodds": 0.1}], 0.1)
                    if row["sequence"] not in known and row["sequence"] not in have:
                        have.add(row["sequence"])
                        rows.append(row)
        rows = rows[:n_target] if n_target else rows
        self.last_stats = {"singles_kept": len(rows), "doubles_added": 0, "singles_dropped_known": 0, "singles_dropped_duplicate": 0, "seconds_per_seed_mean": 0.0}
        return pd.DataFrame(rows, columns=LINEAGE_COLUMNS)


class FakeReviewer:
    def __init__(self, bias): self.bias, self.calls = bias, 0
    def chat_json(self, system, user):
        self.calls += 1
        ids = [int(l.split()[0][3:]) for l in user.splitlines() if l.startswith("id=")]
        return [{"id": i, "EFF": 4, "SAFE": 3 + self.bias, "STRUCT": 3, "ORIG": 4, "comment": "x"} for i in ids]
    def chat(self, s, u): return "meta review text"


def setup(toy, tmp_path):
    tr, te = random_split(toy)
    reg = PMICRegressor(CompositionFeaturizer(), "ETR"); reg.evaluate_and_fit(tr.sequence, tr.pMIC, te.sequence, te.pMIC)
    return tr, reg


def run_v1(toy, tmp_path, **kw):
    """One small V1 loop with the cheap ProtParam tool only; kw overrides run_loop arguments."""
    tr, reg = setup(toy, tmp_path)
    args = dict(version="v1", generator=FakeV1(), regressor=reg, cheap_tools=[ProtParamTool()], expensive_tools=[], reviewers={}, chair=None,
                train_df=tr, out_dir=str(tmp_path), n_loops=1, n_candidates=60, n_keep=5, expensive_top_k=20, log=lambda *_: None)
    args.update(kw)
    return tr, run_loop(**args)


def test_v1_loop_end_to_end(toy, tmp_path):
    tr, reg = setup(toy, tmp_path); gen = FakeV1(); rv = {"efficacy": FakeReviewer(0), "safety": FakeReviewer(1)}
    s = run_loop(version="v1", generator=gen, regressor=reg, cheap_tools=[ProtParamTool()], expensive_tools=[], reviewers=rv, chair=FakeReviewer(0),
                 train_df=tr, out_dir=str(tmp_path), n_loops=2, n_candidates=60, n_keep=5, expensive_top_k=20, batch_size=10, log=lambda *_: None)
    assert len(s) == 2
    for loop in (1, 2):
        top = pd.read_csv(tmp_path / f"loop{loop}_top5.csv"); sl = pd.read_csv(tmp_path / f"loop{loop}_shortlist.csv")
        assert len(top) == 5 and len(sl) == 20
        assert not set(top.sequence) & set(tr.sequence)                              # nothing from the training set
        assert top.final_score.is_monotonic_decreasing and top.meta.notna().all()
        assert (tmp_path / f"loop{loop}_meta_review.txt").read_text(encoding="utf-8") == "meta review text"
    t1 = pd.read_csv(tmp_path / "loop1_top5.csv"); assert gen.calls[1][1] == t1.sequence.tolist()    # winners fed back
    assert rv["efficacy"].calls == 4 and rv["safety"].calls == 4                      # 20 rows / batch 10 x 2 loops


def test_v2_loop_seeds_then_winners(toy, tmp_path):
    tr, reg = setup(toy, tmp_path); gen = FakeV2()
    run_loop(version="v2", generator=gen, regressor=reg, cheap_tools=[ProtParamTool()], expensive_tools=[], reviewers={}, chair=None,
             train_df=tr, out_dir=str(tmp_path), n_loops=2, n_candidates=100, n_keep=4, expensive_top_k=30, n_seeds=6, seed_rule="top_pmic",
             log=lambda *_: None)
    top_pmic = tr.sort_values("pMIC", ascending=False).sequence.tolist()
    assert gen.calls[0]["seeds"] == top_pmic[:6]                                     # top_pmic (no longer the default); n_seeds seeds in ONE generator call
    assert gen.calls[0]["n_target"] == 100 and gen.calls[0]["known"] >= len(tr)      # the loop passes the target and everything seen (TRAIN included)
    top = pd.read_csv(tmp_path / "loop1_top4.csv"); assert top.meta.isna().all() and top.final_score.notna().all()
    winners = top.sequence.tolist()
    # loop 2: the 4 winners become seeds (first), then the next unused TRAIN seeds fill the loop up to n_seeds
    assert gen.calls[1]["seeds"] == winners + top_pmic[6:8]


def test_v2_each_loop_gets_n_seeds_reaches_the_target_and_uses_each_seed_once(toy, tmp_path):
    tr, reg = setup(toy, tmp_path); gen = FakeV2()
    s = run_loop(version="v2", generator=gen, regressor=reg, cheap_tools=[ProtParamTool()], expensive_tools=[], reviewers={}, chair=None,
                 train_df=tr, out_dir=str(tmp_path), n_loops=3, n_candidates=100, n_keep=4, expensive_top_k=30, n_seeds=20, log=lambda *_: None)
    assert (s["generated"] == 100).all() and len(gen.calls) == 3                       # 20 seeds x 8 variants = 160 >= 100, one call per loop
    assert all(len(c["seeds"]) == 20 for c in gen.calls)
    train = set(tr.sequence)
    train_seeds = [x for c in gen.calls for x in c["seeds"] if x in train]             # winners are generated peptides, so they are not in TRAIN
    assert len(train_seeds) == len(set(train_seeds)) == 20 + 16 + 16                   # loop 1: 20 TRAIN seeds; loops 2-3: 4 winners + 16 TRAIN seeds; none reused
    assert gen.calls[1]["seeds"][:4] == pd.read_csv(tmp_path / "loop1_top4.csv").sequence.tolist()


def test_v2_writes_the_lineage_of_every_candidate(toy, tmp_path):
    tr, reg = setup(toy, tmp_path); gen = FakeV2()
    s = run_loop(version="v2", generator=gen, regressor=reg, cheap_tools=[ProtParamTool()], expensive_tools=[], reviewers={}, chair=None,
                 train_df=tr, out_dir=str(tmp_path), n_loops=2, n_candidates=60, n_keep=4, expensive_top_k=20, n_seeds=10, log=lambda *_: None)
    for loop in (1, 2):
        c = pd.read_csv(tmp_path / f"loop{loop}_candidates.csv")
        assert list(c.columns) == LINEAGE_COLUMNS + ["loop"] and len(c) == s.loc[loop - 1, "generated"] and (c["loop"] == loop).all()
        assert c["sequence"].is_unique and not set(c["sequence"]) & set(tr.sequence)
        for r in c.itertuples():                                                       # every candidate can be rebuilt from its lineage
            chars = list(r.seed)
            for p, m in zip(str(r.positions).split(";"), str(r.mut).split(";")):
                chars[int(p)] = m
            assert "".join(chars) == r.sequence
    # loop 2's seeds are loop 1's winners first: their candidates carry them as `seed`
    winners = pd.read_csv(tmp_path / "loop1_top4.csv").sequence.tolist()
    assert set(pd.read_csv(tmp_path / "loop2_candidates.csv")["seed"]) >= set(winners)


def test_v2_reports_a_shortfall_instead_of_failing(toy, tmp_path):
    tr, reg = setup(toy, tmp_path); msgs = []
    s = run_loop(version="v2", generator=FakeV2(), regressor=reg, cheap_tools=[ProtParamTool()], expensive_tools=[], reviewers={}, chair=None,
                 train_df=tr.head(5), out_dir=str(tmp_path), n_loops=1, n_candidates=1000, n_keep=4, expensive_top_k=30, n_seeds=3, log=msgs.append)
    assert 0 < s.loc[0, "generated"] < 1000
    assert any("no more single or double mutants" in m for m in msgs) and any("could be generated" in m for m in msgs)
    assert any("no more single" in m for m in json.loads((tmp_path / "run_meta.json").read_text(encoding="utf-8"))["messages"])


def test_pick_seeds_rules(toy):
    assert pick_seeds(toy, "random", 5).__len__() == 5
    assert rank_seeds(toy, "random") == rank_seeds(toy, "random") and sorted(rank_seeds(toy, "random")) == sorted(toy.sequence)
    assert rank_seeds(toy, "top_pmic")[0] == toy.sort_values("pMIC", ascending=False).sequence.iloc[0]
    with pytest.raises(ValueError): pick_seeds(toy, "lowest", 5)


FAMILY = pd.DataFrame({
    "sequence": ["KKLLKKLLKKLL", "KKLLKKLLKKLV", "KKLLKKLLKKLI", "GGSGGSGGSGGS", "WWRRWWRRWWRR", "PPAPPAPPAPPA"],
    "pMIC": [3.0, 2.9, 2.8, 2.0, 1.0, -1.0]})


def test_diverse_potent_is_the_default_seed_rule_and_skips_near_duplicates():
    import inspect
    assert inspect.signature(run_loop).parameters["seed_rule"].default == "diverse_potent"
    order = rank_seeds(FAMILY, "diverse_potent", max_identity=0.5)
    # the most potent peptide of the KKLL family, then the other families by potency; the two near-duplicates come after, still by potency
    assert order == ["KKLLKKLLKKLL", "GGSGGSGGSGGS", "WWRRWWRRWWRR", "PPAPPAPPAPPA", "KKLLKKLLKKLV", "KKLLKKLLKKLI"]
    assert sorted(order) == sorted(FAMILY.sequence)                                   # still covers the whole training set
    assert rank_seeds(FAMILY, "top_pmic")[:3] == FAMILY.sequence.tolist()[:3]         # top_pmic would have taken all three KKLL variants first


def test_diverse_potent_threshold_and_exclude_list():
    assert rank_seeds(FAMILY, "diverse_potent", max_identity=1.01) == FAMILY.sequence.tolist()           # nothing is ever "too similar": pure potency order
    order = rank_seeds(FAMILY, "diverse_potent", max_identity=0.5, exclude=["KKLLKKLLKKLL"])
    assert "KKLLKKLLKKLL" not in order and order[0] == "KKLLKKLLKKLV"                 # excluded by hand; its closest relative becomes the family's seed
    assert "KKLLKKLLKKLL" not in rank_seeds(FAMILY, "top_pmic", exclude=["KKLLKKLLKKLL"])
    assert len(rank_seeds(FAMILY, "random", exclude=["KKLLKKLLKKLL"])) == len(FAMILY) - 1


def test_v2_loop_with_the_default_rule_records_its_options(toy, tmp_path):
    tr, reg = setup(toy, tmp_path); gen = FakeV2()
    run_loop(version="v2", generator=gen, regressor=reg, cheap_tools=[ProtParamTool()], expensive_tools=[], reviewers={}, chair=None,
             train_df=tr, out_dir=str(tmp_path), n_loops=1, n_candidates=40, n_keep=4, expensive_top_k=20, n_seeds=5,
             seed_opts={"max_identity": 0.6, "exclude": ["X"], "min_net_charge": 1, "max_cys_fraction": 0.15, "max_cys_count": 1}, log=lambda *_: None)
    meta = json.loads((tmp_path / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["seed_rule"] == "diverse_potent"
    assert meta["seed_opts"] == {"max_identity": 0.6, "n_excluded": 1, "min_net_charge": 1, "max_cys_fraction": 0.15, "max_cys_count": 1}
    assert meta["seed_filters"]["n_train"] == len(tr) and meta["seed_filters"]["eligible"] < len(tr)          # the filter counts are kept with the run
    eligible, _ = seed_filters(tr, 1, 0.15)
    assert gen.calls[0]["seeds"] == rank_seeds(eligible, "diverse_potent", max_identity=0.6)[:5]


# ---------------------------------------------------------------- seed filters (placeholders: min net charge, max Cys fraction)
FILTER_DF = pd.DataFrame({"sequence": ["KKKLLLAAAA", "DDELLLAAAA", "KKCCCCAAAA", "KKKXLLAAAA", "DDCCCCAAAA", "KKCLLLAAAA", "KCLLLLAAAA", "KLLLLLLLLLLLLLLLLCCC", "KLLLLLLLLLLLLLLLLCCCC"],
                          "pMIC": [1.0] * 9})


def test_seed_filters_count_what_each_filter_removed():
    keep, info = seed_filters(FILTER_DF, min_net_charge=1, max_cys_fraction=0.15)
    # non-canonical: KKKXLLAAAA. charge < 1 (among the rest): DDELLLAAAA (-3), DDCCCCAAAA (-2). Cys fraction > 0.15 (among the rest): KKCCCCAAAA (0.4),
    # KLLLLLLLLLLLLLLLLCCCC (4/21 = 0.19). Kept: charge >= 1 and Cys <= 0.15, including exactly 0.15 (3 Cys in 20 residues).
    assert info["n_train"] == 9 and info["removed"] == {"noncanonical": 1, "net_charge": 2, "cys_fraction": 2, "cys_count": 0} and info["eligible"] == 4
    assert keep["sequence"].tolist() == ["KKKLLLAAAA", "KKCLLLAAAA", "KCLLLLAAAA", "KLLLLLLLLLLLLLLLLCCC"]
    assert info["fails"] == {"noncanonical": 1, "net_charge": 2, "cys_fraction": 3, "cys_count": 0}      # on their own: DDCCCCAAAA also fails the Cys filter
    assert sum(info["removed"].values()) + info["eligible"] == info["n_train"]
    assert info["eligible_length"] == {"min": 10, "median": 10.0, "max": 20}


def test_seed_filters_are_off_when_null_but_noncanonical_peptides_always_go():
    keep, info = seed_filters(FILTER_DF, None, None)
    assert info["removed"] == {"noncanonical": 1, "net_charge": 0, "cys_fraction": 0, "cys_count": 0} and len(keep) == 8
    keep2, info2 = seed_filters(FILTER_DF, 1, None)
    assert info2["removed"]["cys_fraction"] == 0 and info2["removed"]["net_charge"] == 2
    keep3, info3 = seed_filters(FILTER_DF, None, 0.15)
    assert info3["removed"]["net_charge"] == 0 and info3["removed"]["cys_fraction"] == 3          # KKCCCCAAAA, DDCCCCAAAA, ...CCCC


COUNT_DF = pd.DataFrame({"sequence": ["KKKLLLAAAA",                     # 0 Cys, length 10
                                       "KKCLLLAAAAKKLLLLLLLLLLLLLL",     # 1 Cys, length 26
                                       "KKCLCLAAAAKKLLLLLLLLLLLLLL",     # 2 Cys, length 26: fraction 0.077 passes the fraction filter, the count filter removes it
                                       "KKCCLLAAAA",                     # 2 Cys, length 10: fraction 0.2, removed by the fraction filter first
                                       "DDDLLLAAAA"],                    # charge -3
                         "pMIC": [1.0] * 5})


def test_seed_filters_cys_count_is_applied_after_the_fraction_filter_and_reports_the_length_distribution():
    keep, info = seed_filters(COUNT_DF, min_net_charge=1, max_cys_fraction=0.15, max_cys_count=1)
    assert keep["sequence"].tolist() == ["KKKLLLAAAA", "KKCLLLAAAAKKLLLLLLLLLLLLLL"]
    assert info["removed"] == {"noncanonical": 0, "net_charge": 1, "cys_fraction": 1, "cys_count": 1} and info["eligible"] == 2
    assert info["fails"] == {"noncanonical": 0, "net_charge": 1, "cys_fraction": 1, "cys_count": 2}      # on their own, both 2-Cys peptides fail the count
    assert info["max_cys_count"] == 1 and sum(info["removed"].values()) + info["eligible"] == info["n_train"]
    assert info["eligible_length"] == {"min": 10, "median": 18.0, "max": 26}
    assert len(seed_filters(COUNT_DF, 1, 0.15, 0)[0]) == 1                                              # at most 0 Cys: only the Cys-free peptide
    assert len(seed_filters(COUNT_DF, 1, 0.15, None)[0]) == 3                                           # filter off: the 2-Cys peptide of length 26 stays
    assert seed_filters(COUNT_DF, None, None, None)[1]["eligible_length"] == {"min": 10, "median": 10.0, "max": 26}


def test_seed_filters_with_no_eligible_peptide_have_an_empty_length_summary():
    keep, info = seed_filters(COUNT_DF, min_net_charge=100)
    assert len(keep) == 0 and info["eligible_length"] == {"min": None, "median": None, "max": None}


def test_the_cys_count_filter_defaults_to_1_and_null_switches_it_off():
    assert seed_options_from_config({})["max_cys_count"] == 1
    assert seed_options_from_config({"seed_max_cys_count": None})["max_cys_count"] is None
    assert seed_options_from_config({"seed_max_cys_count": 2})["max_cys_count"] == 2


def test_select_seeds_logs_every_filter_count_and_the_length_distribution():
    msgs = []
    seeds, info = select_seeds(COUNT_DF, [], set(), "top_pmic", 5, {"min_net_charge": 1, "max_cys_fraction": 0.15, "max_cys_count": 1}, msgs.append)
    text = " ".join(msgs)
    assert "net charge >= 1: removed 1" in text and "Cys fraction <= 0.15: removed 1" in text and "Cys count <= 1: removed 1" in text and "2 eligible" in text
    assert "length of the 2 eligible seeds: min 10, median 18, max 26" in text
    assert info["seeds_length"] == {"min": 10, "median": 18.0, "max": 26} and info["n_seeds"] == 2 and len(seeds) == 2
    assert "seed length min 10, median 18, max 26" in text
    msgs.clear()
    select_seeds(COUNT_DF, [], set(), "top_pmic", 5, {"max_cys_count": None}, msgs.append)
    assert "Cys count <= None: removed 0 (filter off)" in " ".join(msgs)


def test_select_seeds_logs_the_filter_counts_and_puts_winners_first_unfiltered():
    msgs = []
    used = {"KKKLLLAAAA"}
    winners = ["DDELLLAAAA"]                                   # fails the charge filter, but it is a winner: kept
    seeds, info = select_seeds(FILTER_DF, winners, used, "top_pmic", 3, {"min_net_charge": 1, "max_cys_fraction": 0.15}, msgs.append, loop=2)
    assert seeds == ["DDELLLAAAA", "KKCLLLAAAA", "KCLLLLAAAA"]       # winner first; then the eligible TRAIN seeds not used yet
    text = " ".join(msgs)
    assert "removed 1 with non-canonical" in text and "net charge >= 1: removed 2" in text and "Cys fraction <= 0.15: removed 2" in text and "4 eligible" in text
    assert "1 winners of the previous loop, 2 from TRAIN" in text
    msgs.clear()
    select_seeds(FILTER_DF, [], set(), "top_pmic", 3, {"min_net_charge": None, "max_cys_fraction": None}, msgs.append)
    assert "(filter off)" in " ".join(msgs)


def test_select_seeds_reports_when_the_pool_is_smaller_than_n_seeds():
    msgs = []
    seeds, _ = select_seeds(FILTER_DF, [], set(), "top_pmic", 50, {"min_net_charge": 1}, msgs.append)
    assert len(seeds) < 50 and any("seed pool exhausted" in m for m in msgs)


GOOD = ("def score(row):\n    s = 0.0\n    if not isnan(row['pmic_pred']):\n        s = s + 0.1 * row['pmic_pred']\n"
        "    if not isnan(row['tox_prob']):\n        s = s - row['tox_prob']\n    return s\n")


class ScorerLLM:
    def chat(self, system, user): return GOOD


def test_agent_written_scorer_is_used_and_logged(toy, tmp_path):
    seen = {}
    real = loop_mod.sel.propose_scorer
    def spy(llm, rows, rng, good_rows=None, bad_rows=None, **kw):
        seen["good"], seen["bad"] = good_rows, bad_rows
        return real(llm, rows, rng, good_rows, bad_rows, **kw)
    loop_mod.sel.propose_scorer = spy
    try:
        _, s = run_v1(toy, tmp_path, scorer_llm=ScorerLLM())
    finally:
        loop_mod.sel.propose_scorer = real
    assert s.loc[0, "scorer"] == "agent"
    top = pd.read_csv(tmp_path / "loop1_top5.csv")
    assert np.allclose(top.final_score, 0.1 * top.pmic_pred)                         # tox_prob is NaN here, so only the pMIC term
    hist = json.loads((tmp_path / "loop1_scorer.json").read_text(encoding="utf-8"))["history"]
    assert hist[-1][1] == "accepted"
    assert seen["good"] and seen["bad"] and min(r["pmic_pred"] for r in seen["good"]) > max(r["pmic_pred"] for r in seen["bad"])
    assert all(np.isnan(r["tox_prob"]) for r in seen["good"])                        # reference rows carry every key, NaN when unknown


def test_agent_scorer_that_fails_on_real_rows_falls_back_to_default(toy, tmp_path, monkeypatch):
    monkeypatch.setattr(loop_mod.sel, "propose_scorer", lambda *a, **k: (lambda row: float("nan"), "code", [(0, "accepted", "")]))
    msgs = []
    _, s = run_v1(toy, tmp_path, scorer_llm=object(), log=msgs.append)
    assert s.loc[0, "scorer"] == "default" and any("failed on the shortlist" in m for m in msgs)
    assert pd.read_csv(tmp_path / "loop1_top5.csv").final_score.notna().all()


def test_rejected_agent_scorer_uses_default(toy, tmp_path, monkeypatch):
    monkeypatch.setattr(loop_mod.sel, "propose_scorer", lambda *a, **k: (None, None, [(0, "rejected", "x")] * 3))
    msgs = []
    _, s = run_v1(toy, tmp_path, scorer_llm=object(), log=msgs.append)
    assert s.loc[0, "scorer"] == "default" and any("rejected 3 times" in m for m in msgs)


def test_independent_check_is_reported_and_never_used_for_selection(toy, tmp_path):
    calls = []
    def indep(seqs):
        calls.append(list(seqs)); return [0.5 * len(s) for s in seqs]
    _, s = run_v1(toy, tmp_path, independent=indep)
    top = pd.read_csv(tmp_path / "loop1_top5.csv")
    assert calls == [top.sequence.tolist()]                                         # finalists only
    assert np.allclose(top.indep_pred, [0.5 * len(x) for x in top.sequence])
    assert "mean_indep_pred_top" in s and "spearman_pred_vs_indep_top" in s
    _, base = run_v1(toy, tmp_path / "again")
    assert pd.read_csv(tmp_path / "again" / "loop1_top5.csv").sequence.tolist() == top.sequence.tolist()   # same winners without it


def test_failing_independent_check_does_not_stop_the_loop(toy, tmp_path):
    def boom(seqs): raise RuntimeError("model missing")
    msgs = []
    _, s = run_v1(toy, tmp_path, independent=boom, log=msgs.append)
    assert len(s) == 1 and any("independent predictor failed" in m for m in msgs)
    assert "indep_pred" not in pd.read_csv(tmp_path / "loop1_top5.csv")


def test_non_ascii_chair_text_is_written_as_utf8(toy, tmp_path):
    class Chair:
        def chat(self, s, u): return "meta ≥ 0.5 – “ok” µM"
    run_v1(toy, tmp_path, reviewers={"efficacy": FakeReviewer(0)}, chair=Chair())
    assert (tmp_path / "loop1_meta_review.txt").read_text(encoding="utf-8") == "meta ≥ 0.5 – “ok” µM"


def test_empty_tool_columns_are_announced_and_run_meta_is_written(toy, tmp_path):
    msgs = []
    run_v1(toy, tmp_path, log=msgs.append)
    assert any("amp_prob is empty" in m for m in msgs) and any("tox_prob is empty" in m for m in msgs)
    meta = json.loads((tmp_path / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["version"] == "v1" and meta["n_loops_done"] == 1 and meta["cheap_tools"] == ["ProtParamTool"]
    assert meta["pmic_convention"].startswith("negative log MIC") and any("amp_prob" in m for m in meta["messages"])


# ---------------------------------------------------------------- version "random": the baseline for V2, run through the same loop
class FlatScorer:
    """A fake ESM2: deterministic log-probabilities that depend on the sequence."""
    def logprobs(self, seq):
        import zlib
        return np.log(np.random.default_rng(zlib.crc32(seq.encode())).dirichlet(np.ones(20), size=len(seq)))


def test_random_version_uses_the_same_seeds_and_the_same_mix_as_v2_and_writes_its_own_lineage(toy, tmp_path):
    from ampdesign.generators.esm_lm import RandomEditGenerator, SeedGuidedGenerator, plan_from_candidates, rule_violations
    tr, reg = setup(toy, tmp_path)
    common = dict(regressor=reg, cheap_tools=[ProtParamTool()], expensive_tools=[], reviewers={}, chair=None, train_df=tr, n_loops=1, n_candidates=80,
                  n_keep=4, expensive_top_k=20, n_seeds=6, seed_rule="top_pmic", log=lambda *_: None)
    s2 = run_loop(version="v2", generator=SeedGuidedGenerator(FlatScorer()), out_dir=str(tmp_path / "v2"), **common)
    v2 = pd.read_csv(tmp_path / "v2" / "loop1_candidates.csv")
    rnd = RandomEditGenerator(FlatScorer(), v2[LINEAGE_COLUMNS], random_state=42)
    sr = run_loop(version="random", generator=rnd, out_dir=str(tmp_path / "random"), **common)
    r = pd.read_csv(tmp_path / "random" / "loop1_candidates.csv")
    assert (sr["generated"] == s2["generated"]).all() and len(r) == len(v2) == 80
    assert plan_from_candidates(r) == plan_from_candidates(v2) and set(r["seed"]) == set(v2["seed"])        # same seeds, same singles/doubles per seed
    assert (r["n_mut"] == 2).any() and list(r.columns) == LINEAGE_COLUMNS + ["loop"]
    assert not set(r["sequence"]) & set(tr["sequence"]) and rule_violations(r[LINEAGE_COLUMNS], known=set(tr["sequence"])) == []
    assert r["sequence"].tolist() != v2["sequence"].tolist()
    assert json.loads((tmp_path / "random" / "run_meta.json").read_text(encoding="utf-8"))["version"] == "random"
    assert len(pd.read_csv(tmp_path / "random" / "loop1_top4.csv")) == 4


def test_run_loop_rejects_an_unknown_version(toy, tmp_path):
    import pytest
    with pytest.raises(AssertionError):
        run_v1(toy, tmp_path, version="v3")


def test_v1_loop_draws_from_the_prior_first_and_adds_perturbed_decodes_around_the_winners_in_loop_2(toy, tmp_path):
    from ampdesign.generators.vae import VAEGenerator, VAEParams, fit
    tr, reg = setup(toy, tmp_path)
    p = VAEParams(hidden=32, emb=16, latent=8, batch_size=32, near_fraction=0.5, noise=0.5)
    model, _ = fit(tr.sequence.tolist(), 25, p, device="cpu", log=lambda *_: None)
    gen = VAEGenerator.from_params(model, p)
    msgs = []
    s = run_loop(version="v1", generator=gen, regressor=reg, cheap_tools=[ProtParamTool()], expensive_tools=[], reviewers={}, chair=None, train_df=tr,
                 out_dir=str(tmp_path), n_loops=2, n_candidates=20, n_keep=4, expensive_top_k=10, log=msgs.append)
    drew = [m for m in msgs if "V1 drew" in m]
    assert len(drew) == 2
    assert "0 perturbed around 0 winners" in drew[0]                      # loop 1: prior only
    assert "around 4 winners" in drew[1] and "0 perturbed around 4 winners" not in drew[1]          # loop 2: perturbed decodes around the 4 winners of loop 1
    st = gen.last_stats
    assert st["n_winners_used"] == 4 and st["n_raw_near"] > 0 and st["near_fraction"] == 0.5
    cands = [pd.read_csv(tmp_path / f"loop{k}_top4.csv") for k in (1, 2)]
    assert not set(cands[0].sequence) & set(tr.sequence) and not set(cands[1].sequence) & set(tr.sequence) and not set(cands[0].sequence) & set(cands[1].sequence)
