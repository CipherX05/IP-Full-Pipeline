"""One MAC-AMP round end to end with fake tools and fake reviewers: shortlist, batches of 10, Sc per batch, Stage-0 ranking, outputs."""
import json
import math
import os
import numpy as np
import pandas as pd
import pytest
from ampdesign import macamp_round as mr
from ampdesign.loop import run_loop
from ampdesign.macamp_port import boundary, evaluation_service as es

sig = lambda x: 1 / (1 + math.exp(-x))


class Reg:
    """pMIC from the K+R fraction (same rule as the toy data)."""
    def predict(self, seqs):
        return np.array([4.0 * (s.count("K") + s.count("R")) / len(s) - 2.0 for s in seqs])


def make_seqs(n):
    return [("K" * (i % 8 + 1) + "ACDEFGHILMNPQSTVWY"[: 4 + (i % 7)] + "LV" * (i // 8 + 1)) for i in range(n)]


@pytest.fixture
def evaluator(monkeypatch, tmp_path):
    monkeypatch.setattr(boundary, "molecular_weight", lambda s: 2000.0)
    boundary.set_regressor(Reg())
    # Sb (Macrel) falls with the position in the list so the order by G is controlled; structure/Foldseek are constant
    monkeypatch.setattr(es, "macrel_predict", lambda seqs, model_path=None: [0.9 - 0.01 * (int(s.count("L")) % 5) for s in seqs])
    monkeypatch.setattr(es, "toxinpred3_predict", lambda seqs: [0.2] * len(seqs))
    monkeypatch.setattr(es, "omegafold_predict", lambda seqs, tmp_dir: [0.75] * len(seqs))
    monkeypatch.setattr(es, "foldseek_compare", lambda seqs, ref_pdb_path, tmp_dir, query_pdbs=None: [0.4] * len(seqs))
    ev = es.Evaluator(ref_pdb_path="ref", structure="omegafold", workspace_dir=str(tmp_path / "ws"))
    yield ev
    boundary.set_regressor(None)


def fake_pipeline(sc_by_batch, seen=None):
    """run_pipeline stand-in: returns the Sc given for the call number."""
    calls = []
    def fn(chunk, skip_agents=None, experiment=None, diagnostics=None, agents_override=None, meta=None, **kw):
        k = len(calls); calls.append([p["sequence"] for p in chunk])
        if seen is not None:
            seen.append(chunk)
        if diagnostics is not None:
            diagnostics.update(parse_ok=True, responders={"EFF": 3}, gamma={"EFF": 1.0}, penalty_applied=False, components={"EFF": 0.0},
                               ac_raw="raw", ac_formatted="formatted")
        return f"comment{k}", sc_by_batch[k], {"Qwen 1": "a", "Qwen 2": "b", "Qwen 3": "c"}
    fn.calls = calls
    return fn


def train_df(seqs):
    return pd.DataFrame({"sequence": seqs, "pMIC": np.linspace(-3, 2, len(seqs))})


def run(evaluator, tmp_path, cands, **kw):
    pl = kw.pop("run_pipeline_fn", None) or fake_pipeline([0.0] * 50)
    # batch_seed=None: the older tests below reason about batches cut in pre-score order; the shuffle has its own tests
    args = dict(evaluator=evaluator, regressor=Reg(), train_df=train_df(["AAAAAAAA", "CCCCCCCCC", "DDDDDDDD"]), out_dir=str(tmp_path / "out"),
                n_keep=5, expensive_top_k=25, batch_size=10, agents=({}, None), run_pipeline_fn=pl, batch_seed=None, log=lambda *_: None)
    args.update(kw)
    return mr.run_macamp_round(cands, **args), pl


def test_round_shapes_batches_and_outputs(evaluator, tmp_path):
    cands = make_seqs(40)
    (short, top), pl = run(evaluator, tmp_path, cands)
    assert len(short) == 25 and len(top) == 5
    assert [len(c) for c in pl.calls] == [10, 10, 5]                         # shortlist cut into batches of 10, best G first
    assert short.sort_values("batch")["batch"].tolist() == [0] * 10 + [1] * 10 + [2] * 5
    for f in ("round1_scored.csv", "round1_shortlist.csv", "round1_top5.csv", "round1_summary.json", "round1_batch0.json", "round1_batch2.json"):
        assert os.path.exists(tmp_path / "out" / f), f
    scored = pd.read_csv(tmp_path / "out" / "round1_scored.csv")
    assert len(scored) == 40 and scored["shortlisted"].sum() == 25
    assert scored["G_pre"].is_monotonic_decreasing                             # pre-score order = shortlist order
    b0 = json.load(open(tmp_path / "out" / "round1_batch0.json"))
    assert b0["reviewer_outputs"] == {"Qwen 1": "a", "Qwen 2": "b", "Qwen 3": "c"} and b0["Sc"] == 0.0 and b0["area_chair_raw"] == "raw"


def test_stage0_score_per_peptide_and_batch_effect(evaluator, tmp_path):
    """Batch 0 gets Sc = -1, batch 1 gets Sc = +1: a peptide with a lower G in batch 1 can outrank a higher-G peptide in batch 0."""
    cands = make_seqs(40)
    (short, top), _ = run(evaluator, tmp_path, cands, run_pipeline_fn=fake_pipeline([-1.0, 1.0, 0.0]), expensive_top_k=25)
    r = short.set_index("sequence")
    for seq, row in r.iterrows():
        g = sig(6 * (0.5 * (row["Sc"] + 1) - 0.52))
        assert row["g"] == pytest.approx(g)
        assert row["r"] == pytest.approx(min(1.0, math.sqrt(row["Sa"]) * math.sqrt(row["Sb"]) * g))        # r = sqrt(Sa) * sqrt(Sb) * g
    assert set(short.loc[short["batch"] == 0, "Sc"]) == {-1.0} and set(short.loc[short["batch"] == 1, "Sc"]) == {1.0}
    # within a batch the order is by G alone
    for b in (0, 1, 2):
        sub = short[short["batch"] == b].sort_values("rank")
        assert sub["G"].is_monotonic_decreasing
    # across batches Sc decides: every member of the +1 batch beats every member of the -1 batch here
    assert short[short["batch"] == 1]["rank"].max() < short[short["batch"] == 0]["rank"].min()
    assert top["batch"].tolist()[:5] == [1] * 5 and (top["rank"] == range(1, 6)).all()


def test_sa_uses_the_converted_mic(evaluator, tmp_path):
    (short, _), _ = run(evaluator, tmp_path, make_seqs(12), expensive_top_k=12)
    row = short.iloc[0]
    pmic = Reg().predict([row["sequence"]])[0]
    mic = 10 ** (-pmic) * 2000.0 / 1000.0                                       # MW forced to 2000 above
    assert row["mic_ug_ml"] == pytest.approx(mic) and row["Sa"] == pytest.approx(1 / (1 + mic))


def test_failed_tool_values_become_null_for_the_reviewers_but_stay_visible_in_the_table(evaluator, monkeypatch, tmp_path):
    monkeypatch.setattr(es, "toxinpred3_predict", lambda seqs: json.dumps({"toxinpred3_predict": []}))       # a failing tool
    monkeypatch.setattr(es, "foldseek_compare", lambda seqs, ref_pdb_path, tmp_dir, query_pdbs=None: (_ for _ in ()).throw(FileNotFoundError("foldseek")))
    seen = []
    (short, _), _ = run(evaluator, tmp_path, make_seqs(12), expensive_top_k=12, run_pipeline_fn=fake_pipeline([0.0] * 5, seen))
    chunk = seen[0]
    assert all(p["toxicity_score"] is None and p["similarity_score"] is None for p in chunk)                 # null, as the prompt promises
    assert all(p["amp_score"] is not None and p["plddt_score"] == 0.75 for p in chunk)
    assert (short["toxicity"] == -1.0).all() and short["tox_failed"].all() and short["sim_failed"].all()     # raw sentinel + flag in the table
    summary = json.load(open(tmp_path / "out" / "round1_summary.json"))
    assert summary["failed"]["toxinpred3"] == 12 and summary["failed"]["foldseek"] == 12 and summary["failed"]["macrel"] == 0


def test_a_failed_reviewer_or_area_chair_is_flagged_in_the_batch_file_the_summary_and_the_log(evaluator, tmp_path):
    def failing(chunk, skip_agents=None, experiment=None, diagnostics=None, agents_override=None, meta=None, **kw):
        diagnostics.update(parse_ok=True, responders={"EFF": 1}, gamma={"EFF": 1.0}, penalty_applied=False, components={"EFF": 0.0},
                           ac_raw="GenAI did not provide a comment", ac_formatted="x")
        return "c", 0.1, {"Qwen": "[EFF:] fine", "Gemini": "GenAI did not provide a comment"}
    logs = []
    run(evaluator, tmp_path, make_seqs(12), expensive_top_k=12, run_pipeline_fn=failing, log=logs.append)
    b0 = json.load(open(tmp_path / "out" / "round1_batch0.json"))
    assert b0["reviewers_failed"] == ["Gemini"] and b0["area_chair_failed"] is True and b0["reviewers"] == ["Qwen", "Gemini"]
    s = json.load(open(tmp_path / "out" / "round1_summary.json"))
    assert s["llm_failures"] == {"batches_with_failed_reviewer": 2, "batches_with_failed_area_chair": 2}
    assert any(m.startswith("WARNING round 1 batch 0") and "Area Chair" in m for m in logs)


def test_healthy_batches_report_no_llm_failures(evaluator, tmp_path):
    logs = []
    run(evaluator, tmp_path, make_seqs(12), expensive_top_k=12, log=logs.append)
    s = json.load(open(tmp_path / "out" / "round1_summary.json"))
    assert s["llm_failures"] == {"batches_with_failed_reviewer": 0, "batches_with_failed_area_chair": 0}
    assert not any("WARNING" in m for m in logs)


def test_the_toxinpred3_value_is_written_to_every_output_table(evaluator, tmp_path):
    """Stage 0 does not use toxicity, so it must at least always be visible (a hard filter is a later decision)."""
    (short, top), _ = run(evaluator, tmp_path, make_seqs(20), expensive_top_k=12)
    for f in ("round1_scored.csv", "round1_shortlist.csv", "round1_top5.csv"):
        t = pd.read_csv(tmp_path / "out" / f)
        assert "toxicity" in t and t["toxicity"].notna().all() and (t["toxicity"] == 0.2).all() and "tox_failed" in t, f
    assert "toxicity" in short and "toxicity" in top


# ---------------------------------------------------------------- batch composition (27 Oct 2026)
def batch_recorder():
    """Fake pipeline that records each chunk and gives batch k the Sc 0.1 * (k + 1), so a wrong peptide <-> batch mapping would show."""
    seen = []
    def fn(chunk, skip_agents=None, experiment=None, diagnostics=None, agents_override=None, meta=None, **kw):
        k = len(seen)
        seen.append([p["sequence"] for p in chunk])
        diagnostics.update(parse_ok=True, responders={"EFF": 2}, gamma={"EFF": 1.0}, penalty_applied=False, components={"EFF": 0.0},
                           ac_raw="raw", ac_formatted="formatted")
        return f"comment{k}", round(0.1 * (k + 1), 3), {"Qwen": "a", "Gemini": "b"}
    fn.seen = seen
    return fn


def test_the_shortlist_is_shuffled_before_batching_and_every_peptide_gets_its_own_batch_score(evaluator, tmp_path):
    pl = batch_recorder()
    (short, top), _ = run(evaluator, tmp_path, make_seqs(40), expensive_top_k=25, batch_seed=7, run_pipeline_fn=pl)
    scored = pd.read_csv(tmp_path / "out" / "round1_scored.csv")
    prescore_order = scored["sequence"].tolist()[:25]                          # shortlist in pre-score order (best G first)
    assert [len(c) for c in pl.seen] == [10, 10, 5]
    assert sorted(x for c in pl.seen for x in c) == sorted(prescore_order)     # every shortlisted peptide reviewed exactly once
    assert pl.seen[0] != prescore_order[:10] and set(pl.seen[0]) != set(prescore_order[:10])      # NOT the ten best together
    # mapping back: each peptide in the table carries the batch it was really reviewed in, and that batch's Sc
    for b, chunk in enumerate(pl.seen):
        rows = short[short["batch"] == b]
        assert set(rows["sequence"]) == set(chunk) and (rows["Sc"] == round(0.1 * (b + 1), 3)).all()
    # the batch file lists the pre-score rank of each member, in the order the reviewers saw them
    for b, chunk in enumerate(pl.seen):
        note = json.load(open(tmp_path / "out" / f"round1_batch{b}.json"))
        assert note["sequences"] == chunk and [prescore_order[i - 1] for i in note["prescore_ranks"]] == chunk
    assert json.load(open(tmp_path / "out" / "round1_summary.json"))["batch_seed"] == 7


def test_the_batch_shuffle_is_seeded_and_can_be_switched_off(evaluator, tmp_path):
    def batches(seed, sub):
        pl = batch_recorder()
        run(evaluator, tmp_path / sub, make_seqs(40), expensive_top_k=25, batch_seed=seed, run_pipeline_fn=pl)
        return pl.seen
    a, b, c = batches(7, "a"), batches(7, "b"), batches(8, "c")
    assert a == b and a != c                                                    # same seed -> same batches; another seed -> other batches
    none = batches(None, "d")
    scored = pd.read_csv(tmp_path / "d" / "out" / "round1_scored.csv")
    assert none[0] == scored["sequence"].tolist()[:10]                          # None keeps the pre-score order (the old behaviour)


def test_batch_shuffle_is_on_by_default_with_seed_42():
    import inspect
    assert inspect.signature(mr.run_macamp_round).parameters["batch_seed"].default == 42


def test_the_log_says_how_many_peptides_had_no_similarity(evaluator, monkeypatch, tmp_path):
    logs = []
    run(evaluator, tmp_path / "ok", make_seqs(12), expensive_top_k=12, log=logs.append)                  # similarity present (0.4 for all)
    assert any("similarity not available for 0 of 12" in m and "Foldseek" not in m for m in logs)
    assert json.load(open(tmp_path / "ok" / "out" / "round1_summary.json"))["no_similarity"] == 0
    monkeypatch.setattr(es, "foldseek_compare", lambda seqs, ref_pdb_path, tmp_dir, query_pdbs=None: (_ for _ in ()).throw(FileNotFoundError("foldseek")))
    logs.clear()
    run(evaluator, tmp_path / "bad", make_seqs(12), expensive_top_k=12, log=logs.append)
    assert any("similarity not available for 12 of 12" in m and "Foldseek missing or failed" in m for m in logs)
    assert json.load(open(tmp_path / "bad" / "out" / "round1_summary.json"))["no_similarity"] == 12
    assert [json.load(open(tmp_path / "bad" / "out" / f"round1_batch{b}.json"))["no_similarity"] for b in (0, 1)] == [10, 2]


# ---------------------------------------------------------------- review_repeats (28 Oct 2026)
def test_review_repeats_default_is_one_review_and_the_faithful_batch_file(evaluator, tmp_path):
    import inspect
    assert inspect.signature(mr.run_macamp_round).parameters["review_repeats"].default == 1
    pl = batch_recorder()
    (short, _), _ = run(evaluator, tmp_path, make_seqs(25), run_pipeline_fn=pl)
    assert len(pl.seen) == 3                                                    # one call per batch
    b0 = json.load(open(tmp_path / "out" / "round1_batch0.json"))
    assert b0["review_repeats"] == 1 and b0["Sc_repeats"] == [b0["Sc"]] and "repeats" not in b0 and "Sc_sd" not in b0
    assert json.load(open(tmp_path / "out" / "round1_summary.json"))["review_repeats"] == 1


def test_review_repeats_reviews_each_batch_n_times_and_uses_the_mean(evaluator, tmp_path):
    seen = []
    scs = iter([0.1, 0.2, 0.3, 0.5, 0.7, 0.9, -0.2, 0.0, 0.2])                  # 3 batches x 3 reviews, in call order
    def pipe(chunk, skip_agents=None, experiment=None, diagnostics=None, agents_override=None, meta=None, **kw):
        seen.append(([p["sequence"] for p in chunk], dict(meta)))
        sc = next(scs)
        diagnostics.update(parse_ok=True, responders={"EFF": 2, "Safe": 2}, gamma={"EFF": 1.0, "Safe": 1.0}, penalty_applied=False,
                           components={"EFF": sc, "Safe": sc + 0.1}, ac_raw=f"raw{sc}", ac_formatted="f")
        return f"comment{sc}", sc, {"Qwen": f"q{sc}", "Gemini": f"g{sc}"}
    (short, _), _ = run(evaluator, tmp_path, make_seqs(25), expensive_top_k=25, run_pipeline_fn=pipe, review_repeats=3)
    assert len(seen) == 9 and [m["repeat"] for _, m in seen] == [0, 1, 2] * 3
    for k in range(3):                                                          # all three reviews of a batch see exactly the same peptides, in the same order
        assert seen[3 * k][0] == seen[3 * k + 1][0] == seen[3 * k + 2][0]
    want = {0: np.mean([0.1, 0.2, 0.3]), 1: np.mean([0.5, 0.7, 0.9]), 2: np.mean([-0.2, 0.0, 0.2])}
    for b, sc in want.items():
        rows = short[short["batch"] == b]
        assert len(rows) in (10, 5) and (rows["Sc"] - sc).abs().max() < 1e-12                 # the table carries the MEAN
        j = json.load(open(tmp_path / "out" / f"round1_batch{b}.json"))
        assert j["Sc"] == pytest.approx(sc) and j["review_repeats"] == 3
        assert j["Sc_repeats"] == [[0.1, 0.2, 0.3], [0.5, 0.7, 0.9], [-0.2, 0.0, 0.2]][b]    # every Sc is stored
        assert j["Sc_sd"] == pytest.approx(float(np.std(j["Sc_repeats"], ddof=1)))
        assert len(j["repeats"]) == 3 and [r["Sc"] for r in j["repeats"]] == j["Sc_repeats"]
        assert [r["reviewer_outputs"]["Qwen"] for r in j["repeats"]] == [f"q{x}" for x in j["Sc_repeats"]]      # each review kept in full
        assert j["reviewer_outputs"]["Qwen"] == j["repeats"][0]["reviewer_outputs"]["Qwen"]                    # top-level fields = review 1
        assert j["components"]["EFF"] == pytest.approx(sc) and j["responders"] == {"EFF": 2, "Safe": 2}
    s = json.load(open(tmp_path / "out" / "round1_summary.json"))
    assert s["review_repeats"] == 3 and [bt["Sc_repeats"] for bt in s["batches"]][0] == [0.1, 0.2, 0.3]


def test_review_repeats_with_fake_llm_agents_through_the_real_run_pipeline(evaluator, tmp_path):
    """Fake reviewers / chair behind the real run_pipeline: every repeat is a fresh call of every agent, and Sc is the mean of the hand-computed values."""
    from test_macamp_area_chair import chair, rev
    class Cycle:
        def __init__(self, *texts): self.texts, self.calls = list(texts), 0
        def generate_response(self, prompt, meta=None):
            t = self.texts[self.calls % len(self.texts)]
            self.calls += 1
            return t
    class Chair:
        def __init__(self): self.calls = 0
        def synthesize_and_score(self, evaluations, meta=None):
            self.calls += 1
            return chair("none", "none", "none", "none")
    qwen, gem, ch = Cycle(rev(.2, .2, .2, .2), rev(.6, .6, .6, .6), rev(.1, .1, .1, .1)), Cycle(rev(.4, .4, .4, .4)), Chair()
    (short, _), _ = run(evaluator, tmp_path, make_seqs(10), expensive_top_k=10, review_repeats=3, run_pipeline_fn=mr.run_pipeline,
                        agents=({"Qwen": qwen, "Gemini": gem}, ch))
    assert (qwen.calls, gem.calls, ch.calls) == (3, 3, 3)                       # one batch, three reviews: three fresh calls of every agent
    j = json.load(open(tmp_path / "out" / "round1_batch0.json"))
    assert j["Sc_repeats"] == pytest.approx([0.3, 0.5, 0.25])                    # (Qwen + Gemini) / 2 in each review: no penalty with two reviewers
    assert j["Sc"] == pytest.approx(np.mean([0.3, 0.5, 0.25])) and (short["Sc"] - j["Sc"]).abs().max() < 1e-9
    assert j["responders"] == {"EFF": 2, "Safe": 2, "DevStruct": 2, "Orig": 2} and j["penalty_applied"] is False


def test_a_failed_chair_in_one_review_is_flagged_and_named(evaluator, tmp_path):
    calls = []
    def pipe(chunk, skip_agents=None, experiment=None, diagnostics=None, agents_override=None, meta=None, **kw):
        k = len(calls); calls.append(k)
        bad = k == 1
        diagnostics.update(parse_ok=True, responders={"EFF": 2}, gamma={"EFF": 1.0}, penalty_applied=False, components={"EFF": 0.0},
                           ac_raw="GenAI did not provide a comment" if bad else "raw", ac_formatted="x")
        return "c", 0.1, {"Qwen": "a", "Gemini": "b"}
    logs = []
    run(evaluator, tmp_path, make_seqs(10), expensive_top_k=10, review_repeats=3, run_pipeline_fn=pipe, log=logs.append)
    j = json.load(open(tmp_path / "out" / "round1_batch0.json"))
    assert j["area_chair_failed"] is True and [r["area_chair_failed"] for r in j["repeats"]] == [False, True, False]
    assert any(m.startswith("WARNING round 1 batch 0") and "in review [2] of 3" in m for m in logs)
    assert json.load(open(tmp_path / "out" / "round1_summary.json"))["llm_failures"]["batches_with_failed_area_chair"] == 1


@pytest.mark.parametrize("bad", [0, -1, 1.5, "2"])
def test_review_repeats_must_be_an_integer_of_at_least_one(evaluator, tmp_path, bad):
    with pytest.raises(ValueError, match="review_repeats"):
        run(evaluator, tmp_path, make_seqs(10), review_repeats=bad)


# ---------------------------------------------------------------- tox_flag and tox_filter (27 Oct 2026)
def toxic_if_even_L(seqs):
    return [0.9 if s.count("L") % 2 == 0 else 0.1 for s in seqs]


def test_tox_flag_is_in_every_table_and_follows_the_threshold(evaluator, monkeypatch, tmp_path):
    monkeypatch.setattr(es, "toxinpred3_predict", toxic_if_even_L)
    (short, top), _ = run(evaluator, tmp_path, make_seqs(30), expensive_top_k=20)
    for f in ("round1_scored.csv", "round1_shortlist.csv", "round1_top5.csv"):
        t = pd.read_csv(tmp_path / "out" / f)
        assert "tox_flag" in t and t["tox_flag"].notna().all(), f
        assert (t["tox_flag"].astype(bool) == (t["toxicity"] >= 0.38)).all(), f
    assert short["tox_flag"].any() and not short["tox_flag"].all()               # both kinds exist, so the check above means something
    (hi, _), _ = run(evaluator, tmp_path / "hi", make_seqs(30), expensive_top_k=20, tox_flag_threshold=0.95)
    (lo, _), _ = run(evaluator, tmp_path / "lo", make_seqs(30), expensive_top_k=20, tox_flag_threshold=0.05)
    assert not hi["tox_flag"].any() and lo["tox_flag"].all()


def test_a_failed_toxinpred3_call_gives_no_flag_not_a_false_flag(evaluator, monkeypatch, tmp_path):
    monkeypatch.setattr(es, "toxinpred3_predict", lambda seqs: json.dumps({"toxinpred3_predict": []}))
    (short, top), _ = run(evaluator, tmp_path, make_seqs(12), expensive_top_k=12, tox_filter=True)
    assert short["tox_flag"].isna().all() and short["tox_failed"].all()
    t = pd.read_csv(tmp_path / "out" / "round1_top5.csv")
    assert t["tox_flag"].isna().all()                                            # empty in the CSV
    assert len(top) == 5                                                         # the filter does not remove peptides it knows nothing about
    s = json.load(open(tmp_path / "out" / "round1_summary.json"))["tox"]
    assert s["flagged_in_shortlist"] == 0 and s["failed_in_top"] == 5 and s["removed_by_filter"] == 0


def test_tox_filter_is_off_by_default_and_leaves_the_ranking_alone(evaluator, monkeypatch, tmp_path):
    import inspect
    assert inspect.signature(mr.run_macamp_round).parameters["tox_filter"].default is False
    monkeypatch.setattr(es, "toxinpred3_predict", toxic_if_even_L)
    (short, top), _ = run(evaluator, tmp_path, make_seqs(30), expensive_top_k=20)
    assert top["sequence"].tolist() == short["sequence"].head(5).tolist()       # plain top-N of the MAC-AMP ranking
    assert top["tox_flag"].astype(bool).any()                                    # and it does contain flagged peptides (precondition of the next test)
    s = json.load(open(tmp_path / "out" / "round1_summary.json"))["tox"]
    assert s["filter"] is False and s["removed_by_filter"] == 0 and s["flagged_in_top"] == int(top["tox_flag"].astype(bool).sum())


def test_tox_filter_removes_flagged_peptides_from_the_top_only(evaluator, monkeypatch, tmp_path):
    monkeypatch.setattr(es, "toxinpred3_predict", toxic_if_even_L)
    (short_off, top_off), _ = run(evaluator, tmp_path / "off", make_seqs(30), expensive_top_k=20)
    (short_on, top_on), _ = run(evaluator, tmp_path / "on", make_seqs(30), expensive_top_k=20, tox_filter=True)
    assert short_on["sequence"].tolist() == short_off["sequence"].tolist()      # the ranking itself is identical
    assert short_on["rank"].tolist() == short_off["rank"].tolist()
    assert len(top_on) == 5 and not top_on["tox_flag"].astype(bool).any()
    expected = short_off[~short_off["tox_flag"].astype(bool)].head(5)             # the next best unflagged peptides take the places
    assert top_on["sequence"].tolist() == expected["sequence"].tolist()
    assert top_on["rank"].tolist() == expected["rank"].tolist() and top_on["rank"].max() > 5       # faithful rank kept, so it has gaps
    s = json.load(open(tmp_path / "on" / "out" / "round1_summary.json"))["tox"]
    assert s["filter"] is True and s["removed_by_filter"] == int(top_off["tox_flag"].astype(bool).sum()) > 0
    assert not pd.read_csv(tmp_path / "on" / "out" / "round1_top5.csv")["tox_flag"].astype(bool).any()       # also in the file


def test_the_default_flag_threshold_is_the_one_the_ported_toxinpred3_function_uses():
    import inspect
    assert inspect.signature(es.toxinpred3_predict).parameters["threshold"].default == mr.DEFAULT_TOX_FLAG_THRESHOLD == 0.38
    assert inspect.signature(mr.run_macamp_round).parameters["tox_flag_threshold"].default == 0.38


def test_review_off_ranks_by_g_alone_and_says_so(evaluator, tmp_path):
    (short, top), pl = run(evaluator, tmp_path, make_seqs(20), review=False, expensive_top_k=20)
    assert pl.calls == [] and (short["scoring"] == "G_only").all() and short["Sc"].isna().all()
    assert short["r"].tolist() == pytest.approx(short["G"].clip(upper=1.0).tolist()) and short["G"].is_monotonic_decreasing


def test_candidates_are_deduplicated_and_ties_are_deterministic(evaluator, tmp_path):
    cands = make_seqs(10)
    (a, _), _ = run(evaluator, tmp_path / "a", cands + cands[:3], expensive_top_k=10)
    (b, _), _ = run(evaluator, tmp_path / "b", list(reversed(cands)), expensive_top_k=10)
    assert len(a) == 10 and a["sequence"].tolist() == b["sequence"].tolist()


def test_toxicity_and_structure_do_not_change_the_order_inside_a_batch(evaluator, monkeypatch, tmp_path):
    """Upstream's Stage 0 uses only Sa, Sb and the batch's Sc. Toxic or badly-folded peptides are ranked by G like any other (they only reach
    the score through the reviewers' Sc). This test pins that property down."""
    cands = make_seqs(10)
    (base, _), _ = run(evaluator, tmp_path / "a", cands, expensive_top_k=10)
    monkeypatch.setattr(es, "toxinpred3_predict", lambda seqs: [0.99 if i % 2 else 0.01 for i in range(len(seqs))])
    monkeypatch.setattr(es, "omegafold_predict", lambda seqs, tmp_dir: [0.2 if i % 2 else 0.9 for i in range(len(seqs))])
    (other, _), _ = run(evaluator, tmp_path / "b", cands, expensive_top_k=10)
    assert base["sequence"].tolist() == other["sequence"].tolist()


# ---------------------------------------------------------------- templates for Foldseek
def test_templates_are_the_most_potent_training_peptides(monkeypatch, tmp_path):
    from ampdesign.macamp_port import esmfold_structure as ef
    df = pd.DataFrame({"sequence": [f"AAAAA{c}" for c in "CDEFGHIKLMNP"], "pMIC": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11.0]})
    asked = {}
    def fake_predict(seqs, tmp_dir):
        asked["seqs"] = list(seqs)
        for i in range(len(seqs)):
            os.makedirs(os.path.dirname(ef.pdb_path(tmp_dir, i)), exist_ok=True)
            open(ef.pdb_path(tmp_dir, i), "w").write(f"pdb {i}")
        return [0.8] * len(seqs)
    monkeypatch.setattr(ef, "esmfold_predict", fake_predict)
    ref = mr.build_template_structures(df, str(tmp_path), n=10)
    assert asked["seqs"] == [f"AAAAA{c}" for c in "PNMLKIHGFE"]               # highest pMIC first (higher = more potent)
    assert sorted(os.listdir(ref)) == sorted([f"template_{i:02d}.pdb" for i in range(1, 11)] + ["templates.csv"])
    t = pd.read_csv(os.path.join(ref, "templates.csv"))
    assert t["pMIC"].tolist() == [11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0]


def test_missing_template_structures_are_an_error(monkeypatch, tmp_path):
    from ampdesign.macamp_port import esmfold_structure as ef
    monkeypatch.setattr(ef, "esmfold_predict", lambda seqs, tmp_dir: [0.0] * len(seqs))      # nothing written
    df = pd.DataFrame({"sequence": ["AAAAAC", "AAAAAD"], "pMIC": [1.0, 2.0]})
    with pytest.raises(RuntimeError, match="template structures"):
        mr.build_template_structures(df, str(tmp_path), n=2)


# ---------------------------------------------------------------- the loop hook
class Gen:
    def __init__(self): self.calls = []
    def generate(self, n_target, winners=None, known=None):
        k = len(self.calls)
        self.calls.append(list(winners or []))
        return [f"{'K' * (i % 5 + 1)}{'ACDEFG'[: i % 6 + 1]}{'LV' * (i // 6 + 2)}" for i in range(k * n_target, (k + 1) * n_target)]   # new peptides every call


def test_loop_uses_the_macamp_round_when_given(evaluator, tmp_path):
    gen, reg = Gen(), Reg()
    rf = mr.make_round_fn(evaluator=evaluator, regressor=reg, train_df=train_df(["AAAAAAAA", "CCCCCCCCC"]), out_dir=str(tmp_path / "r"), n_keep=4,
                          expensive_top_k=12, batch_size=10, agents=({}, None), run_pipeline_fn=fake_pipeline([0.0] * 20), log=lambda *_: None)
    s = run_loop(version="v1", generator=gen, regressor=reg, cheap_tools=[], expensive_tools=[], reviewers={}, chair=None,
                 train_df=train_df(["AAAAAAAA", "CCCCCCCCC"]), out_dir=str(tmp_path / "loop"), n_loops=2, n_candidates=30, n_keep=4,
                 round_fn=rf, log=lambda *_: None)
    assert len(s) == 2 and (s["scorer"] == "macamp_stage0").all() and "mean_r_top" in s
    assert gen.calls[0] == [] and len(gen.calls[1]) == 4                       # winners of round 1 fed back to the generator, as before
    assert os.path.exists(tmp_path / "r" / "round1_top4.csv") and os.path.exists(tmp_path / "r" / "round2_top4.csv")
    assert not os.path.exists(tmp_path / "loop" / "loop1_top4.csv")           # the placeholder-weight path was not used
    assert {"seconds_generate", "seconds_round", "seconds"} <= set(s.columns) and (s["seconds_round"] >= 0).all()                  # stage timings
    meta = json.load(open(tmp_path / "loop" / "run_meta.json"))
    assert [x["loop"] for x in meta["stage_seconds"]] == [1, 2] and all({"generate_seeds_and_candidates", "round_all_stages"} <= set(x) for x in meta["stage_seconds"])


# ---------------------------------------------------------------- stage timings and the config-driven round builder
def test_round_summary_has_stage_timings_and_every_batch_has_its_seconds(evaluator, tmp_path):
    run(evaluator, tmp_path, make_seqs(40))
    s = json.load(open(tmp_path / "out" / "round1_summary.json"))
    assert set(s["seconds_stage"]) == {"cheap_tools_all_candidates", "structure_tools_shortlist", "llm_review", "scoring_and_writing"}
    assert all(v >= 0 for v in s["seconds_stage"].values()) and s["seconds"] >= sum(s["seconds_stage"].values()) - 0.2
    assert set(s["tool_timings"]) == {"cheap", "structure"} and {"ToxinPred3", "Macrel"} <= set(s["tool_timings"]["cheap"])
    assert len(s["batches"]) == 3 and all(b["seconds"] >= 0 for b in s["batches"])


def test_round_fn_from_config_passes_the_config_through(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(mr, "build_template_structures", lambda df, out_dir, n, structure: seen.update(templates=(n, structure)) or str(tmp_path / "refs"))
    monkeypatch.setattr(mr, "Evaluator", lambda **kw: seen.update(evaluator=kw) or "EV")
    monkeypatch.setattr(mr, "make_round_fn", lambda **kw: seen.update(round=kw) or "RF")
    monkeypatch.setenv("AMP_TEST_TOOL_PATH", "keep-me")                                                  # an existing variable is not overwritten
    cfg = {"loop": {"n_keep": 20, "expensive_top_k": 100},
           "macamp": {"structure": "esmfold", "n_templates": 10, "review_batch_size": 10, "experiment": "qwen_gemini_reviewers_gemini_ac", "qwen_tag": "qwen3.5:9b",
                      "gemini_model": "gemini-2.5-flash", "rescore_reviewer_scores": True, "batch_shuffle_seed": 42, "review_repeats": 2,
                      "tox_flag_threshold": 0.38, "tox_filter": False, "ollama": {"think": False}, "env": {"AMP_TEST_TOOL_PATH": "overwritten", "AMP_TEST_NEW": "x"}}}
    fn, setup = mr.round_fn_from_config(cfg, train_df(["AAAAAAAA", "CCCCCCCCC"]), Reg(), str(tmp_path / "o"))
    assert fn == "RF" and "template_structures" in setup and seen["templates"] == (10, "esmfold")
    r = seen["round"]
    assert r["review_repeats"] == 2 and r["n_keep"] == 20 and r["expensive_top_k"] == 100 and r["batch_size"] == 10 and r["review"] is True
    assert r["experiment"] == "qwen_gemini_reviewers_gemini_ac" and r["local_models"] == {"qwen": "qwen3.5:9b"} and r["gemini_model"] == "gemini-2.5-flash"
    assert r["rescore"] is True and r["batch_seed"] == 42 and r["local_options"]["think"] is False and seen["evaluator"]["structure"] == "esmfold"
    assert os.environ["AMP_TEST_TOOL_PATH"] == "keep-me" and os.environ["AMP_TEST_NEW"] == "x"
    monkeypatch.delenv("AMP_TEST_NEW")


# ---------------------------------------------------------------- V2 and the random baseline through the MAC-AMP round, and the summary script on their files
def _summarizer():
    import importlib.util
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", "summarize_v2_vs_random.py")
    spec = importlib.util.spec_from_file_location("summarize_v2_vs_random", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def test_variance_decomposition_matches_a_hand_calculation():
    mod = _summarizer()
    df = pd.DataFrame({"seed": ["A", "A", "B", "B"], "pmic_pred": [1.0, 3.0, 5.0, 9.0]})
    vd = mod.variance_decomposition(df)
    assert vd["ss_total"] == pytest.approx(35.0) and vd["ss_between"] == pytest.approx(25.0) and vd["ss_within"] == pytest.approx(10.0)
    assert vd["share_between"] == pytest.approx(25 / 35) and vd["share_within"] == pytest.approx(10 / 35) and vd["n_groups"] == 2
    assert vd["sd_within_pooled"] == pytest.approx(math.sqrt(10 / 2)) and vd["mean_within_group_range"] == pytest.approx(3.0)
    assert mod.variance_decomposition(pd.DataFrame({"seed": ["A"] * 3 + ["B"] * 3, "pmic_pred": [1, 1, 1, 2, 2, 2.0]}))["share_between"] == pytest.approx(1.0)


def test_v2_and_random_arms_run_through_the_round_and_the_summary_script_reads_their_files(evaluator, tmp_path):
    import zlib
    from ampdesign.generators.esm_lm import RandomEditGenerator, SeedGuidedGenerator

    class Flat:
        def logprobs(self, seq):
            return np.log(np.random.default_rng(zlib.crc32(seq.encode())).dirichlet(np.ones(20), size=len(seq)))

    train = pd.DataFrame({"sequence": make_seqs(30), "pMIC": np.linspace(-3, 2, 30)})

    def arm(version, gen, name):
        d = str(tmp_path / name)
        rf = mr.make_round_fn(evaluator=evaluator, regressor=Reg(), train_df=train, out_dir=d, n_keep=5, expensive_top_k=25, batch_size=10, agents=({}, None),
                              run_pipeline_fn=fake_pipeline([0.1, 0.3, -0.2, 0.0, 0.4, 0.2]), review_repeats=2, log=lambda *_: None)
        run_loop(version=version, generator=gen, regressor=Reg(), cheap_tools=[], expensive_tools=[], reviewers={}, chair=None, train_df=train, out_dir=d,
                 n_loops=1, n_candidates=100, n_keep=5, expensive_top_k=25, n_seeds=8, seed_rule="top_pmic", round_fn=rf, log=lambda *_: None)
        return d

    d2 = arm("v2", SeedGuidedGenerator(Flat()), "v2")
    v2 = pd.read_csv(os.path.join(d2, "loop1_candidates.csv"))
    assert (v2["n_mut"] == 1).sum() == 72 and (v2["n_mut"] == 2).sum() == 28
    dr = arm("random", RandomEditGenerator(Flat(), v2, random_state=42), "random")
    mod = _summarizer()
    out = str(tmp_path / "summary")
    js = mod.summarize(train, Reg(), d2, dr, out)
    text = open(os.path.join(out, "summary_v2_vs_random.md"), encoding="utf-8").read()
    for needle in ("## V2 arm", "## Random arm", "### Top 20", "Sc per review batch", "Time per stage", "Side by side", "between seed families", "do not support a claim"):
        assert needle in text, needle
    assert js["V2"]["candidates"] == {"total": 100, "singles": 72, "doubles": 28, "seeds": 8, "shortlisted": 25}
    assert js["Random"]["candidates"] == js["V2"]["candidates"]                                  # same budget and mix
    assert js["V2"]["batches"]["n_batches"] == 3 and len(js["V2"]["batches"]["per_batch"]) == 3
    assert js["V2"]["batches"]["mean_abs_diff_between_repeats"] == pytest.approx(np.mean([abs(0.1 - 0.3), abs(-0.2 - 0.0), abs(0.4 - 0.2)]))
    for arm_name in ("V2", "Random"):
        vd = js["variance"][arm_name]["decomposition"]
        assert vd["n"] == 100 and vd["n_groups"] == 8 and vd["share_between"] + vd["share_within"] == pytest.approx(1.0)
        assert set(js["variance"][arm_name]["delta_vs_seed"]) == {"single", "double", "all"}
        assert js[arm_name]["top20_by_seed"]["counts"] and sum(js[arm_name]["top20_by_seed"]["counts"].values()) == 5
        assert 0.0 < js[arm_name]["nn_identity"]["all_candidates"]["min"] <= 1.0
    assert os.path.exists(os.path.join(out, "top20_v2.csv")) and os.path.exists(os.path.join(out, "summary_v2_vs_random.json"))
    t = pd.read_csv(os.path.join(out, "top20_v2.csv"))
    assert {"seed", "edits", "pmic_pred", "Sa", "Sb", "tox_hybrid", "tox_flag", "nn_identity", "Sc", "r"} <= set(t.columns) and t["edits"].str.contains(":").all()
