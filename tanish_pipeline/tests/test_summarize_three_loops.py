"""scripts/summarize_three_loops.py: lineage and edits by hand, the Sc spread, the ordering of the combined table, the ToxinPred 3 scores through a fake CLI, and a synthetic two-loop V2 arm end to end."""
import importlib.util, json, math, os, sys, textwrap

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
spec = importlib.util.spec_from_file_location("summarize_three_loops", os.path.join(ROOT, "scripts", "summarize_three_loops.py"))
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)


def test_net_charge_and_edits_with_residues_numbered_from_one():
    assert st.net_charge("KRKDEA") == 1 and st.net_charge("DDEE") == -4 and st.net_charge("AAAA") == 0
    assert st.edits("AKLV", "AKLV") == "" and st.edits("AKLV", "AKLK") == "V4K" and st.edits("AKLV", "GKLK") == "A1G;V4K" and st.edits("AK", "AKL") == "length differs"


def test_root_of_follows_the_chain_back_to_train_and_cannot_loop_forever():
    train = {"ROOT"}
    parents = {"CHILD": "ROOT", "GRAND": "CHILD", "LOOPA": "LOOPB", "LOOPB": "LOOPA"}
    assert st.root_of("GRAND", parents, train) == "ROOT" and st.root_of("CHILD", parents, train) == "ROOT" and st.root_of("ROOT", parents, train) == "ROOT"
    assert st.root_of("UNKNOWN", parents, train) == "UNKNOWN"                                  # no recorded parent: itself
    assert st.root_of("LOOPA", parents, train) in ("LOOPA", "LOOPB")                            # terminates


def test_order_combined_puts_flag_false_first_then_unknown_then_true_and_sorts_by_r():
    df = pd.DataFrame({"sequence": list("abcdefg"), "tox_flag": [True, False, np.nan, "False", "True", False, np.nan], "r": [0.9, 0.5, 0.8, 0.7, 0.95, 0.6, 0.1]})
    out = st.order_combined(df)
    assert list(out["sequence"]) == ["d", "f", "b", "c", "g", "e", "a"]                        # False: d .7, f .6, b .5 | unknown: c .8, g .1 | True: e .95, a .9


def test_sc_by_batch_returns_the_mean_and_every_repeat(tmp_path):
    json.dump({"batch": 3, "Sc": 0.25, "Sc_repeats": [0.1, 0.4]}, open(tmp_path / "round2_batch3.json", "w", encoding="utf-8"))
    json.dump({"batch": 0, "Sc": -0.1, "Sc_repeats": [-0.1]}, open(tmp_path / "round2_batch0.json", "w", encoding="utf-8"))
    assert st.sc_by_batch(str(tmp_path), 2) == {3: (0.25, [0.1, 0.4]), 0: (-0.1, [-0.1])} and st.sc_by_batch(str(tmp_path), 1) == {}


def test_toxinpred_scores_through_a_fake_cli_drop_the_appended_standard_peptide(tmp_path):
    fake = tmp_path / "fake_tox.py"
    fake.write_text(textwrap.dedent("""
        import sys
        a = sys.argv; fa, out = a[a.index('-i') + 1], a[a.index('-o') + 1]
        seqs = [l.strip() for l in open(fa) if not l.startswith('>')]
        with open(out, 'w') as f:
            f.write('Subject,ML Score,MERCI Score Pos,MERCI Score Neg,Hybrid Score,Prediction,PPV\\n')
            for i, s in enumerate(seqs): f.write(f'seq{i},{len(s) / 100},0,0,{len(s) / 100 - 0.1},Non-Toxin,0.1\\n')
        """), encoding="utf-8")
    df = st.toxinpred3_scores(["AAAAA", "K" * 20], f"{sys.executable} {fake}", dict(os.environ))                # a 5-mer makes the wrapper append a standard peptide
    assert list(df["sequence"]) == ["AAAAA", "K" * 20] and list(df["tox_ml"]) == pytest.approx([0.05, 0.20]) and list(df["tox_hybrid"]) == pytest.approx([-0.05, 0.10])


def make_arm(tmp_path):
    arm = tmp_path / "arm"
    arm.mkdir()
    train = ["AKLVAKLVAK", "GGKKLLRRFF"]
    # loop 1: candidates are edits of TRAIN peptides; loop 2: one candidate is an edit of a loop-1 winner
    pd.DataFrame({"sequence": ["AKLVAKLVKK", "AKLVAKLVAR"], "seed": [train[0], train[0]]}).to_csv(arm / "loop1_candidates.csv", index=False)
    pd.DataFrame({"sequence": ["AKLVAKLVKR", "AKLVAKLVRR", "GGKKLLRRFA"], "seed": ["AKLVAKLVKK", "AKLVAKLVAR", train[1]]}).to_csv(arm / "loop2_candidates.csv", index=False)
    for L, cands in ((1, ["AKLVAKLVKK", "AKLVAKLVAR"]), (2, ["AKLVAKLVKR", "AKLVAKLVRR", "GGKKLLRRFA"])):
        rows = [{"sequence": s, "pmic_pred": 0.5 + i, "mic_ug_ml": 1.0, "Sa": 0.8, "Sb": 0.6, "toxicity": 0.2 + 0.3 * i, "tox_flag": bool(0.2 + 0.3 * i >= 0.38), "plddt": 0.7, "nn_identity": 0.9 - 0.4 * i,
                 "batch": i, "Sc": 0.1 * (i + 1), "G": 0.7, "r": 0.6 - 0.1 * i, "rank": i + 1, "tox_failed": False} for i, s in enumerate(cands)]
        pd.DataFrame(rows).to_csv(arm / f"round{L}_top20.csv", index=False)
        pd.DataFrame(rows).assign(shortlisted=True).to_csv(arm / f"round{L}_scored.csv", index=False)
        pd.DataFrame(rows).to_csv(arm / f"round{L}_shortlist.csv", index=False)
        for b in range(2):
            json.dump({"batch": b, "Sc": 0.1 * (b + 1), "Sc_repeats": [0.1 * (b + 1) - 0.05, 0.1 * (b + 1) + 0.05], "repeats": [{"reviewers_failed": [], "area_chair_failed": False}] * 2},
                      open(arm / f"round{L}_batch{b}.json", "w", encoding="utf-8"))
        json.dump({"shortlisted": 2, "failed": {"macrel": 0, "toxinpred3": 0, "structure": 0, "foldseek": 2}, "seconds": 12.0,
                   "seconds_stage": {"cheap_tools_all_candidates": 1.0, "structure_tools_shortlist": 2.0, "llm_review": 3.0, "scoring_and_writing": 0.0}}, open(arm / f"round{L}_summary.json", "w", encoding="utf-8"))
    return arm, train


def test_kept_table_and_loop_summary_on_a_synthetic_v2_arm(tmp_path):
    arm, train = make_arm(tmp_path)
    parents = st.parents_of(str(arm), 2)
    kept2 = st.kept_table(str(arm), "v2", 2, set(train), parents, train, tox=None, apex=pd.DataFrame({"sequence": ["AKLVAKLVKR", "AKLVAKLVRR", "GGKKLLRRFA"], "apex_primary": [-1.5, -2.5, -2.0], "apex_flag": ["ok", "ok", "ok"]}))
    a = kept2.set_index("sequence").loc["AKLVAKLVKR"]
    assert (a["seed"], a["seed_edits"], a["root_seed"], a["root_edits"], a["n_edits_from_root"]) == ("AKLVAKLVKK", "K10R", "AKLVAKLVAK", "A9K;K10R", 2)      # loop-2 winner of a loop-1 winner: two edits from the TRAIN root
    b = kept2.set_index("sequence").loc["GGKKLLRRFA"]
    assert (b["seed"], b["root_seed"], b["root_edits"], b["n_edits_from_root"]) == ("GGKKLLRRFF", "GGKKLLRRFF", "F10A", 1)
    assert a["Sc"] == pytest.approx(0.1) and a["Sc_repeats"] == pytest.approx([0.05, 0.15]) and a["Sc_sd"] == pytest.approx(math.sqrt(0.005)) and a["apex_primary"] == pytest.approx(-1.5)
    assert a["length"] == 10 and a["net_charge"] == st.net_charge("AKLVAKLVKR") and a["nn_train_seq"] in train
    s = st.loop_summary(str(arm), "v2", 2, kept2, train, prev_kept=["AKLVAKLVKK", "AKLVAKLVAR"])
    assert s["candidates"] == 3 and s["distinct_seeds_in_kept"] == 3 and s["distinct_root_seeds_in_kept"] == 2 and s["median_edits_from_root"] == pytest.approx(2.0)   # two kept peptides share one TRAIN root
    assert s["share_nn_identity_below_0.6"] == pytest.approx(0.0) and s["nn_identity_all"]["median"] == pytest.approx(0.8)       # recomputed against TRAIN: 0.8, 0.8, 0.9
    assert s["share_nn_identity_below_0.6_kept"] == pytest.approx(2 / 3)                                                           # the stored nn_identity of the kept rows: 0.9, 0.5, 0.1
    edge = st.loop_summary(str(arm), "v2", 2, kept2.assign(nn_identity=[0.6, 0.5999, 0.9]), train, None)
    assert edge["share_nn_identity_below_0.6_kept"] == pytest.approx(1 / 3)                                                        # exactly 0.6 is not below 0.6
    assert s["tox_flag_share"]["kept_n"] == 2 and s["tox_flag_share"]["kept_with_value"] == 3                                       # flags False, True, True
    assert s["llm"]["gemini_calls"] == 8 and s["llm"]["gemini_failed"] == 0 and s["failed_tools"]["foldseek"] == 2 and s["apex_primary_kept"]["mean"] == pytest.approx(-2.0) and s["apex_primary_kept"]["n"] == 3
    assert s["identity_to_previous_loops_kept"]["median"] == pytest.approx(np.median([st.nearest(x, ["AKLVAKLVKK", "AKLVAKLVAR"])[0] for x in kept2["sequence"]]))
    text = st.md_kept(kept2, "v2") + st.md_loops([s])
    assert "AKLVAKLVKR" in text and "A9K;K10R" in text and "| v2 | 2 |" in text


# ------------------------------------------------------------------ 2 Nov 2026: near-copy column, ToxinPred 3 ML score and ML flag next to the Hybrid score and tox_flag
import shutil                                                                            # noqa: E402
import yaml                                                                              # noqa: E402

FAKE_TOX = textwrap.dedent("""
    import sys
    a = sys.argv; fa, out = a[a.index('-i') + 1], a[a.index('-o') + 1]
    seqs = [l.strip() for l in open(fa) if not l.startswith('>')]
    with open(out, 'w') as f:
        f.write('Subject,ML Score,MERCI Score Pos,MERCI Score Neg,Hybrid Score,Prediction,PPV\\n')
        for i, s in enumerate(seqs):
            ml = round(0.15 * s.count('K'), 2)
            f.write(f'seq{i},{ml},0,0,{ml if ml >= 0.4 else ml - 0.5},Non-Toxin,0.1\\n')
    """)


def fake_ml(s):
    return round(0.15 * s.count("K"), 2)


def test_near_copy_is_nearest_train_identity_at_or_above_0_9_and_the_ml_flag_at_or_above_the_threshold(tmp_path):
    arm, train = make_arm(tmp_path)
    top = pd.read_csv(arm / "round2_top20.csv")
    top["nn_identity"] = [0.9, 0.8999, 0.95]
    top.to_csv(arm / "round2_top20.csv", index=False)
    seqs = top["sequence"].tolist()
    tox = pd.DataFrame({"sequence": seqs[:2] + ["OTHERSEQ"], "tox_ml": [0.38, 0.3799, 0.99], "tox_hybrid": [0.38, -0.12, 0.99]})                  # a superset, and one kept peptide (the 3rd) has no value
    k = st.kept_table(str(arm), "v2", 2, set(train), st.parents_of(str(arm), 2), train, tox=tox, apex=None)
    assert k["near_copy"].tolist() == [True, False, True]                                                                    # 0.9 counts, 0.8999 does not
    assert k["tox_ml_flag"].tolist() == [True, False, None]                                                                  # 0.38 counts, 0.3799 does not, missing stays missing
    assert "OTHERSEQ" not in k["sequence"].tolist() and k["tox_ml"].iloc[:2].tolist() == [0.38, 0.3799]
    assert "tox_ml_flag" not in st.kept_table(str(arm), "v2", 2, set(train), st.parents_of(str(arm), 2), train, tox=None, apex=None)       # no CLI, no ML columns
    assert st.kept_table(str(arm), "v2", 2, set(train), st.parents_of(str(arm), 2), train, tox=tox, apex=None, tox_threshold=0.5)["tox_ml_flag"].tolist() == [False, False, None]


def test_loop_summary_adds_near_copy_shares_ml_flag_shares_and_checks_the_hybrid_score_of_every_candidate(tmp_path):
    arm, train = make_arm(tmp_path)
    scored = pd.read_csv(arm / "round2_scored.csv")
    tox_all = pd.DataFrame({"sequence": scored["sequence"], "tox_ml": scored["toxicity"] + 0.5, "tox_hybrid": scored["toxicity"]})            # the loop's Hybrid score, and an ML score above it
    kept = st.kept_table(str(arm), "v2", 2, set(train), st.parents_of(str(arm), 2), train, tox=tox_all, apex=None)
    s = st.loop_summary(str(arm), "v2", 2, kept, train, None, tox_all)
    assert s["near_copy"] == {"threshold": 0.9, "share_all": pytest.approx(1 / 3), "n_all": 1, "share_kept": pytest.approx(1 / 3), "n_kept": 1}      # recomputed: 0.8, 0.8, 0.9 | stored: 0.9, 0.5, 0.1
    assert s["tox_ml_flag_share"] == {"threshold": 0.38, "all": 1.0, "shortlist": 1.0, "kept": 1.0, "kept_n": 3, "kept_with_value": 3}
    assert s["tox_hybrid_matches_loop_all_candidates"] is True
    assert s["kept_hybrid_unflagged_but_ml_flagged"] == 1                                                                    # the first kept peptide: Hybrid 0.2 (tox_flag False), ML 0.7
    assert s["tox_flag_share"]["kept_n"] == 2                                                                                # the loop's own flag is unchanged
    bad = tox_all.assign(tox_hybrid=tox_all["tox_hybrid"] + 0.1)
    assert st.loop_summary(str(arm), "v2", 2, kept, train, None, bad)["tox_hybrid_matches_loop_all_candidates"] is False                       # a different Hybrid score is caught
    assert "tox_ml_flag_share" not in st.loop_summary(str(arm), "v2", 2, kept, train, None)                                  # without the CLI output the keys are absent
    assert st.loop_summary(str(arm), "v2", 2, kept, train, None, tox_all, tox_threshold=0.8)["tox_ml_flag_share"]["kept_n"] == 2                # 0.7, 1.0, 1.3 against 0.8


def test_the_tables_show_ml_score_ml_flag_tox_flag_and_near_copy_side_by_side(tmp_path):
    arm, train = make_arm(tmp_path)
    scored = pd.read_csv(arm / "round2_scored.csv")
    tox_all = pd.DataFrame({"sequence": scored["sequence"], "tox_ml": [0.71, 0.22, 0.95], "tox_hybrid": scored["toxicity"]})
    kept = st.kept_table(str(arm), "v2", 2, set(train), st.parents_of(str(arm), 2), train, tox=tox_all, apex=None)
    md = st.md_kept(kept, "v2")
    head = md.splitlines()[0]
    assert "tox ML | tox hybrid | ML flag (ML ≥ 0.38) | tox_flag (hybrid ≥ 0.38) | near-copy (nn ≥ 0.9)" in head
    row0 = [l for l in md.splitlines() if "AKLVAKLVKR" in l][0]
    assert "| 0.71 | 0.20 | True | False | True |" in row0                                                                     # ML 0.71, hybrid 0.20, ML flag True, tox_flag False, near-copy True
    row1 = [l for l in md.splitlines() if "AKLVAKLVRR" in l][0]
    assert "| 0.22 | 0.50 | False | True | False |" in row1
    assert "n/a" in st.md_kept(st.kept_table(str(arm), "v2", 2, set(train), st.parents_of(str(arm), 2), train, tox=None, apex=None), "v2")        # no CLI: n/a, not a crash
    comb = st.md_combined(st.order_combined(kept.assign(version="v2")))
    assert "| tox ML | tox hybrid | ML flag | tox_flag | near-copy |" in comb and "| 0.71 | 0.20 | True | False | True |" in comb
    s = st.loop_summary(str(arm), "v2", 2, kept, train, None, tox_all)
    loops = st.md_loops([s])
    assert "near-copy (nn ≥ 0.9) all / kept" in loops and "ML flag all / shortlist / kept" in loops and "| 33.3% (1) / 1 of 3 |" in loops and loops.count("0.67 / 0.67 / 2 of 3") == 2          # tox_flag and ML flag both 2 of 3 here
    assert "n/a (CLI not run)" in st.md_loops([st.loop_summary(str(arm), "v2", 2, kept, train, None)])


def test_the_review_table_shows_unparsed_reviews_retries_and_caps():
    base = {"version": "v1", "loop": 3, "llm": {"gemini_failed": 40, "gemini_calls": 40, "gemini_failure_share": 1.0, "marked": True, "qwen_failed": 20, "qwen_calls": 20,
                                                 "reviewers": {"Qwen": {"reviews": 20, "unparsed": 5, "unparsed_share": 0.25, "retried": 5, "recovered": 2},
                                                               "Gemini": {"reviews": 20, "unparsed": 4, "unparsed_share": 0.2, "retried": 0, "recovered": 0}}},
            "review_settings": {"review_guard": True}, "cap": {"max_per_root": 3, "max_per_root_applied": False, "max_per_nn": 2, "skipped": 7, "uncapped_top_replaced": 4, "kept": 17, "n_keep": 20, "underfilled": True}}
    md = st.md_review([base, {**base, "loop": 1, "cap": None, "llm": {**base["llm"], "reviewers": {}}, "review_settings": None}])
    assert "Qwen 5 of 20 **>20%**; Gemini 4 of 20 |" in md and "| Qwen 5 / 2 |" in md and "**MARKED**" in md                  # 4 of 20 is exactly 20%: not flagged
    assert "max_per_root 3 (not applied: no lineage), max_per_nn 2: 7 passed over, 4 of the uncapped top replaced, kept 17 of 20 **UNDERFILLED**" in md
    assert "| n/a | n/a (no retry in this run) | off |" in md


def test_main_writes_the_report_with_the_new_columns_a_stopped_arm_note_and_honours_out_dir(tmp_path, monkeypatch):
    arm, train = make_arm(tmp_path)
    arms = tmp_path / "arms"
    shutil.copytree(arm, arms / "v2")
    pd.DataFrame({"loop": [1, 2]}).to_csv(arms / "v2" / "summary.csv", index=False)
    sc2 = pd.read_csv(arms / "v2" / "round2_scored.csv")                                                                     # 5 candidates, 3 of them kept: the CLI must be run on all 5
    pd.concat([sc2, sc2.iloc[[0]].assign(sequence="KKKKKKKKKK"), sc2.iloc[[0]].assign(sequence="AAAAAAAAAA")], ignore_index=True).to_csv(arms / "v2" / "round2_scored.csv", index=False)
    (arms / "v1").mkdir()
    json.dump({"version": "v1", "loop": 3, "message": "review quality, loop 3: Sc is exactly 0.0 for all 10 batches"}, open(arms / "v1" / "STOPPED_review_quality.json", "w", encoding="utf-8"))
    pd.DataFrame({"Sequence": train, "pMIC": [1.0, 2.0]}).to_csv(tmp_path / "train.csv", index=False)
    root = tmp_path / "run"
    root.mkdir()
    cfg = {"data": {"train_csv": str(tmp_path / "train.csv"), "seq_col": "Sequence", "y_col": "pMIC"}, "loop": {"n_loops": 2, "out_dir": str(arms)}, "macamp": {"tox_flag_threshold": 0.38}}
    (root / "config_run.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    fake = tmp_path / "fake_tox.py"
    fake.write_text(FAKE_TOX, encoding="utf-8")
    monkeypatch.setenv("TOXINPRED3_CMD", f"{sys.executable} {fake}")
    out = tmp_path / "elsewhere"
    st.main(["--root", str(root), "--out-dir", str(out)])
    assert (out / "report.md").exists() and (out / "report.json").exists() and (out / "combined_final_kept.csv").exists() and not (root / "report").exists()
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "V1 was STOPPED by the review-quality guard in loop 3" in md and "Sc is exactly 0.0" in md
    assert "## Review quality, retries and caps per loop" in md and "ML flag (ML ≥ 0.38)" in md and "near-copy (nn ≥ 0.9)" in md
    k = pd.read_csv(out / "kept_v2_loop2.csv")
    assert k["tox_ml"].tolist() == pytest.approx([fake_ml(s) for s in k["sequence"]]) and k["tox_ml_flag"].tolist() == [fake_ml(s) >= 0.38 for s in k["sequence"]]
    assert k["near_copy"].tolist() == [True, False, False] and set(k["tox_flag"].astype(str)) == {"True", "False"}
    rep = json.load(open(out / "report.json", encoding="utf-8"))["versions"]["v2"]["loops"][1]
    assert rep["tox_ml_flag_share"]["kept_n"] == sum(fake_ml(s) >= 0.38 for s in k["sequence"]) and rep["near_copy"]["n_kept"] == 1
    all5 = pd.read_csv(arms / "v2" / "round2_scored.csv")["sequence"].tolist()
    assert rep["candidates"] == 5 and rep["tox_ml_flag_share"]["all"] == pytest.approx(np.mean([fake_ml(s) >= 0.38 for s in all5]))      # over ALL 5, not the 3 kept
    assert rep["tox_hybrid_matches_loop_all_candidates"] is False                                                           # the fake CLI's Hybrid scores differ from the loop's: the check says so
    comb = pd.read_csv(out / "combined_final_kept.csv")
    assert {"tox_ml", "tox_ml_flag", "near_copy", "tox_flag"} <= set(comb.columns)
