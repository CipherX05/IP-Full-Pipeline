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
