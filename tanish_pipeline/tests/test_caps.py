"""Caps on the kept set (2 Nov 2026; OFF by default): max_per_root (V2 lineage root) and max_per_nn (nearest-TRAIN peptide). Hand-worked rankings first, then rounds with lineage files."""
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from ampdesign import macamp_round as mr
from ampdesign.caps import SKIPPED_COLUMNS, apply_caps, check_cap
from ampdesign.lineage import edits, parents_of, root_of
from ampdesign.macamp_port import evaluation_service as es
from test_macamp_round import Reg, evaluator, fake_pipeline, make_seqs, run, train_df      # noqa: F401  (evaluator is a fixture)


def ranked(rows):
    """rows: (sequence, root, nn); rank 1.. in the order given, r falling with the rank."""
    return pd.DataFrame({"sequence": [r[0] for r in rows], "rank": range(1, len(rows) + 1), "r": [1.0 - 0.05 * i for i in range(len(rows))], "G": [0.9] * len(rows),
                         "root_seed": [r[1] for r in rows], "nn_train_seq": [r[2] for r in rows]})


ROWS = [("a", "R1", "N1"), ("b", "R1", "N2"), ("c", "R1", "N3"), ("d", "R2", "N1"), ("e", "R2", "N4"), ("f", "R1", "N5"), ("g", "R3", "N6")]


# ------------------------------------------------------------------ check_cap
@pytest.mark.parametrize("ok, want", [(None, None), (1, 1), (5, 5), (3.0, 3), (np.int64(2), 2)])
def test_check_cap_accepts_off_or_an_integer_of_at_least_one(ok, want):
    assert check_cap("max_per_root", ok) == want


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, False, "2", 0.0])
def test_check_cap_rejects_everything_else(bad):
    with pytest.raises(ValueError, match="max_per_root"):
        check_cap("max_per_root", bad)


# ------------------------------------------------------------------ apply_caps, by hand
def test_root_cap_skips_the_third_peptide_of_a_root_and_goes_on_down_the_ranking():
    kept, skipped = apply_caps(ranked(ROWS), n_keep=4, max_per_root=2)
    assert kept["sequence"].tolist() == ["a", "b", "d", "e"] and kept["rank"].tolist() == [1, 2, 4, 5]               # the rank keeps its gap
    assert skipped["sequence"].tolist() == ["c"]                                                                    # f and g were never reached: n_keep was full
    s = skipped.iloc[0]
    assert (s["reason"], s["rank"], s["root_seed"], s["same_root_already_kept"]) == ("root", 3, "R1", 2) and pd.isna(s["same_nn_already_kept"])
    assert list(skipped.columns) == SKIPPED_COLUMNS


def test_nn_cap_counts_the_nearest_train_peptide():
    kept, skipped = apply_caps(ranked(ROWS), n_keep=4, max_per_nn=1)
    assert kept["sequence"].tolist() == ["a", "b", "c", "e"]                                                        # d shares N1 with a
    assert skipped["sequence"].tolist() == ["d"] and skipped.iloc[0]["reason"] == "nn" and skipped.iloc[0]["same_nn_already_kept"] == 1


def test_both_caps_together_name_the_reason_and_can_leave_the_set_underfilled():
    rows = ROWS + [("h", "R1", "N1")]
    kept, skipped = apply_caps(ranked(rows), n_keep=5, max_per_root=2, max_per_nn=1)
    # a keep; b keep (R1 has 2); c: root full -> 'root'; d: N1 taken -> 'nn'; e keep; f: root full -> 'root'; g keep; h: R1 full AND N1 taken -> 'root+nn'
    assert kept["sequence"].tolist() == ["a", "b", "e", "g"]
    assert dict(zip(skipped["sequence"], skipped["reason"])) == {"c": "root", "d": "nn", "f": "root", "h": "root+nn"}
    assert len(kept) < 5                                                                                            # nothing is relaxed: fewer than n_keep


def test_a_cap_of_one_keeps_the_first_of_each_root_in_rank_order():
    kept, skipped = apply_caps(ranked(ROWS), n_keep=10, max_per_root=1)
    assert kept["sequence"].tolist() == ["a", "d", "g"] and skipped["sequence"].tolist() == ["b", "c", "e", "f"]


def test_no_cap_returns_the_top_unchanged_and_nothing_is_skipped():
    r = ranked(ROWS)
    kept, skipped = apply_caps(r, n_keep=4)
    assert kept["sequence"].tolist() == ["a", "b", "c", "d"] and skipped.empty and list(skipped.columns) == SKIPPED_COLUMNS
    assert r["sequence"].tolist() == [x[0] for x in ROWS]                                                           # the input is not changed


def test_a_cap_that_never_binds_equals_the_uncapped_top():
    kept, skipped = apply_caps(ranked(ROWS), n_keep=4, max_per_root=10, max_per_nn=10)
    assert kept["sequence"].tolist() == ["a", "b", "c", "d"] and skipped.empty


# ------------------------------------------------------------------ lineage helpers
def test_parents_of_reads_only_the_loops_asked_for_and_root_of_follows_the_chain(tmp_path):
    pd.DataFrame({"sequence": ["C1"], "seed": ["T1"]}).to_csv(tmp_path / "loop1_candidates.csv", index=False)
    pd.DataFrame({"sequence": ["C2"], "seed": ["C1"]}).to_csv(tmp_path / "loop2_candidates.csv", index=False)
    assert parents_of(str(tmp_path), 1) == {"C1": "T1"} and parents_of(str(tmp_path), 2) == {"C1": "T1", "C2": "C1"} and parents_of(str(tmp_path / "none"), 3) == {}
    assert root_of("C2", parents_of(str(tmp_path), 2), {"T1"}) == "T1"
    assert edits("AKLV", "AKLK") == "V4K"


# ------------------------------------------------------------------ inside a round
def write_lineage(out, cands, seeds, loop=1):
    os.makedirs(out, exist_ok=True)
    pd.DataFrame({"sequence": cands, "seed": seeds}).to_csv(os.path.join(out, f"loop{loop}_candidates.csv"), index=False)


def plain_walk(sl, n_keep, max_root=None, max_nn=None):
    """The same rule written without caps.py: the expected kept sequences and skipped ones from a shortlist file in rank order."""
    rc, nc, kept, skipped = Counter(), Counter(), [], []
    for r in sl.sort_values("rank").to_dict("records"):
        if len(kept) == n_keep:
            break
        root, nn = r.get("root_seed"), r.get("nn_train_seq")
        if (max_root is not None and rc[root] >= max_root) or (max_nn is not None and nc[nn] >= max_nn):
            skipped.append(r["sequence"])
            continue
        kept.append(r["sequence"]); rc[root] += 1; nc[nn] += 1
    return kept, skipped


def test_root_cap_in_a_round_matches_an_independent_walk_and_writes_what_was_skipped(evaluator, tmp_path):
    cands = make_seqs(40)
    write_lineage(tmp_path / "out", cands, [f"SEED{i % 8}" for i in range(40)])                                  # 8 roots shared out over the ranks
    logs = []
    (short, top), _ = run(evaluator, tmp_path, cands, max_per_root=1, n_keep=5, log=logs.append)
    out = tmp_path / "out"
    sl, sk = pd.read_csv(out / "round1_shortlist.csv"), pd.read_csv(out / "round1_cap_skipped.csv")
    want_kept, want_skipped = plain_walk(sl, 5, max_root=1)
    assert top["sequence"].tolist() == want_kept and sk["sequence"].tolist() == want_skipped and len(want_skipped) > 0       # the cap did something
    assert top["root_seed"].nunique() == 5                                                                       # one per root
    assert top["rank"].is_monotonic_increasing and top["rank"].tolist() != [1, 2, 3, 4, 5]                       # rank is the uncapped rank, so it has gaps
    assert sl["rank"].tolist() == list(range(1, len(sl) + 1)) and "root_seed" in sl and sl["cap_skipped"].sum() == len(want_skipped)
    assert set(sl.head(5)["sequence"]) - set(top["sequence"]) <= set(sk["sequence"])                            # the uncapped top 5 can be rebuilt: whatever is missing from the capped top was skipped
    assert (pd.read_csv(out / "round1_top5.csv")["sequence"].tolist() == want_kept)
    c = json.load(open(out / "round1_summary.json"))["cap"]
    assert c["max_per_root"] == 1 and c["max_per_root_applied"] is True and c["max_per_nn"] is None and c["kept"] == 5 and c["skipped"] == len(want_skipped)
    assert c["skipped_by"] == {"root": len(want_skipped), "nn": 0, "root+nn": 0} and c["underfilled"] is False and c["distinct_roots_in_shortlist"] == sl["root_seed"].nunique() >= 5
    assert c["uncapped_top_replaced"] == len(set(sl.head(5)["sequence"]) - set(top["sequence"]))
    assert any(m.startswith("round 1: caps (max_per_root=1") for m in logs) and not any("WARNING" in m for m in logs)


def test_nn_cap_in_a_round(evaluator, tmp_path):
    cands = make_seqs(40)
    train = train_df(["KKKKK" + "AC" * 3, "KKKKKKKK" + "DE" * 4, "RRRRRRRR" + "FG" * 3, "KRKRKRKR" + "LV" * 4, "LLLLVVVV" + "KK" * 3, "GGGGSSSS" + "KR" * 3])
    (short, top), _ = run(evaluator, tmp_path, cands, train_df=train, max_per_nn=2, n_keep=5, log=lambda *_: None)
    sl, sk = pd.read_csv(tmp_path / "out" / "round1_shortlist.csv"), pd.read_csv(tmp_path / "out" / "round1_cap_skipped.csv")
    want_kept, want_skipped = plain_walk(sl, 5, max_nn=2)
    assert top["sequence"].tolist() == want_kept and sk["sequence"].tolist() == want_skipped and want_skipped
    assert max(Counter(top["nn_train_seq"]).values()) <= 2 and "nn" in set(sk["reason"]) and "root_seed" not in sl
    assert json.load(open(tmp_path / "out" / "round1_summary.json"))["cap"]["max_per_root"] is None


def test_a_root_cap_is_not_applied_to_an_arm_without_lineage_and_says_so(evaluator, tmp_path):
    logs = []
    (_, top), _ = run(evaluator, tmp_path, make_seqs(40), max_per_root=1, log=logs.append)                      # no loop1_candidates.csv: a de novo arm
    (_, uncapped), _ = run(evaluator, tmp_path / "plain", make_seqs(40))
    assert top["sequence"].tolist() == uncapped["sequence"].tolist()
    c = json.load(open(tmp_path / "out" / "round1_summary.json"))["cap"]
    assert c["max_per_root"] == 1 and c["max_per_root_applied"] is False and c["skipped"] == 0 and c["distinct_roots_in_shortlist"] is None
    assert any("max_per_root=1 is NOT applied" in m for m in logs)
    assert "root_seed" not in pd.read_csv(tmp_path / "out" / "round1_shortlist.csv")


def test_the_root_is_found_through_the_winners_of_the_previous_loop(evaluator, tmp_path):
    cands = make_seqs(40)
    train = train_df(["TRAINAAAAK", "TRAINBBBBK"])
    write_lineage(tmp_path / "out", ["WIN1"], ["TRAINAAAAK"], loop=1)                                            # a loop-1 winner of TRAIN peptide A
    write_lineage(tmp_path / "out", cands, ["WIN1" if i % 2 == 0 else "TRAINBBBBK" for i in range(40)], loop=2)   # loop 2: even ones from that winner, odd ones from TRAIN peptide B
    (_, top), _ = run(evaluator, tmp_path, cands, train_df=train, loop_id=2, max_per_root=2, n_keep=4, log=lambda *_: None)
    assert Counter(top["root_seed"]) == {"TRAINAAAAK": 2, "TRAINBBBBK": 2}                                       # WIN1 counts as TRAINAAAAK


def test_too_few_peptides_that_fit_the_cap_means_fewer_kept_and_a_warning(evaluator, tmp_path):
    cands = make_seqs(40)
    write_lineage(tmp_path / "out", cands, [f"SEED{i % 3}" for i in range(40)])                                  # only 3 roots
    logs = []
    (_, top), _ = run(evaluator, tmp_path, cands, max_per_root=1, n_keep=5, log=logs.append)
    assert len(top) == 3
    c = json.load(open(tmp_path / "out" / "round1_summary.json"))["cap"]
    assert c["underfilled"] is True and c["kept"] == 3 and c["n_keep"] == 5
    assert any(m.startswith("WARNING round 1: the caps left only 3 of the 5") for m in logs)


def test_no_cap_means_no_new_files_columns_or_summary_entries(evaluator, tmp_path):
    run(evaluator, tmp_path, make_seqs(40))
    out = tmp_path / "out"
    assert not (out / "round1_cap_skipped.csv").exists() and json.load(open(out / "round1_summary.json"))["cap"] is None
    assert not {"root_seed", "cap_skipped"} & set(pd.read_csv(out / "round1_shortlist.csv").columns)
    assert "nn_train_seq" in pd.read_csv(out / "round1_shortlist.csv")                                           # the nearest TRAIN sequence is stored for every round


def test_the_filter_applies_first_and_the_cap_after_it(evaluator, tmp_path, monkeypatch):
    cands = make_seqs(40)
    write_lineage(tmp_path / "out", cands, [f"SEED{i % 8}" for i in range(40)])
    (_, base), _ = run(evaluator, tmp_path / "base", cands, n_keep=5, log=lambda *_: None)
    flagged = set(base["sequence"].head(2))                                                                      # make the two best peptides toxic, by name
    monkeypatch.setattr(es, "toxinpred3_predict", lambda seqs: [0.9 if s in flagged else 0.1 for s in seqs])
    (_, top), _ = run(evaluator, tmp_path, cands, tox_filter=True, max_per_root=1, n_keep=5, log=lambda *_: None)
    (_, only_filter), _ = run(evaluator, tmp_path / "f", cands, tox_filter=True, n_keep=5, log=lambda *_: None)
    assert not (set(top["sequence"]) & flagged) and top["root_seed"].nunique() == 5
    s, f = (json.load(open(p / "out" / "round1_summary.json")) for p in (tmp_path, tmp_path / "f"))
    assert s["tox"]["removed_by_filter"] == f["tox"]["removed_by_filter"] == 2                                   # the filter's own count does not include peptides the cap passed over
    assert s["cap"]["uncapped_top_replaced"] >= 2 and not (set(only_filter["sequence"]) & flagged)


def test_a_bad_cap_stops_before_any_work(evaluator, tmp_path):
    with pytest.raises(ValueError, match="max_per_nn"):
        run(evaluator, tmp_path, make_seqs(40), max_per_nn=0)
    assert not (tmp_path / "out").exists()
