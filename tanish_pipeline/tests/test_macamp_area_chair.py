"""Area Chair arithmetic of the MAC-AMP port, on synthetic reviewer / Area Chair texts. Every expected number below was worked out by hand
(shown in the comments) before it was compared with the code."""
import re
import pytest
from ampdesign.macamp_port import area_chair_calculate_helper as ac


def rev(e, s, d, o):
    """One reviewer's four lines, with the given [Score_*] values."""
    return (f"[EFF:][comment]c[Tags: none][Score_EFF: {e:+.3f}][notes]none\n"
            f"[Safe:][comment]c[Tags: none][Score_Safe: {s:+.3f}][notes]none\n"
            f"[DevStruct:][comment]c[Tags: none][Score_DS: {d:+.3f}][notes]none\n"
            f"[Orig:][comment]c[Tags: none][Score_Orig: {o:+.3f}][notes]none\n")


def chair(e, s, d, o):
    """The Area Chair's four lines with the given Dist strings ('none' = no overlapping core)."""
    n = lambda x: 0 if x == "none" else x.count("(")
    return (f"[EFF:][meta_comment]x[EFF_Tags: none][Dist: {e}][Num: {n(e)}]\n"
            f"[Safe:][meta_comment]x[Safe_Tags: none][Dist: {s}][Num: {n(s)}]\n"
            f"[DevStruct:][meta_comment]x[DS_Tags: none][Dist: {d}][Num: {n(d)}]\n"
            f"[Orig:][meta_comment]x[Orig_Tags: none][Dist: {o}][Num: {n(o)}]\n")


REVIEWERS = {"Qwen 1": rev(.6, .2, .4, .0), "Qwen 2": rev(.3, .1, .2, -.2), "Qwen 3": rev(.9, .3, .6, .2)}
AREA = chair("(-1,-1,1) | (0,0)", "(1,1)", "(-1,1) | (1,1)", "none")


# ---------------------------------------------------------------- the verbatim files really are verbatim
import os
UPSTREAM = os.path.join(os.path.dirname(__file__), "..", "..", "MAC-AMP_v1-main", "Generation_Module")


@pytest.mark.skipif(not os.path.isdir(UPSTREAM), reason="MAC-AMP clone not next to the project")
@pytest.mark.parametrize("ours, theirs, header_lines", [
    (ac.__file__, os.path.join(UPSTREAM, "utils", "area_chair_calculate_helper.py"), 5),
    (os.path.join(os.path.dirname(ac.__file__), "predictor.py"), os.path.join(UPSTREAM, "macrel_predictor", "predictor.py"), 4),
])
def test_verbatim_files_equal_upstream_after_the_header(ours, theirs, header_lines):
    mine = open(ours, encoding="utf-8").read().splitlines()[header_lines:]
    assert mine == open(theirs, encoding="utf-8").read().splitlines()


# ---------------------------------------------------------------- Dist parsing
def test_parse_dist_groups():
    assert ac._parse_dist_for_dim(AREA, "EFF") == [[-1, -1, 1], [0, 0]]
    assert ac._parse_dist_for_dim(AREA, "Safe") == [[1, 1]]
    assert ac._parse_dist_for_dim(AREA, "DevStruct") == [[-1, 1], [1, 1]]      # block written as [DevStruct:] / [DS_Tags:]
    assert ac._parse_dist_for_dim(AREA, "Orig") == []                          # "none"


def test_parse_dist_tolerates_placeholders_and_missing_blocks():
    assert ac._parse_dist_for_dim("[EFF:][meta_comment]x[Dist: N/A][Num: 0]", "EFF") == []
    assert ac._parse_dist_for_dim("[EFF:][meta_comment]x[Dist: null][Num: 0]", "EFF") == []
    assert ac._parse_dist_for_dim("nothing useful", "Orig") == []
    assert ac._parse_dist_for_dim("[EFF:][meta_comment]x[Dist: (1,0,-1)(0)(-1,-1,1)][Num: 3]", "EFF") == [[1, 0, -1], [0], [-1, -1, 1]]


# ---------------------------------------------------------------- the penalty
@pytest.mark.parametrize("groups, weight", [
    ([[1, 1]], 0.0),                     # all positive: mean 1 -> 1 - 1 = 0
    ([[-1, 1]], 1.0),                    # opposite: mean 0 -> 1 - 0 = 1
    ([[0, 0, 0]], 1.0),                  # all NEUTRAL counts as maximal "disagreement" (upstream quirk: 1 - |mean| with mean 0)
    ([[-1, -1, 1], [0, 0]], 5 / 6),      # (1 - 1/3 + 1 - 0) / 2 = (2/3 + 1) / 2
    ([[1, 1], [-1, 1]], 0.5),            # (0 + 1) / 2
    ([], 0.0),
])
def test_penalty_weight(groups, weight):
    assert ac._penalty_from_groups(groups)[0] == pytest.approx(weight)


def test_gamma_is_clipped_to_0_6_to_1():
    # penalty weight 1.0 -> 1 - 0.6 = 0.4 -> clipped up to 0.6 ;  weight 5/6 -> 1 - 0.5 = 0.5 -> 0.6 ;  weight 0.5 -> 0.7 ; weight 0 -> 1
    r = {"a": rev(.5, .5, .5, .5), "b": rev(.5, .5, .5, .5), "c": rev(.5, .5, .5, .5)}
    g = lambda dist: ac.compute_metacore_dimension(r, chair(dist, "none", "none", "none"), "EFF")["debug"]["gamma"]
    assert g("(-1,1)") == pytest.approx(0.6)
    assert g("(-1,-1,1) | (0,0)") == pytest.approx(0.6)
    assert g("(1,1) | (-1,1)") == pytest.approx(0.7)
    assert g("(1,1)") == pytest.approx(1.0)


# ---------------------------------------------------------------- one dimension
def test_dimension_with_three_reviewers_uses_the_penalty():
    d = ac.compute_metacore_dimension(REVIEWERS, AREA, "EFF")
    assert d["meta_score"] == pytest.approx(0.6)                 # (0.6 + 0.3 + 0.9) / 3
    assert d["penalty_weight"] == pytest.approx(5 / 6)
    assert d["debug"]["gamma"] == pytest.approx(0.6)
    assert d["Metacore"] == pytest.approx(0.36)                  # 0.6 * 0.6
    assert d["debug"]["num_responders"] == 3


def test_dimension_with_fewer_than_three_reviewers_has_no_penalty():
    two = {k: REVIEWERS[k] for k in ("Qwen 1", "Qwen 2")}
    d = ac.compute_metacore_dimension(two, AREA, "EFF")          # same Dist text as above
    assert d["meta_score"] == pytest.approx(0.45) and d["debug"]["gamma"] == 1.0 and d["penalty_weight"] == 0.0
    assert d["Metacore"] == pytest.approx(0.45)
    one = ac.compute_metacore_dimension({"Qwen 1": REVIEWERS["Qwen 1"]}, AREA, "EFF")
    assert one["debug"]["gamma"] == 1.0 and one["Metacore"] == pytest.approx(0.6)
    none = ac.compute_metacore_dimension({"x": "Local (Ollama) model did not provide a comment"}, AREA, "EFF")
    assert none["debug"]["num_responders"] == 0 and none["Metacore"] == 0.0 and none["debug"]["gamma"] == 1.0


def test_the_penalty_pulls_a_negative_dimension_score_toward_zero():
    """Metacore = gamma * mean. With a negative mean, disagreement (gamma 0.6) makes the dimension score LESS negative: -0.5 -> -0.3."""
    r = {k: rev(-.5, 0, 0, 0) for k in "abc"}
    d = ac.compute_metacore_dimension(r, chair("(-1,1)", "none", "none", "none"), "EFF")
    assert d["meta_score"] == pytest.approx(-0.5) and d["debug"]["gamma"] == pytest.approx(0.6) and d["Metacore"] == pytest.approx(-0.3)


def test_reviewers_without_a_score_tag_are_ignored_not_counted_as_zero():
    r = {"a": rev(.6, 0, 0, 0), "b": "no tags here", "c": rev(.2, 0, 0, 0)}
    d = ac.compute_metacore_dimension(r, chair("none", "none", "none", "none"), "EFF")
    assert d["debug"]["num_responders"] == 2 and d["meta_score"] == pytest.approx(0.4)


def test_score_tag_aliases():
    t = "[DevStruct:][comment]c[Tags: none][Score_DS: +0.500][notes]none"
    assert ac._extract_score_from_text(t, "DevStruct") == 0.5
    assert ac._extract_score_from_text("[Score_DevStruct: -0.25]", "DevStruct") == -0.25
    assert ac._extract_score_from_text("[Score_EFF: x]", "EFF") is None
    assert ac.compute_metacore_dimension(REVIEWERS, AREA, "ds")["dimension"] == "DevStruct"      # alias for the dimension name
    with pytest.raises(ValueError):
        ac.compute_metacore_dimension(REVIEWERS, AREA, "toxicity")


# ---------------------------------------------------------------- all dimensions and the overall MetaScore
def test_overall_meta_score_by_hand():
    res = ac.compute_metacore_all(REVIEWERS, AREA)
    overall, comps = ac.compute_meta_score(res)
    # EFF 0.6 * 0.6 = 0.36 ; Safe 0.2 * 1 = 0.2 ; DevStruct 0.4 * 0.7 = 0.28 ; Orig 0.0 * 1 = 0   ->   mean = 0.84 / 4 = 0.21
    assert comps == pytest.approx({"EFF": 0.36, "Safe": 0.2, "DevStruct": 0.28, "Orig": 0.0})
    assert overall == pytest.approx(0.21)


def test_overall_is_clipped_to_minus_one_one():
    hi = {k: rev(1.4, 1.4, 1.4, 1.4) for k in "abc"}
    lo = {k: rev(-1.4, -1.4, -1.4, -1.4) for k in "abc"}
    none = chair("none", "none", "none", "none")
    assert ac.compute_meta_score(ac.compute_metacore_all(hi, none))[0] == 1.0
    assert ac.compute_meta_score(ac.compute_metacore_all(lo, none))[0] == -1.0


def test_what_the_penalty_does_with_three_two_and_one_reviewers():
    """The same reviewer scores and the same Area Chair Dist text, with 3 / 2 / 1 reviewers that gave a score."""
    meta = lambda rs: ac.compute_meta_score(ac.compute_metacore_all(rs, AREA))[0]
    three = meta(REVIEWERS)                                              # 0.21: penalised (EFF x0.6, DevStruct x0.7)
    without_penalty = sum([0.6, 0.2, 0.4, 0.0]) / 4                      # 0.30: the same three reviewers' mean scores, gamma = 1
    two = meta({k: REVIEWERS[k] for k in ("Qwen 1", "Qwen 2")})          # (0.45 + 0.15 + 0.30 - 0.10) / 4 = 0.20, never penalised
    one = meta({"Qwen 1": REVIEWERS["Qwen 1"]})                          # (0.6 + 0.2 + 0.4 + 0.0) / 4 = 0.30, never penalised
    assert three == pytest.approx(0.21) and without_penalty == pytest.approx(0.30)
    assert three == pytest.approx(without_penalty - 0.09)               # the penalty is worth 0.09 of MetaScore here
    assert two == pytest.approx(0.20) and one == pytest.approx(0.30)


# ---------------------------------------------------------------- rewriting the Area Chair text
def test_format_area_meta_with_scores():
    out = ac.format_area_meta_with_scores(REVIEWERS, AREA)
    for tag, val in (("EFF", "+0.360"), ("Safe", "+0.200"), ("DevStruct", "+0.280"), ("Orig", "+0.000")):
        assert f"[MetaScore_{tag}: {val}]" in out
    assert "[Dist:" not in out and "[Num:" not in out                   # stripped
    last = out.strip().split("\n")[-1]
    assert last == "[MetaScore: +0.210]"
    assert re.search(r"(?mi)^\[MetaScore:\s*([+-]?\d+(?:\.\d+)?)\]\s*$", last)   # the regex run_pipeline uses on the last line


def test_format_keeps_an_existing_overall_tag_and_does_not_add_a_second():
    text = AREA + "[MetaScore: +0.500]\n"
    out = ac.format_area_meta_with_scores(REVIEWERS, text)
    assert out.count("[MetaScore:") == 1 and "+0.210" not in out
