"""scripts/overlap_check.py: the exact-length prefilter against brute force, the counts against hand calculations, and the script end to end on toy CSVs."""
import hashlib, importlib.util, json, os, random, subprocess, sys

import pandas as pd
import pytest

from ampdesign.similarity import identity

ROOT = os.path.join(os.path.dirname(__file__), "..")
spec = importlib.util.spec_from_file_location("overlap_check", os.path.join(ROOT, "scripts", "overlap_check.py"))
oc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oc)


def test_prefiltered_search_equals_brute_force_on_random_sequences():
    rng = random.Random(3)
    refs = ["".join(rng.choice("ACDKLR") for _ in range(rng.randint(5, 14))) for _ in range(150)]
    idx = oc.build_index(refs)
    for _ in range(120):
        q = "".join(rng.choice("ACDKLR") for _ in range(rng.randint(5, 14)))
        brute = any(identity(q, r) >= 0.8 for r in set(refs)) or q in refs
        assert oc.has_identity_at_least(q, idx, 0.8) == brute, q


def test_counts_against_hand_calculation_exact_vs_identity_threshold():
    ref = "AAAAAAAAAA"                                                          # 10-mer
    idx = {"r": oc.build_index([ref, "KKKKKKKKKKKK"])}
    qs = [ref,                                                                  # exact
          "AAAAAAAAAK",                                                         # 1 substitution: identity 0.9
          "AAAAAAAAKK",                                                         # 2 substitutions: identity 0.8 (the limit counts)
          "AAAAAAAKKK",                                                         # 3 substitutions: 0.7 (does not)
          "AAAAAAAA",                                                           # 8-mer inside the 10-mer: 8 matches - 2 gaps = 0.6
          "WWWWWWWWWW"]                                                         # unrelated
    c = oc.count_set(qs, idx, 0.8)
    assert c["r"] == {"n": 6, "n_exact": 1, "n_ge": 3} and c["any"] == c["r"]


def test_a_match_across_different_lengths_is_found_in_both_directions_at_exactly_the_limit():
    idx10, idx9 = oc.build_index(["AAAAAAAAAA"]), oc.build_index(["AAAAAAAAA"])
    assert identity("AAAAAAAAA", "AAAAAAAAAA") == pytest.approx(0.8)                       # 9 matches - 1 gap = 8, divided by 10
    assert oc.has_identity_at_least("AAAAAAAAA", idx10, 0.8) and oc.has_identity_at_least("AAAAAAAAAA", idx9, 0.8)
    assert not oc.has_identity_at_least("AAAAAAAA", idx10, 0.8)                            # 8 matches - 2 gaps = 6, divided by 10 = 0.6


def test_any_is_the_union_over_the_references_and_input_is_normalised():
    idx = {"a": oc.build_index(["AAAAAAAAAA"]), "b": oc.build_index(["CCCCCCCCCC"])}
    c = oc.count_set(["aaaaaaaaaa ", "CCCCCCCCCK", "AAAAAAAAAA", "WWWWWWWWWW"], idx, 0.8)
    assert c["a"] == {"n": 4, "n_exact": 2, "n_ge": 2} and c["b"] == {"n": 4, "n_exact": 0, "n_ge": 1}
    assert c["any"] == {"n": 4, "n_exact": 2, "n_ge": 3}


def test_the_script_writes_counts_only_and_records_the_reference_hash(tmp_path):
    ref = tmp_path / "ref.csv"
    pd.DataFrame({"ID": [1, 2], "SEQUENCE": ["AAAAAAAAAA", "GGGGGGGGGGGG"]}).to_csv(ref, index=False)
    pd.DataFrame({"Sequence": ["AAAAAAAAAA", "KKKKKKKKKK"], "pMIC": [0.0, 1.0]}).to_csv(tmp_path / "tr.csv", index=False)
    pd.DataFrame({"Sequence": ["GGGGGGGGGGGK"], "pMIC": [0.0]}).to_csv(tmp_path / "te.csv", index=False)
    pd.DataFrame({"sequence": ["AAAAAAAAAK", "AAAAAAAAAA", "WWWWWWWWWW"]}).to_csv(tmp_path / "arm.csv", index=False)
    out = tmp_path / "out"
    p = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "overlap_check.py"), "--train", str(tmp_path / "tr.csv"), "--test", str(tmp_path / "te.csv"),
                        "--ref", f"r={ref}", "--arm", f"V9={tmp_path / 'arm.csv'}", "--out-dir", str(out)], capture_output=True, text=True, encoding="utf-8")
    assert p.returncode == 0, p.stderr
    j = json.load(open(out / "overlap.json", encoding="utf-8"))
    assert j["sets"]["TRAIN"]["r"] == {"n": 2, "n_exact": 1, "n_ge": 1}
    assert j["sets"]["TEST"]["r"] == {"n": 1, "n_exact": 0, "n_ge": 1}               # 11 of 12 identical: identity 11/12
    assert j["sets"]["V9"]["any"] == {"n": 3, "n_exact": 1, "n_ge": 2}
    assert j["refs"]["r"]["sha1"] == hashlib.sha1(open(ref, "rb").read()).hexdigest() and j["refs"]["r"]["n_unique"] == 2
    text = (out / "overlap.md").read_text(encoding="utf-8") + json.dumps(j)
    assert "GGGGGGGGGGGG" not in text and "AAAAAAAAAA" not in text                  # counts only: no sequence is written
