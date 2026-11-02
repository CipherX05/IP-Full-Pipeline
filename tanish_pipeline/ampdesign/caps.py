"""OURS (a DEVIATION from MAC-AMP, added 2 Nov 2026 at Tanish's direction). Optional caps on the kept set of a round. Both are OFF by default.

MAC-AMP keeps the top `n_keep` by r. With a cap the final selection walks the same r ranking and skips a peptide when keeping it would exceed

  max_per_root : N kept peptides that share one lineage root (V2: the TRAIN seed the candidate descends from, see lineage.py), or
  max_per_nn   : N kept peptides that share the same nearest-TRAIN peptide (made for V1, which has no lineage; works for any arm),

then goes on down the ranking, so `n_keep` is still filled whenever the shortlist has enough peptides that satisfy the caps. If it does not, FEWER than
`n_keep` are kept and the round says so (nothing is relaxed silently). The cap acts only on the ranking inside the shortlist (it does not change which
peptides are shortlisted or reviewed). `rank` keeps the uncapped r-rank, so it has gaps, as with tox_filter. The skipped peptides are written out
(round<L>_cap_skipped.csv) so that the uncapped ranking (the shortlist file sorted by `rank`) can be reconstructed from the capped one."""
from __future__ import annotations

from collections import Counter

import pandas as pd

SKIPPED_COLUMNS = ["sequence", "rank", "r", "G", "root_seed", "nn_train_seq", "reason", "same_root_already_kept", "same_nn_already_kept"]


def check_cap(name: str, value):
    """None (off) or an integer >= 1. A bool, a float with a fraction, 0 or a negative number is a mistake in the config, not a setting."""
    if value is None:
        return None
    if isinstance(value, bool) or int(value) != value or value < 1:
        raise ValueError(f"{name} must be null (off) or an integer >= 1, got {value!r}")
    return int(value)


def apply_caps(ranked: pd.DataFrame, n_keep: int, max_per_root=None, max_per_nn=None):
    """ranked: the candidates in r order with columns sequence, rank, r, G and, for an active cap, root_seed (max_per_root) / nn_train_seq (max_per_nn).
    Returns (kept, skipped). `skipped` lists, in r order, every peptide passed over because of a cap BEFORE `n_keep` was filled (the peptides further
    down the ranking were never looked at), with the reason ('root', 'nn' or 'root+nn') and how many kept peptides already shared its root / nearest."""
    max_per_root, max_per_nn = check_cap("max_per_root", max_per_root), check_cap("max_per_nn", max_per_nn)
    root_n, nn_n = Counter(), Counter()
    keep, skipped = [], []
    for i, r in enumerate(ranked.to_dict("records")):
        if len(keep) >= n_keep:
            break
        root, nn = r.get("root_seed"), r.get("nn_train_seq")
        why = []
        if max_per_root is not None and root_n[root] >= max_per_root:
            why.append("root")
        if max_per_nn is not None and nn_n[nn] >= max_per_nn:
            why.append("nn")
        if why:
            skipped.append({"sequence": r["sequence"], "rank": r.get("rank"), "r": r.get("r"), "G": r.get("G"), "root_seed": root, "nn_train_seq": nn,
                            "reason": "+".join(why), "same_root_already_kept": root_n[root] if max_per_root is not None else None,
                            "same_nn_already_kept": nn_n[nn] if max_per_nn is not None else None})
            continue
        keep.append(i)
        root_n[root] += 1
        nn_n[nn] += 1
    return ranked.iloc[keep].copy(), pd.DataFrame(skipped, columns=SKIPPED_COLUMNS)
