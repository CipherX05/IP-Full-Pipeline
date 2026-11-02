"""The closed loop (all four modules). No reinforcement learning, no reward training, no weight updates.

per loop:
 1. generate  V1: VAE samples (and samples near last loop's winners)   V2: ESM2 edits of seed peptides
              V2 takes seeds in batches (winners first, then down the seed-rule ranking) until `n_candidates` is reached
              random: the BASELINE for V2 (same seeds, same number of singles and doubles per seed, but random sites and residues)
 2. drop duplicates and anything already in the training set
 3. Module 1: pMIC regressor + cheap tools (ProtParam, Macrel, ToxinPred) on ALL candidates
 4. pre-rank with the default scorer (no meta) -> shortlist of `expensive_top_k`
    (engineering choice so that structure prediction and LLM reviews stay affordable; set it to >= n_candidates to review all)
 5. Module 1 expensive tools (structure, Foldseek) + Module 2 reviews on the shortlist only
 6. Module 3: final scorer ranks the shortlist -> keep `n_keep`
 7. log novelty (nearest-training identity); optional independent check of the finalists; feed the winners back
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import review_simple as rv
from . import selection as sel
from . import AA
from .review_quality import ReviewQualityError
from .similarity import identity, nearest
from .tools import collect

REVIEW_COLS = ("pmic_pred", "amp_prob", "tox_prob", "plddt", "fs_tm", "charge_ph7", "gravy", "nn_identity")
_NAN_ROW = {"amp_prob": np.nan, "tox_prob": np.nan, "plddt": np.nan, "meta": np.nan}


def _write(path: str, text: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def run_loop(*, version: str, generator, regressor, cheap_tools, expensive_tools, reviewers: dict, chair,
             train_df: pd.DataFrame, out_dir: str, n_loops: int = 3, n_candidates: int = 1000, n_keep: int = 20,
             expensive_top_k: int = 100, review_cols=REVIEW_COLS, batch_size: int = 10, scorer=None, scorer_llm=None,
             seed_rule: str = "diverse_potent", n_seeds: int = 100, seed_opts: dict | None = None, independent=None, round_fn=None,
             log=print) -> pd.DataFrame:
    """independent: optional callable list[str] -> predicted pMIC (HIGHER = MORE POTENT) from a model that is NOT the
    loop's regressor (the paper used APEX 1.1). It is run on the finalists only, written to the output, and never
    used for selection.

    round_fn: optional (candidates, loop_number) -> (shortlist_df, top_df), e.g. macamp_round.make_round_fn(...). When given, steps 3-6 below
    (tools, review, scoring) are replaced by that round, i.e. the MAC-AMP port and its Stage-0 score rank and select instead of the placeholder
    weights. The generators are still called as before, so with round_fn nothing about generation changes."""
    assert version in ("v1", "v2", "random")
    os.makedirs(out_dir, exist_ok=True)
    train_seqs = train_df["sequence"].tolist()
    known = set(train_seqs)
    lo, hi = float(train_df["pMIC"].min()), float(train_df["pMIC"].max())
    default_scorer = sel.make_default_scorer(lo, hi)
    good_rows, bad_rows = _reference_rows(train_df)

    winners: list[str] = []
    seen_all: set[str] = set(known)
    used_seeds: set[str] = set()
    seed_filter_info: dict | None = None
    summary, notes = [], []
    stage_seconds: list[dict] = []

    def say(msg: str):
        notes.append(msg)
        log(msg)

    def write_outputs(stopped=None) -> pd.DataFrame:
        """summary.csv and run_meta.json of the loops finished so far. `stopped` (a dict) is set when the arm was stopped by a review-quality error:
        the finished loops are still documented, and run_meta says that the run did not finish."""
        out = pd.DataFrame(summary)
        out.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
        _write(os.path.join(out_dir, "run_meta.json"), json.dumps({
            "version": version, "n_loops_requested": n_loops, "n_loops_done": len(summary), "n_candidates": n_candidates,
            "n_keep": n_keep, "expensive_top_k": expensive_top_k, "n_train": len(train_df), "seed_rule": seed_rule, "n_seeds": n_seeds,
            "seed_opts": {"max_identity": (seed_opts or {}).get("max_identity"), "n_excluded": len((seed_opts or {}).get("exclude") or ()),
                          "min_net_charge": (seed_opts or {}).get("min_net_charge"), "max_cys_fraction": (seed_opts or {}).get("max_cys_fraction"),
                          "max_cys_count": (seed_opts or {}).get("max_cys_count")},
            "seed_filters": seed_filter_info,
            "cheap_tools": [type(t).__name__ for t in cheap_tools], "expensive_tools": [type(t).__name__ for t in expensive_tools],
            "reviewers": list(reviewers), "agent_written_scorer": scorer_llm is not None and scorer is None,
            "independent_check": independent is not None, "pmic_convention": "negative log MIC, higher = more potent",
            "stopped": stopped, "stage_seconds": stage_seconds, "messages": notes}, indent=2))
        return out

    for loop in range(1, n_loops + 1):
        t0 = time.time()
        # 1. generate
        lineage = None
        if version == "v1":
            cands = generator.generate(n_candidates, winners=winners or None, known=seen_all)
            st = getattr(generator, "last_stats", None) or {}
            if st:
                say(f"loop {loop}: V1 drew {st.get('n_raw')} decodes ({st.get('n_raw_prior')} from the prior, {st.get('n_raw_near')} perturbed around {st.get('n_winners_used')} winners): "
                    f"invalid length {st.get('n_invalid_length')}, exact copies of TRAIN or earlier candidates {st.get('n_in_known')}, duplicates {st.get('n_duplicate')}, kept {st.get('n_kept')}")
        else:                                          # v2 and the random baseline share this path (same seeds; the generator object differs)
            lineage, seed_info = generate_v2(generator, train_df, winners, used_seeds, seen_all, seed_rule, n_seeds, n_candidates, say, loop, seed_opts)
            seed_filter_info = seed_info
            cands = lineage["sequence"].tolist()
        cands = list(dict.fromkeys(c for c in cands if c not in seen_all))[:n_candidates]
        if not cands:
            say(f"loop {loop}: no new candidates; stopping")
            break
        if len(cands) < n_candidates:
            say(f"loop {loop}: only {len(cands)} of {n_candidates} candidates could be generated")
        seen_all.update(cands)
        t_gen = time.time() - t0
        if lineage is not None:                        # the lineage of every V2 candidate: seed, positions, wt, mut, esm_logodds
            lineage[lineage["sequence"].isin(set(cands))].assign(loop=loop).to_csv(os.path.join(out_dir, f"loop{loop}_candidates.csv"), index=False)

        if round_fn is not None:                       # MAC-AMP port: module 1 + module 2 + Stage-0 score do steps 3-6
            t1 = time.time()
            try:
                short, top = round_fn(cands, loop)
            except ReviewQualityError as e:            # the review of this loop is not usable: keep what is written, document the finished loops, stop this arm
                say(f"loop {loop}: STOPPED by the review-quality guard: {e}")
                write_outputs(stopped={"loop": loop, "message": str(e), **e.info})
                raise
            t_round = time.time() - t1
            stage_seconds.append({"loop": loop, "generate_seeds_and_candidates": round(t_gen, 1), "round_all_stages": round(t_round, 1)})
            rho = float("nan")
            if independent is not None:
                try:
                    top = top.copy()
                    top["indep_pred"] = np.asarray(independent(top["sequence"].tolist()), dtype=float)
                    if top["indep_pred"].nunique() > 1 and top["pmic_pred"].nunique() > 1:
                        rho = float(spearmanr(top["pmic_pred"], top["indep_pred"])[0])
                    top.to_csv(os.path.join(out_dir, f"round{loop}_top{n_keep}.csv"), index=False)
                except Exception as e:
                    say(f"loop {loop}: independent predictor failed: {e}")
            winners = top["sequence"].tolist()
            row = {"loop": loop, "generated": len(cands), "shortlisted": len(short), "kept": len(top), "scorer": "macamp_stage0",
                   "mean_pmic_pred_top": float(top["pmic_pred"].mean()), "mean_nn_identity_top": float(top["nn_identity"].mean()),
                   "mean_r_top": float(top["r"].mean()), "seconds_generate": round(t_gen, 1), "seconds_round": round(t_round, 1),
                   "seconds": round(time.time() - t0, 1)}
            if "indep_pred" in top:
                row["mean_indep_pred_top"], row["spearman_pred_vs_indep_top"] = float(top["indep_pred"].mean()), rho
            summary.append(row)
            log(json.dumps(row))
            continue

        # 3. module 1 (cheap, all)
        df = collect(cands, cheap_tools)
        df.insert(0, "sequence", cands)
        df["pmic_pred"] = regressor.predict(cands)
        for c in ("amp_prob", "tox_prob", "plddt"):
            if c not in df:
                df[c] = np.nan
        for c in ("amp_prob", "tox_prob"):
            if df[c].isna().all():
                say(f"loop {loop}: {c} is empty (tool not enabled or not available); the scorer ignores it")

        # 4. pre-rank, shortlist
        df["prescore"] = [default_scorer({**r, "meta": np.nan}) for r in df.to_dict("records")]
        short = df.sort_values("prescore", ascending=False).head(expensive_top_k).copy()

        # 5. expensive tools + reviews on the shortlist
        if expensive_tools:
            ex = collect(short["sequence"].tolist(), expensive_tools)
            for c in ex.columns:
                short[c] = ex[c].values
        short["nn_identity"] = [nearest(s, train_seqs)[0] for s in short["sequence"]]
        rows = short.to_dict("records")
        if reviewers:
            reviews = rv.review_batches(reviewers, rows, list(review_cols), batch_size)
            merged = rv.area_chair(reviews)
            short["meta"], short["disagreement"], short["n_reviewers"] = merged["meta"], merged["D"], merged["n_reviewers"]
            n_unscored = int((merged["n_reviewers"] == 0).sum())
            if n_unscored:
                say(f"loop {loop}: {n_unscored} of {len(rows)} shortlisted candidates got no usable review (meta left empty)")
            if chair is not None:
                try:
                    _write(os.path.join(out_dir, f"loop{loop}_meta_review.txt"), rv.meta_review_text(chair, rows, merged["meta"]))
                except Exception as e:
                    say(f"loop {loop}: chair summary failed: {e}")
        else:
            short["meta"], short["disagreement"], short["n_reviewers"] = np.nan, np.nan, 0

        # 6. module 3
        rows = short.to_dict("records")
        scorer_used = "default"
        if scorer is not None:
            final_scorer, scorer_used = scorer, "given"
        elif scorer_llm is not None:
            fn, code, hist = sel.propose_scorer(scorer_llm, rows, (lo, hi), good_rows, bad_rows)
            _write(os.path.join(out_dir, f"loop{loop}_scorer.json"), json.dumps({"history": hist, "code": code}, indent=2))
            if fn is None:
                say(f"loop {loop}: agent-written scorer rejected {len(hist)} times; using the default scorer")
                final_scorer = default_scorer
            else:
                final_scorer, scorer_used = fn, "agent"
        else:
            final_scorer = default_scorer
        if scorer_used == "agent":
            scores = _finite_scores(final_scorer, rows)
            if scores is None:  # validated on samples, still failed on a real row: never mix two scorers in one ranking
                say(f"loop {loop}: the agent-written scorer failed on the shortlist; using the default scorer for the whole loop")
                scores, scorer_used = [default_scorer(r) for r in rows], "default"
        else:
            scores = [final_scorer(r) for r in rows]
        short["final_score"] = scores
        top = short.sort_values("final_score", ascending=False).head(n_keep).copy()
        top.insert(0, "loop", loop)
        top.insert(1, "version", version)

        # 7. finalist check with an independent predictor (reporting only), then feedback
        rho = float("nan")
        if independent is not None:
            try:
                top["indep_pred"] = np.asarray(independent(top["sequence"].tolist()), dtype=float)
                if top["indep_pred"].nunique() > 1 and top["pmic_pred"].nunique() > 1:
                    rho = float(spearmanr(top["pmic_pred"], top["indep_pred"])[0])
            except Exception as e:
                say(f"loop {loop}: independent predictor failed: {e}")
        top.to_csv(os.path.join(out_dir, f"loop{loop}_top{n_keep}.csv"), index=False)
        short.assign(loop=loop).to_csv(os.path.join(out_dir, f"loop{loop}_shortlist.csv"), index=False)

        winners = top["sequence"].tolist()
        row = {"loop": loop, "generated": len(cands), "shortlisted": len(short), "kept": len(top), "scorer": scorer_used,
               "mean_pmic_pred_top": float(top["pmic_pred"].mean()), "mean_nn_identity_top": float(top["nn_identity"].mean()),
               "seconds": round(time.time() - t0, 1)}
        if independent is not None and "indep_pred" in top:
            row["mean_indep_pred_top"] = float(top["indep_pred"].mean())
            row["spearman_pred_vs_indep_top"] = rho
        summary.append(row)
        log(json.dumps(row))
    return write_outputs()


def _finite_scores(fn, rows: list[dict]):
    """Scores for all rows, or None if the function raised or returned a non-finite value on any row."""
    try:
        vals = [fn(r) for r in rows]
    except Exception:
        return None
    return vals if all(isinstance(v, (int, float)) and np.isfinite(v) for v in vals) else None


def _reference_rows(train_df: pd.DataFrame, frac: float = 0.1, cap: int = 20):
    """Known potent and known weak training peptides, as rows with only pmic_pred filled, for the scorer validator.
    It checks that an agent-written scorer ranks potent above weak when nothing else is known."""
    y = train_df["pMIC"]
    k = max(1, min(cap, int(len(train_df) * frac)))
    good = train_df.loc[y.nlargest(k).index, "pMIC"]
    bad = train_df.loc[y.nsmallest(k).index, "pMIC"]
    mk = lambda v: {"pmic_pred": float(v), **_NAN_ROW}
    return [mk(v) for v in good], [mk(v) for v in bad]


_SEED_CACHE: dict = {}


def rank_seeds(train_df: pd.DataFrame, rule: str, max_identity: float = 0.5, exclude=()) -> list[str]:
    """All training peptides in seed order (minus `exclude`). The seed rule is an OPEN decision:
      diverse_potent  most potent first, but a peptide is skipped while it has identity >= max_identity (ampdesign.similarity.identity) to a
                      seed already taken; the skipped ones follow, most potent first, so the list still covers the whole training set. This is the
                      default: the top pMIC labels look noisy (4 of the 10 highest are variants of one Cys-rich sequence; see CLAUDE.md), and
                      seeds picked by potency alone inherit that.
      top_pmic        most potent first, no diversity. Kept for comparison only.
      random          fixed permutation (seed 42).
    `exclude` is for peptides Tanish rejects after looking at the top labels by eye."""
    drop = set(exclude or ())
    df = train_df[~train_df["sequence"].isin(drop)] if drop else train_df
    if rule == "top_pmic":
        return df.sort_values("pMIC", ascending=False, kind="stable")["sequence"].tolist()
    if rule == "random":
        return df.sample(frac=1.0, random_state=42)["sequence"].tolist()
    if rule == "diverse_potent":
        order = df.sort_values("pMIC", ascending=False, kind="stable")["sequence"].tolist()
        key = (tuple(order), float(max_identity))
        if key not in _SEED_CACHE:
            taken: list[str] = []
            skipped: list[str] = []
            for s in order:
                (skipped if any(identity(s, t) >= max_identity for t in taken) else taken).append(s)
            _SEED_CACHE[key] = taken + skipped
        return list(_SEED_CACHE[key])
    raise ValueError(f"unknown seed rule {rule!r}")


def pick_seeds(train_df: pd.DataFrame, rule: str, n: int, **opts) -> list[str]:
    return rank_seeds(train_df, rule, **opts)[:n]


def net_charge(seq: str) -> int:
    """Simple net charge for the seed filter: K + R - D - E (His and the termini are ignored). A placeholder definition."""
    return seq.count("K") + seq.count("R") - seq.count("D") - seq.count("E")


def cys_fraction(seq: str) -> float:
    return seq.count("C") / len(seq) if seq else 0.0


def _length_summary(seqs) -> dict:
    n = [len(x) for x in seqs]
    return {"min": int(min(n)), "median": float(np.median(n)), "max": int(max(n))} if n else {"min": None, "median": None, "max": None}


def seed_filters(train_df: pd.DataFrame, min_net_charge=None, max_cys_fraction=None, max_cys_count=None):
    """Placeholder seed filters (config esm2.seed_min_net_charge / seed_max_cys_fraction / seed_max_cys_count; None = that filter is off). Peptides with
    a residue outside the 20 canonical amino acids are always removed (the generator cannot score them). Applied in this order to the TRAIN table, before
    the seed rule ranks the rest: non-canonical, net charge, Cys fraction, Cys count. Returns (eligible_df, info): info has the sequential counts
    ('removed', each peptide counted at the first filter it fails), the independent counts ('fails', how many fail each filter on its own) and the
    length distribution (min / median / max) of the eligible peptides."""
    seqs = train_df["sequence"]
    ok_canon = seqs.map(lambda s: set(s) <= set(AA) and len(s) > 0)
    ok_charge = seqs.map(lambda s: net_charge(s) >= min_net_charge) if min_net_charge is not None else pd.Series(True, index=train_df.index)
    ok_cys = seqs.map(lambda s: cys_fraction(s) <= max_cys_fraction) if max_cys_fraction is not None else pd.Series(True, index=train_df.index)
    ok_count = seqs.map(lambda s: s.count("C") <= max_cys_count) if max_cys_count is not None else pd.Series(True, index=train_df.index)
    keep1 = ok_canon
    keep2 = keep1 & ok_charge
    keep3 = keep2 & ok_cys
    keep4 = keep3 & ok_count
    info = {"n_train": int(len(train_df)),
            "removed": {"noncanonical": int((~keep1).sum()), "net_charge": int((keep1 & ~ok_charge).sum()), "cys_fraction": int((keep2 & ~ok_cys).sum()),
                        "cys_count": int((keep3 & ~ok_count).sum())},
            "fails": {"noncanonical": int((~ok_canon).sum()), "net_charge": int((~ok_charge).sum()), "cys_fraction": int((~ok_cys).sum()),
                      "cys_count": int((~ok_count).sum())},
            "min_net_charge": min_net_charge, "max_cys_fraction": max_cys_fraction, "max_cys_count": max_cys_count, "eligible": int(keep4.sum()),
            "eligible_length": _length_summary(seqs[keep4])}
    return train_df[keep4], info


def seed_options_from_config(e: dict) -> dict:
    """The seed options (rank_seeds / seed_filters) from the config's esm2: block."""
    return {"max_identity": e.get("seed_max_identity", 0.5), "exclude": e.get("seed_exclude") or [],
            "min_net_charge": e.get("seed_min_net_charge"), "max_cys_fraction": e.get("seed_max_cys_fraction"),
            "max_cys_count": e.get("seed_max_cys_count", 1)}          # default 1; an explicit null switches the filter off


def select_seeds(train_df, winners, used_seeds, rule, n_seeds, seed_opts=None, say=print, loop=1):
    """The seeds of one V2 loop: last loop's winners first (not filtered: the pipeline picked them), then TRAIN peptides in the order of the seed rule
    (default diverse_potent) AFTER the seed filters, skipping seeds already used in this run, until n_seeds. Returns (seeds, filter_info) and logs how
    many peptides each filter removed."""
    o = dict(seed_opts or {})
    eligible, info = seed_filters(train_df, o.get("min_net_charge"), o.get("max_cys_fraction"), o.get("max_cys_count"))
    rm, fl = info["removed"], info["fails"]
    off = lambda key: " (filter off)" if info[key] is None else ""
    L = info["eligible_length"]
    say(f"loop {loop}: seed filters on {info['n_train']} TRAIN peptides, applied in this order: removed {rm['noncanonical']} with non-canonical residues"
        f"; net charge >= {info['min_net_charge']}: removed {rm['net_charge']}{off('min_net_charge')}"
        f"; Cys fraction <= {info['max_cys_fraction']}: removed {rm['cys_fraction']}{off('max_cys_fraction')}"
        f"; Cys count <= {info['max_cys_count']}: removed {rm['cys_count']}{off('max_cys_count')}"
        f"; {info['eligible']} eligible (on their own, {fl['net_charge']} fail the charge filter, {fl['cys_fraction']} the Cys-fraction filter and "
        f"{fl['cys_count']} the Cys-count filter)")
    if info["eligible"]:
        say(f"loop {loop}: length of the {info['eligible']} eligible seeds: min {L['min']}, median {L['median']:g}, max {L['max']}")
    ranked = rank_seeds(eligible, rule, max_identity=o.get("max_identity", 0.5), exclude=o.get("exclude") or ())
    first = set(winners)
    pool = [s for s in list(winners) + [s for s in ranked if s not in first] if s not in used_seeds]
    seeds = list(dict.fromkeys(pool))[:n_seeds]
    n_win = sum(s in first for s in seeds)
    info = {**info, "n_seeds": len(seeds), "seeds_length": _length_summary(seeds)}
    if len(seeds) < n_seeds:
        say(f"loop {loop}: only {len(seeds)} of {n_seeds} seeds available (seed pool exhausted)")
    say(f"loop {loop}: {len(seeds)} seeds ({n_win} winners of the previous loop, {len(seeds) - n_win} from TRAIN by rule {rule})"
        + (f"; seed length min {info['seeds_length']['min']}, median {info['seeds_length']['median']:g}, max {info['seeds_length']['max']}" if seeds else ""))
    return seeds, info


def generate_v2(generator, train_df, winners, used_seeds, seen_all, rule, n_seeds, n_candidates, say, loop, seed_opts=None):
    """V2 candidates for one loop: select_seeds, then ONE generator call (single mutants of every seed, then double mutants until n_candidates;
    see generators/esm_lm.py). Returns (lineage DataFrame, seed filter info). A seed is used once per run (the ESM2 edit of the same seed is
    deterministic, so a second use would only repeat sequences that are already in seen_all)."""
    t0 = time.time()
    seeds, info = select_seeds(train_df, winners, used_seeds, rule, n_seeds, seed_opts, say, loop)
    t_select = time.time() - t0
    used_seeds.update(seeds)
    t0 = time.time()
    cand = generator.generate(seeds, known=seen_all, n_target=n_candidates)
    t_generate = time.time() - t0
    st = getattr(generator, "last_stats", None) or {}
    if st:
        say(f"loop {loop}: {st.get('singles_kept')} single + {st.get('doubles_added')} double mutants = {len(cand)} computational candidates "
            f"(target {n_candidates}; dropped as known {st.get('singles_dropped_known')}, as duplicate {st.get('singles_dropped_duplicate')}, "
            f"as same composition as the seed {st.get('dropped_same_composition')}); "
            f"ESM2 scoring {st.get('seconds_per_seed_mean', 0):.1f} s per seed; seed selection {t_select:.1f} s, candidate generation {t_generate:.1f} s")
    if len(cand) < n_candidates:
        say(f"loop {loop}: no more single or double mutants of these {len(seeds)} seeds: {len(cand)} of {n_candidates}")
    return cand, info
