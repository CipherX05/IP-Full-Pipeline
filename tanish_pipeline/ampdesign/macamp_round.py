"""OURS (not upstream code). One MAC-AMP evaluation + ranking round on a list of candidate sequences.

It chains the ported pieces in the order upstream's training loop uses them (run_ppo_training.py, lines ~455-481), with the engineering split we
already had (cheap tools on everything, structure and LLM review only on a shortlist):

 1. Module 1, cheap tools on ALL candidates: ProtParam, ToxinPred3 (Va), Macrel (Sb), our regressor -> MIC (ug/mL) -> Hill score Sa.
 2. Pre-score G = Sa^0.5 * Sb^0.5 (Stage 0 without the gate) -> shortlist of `expensive_top_k`.
 3. Module 1, expensive tools on the shortlist: structure (ESMFold or OmegaFold) -> pLDDT, then Foldseek against the template structures
    (the 10 most potent training peptides) -> similarity.
 4. Module 2: the shortlist is SHUFFLED with a seeded RNG (`batch_seed`; DEVIATION, 27 Oct 2026: it used to be cut in pre-score order, so batch 0
    held the best peptides and batch-level Sc noise fell systematically on them), then cut into batches of `batch_size` (upstream: 10). For every
    batch: the reviewers (default Qwen + Gemini) each write four lines, the Area Chair (Gemini) aggregates them, the hard logic
    (area_chair_calculate_helper) turns that into the batch's MetaScore Sc in [-1, 1]. `batch_seed=None` keeps the pre-score order.
 5. Stage-0 score per peptide:  r_i = clip01( sqrt(Sa_i) * sqrt(Sb_i) * sigmoid(6 * ((Sc + 1) / 2 - 0.52)) ).
    Sa_i and Sb_i are the peptide's own; Sc is the BATCH's, shared by its members (upstream does exactly this). So inside a batch the ranking is by
    G alone; toxicity and structure reach the ranking only through the reviewers' Sc, as upstream. They are shown to the reviewers, and they are
    in the output tables.
 6. Rank by r (ties: G, then sequence), keep `n_keep`. Ranking itself is MAC-AMP-faithful. Reporting only: every table has `tox_flag`
    (ToxinPred 3 Hybrid Score >= `tox_flag_threshold`, default 0.38 = the threshold the ported toxinpred3_predict uses; <NA> if the tool failed).
    With `tox_filter=True` (default False) flagged peptides are removed from the final top `n_keep` (the next best take their place; `rank`
    stays the faithful rank, so it then has gaps). Peptides whose ToxinPred 3 call failed are not removed: they are not known to be toxic.

Failed tools: upstream's fallback value is -1.0 (0.0 for a failed structure or MIC). The reviewer prompt promises "missing values are filled with
null", so those sentinels become null in the JSON the reviewers see; the tables keep the raw value and a `*_failed` flag.
"""
from __future__ import annotations

import glob
import json
import math
import os
import shutil
import time
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .macamp_port import boundary
from .macamp_port.discussion_agents import build_agents_by_experiment, is_failed_reply, run_pipeline, _load_prompt
from .macamp_port.evaluation_service import Evaluator, compute_rewards, safe_pow
from .similarity import nearest

_FAIL = {"amp_score": (-1.0,), "toxicity_score": (-1.0,), "plddt_score": (-1.0, 0.0), "similarity_score": (-1.0,), "mic_original": (-1.0, 0.0)}


def build_template_structures(train_df: pd.DataFrame, out_dir: str, n: int = 10, structure: str = "esmfold", workspace: Optional[str] = None) -> str:
    """Predict the structures of the `n` most potent training peptides (HIGHEST pMIC) and put them in <out_dir>/ref_pdbs. Returns that folder.
    The paper used 10 templates."""
    from .macamp_port.evaluation_service import omegafold_predict
    from .macamp_port.esmfold_structure import esmfold_pdb_files, esmfold_predict

    ref = os.path.join(out_dir, "ref_pdbs")
    os.makedirs(ref, exist_ok=True)
    top = train_df.sort_values("pMIC", ascending=False, kind="stable").head(n)
    seqs = top["sequence"].tolist()
    work = os.path.join(workspace or out_dir, "tmp_templates")
    if structure == "esmfold":
        esmfold_predict(seqs, tmp_dir=work)
        pdbs = esmfold_pdb_files(work, len(seqs))
    else:
        omegafold_predict(seqs, tmp_dir=work)
        pdbs = [next(iter(glob.glob(os.path.join(work, f"query_pdb_{i}", "*.pdb"))), None) for i in range(len(seqs))]
    kept = []
    for rank, (seq, pmic, p) in enumerate(zip(seqs, top["pMIC"], pdbs), start=1):
        if p and os.path.exists(p):
            shutil.copy(p, os.path.join(ref, f"template_{rank:02d}.pdb"))
            kept.append({"template": f"template_{rank:02d}", "sequence": seq, "pMIC": float(pmic)})
    pd.DataFrame(kept).to_csv(os.path.join(ref, "templates.csv"), index=False)
    if len(kept) < n:
        raise RuntimeError(f"only {len(kept)} of {n} template structures could be predicted")
    return ref


def _none_if_failed(key: str, v):
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(v) or any(v == f for f in _FAIL.get(key, ())):
        return None
    return v


def _G(sa: float, sb: float) -> float:
    return safe_pow(sa, 0.5, 1e-6) * safe_pow(sb, 0.5, 1e-6)


def _merge_dim_dicts(dicts, fn):
    """{dim: value} dicts from several reviews -> one dict, `fn` applied to the list of values of each dim (None if any review has no dict)."""
    if any(not isinstance(d, dict) for d in dicts):
        return None
    return {k: fn([d[k] for d in dicts]) for k in dicts[0]}


DEFAULT_TOX_FLAG_THRESHOLD = 0.38        # = the `threshold` default of the ported toxinpred3_predict (a test keeps the two equal)


def tox_flag(toxicity, threshold: float = DEFAULT_TOX_FLAG_THRESHOLD):
    """Nullable boolean per peptide: True when the ToxinPred 3 Hybrid Score >= threshold, False below it, <NA> when the tool failed
    (-1.0 or NaN). A failed tool is not evidence that a peptide is safe, so it is neither True nor False."""
    out = []
    for v in toxicity:
        try:
            x = float(v)
        except (TypeError, ValueError):
            out.append(pd.NA)
            continue
        out.append(pd.NA if (math.isnan(x) or x == -1.0) else bool(x >= threshold))
    return pd.array(out, dtype="boolean")


def run_macamp_round(candidates, *, evaluator: Evaluator, regressor, train_df: pd.DataFrame, out_dir: str, loop_id: int = 1,
                     n_keep: int = 20, expensive_top_k: int = 100, batch_size: int = 10, review: bool = True,
                     experiment: str = "qwen_gemini_reviewers_gemini_ac", local_models=None, ollama_host=None, local_options=None,
                     gemini_model=None, rescore: bool = False, agents=None, run_pipeline_fn: Callable = run_pipeline,
                     batch_seed: Optional[int] = 42, tox_flag_threshold: float = DEFAULT_TOX_FLAG_THRESHOLD, tox_filter: bool = False,
                     review_repeats: int = 1, log: Callable = print):
    """Returns (shortlist_df, top_df). review=False skips module 2: r is then G alone (Sc and g are NaN) and the table says so.
    batch_seed: seed of the shuffle of the shortlist before it is cut into review batches (None = keep the pre-score order).
    tox_flag_threshold / tox_filter: see the module docstring, item 6.
    review_repeats: 1 = one review per batch, as upstream. N > 1 (DEVIATION, 28 Oct 2026): every batch is reviewed N times with fresh LLM calls and
      the batch's Sc is the mean of the N values (Sc is a noisy number built from sampled LLM text). The batch json keeps every Sc (`Sc_repeats`),
      their sd (`Sc_sd`) and, for N > 1, every review in full (`repeats`); `responders` / `gamma` are the minimum over the reviews, `components`
      the mean, `penalty_applied` true if any review applied it, `reviewers_failed` / `area_chair_failed` flag a failure in any review."""
    if int(review_repeats) != review_repeats or review_repeats < 1:
        raise ValueError(f"review_repeats must be an integer >= 1, got {review_repeats!r}")
    review_repeats = int(review_repeats)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    boundary.set_regressor(regressor)
    cands = list(dict.fromkeys(candidates))
    n = len(cands)
    train_seqs = train_df["sequence"].tolist()

    # 1. cheap tools on everything
    t_stage = time.time()
    cheap = evaluator.run_cheap_tools(cands)
    sa = np.asarray(cheap["mic_score"], dtype=float)
    sb = np.asarray(cheap["antimicrobial_activity"], dtype=float)
    df = pd.DataFrame({"sequence": cands, "pmic_pred": np.asarray(regressor.predict(cands), dtype=float),
                       "mic_ug_ml": cheap["mic_original"], "Sa": sa, "Sb": sb, "toxicity": cheap["toxicity"]})
    df["G_pre"] = [_G(a, b) for a, b in zip(df["Sa"], df["Sb"])]
    df["amp_failed"], df["tox_failed"] = df["Sb"] == -1.0, df["toxicity"] == -1.0
    df["tox_flag"] = tox_flag(df["toxicity"], tox_flag_threshold)
    df = df.sort_values(["G_pre", "sequence"], ascending=[False, True], kind="stable").reset_index(drop=True)
    df["shortlisted"] = df.index < expensive_top_k
    df.to_csv(os.path.join(out_dir, f"round{loop_id}_scored.csv"), index=False)
    short = df[df["shortlisted"]].copy().reset_index(drop=True)
    seqs = short["sequence"].tolist()
    log(f"round {loop_id}: {n} candidates, cheap tools done, shortlist {len(seqs)}")
    sec_cheap, t_stage = time.time() - t_stage, time.time()

    # 3. expensive tools on the shortlist
    struct = evaluator.run_structure_tools(seqs)
    sec_struct, t_stage = time.time() - t_stage, time.time()
    short["plddt"] = struct["structure_prediction"]
    short["similarity"] = struct["similarity_analysis"]
    short["nn_identity"] = [nearest(s, train_seqs)[0] for s in seqs]
    short["plddt_failed"] = [v in (-1.0, 0.0) for v in short["plddt"]]
    short["sim_failed"] = [v == -1.0 or (isinstance(v, float) and math.isnan(v)) for v in short["similarity"]]
    n_nosim = int(short["sim_failed"].sum())
    log(f"round {loop_id}: similarity not available for {n_nosim} of {len(seqs)} shortlisted peptides"
        + (" (Foldseek missing or failed: the reviewers get 'foldseek_similarity: not available' and are told not to infer it)" if n_nosim else ""))

    # peptides_info as upstream's parse_batch_evaluation builds it, failures turned into null
    phys = cheap["physicochemical_properties"]
    phys_by_seq = {c: phys[i] for i, c in enumerate(cands)}
    peptides_info = []
    for r in short.to_dict("records"):
        peptides_info.append({
            "sequence": r["sequence"], "physicochemical_propertie": phys_by_seq.get(r["sequence"]),
            "amp_score": _none_if_failed("amp_score", r["Sb"]), "toxicity_score": _none_if_failed("toxicity_score", r["toxicity"]),
            "plddt_score": _none_if_failed("plddt_score", r["plddt"]), "similarity_score": _none_if_failed("similarity_score", r["similarity"]),
            "mic_score": r["Sa"], "mic_original": _none_if_failed("mic_original", r["mic_ug_ml"])})

    # 4. module 2: batches of `batch_size`. The shortlist is in pre-score order (best G first); with a batch_seed it is shuffled first, so the
    #    batch-level Sc noise does not fall systematically on the best peptides. `order[k]` = position in the shortlist of the k-th peptide to review,
    #    and every per-batch result is written back to that position, so the table's Sc and batch always belong to the right peptide.
    sc_by_idx = np.full(len(seqs), np.nan)
    batch_id = np.full(len(seqs), -1)
    batch_notes = []
    if review and seqs:
        if agents is None:
            reviewer_prompt, chair_prompt = _load_prompt()
            agents = build_agents_by_experiment(experiment, reviewer_prompt, chair_prompt, local_models=local_models, ollama_host=ollama_host,
                                                local_options=local_options, rescore=rescore, gemini_model=gemini_model)
        order = np.arange(len(seqs)) if batch_seed is None else np.random.RandomState(int(batch_seed)).permutation(len(seqs))
        for b, start in enumerate(range(0, len(order), batch_size)):
            t_batch = time.time()
            idx = order[start:start + batch_size]
            chunk = [peptides_info[i] for i in idx]
            # review_repeats > 1 (deviation, 28 Oct 2026): the same batch is reviewed that many times with fresh LLM calls and Sc is the mean
            reps = []
            for rep in range(review_repeats):
                diag: dict = {}
                comments, sc_k, evaluations = run_pipeline_fn(chunk, skip_agents=[], experiment=experiment, diagnostics=diag, agents_override=agents,
                                                              meta={"stage": "round", "iter": loop_id, "response_id": b, "repeat": rep})
                # a failed LLM call comes back as a fixed "did not provide a comment" text and the round would otherwise carry on as if it were a review
                reps.append({"Sc": float(sc_k), "comments": comments, "evaluations": evaluations, "diag": diag,
                             "reviewers_failed": [name for name, text in evaluations.items() if is_failed_reply(text)],
                             "area_chair_failed": diag.get("ac_raw") is not None and is_failed_reply(diag.get("ac_raw"))})
            sc_list = [r["Sc"] for r in reps]
            sc = float(np.mean(sc_list))
            sc_by_idx[idx] = sc
            batch_id[idx] = b
            first = reps[0]
            multi = review_repeats > 1
            reviewers_failed = [n for n in first["evaluations"] if any(n in r["reviewers_failed"] for r in reps)]
            chair_failed = any(r["area_chair_failed"] for r in reps)
            d0 = first["diag"]
            note = {"batch": b, "size": len(chunk), "Sc": sc,
                    "parse_ok": all(r["diag"].get("parse_ok") for r in reps) if multi else d0.get("parse_ok"),
                    "responders": _merge_dim_dicts([r["diag"].get("responders") for r in reps], min) if multi else d0.get("responders"),
                    "gamma": _merge_dim_dicts([r["diag"].get("gamma") for r in reps], min) if multi else d0.get("gamma"),
                    "penalty_applied": any(r["diag"].get("penalty_applied") for r in reps) if multi else d0.get("penalty_applied"),
                    "components": _merge_dim_dicts([r["diag"].get("components") for r in reps], lambda v: float(np.mean(list(v)))) if multi else d0.get("components"),
                    "reviewers": list(first["evaluations"]), "reviewers_failed": reviewers_failed, "area_chair_failed": chair_failed,
                    "prescore_ranks": [int(i) + 1 for i in idx], "no_similarity": sum(1 for p in chunk if p["similarity_score"] is None),
                    "review_repeats": review_repeats, "Sc_repeats": sc_list, "seconds": round(time.time() - t_batch, 1)}
            if multi:
                note["Sc_sd"] = float(np.std(sc_list, ddof=1))
            batch_notes.append(note)
            if reviewers_failed or chair_failed:
                bad = [k + 1 for k, r in enumerate(reps) if r["reviewers_failed"] or r["area_chair_failed"]]
                log(f"WARNING round {loop_id} batch {b}: LLM call failed for reviewers {reviewers_failed}"
                    f"{' and for the Area Chair (its comments are empty, and without its [Dist] groups no disagreement penalty can apply)' if chair_failed else ''}."
                    f"{f' (in review {bad} of {review_repeats})' if multi else ''}"
                    f" Sc was computed from the reviewers that answered.")
            record = {**note, "sequences": [p["sequence"] for p in chunk], "reviewer_outputs": first["evaluations"],
                      "area_chair_raw": d0.get("ac_raw"), "area_chair_formatted": d0.get("ac_formatted"), "meta_comments": first["comments"]}
            if multi:                                    # every review in full; the top-level fields above are review 1
                record["repeats"] = [{"repeat": k + 1, "Sc": r["Sc"], "parse_ok": r["diag"].get("parse_ok"), "responders": r["diag"].get("responders"),
                                      "gamma": r["diag"].get("gamma"), "penalty_applied": r["diag"].get("penalty_applied"),
                                      "components": r["diag"].get("components"), "reviewers_failed": r["reviewers_failed"],
                                      "area_chair_failed": r["area_chair_failed"], "reviewer_outputs": r["evaluations"],
                                      "area_chair_raw": r["diag"].get("ac_raw"), "area_chair_formatted": r["diag"].get("ac_formatted"),
                                      "meta_comments": r["comments"]} for k, r in enumerate(reps)]
            with open(os.path.join(out_dir, f"round{loop_id}_batch{b}.json"), "w", encoding="utf-8") as f:
                json.dump(record, f, indent=2, default=str)
            log(f"round {loop_id}: batch {b} Sc={sc:+.3f}"
                + (f" (mean of {review_repeats} reviews {[round(x, 3) for x in sc_list]}, sd {note['Sc_sd']:.3f})" if multi else "")
                + f" responders={d0.get('responders')} penalty_applied={note['penalty_applied']}")
    short["batch"], short["Sc"] = batch_id, sc_by_idx
    sec_review, t_stage = time.time() - t_stage, time.time()

    # 5. Stage-0 score
    short["G"] = [_G(a, b) for a, b in zip(short["Sa"], short["Sb"])]
    short["g"] = [1.0 / (1.0 + math.exp(-6.0 * (0.5 * (sc + 1.0) - 0.52))) if not math.isnan(sc) else float("nan") for sc in short["Sc"]]
    short["r"] = [compute_rewards(a, b, sc) if not math.isnan(sc) else min(1.0, G) for a, b, sc, G in zip(short["Sa"], short["Sb"], short["Sc"], short["G"])]
    short["scoring"] = "stage0" if review else "G_only"
    short = short.sort_values(["r", "G", "sequence"], ascending=[False, False, True], kind="stable").reset_index(drop=True)
    short["rank"] = short.index + 1
    flagged = short["tox_flag"].fillna(False).astype(bool)
    top_unfiltered = short.head(n_keep)
    top = (short[~flagged] if tox_filter else short).head(n_keep).copy()
    tox_summary = {"threshold": tox_flag_threshold, "filter": bool(tox_filter), "flagged_in_shortlist": int(flagged.sum()),
                   "flagged_in_top": int(top["tox_flag"].fillna(False).astype(bool).sum()),
                   "failed_in_top": int(top["tox_failed"].sum()),
                   "removed_by_filter": int((~top_unfiltered["sequence"].isin(top["sequence"])).sum()) if tox_filter else 0}
    log(f"round {loop_id}: tox_flag (ToxinPred 3 >= {tox_flag_threshold}): {tox_summary['flagged_in_shortlist']} of {len(short)} shortlisted, "
        f"{tox_summary['flagged_in_top']} of the {len(top)} kept"
        + (f"; tox_filter on: {tox_summary['removed_by_filter']} flagged peptide(s) removed from the top" if tox_filter else "; tox_filter off: ranking unchanged")
        + (f"; {tox_summary['failed_in_top']} kept peptide(s) have no ToxinPred 3 value" if tox_summary["failed_in_top"] else ""))

    short.to_csv(os.path.join(out_dir, f"round{loop_id}_shortlist.csv"), index=False)
    top.to_csv(os.path.join(out_dir, f"round{loop_id}_top{n_keep}.csv"), index=False)
    with open(os.path.join(out_dir, f"round{loop_id}_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"candidates": n, "shortlisted": len(seqs), "kept": len(top), "review": review, "experiment": experiment if review else None,
                   "batch_seed": batch_seed, "review_repeats": review_repeats, "tox": tox_summary, "no_similarity": n_nosim,
                   "batches": batch_notes,
                   "llm_failures": {"batches_with_failed_reviewer": sum(1 for x in batch_notes if x["reviewers_failed"]),
                                    "batches_with_failed_area_chair": sum(1 for x in batch_notes if x["area_chair_failed"])},
                   "failed": {"macrel": int(df["amp_failed"].sum()), "toxinpred3": int(df["tox_failed"].sum()),
                              "structure": int(short["plddt_failed"].sum()), "foldseek": int(short["sim_failed"].sum())},
                   "seconds_stage": {"cheap_tools_all_candidates": round(sec_cheap, 1), "structure_tools_shortlist": round(sec_struct, 1),
                                     "llm_review": round(sec_review, 1), "scoring_and_writing": round(time.time() - t_stage, 1)},
                   "tool_timings": {"cheap": cheap.get("timings"), "structure": struct.get("timings")},
                   "seconds": round(time.time() - t0, 1)}, f, indent=2, default=str)
    return short, top


def make_round_fn(**kwargs) -> Callable:
    """round_fn for loop.run_loop(round_fn=...): (candidates, loop_number) -> (shortlist_df, top_df)."""
    def round_fn(cands, loop_id):
        return run_macamp_round(cands, loop_id=loop_id, **kwargs)
    return round_fn


def apply_env(cfg: dict):
    """macamp.env entries go into os.environ unless the variable is already set (tool paths only; API keys are never read from or written to the config)."""
    for k, v in ((cfg.get("macamp") or {}).get("env") or {}).items():
        os.environ.setdefault(k, str(v))


def round_fn_from_config(cfg: dict, train_df: pd.DataFrame, regressor, out_dir: str, review: bool = True, log: Callable = print):
    """(round_fn for loop.run_loop, {setup stage: seconds}) from config.yaml (macamp: and loop: blocks); the same set-up as scripts/run_macamp_round.py.
    The Foldseek template structures (the macamp.n_templates most potent TRAIN peptides) are predicted into <out_dir>/ref_pdbs unless templates.csv is already there."""
    from .macamp_port.discussion_agents import DEFAULT_LOCAL_OPTIONS
    m, lp = cfg["macamp"], cfg["loop"]
    apply_env(cfg)
    setup = {}
    boundary.set_regressor(regressor)
    ref = os.path.join(out_dir, "ref_pdbs")
    t = time.time()
    if not os.path.exists(os.path.join(ref, "templates.csv")):
        ref = build_template_structures(train_df, out_dir, n=m["n_templates"], structure=m["structure"])
    setup["template_structures"] = round(time.time() - t, 1)
    ev = Evaluator(ref_pdb_path=ref, structure=m["structure"], workspace_dir=os.path.join(out_dir, "workspace"))
    opts = {**DEFAULT_LOCAL_OPTIONS, **(m.get("ollama") or {})}
    fn = make_round_fn(evaluator=ev, regressor=regressor, train_df=train_df, out_dir=out_dir, n_keep=lp["n_keep"], expensive_top_k=lp["expensive_top_k"],
                       batch_size=m["review_batch_size"], review=review, experiment=m["experiment"], local_models={"qwen": m["qwen_tag"]},
                       local_options=opts, gemini_model=m["gemini_model"], rescore=m["rescore_reviewer_scores"], batch_seed=m.get("batch_shuffle_seed", 42),
                       tox_flag_threshold=m.get("tox_flag_threshold", 0.38), tox_filter=bool(m.get("tox_filter", False)),
                       review_repeats=int(m.get("review_repeats", 1)), log=log)
    return fn, setup
