"""Report for the V1 / V2 three-loop run (scripts/run_three_loops.py). Usage:
    python scripts/summarize_three_loops.py --root runs/v1_v2_3loops [--apex-dir runs/v1_v2_3loops/apex] [--no-tox]
Reads only the files the loops wrote (arms/<v1|v2>/round<L>_*.csv|json, loop<L>_candidates.csv, summary.csv, run_meta.json, setup_seconds.json), the TRAIN file named in config_run.yaml,
and, if present, the APEX outputs of the kept peptides (<apex-dir>/apex_<version>_loop<L>.csv from scripts/run_apex.py). Nothing is generated, selected or changed.
Per version and loop: the 20 kept computational candidates with sequence, lineage (V2: immediate seed + edits, root TRAIN seed + edits from it, residues 1-based as V14K), length,
net charge (K + R - D - E), pmic_pred, Sa, Sb, ToxinPred 3 ML score and Hybrid score (the CLI is run again on the kept peptides, same options as the loop: model 2, threshold 0.38; the
Hybrid score is checked against the one the loop used), tox_flag, nearest-TRAIN identity, pLDDT (0-1), Sc of the batch (mean of the review repeats, with the repeats), r, APEX PRIMARY.
Per loop: counts, tox_flag shares, distinct seeds / lineages in the top 20, the share of the 1,000 with nearest-TRAIN identity < 0.6 (where the regressor's TEST R2 was only 0.32 to 0.35),
failed LLM and tool calls, seconds per stage. A combined table of the kept peptides of the last loop of both versions, tox_flag False first, then by r.
Writes report.md, report.json and the kept tables as CSV into <root>/report/ (or --out-dir).
Added 2 Nov 2026: a `near_copy` column (nearest-TRAIN identity >= 0.9) in every kept table and summary; the ToxinPred 3 ML score next to the Hybrid score everywhere and an `ML flag`
(ML score >= macamp.tox_flag_threshold, 0.38) next to `tox_flag` (Hybrid >= 0.38). The CLI is now run on ALL candidates of each loop (not only the kept 20), so the flag shares are given for
all / shortlist / kept and the Hybrid score is checked against the loop's for every candidate. The loop's own CSVs still hold only the Hybrid score. Also: per loop the reviews with no parsed
score, the Qwen retries, the caps (round<L>_cap_skipped.csv) and a stopped arm (STOPPED_review_quality.json), when the run has them (older runs do not; the counts of unparsed reviews are
then recomputed from the reviewers' saved replies). tox_filter is not changed by any of this."""
import argparse, glob, json, os, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
import yaml
from ampdesign.macamp_port.evaluation_service import _tool_env
from ampdesign.lineage import edits, parents_of, root_of          # moved to the package (the cap in macamp_round.py uses them too); re-exported here
from ampdesign.macamp_round import apply_env
from ampdesign.similarity import nearest
from run_three_loops import loop_llm_stats

LOW_IDENTITY = 0.6
NEAR_COPY = 0.9            # nearest-TRAIN identity at or above this = near-copy of a TRAIN peptide
TOX_THRESHOLD = 0.38
PRIMARY = "apex_primary"


def net_charge(s: str) -> int:
    return s.count("K") + s.count("R") - s.count("D") - s.count("E")


def sc_by_batch(arm_dir: str, loop: int) -> dict:
    """{batch: (Sc mean, [Sc of each review repeat])} from round<loop>_batch<b>.json."""
    out = {}
    for f in glob.glob(os.path.join(arm_dir, f"round{loop}_batch*.json")):
        d = json.load(open(f, encoding="utf-8"))
        out[int(d["batch"])] = (float(d["Sc"]), [float(x) for x in d.get("Sc_repeats", [d["Sc"]])])
    return out


def toxinpred3_scores(seqs, cmd: str, env: dict, model: int = 2, threshold: float = 0.38) -> pd.DataFrame:
    """ML score and Hybrid score of each sequence from the ToxinPred 3 CLI (the options of the loop's wrapper; a standard peptide is appended if any sequence is shorter than 10, as there)."""
    seqs = list(seqs)
    run = seqs + (["KLFKFFKDLLGKFLG"] if any(len(s) < 10 for s in seqs) else [])
    with tempfile.TemporaryDirectory(prefix="tox_report_") as wd:
        fa, out = os.path.join(wd, "in.fa"), os.path.join(wd, "out.csv")
        open(fa, "w").write("".join(f">seq{i}\n{s}\n" for i, s in enumerate(run)))
        q = lambda p: f'"{p}"' if os.path.exists(p) and " " in p else p     # quote a path with spaces, leave a command line with arguments alone
        subprocess.run(f"{q(cmd)} -i {fa} -o {out} -m {model} -t {threshold}", shell=True, check=True, cwd=wd, env=env, capture_output=True, text=True)
        df = pd.read_csv(out)
    df = df.iloc[:len(seqs)]
    return pd.DataFrame({"sequence": seqs, "tox_ml": df["ML Score"].to_numpy(float), "tox_hybrid": df["Hybrid Score"].to_numpy(float)})


def kept_table(arm_dir: str, version: str, loop: int, train: set, parents: dict, train_seqs: list, tox: pd.DataFrame | None, apex: pd.DataFrame | None,
               tox_threshold: float = TOX_THRESHOLD) -> pd.DataFrame:
    """The kept peptides of one loop. `tox` (sequence, tox_ml, tox_hybrid) may hold more sequences than the kept ones (it is merged on the sequence).
    near_copy = stored nearest-TRAIN identity >= NEAR_COPY; tox_ml_flag = ML score >= tox_threshold (None when the CLI was not run), next to tox_flag (Hybrid score, from the loop)."""
    top = pd.read_csv(os.path.join(arm_dir, f"round{loop}_top20.csv"))
    sc = sc_by_batch(arm_dir, loop)
    rows = []
    for rank, r in enumerate(top.to_dict("records"), start=1):
        s = r["sequence"]
        row = {"version": version, "loop": loop, "rank": int(r.get("rank", rank)), "sequence": s, "length": len(s), "net_charge": net_charge(s)}
        if version == "v2":
            parent = parents.get(s, "")
            root = root_of(s, parents, train)
            row.update({"seed": parent, "seed_edits": edits(parent, s) if parent else "", "root_seed": root, "root_edits": edits(root, s), "n_edits_from_root": sum(a != b for a, b in zip(root, s)) if len(root) == len(s) else None})
        else:
            row.update({"seed": "de novo (VAE)", "seed_edits": "", "root_seed": "", "root_edits": "", "n_edits_from_root": None})
        b = int(r["batch"]) if pd.notna(r.get("batch")) else -1
        m, reps = sc.get(b, (float(r["Sc"]) if pd.notna(r.get("Sc")) else np.nan, []))
        row.update({"pmic_pred": r["pmic_pred"], "Sa": r["Sa"], "Sb": r["Sb"], "tox_hybrid_loop": r["toxicity"], "tox_flag": r["tox_flag"], "nn_identity": r["nn_identity"],
                    "near_copy": bool(r["nn_identity"] >= NEAR_COPY),
                    "plddt": r["plddt"], "batch": b, "Sc": m, "Sc_repeats": reps, "Sc_sd": float(np.std(reps, ddof=1)) if len(reps) > 1 else np.nan, "r": r["r"], "G": r.get("G")})
        rows.append(row)
    df = pd.DataFrame(rows)
    nn = [nearest(s, train_seqs) for s in df["sequence"]]
    df["nn_train_seq"] = [x[1] for x in nn]
    if tox is not None:
        df = df.merge(tox, on="sequence", how="left")
        df["tox_ml_flag"] = [None if pd.isna(v) else bool(v >= tox_threshold) for v in df["tox_ml"]]
    if apex is not None and PRIMARY in apex:
        df = df.merge(apex[["sequence", PRIMARY, "apex_flag"]], on="sequence", how="left")
    return df


def _share(values) -> float | None:
    """Mean of a True / False / missing series (missing values are left out); None if nothing is left."""
    v = pd.Series(list(values), dtype="object").map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}).dropna()
    return float(v.mean()) if len(v) else None


def loop_summary(arm_dir: str, version: str, loop: int, kept: pd.DataFrame, train_seqs: list, prev_kept: list | None, tox_all: pd.DataFrame | None = None,
                 tox_threshold: float = TOX_THRESHOLD) -> dict:
    """tox_all: sequence, tox_ml, tox_hybrid for ALL candidates of the loop (the CLI output), or None; it adds the ML-flag shares and the Hybrid check over all candidates."""
    sc = pd.read_csv(os.path.join(arm_dir, f"round{loop}_scored.csv"))
    short_df = pd.read_csv(os.path.join(arm_dir, f"round{loop}_shortlist.csv"))
    nn_all = np.array([nearest(s, train_seqs)[0] for s in sc["sequence"]])
    flag = lambda x: pd.Series(list(x)).map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}).dropna()
    f_all, f_short = flag(sc["tox_flag"]), flag(short_df["tox_flag"])
    f_kept = flag(kept["tox_flag"])
    summ = json.load(open(os.path.join(arm_dir, f"round{loop}_summary.json"), encoding="utf-8"))
    out = {"version": version, "loop": loop, "candidates": len(sc), "shortlisted": summ["shortlisted"], "kept": len(kept),
           "pmic_pred_all": {"mean": float(sc["pmic_pred"].mean()), "median": float(sc["pmic_pred"].median())}, "pmic_pred_kept_mean": float(kept["pmic_pred"].mean()),
           "r_kept": {"mean": float(kept["r"].mean()), "min": float(kept["r"].min()), "max": float(kept["r"].max())},
           "nn_identity_all": {"median": float(np.median(nn_all)), "min": float(nn_all.min()), "max": float(nn_all.max())}, "share_nn_identity_below_0.6": float((nn_all < LOW_IDENTITY).mean()),
           "share_nn_identity_below_0.6_kept": float((kept["nn_identity"] < LOW_IDENTITY).mean()),
           "near_copy": {"threshold": NEAR_COPY, "share_all": float((nn_all >= NEAR_COPY).mean()), "n_all": int((nn_all >= NEAR_COPY).sum()),
                         "share_kept": float((kept["nn_identity"] >= NEAR_COPY).mean()), "n_kept": int((kept["nn_identity"] >= NEAR_COPY).sum())},
           "tox_flag_share": {"all": float(f_all.mean()) if len(f_all) else None, "shortlist": float(f_short.mean()) if len(f_short) else None, "kept": float(f_kept.mean()) if len(f_kept) else None,
                              "kept_n": int(f_kept.sum()), "kept_with_value": int(len(f_kept))},
           "distinct_nearest_train_in_kept": int(kept["nn_train_seq"].nunique()), "failed_tools": summ["failed"], "llm": loop_llm_stats(arm_dir, loop),
           "seconds_stage": summ["seconds_stage"], "seconds_round": summ["seconds"],
           "cap": summ.get("cap"), "review_format": summ.get("review_format"), "review_settings": summ.get("review_settings")}
    if tox_all is not None:                                               # ML score (>= threshold) next to the Hybrid score (the loop's tox_flag)
        ml = tox_all.set_index("sequence")["tox_ml"]
        ml_flag = lambda seqs: [None if s not in ml.index or pd.isna(ml[s]) else bool(ml[s] >= tox_threshold) for s in seqs]
        k = ml_flag(kept["sequence"])
        out["tox_ml_flag_share"] = {"threshold": tox_threshold, "all": _share(ml_flag(sc["sequence"])), "shortlist": _share(ml_flag(short_df["sequence"])), "kept": _share(k),
                                    "kept_n": int(sum(1 for x in k if x)), "kept_with_value": int(sum(1 for x in k if x is not None))}
        both = sc.merge(tox_all, on="sequence", how="left")
        out["tox_hybrid_matches_loop_all_candidates"] = bool(((both["tox_hybrid"] - both["toxicity"]).abs() < 1e-6).all())
        out["kept_hybrid_unflagged_but_ml_flagged"] = int(sum(1 for a, b in zip(kept["tox_flag"], k) if a in (False, "False") and b is True))
    if version == "v2":
        out.update({"distinct_seeds_in_kept": int(kept["seed"].nunique()), "distinct_root_seeds_in_kept": int(kept["root_seed"].nunique()),
                    "median_edits_from_root": float(kept["n_edits_from_root"].median()), "share_kept_with_parent_not_in_train": float((kept["seed"] != kept["root_seed"]).mean())})
    if prev_kept:
        ids = [nearest(s, prev_kept)[0] for s in kept["sequence"]]
        out["identity_to_previous_loops_kept"] = {"median": float(np.median(ids)), "share_ge_0.5": float(np.mean([i >= 0.5 for i in ids]))}
    if PRIMARY in kept:
        a = kept[PRIMARY].dropna()
        out["apex_primary_kept"] = {"n": int(len(a)), "mean": float(a.mean()) if len(a) else None, "median": float(a.median()) if len(a) else None}
    return out


def order_combined(df: pd.DataFrame) -> pd.DataFrame:
    """tox_flag False first, then unknown, then True; inside each by r descending (ties: sequence). tox_flag is the loop's Hybrid-score flag; the ML flag is shown, not sorted on."""
    key = df["tox_flag"].map({False: 0, "False": 0, True: 2, "True": 2}).fillna(1)
    return df.assign(_k=key).sort_values(["_k", "r", "sequence"], ascending=[True, False, True], kind="stable").drop(columns="_k").reset_index(drop=True)


def f3(v, k=3):
    return "n/a" if v is None or (isinstance(v, float) and v != v) else f"{v:.{k}f}"


def fb(v) -> str:
    """True / False / n/a for a boolean that may be missing."""
    return "n/a" if v is None or v is pd.NA or (isinstance(v, float) and v != v) else str(v)


def pct(v) -> str:
    return "n/a" if v is None else f"{100 * v:.1f}%"


def md_kept(df: pd.DataFrame, version: str) -> str:
    v2 = version == "v2"
    cols = ("| # | sequence | " + ("seed → edits (root seed edits) | " if v2 else "lineage | ") +
            "len | charge | pmic_pred | Sa | Sb | tox ML | tox hybrid | ML flag (ML ≥ 0.38) | tox_flag (hybrid ≥ 0.38) | near-copy (nn ≥ 0.9) | nn-TRAIN | pLDDT | Sc (repeats) | r | APEX |\n")
    cols += "|--:|---|---|--:|--:|--:|--:|--:|--:|--:|---|---|---|--:|--:|---|--:|--:|\n"
    rows = ""
    for _, x in df.iterrows():
        lin = (f"{x['seed']} → {x['seed_edits'] or '-'}" + (f" ({x['root_seed']}: {x['root_edits'] or '-'})" if x["root_seed"] != x["seed"] else "")) if v2 else "de novo"
        reps = ", ".join(f"{y:+.2f}" for y in x["Sc_repeats"])
        rows += (f"| {x['rank']} | {x['sequence']} | {lin} | {x['length']} | {x['net_charge']:+d} | {f3(x['pmic_pred'], 2)} | {f3(x['Sa'], 2)} | {f3(x['Sb'], 2)} | {f3(x.get('tox_ml'), 2)} | "
                 f"{f3(x.get('tox_hybrid'), 2)} | {fb(x.get('tox_ml_flag'))} | {fb(x['tox_flag'])} | {fb(x.get('near_copy'))} | {f3(x['nn_identity'], 2)} | {f3(x['plddt'], 2)} | "
                 f"{f3(x['Sc'], 2)} ({reps}) | {f3(x['r'], 3)} | {f3(x.get(PRIMARY), 2)} |\n")
    return cols + rows


def md_loops(summaries: list) -> str:
    head = ("| version | loop | cand. | pmic_pred all mean | kept mean | mean r kept | nn-TRAIN < 0.6 (all) | near-copy (nn ≥ 0.9) all / kept | tox_flag all / shortlist / kept | "
            "ML flag all / shortlist / kept | distinct seeds (roots) / nearest-TRAIN in kept | seconds (cheap / ESMFold / review / round) |\n|---|--:|--:|--:|--:|--:|--:|---|---|---|---|---|\n")
    rows = ""
    for s in summaries:
        t, st, nc, ml = s["tox_flag_share"], s["seconds_stage"], s["near_copy"], s.get("tox_ml_flag_share")
        d = (f"{s['distinct_seeds_in_kept']} ({s['distinct_root_seeds_in_kept']}) / {s['distinct_nearest_train_in_kept']}" if s["version"] == "v2" else f"n/a / {s['distinct_nearest_train_in_kept']}")
        mlt = f"{f3(ml['all'], 2)} / {f3(ml['shortlist'], 2)} / {ml['kept_n']} of {ml['kept_with_value']}" if ml else "n/a (CLI not run)"
        rows += (f"| {s['version']} | {s['loop']} | {s['candidates']} | {f3(s['pmic_pred_all']['mean'], 2)} | {f3(s['pmic_pred_kept_mean'], 2)} | {f3(s['r_kept']['mean'], 3)} | "
                 f"{100 * s['share_nn_identity_below_0.6']:.1f}% | {pct(nc['share_all'])} ({nc['n_all']}) / {nc['n_kept']} of {s['kept']} | "
                 f"{f3(t['all'], 2)} / {f3(t['shortlist'], 2)} / {t['kept_n']} of {t['kept_with_value']} | {mlt} | {d} | "
                 f"{st['cheap_tools_all_candidates']:.0f} / {st['structure_tools_shortlist']:.0f} / {st['llm_review']:.0f} / {s['seconds_round']:.0f} |\n")
    return head + rows


def md_review(summaries: list) -> str:
    """Per loop: failed LLM calls, reviews with no parsed score, Qwen retries, caps."""
    head = ("| version | loop | Gemini failed / calls | Qwen failed | reviews with no parsed score (per reviewer) | retried / recovered (Qwen) | caps |\n|---|--:|--:|--:|---|---|---|\n")
    rows = ""
    for s in summaries:
        l, cap = s["llm"], s.get("cap")
        mark = " **MARKED**" if l["marked"] else ""
        per = "; ".join(f"{n} {c['unparsed']} of {c['reviews']}" + (" **>20%**" if c["unparsed_share"] > 0.2 + 1e-9 else "") for n, c in (l.get("reviewers") or {}).items()) or "n/a"
        rt = "; ".join(f"{n} {c['retried']} / {c['recovered']}" for n, c in (l.get("reviewers") or {}).items() if c["retried"]) or ("0" if s.get("review_settings") else "n/a (no retry in this run)")
        cp = (f"max_per_root {cap['max_per_root']}{'' if cap['max_per_root_applied'] or cap['max_per_root'] is None else ' (not applied: no lineage)'}, max_per_nn {cap['max_per_nn']}: "
              f"{cap['skipped']} passed over, {cap['uncapped_top_replaced']} of the uncapped top replaced, kept {cap['kept']} of {cap['n_keep']}"
              f"{' **UNDERFILLED**' if cap['underfilled'] else ''}") if cap else "off"
        rows += (f"| {s['version']} | {s['loop']} | {l['gemini_failed']} / {l['gemini_calls']} ({100 * l['gemini_failure_share']:.0f}%){mark} | {l['qwen_failed']} / {l['qwen_calls']} | "
                 f"{per} | {rt} | {cp} |\n")
    return head + rows


def md_combined(df: pd.DataFrame) -> str:
    head = ("| # | version | rank in version | sequence | len | charge | tox ML | tox hybrid | ML flag | tox_flag | near-copy | r | pmic_pred | nn-TRAIN | pLDDT | APEX |\n"
            "|--:|---|--:|---|--:|--:|--:|--:|---|---|---|--:|--:|--:|--:|--:|\n")
    rows = "".join(f"| {i + 1} | {x['version']} | {x['rank']} | {x['sequence']} | {x['length']} | {x['net_charge']:+d} | {f3(x.get('tox_ml'), 2)} | {f3(x.get('tox_hybrid'), 2)} | "
                   f"{fb(x.get('tox_ml_flag'))} | {fb(x['tox_flag'])} | {fb(x.get('near_copy'))} | {f3(x['r'], 3)} | "
                   f"{f3(x['pmic_pred'], 2)} | {f3(x['nn_identity'], 2)} | {f3(x['plddt'], 2)} | {f3(x.get(PRIMARY), 2)} |\n" for i, x in df.iterrows())
    return head + rows


def stopped_note(arm: str, v: str) -> str:
    f = os.path.join(arm, "STOPPED_review_quality.json")
    if not os.path.exists(f):
        return ""
    d = json.load(open(f, encoding="utf-8"))
    return f"**{v.upper()} was STOPPED by the review-quality guard in loop {d.get('loop')}**: {d.get('message')}\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--apex-dir", default=None); ap.add_argument("--no-tox", action="store_true")
    ap.add_argument("--out-dir", default=None, help="where to write the report (default <root>/report)"); a = ap.parse_args(argv)
    root = os.path.abspath(a.root)
    cfg = yaml.safe_load(open(os.path.join(root, "config_run.yaml"), encoding="utf-8"))
    n_loops = int(cfg["loop"]["n_loops"])
    d = cfg["data"]
    tox_thr = float((cfg.get("macamp") or {}).get("tox_flag_threshold", TOX_THRESHOLD))
    train = pd.read_csv(d["train_csv"]).rename(columns={d["seq_col"]: "sequence"})
    train_seqs, train_set = train["sequence"].tolist(), set(train["sequence"])
    apply_env(cfg)                                                       # tool paths from macamp.env (never a key)
    env = _tool_env()                                                    # the environment the loop gave ToxinPred 3 (PATH with the perl shim)
    apex_dir = a.apex_dir or os.path.join(root, "apex")
    out_dir = os.path.abspath(a.out_dir) if a.out_dir else os.path.join(root, "report")
    os.makedirs(out_dir, exist_ok=True)
    report, md, summaries, kept_all, notes = {"versions": {}}, [], [], [], []
    for v in ("v1", "v2"):
        arm = os.path.join(cfg["loop"]["out_dir"], v)
        if not os.path.exists(os.path.join(arm, "summary.csv")):
            md.append(f"## {v}: no summary.csv (the run did not finish); only the loops with files are reported\n")
        n = stopped_note(arm, v)
        if n:
            notes.append(n)
        parents = parents_of(arm, n_loops) if v == "v2" else {}
        prev = None
        report["versions"][v] = {"loops": [], "run_meta": json.load(open(os.path.join(arm, "run_meta.json"), encoding="utf-8")) if os.path.exists(os.path.join(arm, "run_meta.json")) else None,
                                 "setup_seconds": json.load(open(os.path.join(arm, "setup_seconds.json"), encoding="utf-8")) if os.path.exists(os.path.join(arm, "setup_seconds.json")) else None}
        for L in range(1, n_loops + 1):
            if not os.path.exists(os.path.join(arm, f"round{L}_summary.json")):
                continue
            tox_all = None
            if not a.no_tox:                                             # ML and Hybrid score of ALL candidates of the loop (the kept ones are a subset)
                tox_all = toxinpred3_scores(pd.read_csv(os.path.join(arm, f"round{L}_scored.csv"))["sequence"].tolist(), os.environ["TOXINPRED3_CMD"], env)
            apex_f = os.path.join(apex_dir, f"apex_{v}_loop{L}.csv")
            apex = pd.read_csv(apex_f) if os.path.exists(apex_f) else None
            kept = kept_table(arm, v, L, train_set, parents, train_seqs, tox_all, apex, tox_thr)
            if tox_all is not None:
                kept["tox_hybrid_matches_loop"] = (kept["tox_hybrid"] - kept["tox_hybrid_loop"]).abs() < 1e-6
            s = loop_summary(arm, v, L, kept, train_seqs, prev, tox_all, tox_thr)
            if tox_all is not None:
                s["tox_hybrid_matches_loop_all"] = bool(kept["tox_hybrid_matches_loop"].all())
            summaries.append(s); report["versions"][v]["loops"].append(s)
            kept.to_csv(os.path.join(out_dir, f"kept_{v}_loop{L}.csv"), index=False)
            prev = kept["sequence"].tolist()                                   # the next loop is compared with this loop's kept peptides
            kept_all.append(kept)
        last = [k for k in kept_all if k["version"].iloc[0] == v]
        if last:
            md.append(f"## {v.upper()}: the {len(last[-1])} kept computational candidates after loop {int(last[-1]['loop'].iloc[0])}\n\n" + md_kept(last[-1], v))
    md.insert(0, "# Per-loop summaries\n\n" + "".join(n + "\n" for n in notes) + md_loops(summaries) + "\n\n## Review quality, retries and caps per loop\n\n" + md_review(summaries) + "\n")
    finals = [max((k for k in kept_all if k["version"].iloc[0] == v), key=lambda k: int(k["loop"].iloc[0])) for v in ("v1", "v2") if any(k["version"].iloc[0] == v for k in kept_all)]
    if finals:
        comb = order_combined(pd.concat(finals, ignore_index=True))
        comb.to_csv(os.path.join(out_dir, "combined_final_kept.csv"), index=False)
        md.append("## Combined: the kept candidates of the last loop of both versions, tox_flag False first, then by r\n\n" + md_combined(comb))
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
