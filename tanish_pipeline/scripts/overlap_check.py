"""Overlap of our sets with the training CSVs of other predictors. Usage:
    python scripts/overlap_check.py --train TRAIN.csv --test TEST.csv --ref bert_ec=PATH --ref bert_sa=PATH --ref mbc_ec=PATH \\
        --arm V1=PATH --arm V2=PATH --arm random=PATH [--out-dir runs/overlap_check]
NAME=PATH[::COLUMN] (column default SEQUENCE for --ref, sequence for --arm). COUNTS ONLY are written (overlap.json, overlap.md): nothing from the other CSVs is copied.
For every set of ours (TRAIN, TEST, each candidate arm) and for every reference CSV and for "any" reference: n_exact = sequences that appear in the reference CSV;
n_ge = sequences whose nearest reference sequence has identity >= --threshold (our metric, ampdesign.similarity.identity; exact matches count, identity 1.0).
The reference CSVs are the WHOLE data sets of BERT-AmPEP60 (E. coli, S. aureus; DBAASP, July 2023) and MBC-Attention (E. coli; DBAASP v3, Aug 2021), so they contain the
authors' own test splits as well as their training splits: the counts are upper bounds for "in the training set of the released model". APEX's training lists are not public.
Exact length prefilter: identity <= shorter / longer, so a reference shorter than threshold * len or longer than len / threshold cannot reach the threshold."""
import argparse, hashlib, json, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
from ampdesign.similarity import identity


def norm(s) -> str:
    return str(s).strip().upper()


def build_index(seqs) -> dict:
    """{length: [unique sequences of that length]} of a reference set."""
    by_len = {}
    for s in sorted(set(norm(x) for x in seqs)):
        by_len.setdefault(len(s), []).append(s)
    return by_len


def has_identity_at_least(query: str, by_len: dict, threshold: float) -> bool:
    q = norm(query)
    lo, hi = math.ceil(threshold * len(q) - 1e-9), math.floor(len(q) / threshold + 1e-9)
    if q in by_len.get(len(q), ()):                                            # exact match first (identity 1.0)
        return True
    for L in range(lo, hi + 1):
        for r in by_len.get(L, ()):
            if identity(q, r) >= threshold:
                return True
    return False


def count_set(seqs, indexes: dict, threshold: float) -> dict:
    """indexes: {ref name: by_len}. Returns {ref name (and 'any'): {'n', 'n_exact', 'n_ge'}}."""
    seqs = [norm(s) for s in seqs]
    exact_sets = {k: set(s for ls in v.values() for s in ls) for k, v in indexes.items()}
    out = {k: {"n": len(seqs), "n_exact": 0, "n_ge": 0} for k in list(indexes) + ["any"]}
    for s in seqs:
        ex_any = ge_any = False
        for k, idx in indexes.items():
            ex = s in exact_sets[k]
            ge = ex or has_identity_at_least(s, idx, threshold)
            out[k]["n_exact"] += ex; out[k]["n_ge"] += ge
            ex_any |= ex; ge_any |= ge
        out["any"]["n_exact"] += ex_any; out["any"]["n_ge"] += ge_any
    return out


def split_arg(text: str, default_col: str):
    name, rest = text.split("=", 1)
    path, _, col = rest.partition("::")                                        # '::' because a Windows path already contains ':'
    return name, path, col or default_col


def md(result: dict) -> str:
    refs = list(result["refs"])
    head = "| set | n | " + " | ".join(f"{r}: exact / >= {result['threshold']}" for r in refs + ["any"]) + " |\n|---|--:|" + "--:|" * (len(refs) + 1) + "\n"
    rows = ""
    for name, c in result["sets"].items():
        rows += f"| {name} | {c['any']['n']} | " + " | ".join(f"{c[r]['n_exact']} / {c[r]['n_ge']}" for r in refs + ["any"]) + " |\n"
    refrows = "".join(f"- {r}: {v['n_rows']} rows, {v['n_unique']} unique sequences, {v['bytes']} bytes, sha1 {v['sha1']}\n" for r, v in result["refs"].items())
    return ("Counts only. n_exact = sequences found in the reference CSV; n_ge = nearest reference identity >= threshold (exact matches included). The reference CSVs are the authors' WHOLE "
            "data sets (train + their test split), so counts are upper bounds for the released models' training sets.\n\n" + head + rows + "\nReference files:\n" + refrows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--test", required=True); ap.add_argument("--seq-col", default="Sequence")
    ap.add_argument("--ref", action="append", required=True); ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--threshold", type=float, default=0.8); ap.add_argument("--out-dir", default="runs/overlap_check"); a = ap.parse_args()
    ours = {"TRAIN": pd.read_csv(a.train)[a.seq_col].tolist(), "TEST": pd.read_csv(a.test)[a.seq_col].tolist()}
    for arm in a.arm:
        name, path, col = split_arg(arm, "sequence")
        ours[name] = pd.read_csv(path)[col].tolist()
    indexes, refs = {}, {}
    for r in a.ref:
        name, path, col = split_arg(r, "SEQUENCE")
        seqs = pd.read_csv(path)[col].tolist()
        indexes[name] = build_index(seqs)
        raw = open(path, "rb").read()
        refs[name] = {"file": os.path.basename(os.path.dirname(path)) + "/" + os.path.basename(path), "n_rows": len(seqs), "n_unique": len(set(norm(s) for s in seqs)), "bytes": len(raw), "sha1": hashlib.sha1(raw).hexdigest()}
    result = {"threshold": a.threshold, "refs": refs, "sets": {k: count_set(v, indexes, a.threshold) for k, v in ours.items()}}
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "overlap.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    text = md(result)
    with open(os.path.join(a.out_dir, "overlap.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
