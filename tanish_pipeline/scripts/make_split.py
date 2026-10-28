"""Make a random 80/20 split from ONE csv of all peptides (only if you do not already have the project's train.csv / test.csv).
Usage: python scripts/make_split.py --all data/all.csv --out data [--seq-col sequence --y-col pMIC]
Random split only (by decision), seed 42. This will NOT reproduce your original 1,580 / 395 files unless they were made the
same way; if you have those files, use them instead (the loaders keep the exact split)."""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ampdesign.data import load_table, random_split

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--all", required=True); ap.add_argument("--out", default="data")
    ap.add_argument("--seq-col", default="sequence"); ap.add_argument("--y-col", default="pMIC")
    ap.add_argument("--test-size", type=float, default=0.2); ap.add_argument("--seed", type=int, default=42); a = ap.parse_args()
    df = load_table(a.all, a.seq_col, a.y_col)
    dup = int(df["sequence"].duplicated().sum())
    if dup:
        print(f"WARNING: {dup} duplicated sequences; they can land in both train and test and load_split will then refuse the files.")
    tr, te = random_split(df, a.test_size, a.seed)
    os.makedirs(a.out, exist_ok=True)
    tr.to_csv(os.path.join(a.out, "train.csv"), index=False); te.to_csv(os.path.join(a.out, "test.csv"), index=False)
    print(f"{len(df)} peptides -> {len(tr)} train / {len(te)} test (project record: 1,975 -> 1,580 / 395)")
