"""Nearest-TRAIN identity (project function ampdesign.similarity.nearest) for every TEST peptide of the NEW split, and for the OLD split with the same function."""
import sys, time
sys.path.insert(0, r"C:\Users\tanis\OneDrive\Documents\Summer Sem 3\IP\Full Pipeline\tanish_pipeline")
import numpy as np, pandas as pd
from multiprocessing import Pool
from ampdesign.similarity import nearest

NEW = r"C:\Users\tanis\OneDrive\Documents\Summer Sem 3\IP\Full Pipeline\pMIC_split_Model_Datasets"
OLD = r"C:\Users\tanis\OneDrive\Documents\Summer Sem 3\IP\tool\Dataset"
SP = r"C:\Users\tanis\AppData\Local\Temp\claude\61b9bfa3f751c6ea\a6f679e1-6cfd-47f7-95ea-dc116af17056\scratchpad"
_REF = None
def _init(ref):
    global _REF; _REF = ref
def _one(s):
    return nearest(s, _REF)
BINS = [(0, 0.4, "< 0.4"), (0.4, 0.6, "0.4 to 0.6"), (0.6, 0.8, "0.6 to 0.8"), (0.8, 1.0001, ">= 0.8")]
def run(test_seqs, train_seqs, label):
    t = time.time()
    with Pool(16, initializer=_init, initargs=(train_seqs,)) as p:
        res = p.map(_one, test_seqs, chunksize=8)
    ids = np.array([r[0] for r in res]); nn = [r[1] for r in res]
    print(f"\n=== {label}: {len(test_seqs)} TEST peptides vs {len(train_seqs)} TRAIN ({time.time()-t:.0f} s) ===")
    print(f"median {np.median(ids):.3f}  mean {ids.mean():.3f}  min {ids.min():.3f}  max {ids.max():.3f}   exact copies (identity 1.0): {(ids>=1.0).sum()}")
    for lo, hi, nm in BINS:
        n = int(((ids >= lo) & (ids < hi)).sum())
        print(f"   {nm:11s} n {n:4d}  ({100*n/len(ids):4.1f}%)")
    return ids, nn

if __name__ == "__main__":
    ld = lambda d, s: pd.read_csv(f"{d}\Extracellular_Natural_{s}.csv")
    ntr, nte, otr, ote = ld(NEW,"TRAIN"), ld(NEW,"TEST"), ld(OLD,"TRAIN"), ld(OLD,"TEST")
    ids, nn = run(nte.Sequence.tolist(), ntr.Sequence.tolist(), "NEW split")
    pd.DataFrame({"Sequence": nte.Sequence, "pMIC": nte.pMIC, "nn_identity": ids, "nn_train_seq": nn}).to_csv(SP + r"\new_test_identity.csv", index=False)
    oids, _ = run(ote.Sequence.tolist(), otr.Sequence.tolist(), "OLD split (same function)")
    print("\nrecorded for the OLD TEST file in CLAUDE.md (29 Oct 2026): median 0.775; < 0.4 n 95, 0.4-0.6 n 44, 0.6-0.8 n 65, >= 0.8 n 191")
    print("the 0.667 quoted in the request is the median of natural held-out 10% of OLD TRAIN against the other 90% (a different quantity).")
