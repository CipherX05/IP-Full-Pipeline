import pandas as pd, numpy as np
NEW = r"C:\Users\tanis\OneDrive\Documents\Summer Sem 3\IP\Full Pipeline\pMIC_split_Model_Datasets"
OLD = r"C:\Users\tanis\OneDrive\Documents\Summer Sem 3\IP\tool\Dataset"
ld = lambda d, s: pd.read_csv(f"{d}\Extracellular_Natural_{s}.csv")
ntr, nte, otr, ote = ld(NEW,"TRAIN"), ld(NEW,"TEST"), ld(OLD,"TRAIN"), ld(OLD,"TEST")
O_TR, O_TE = set(otr.Sequence), set(ote.Sequence)
def where(seq):
    a, b = seq in O_TR, seq in O_TE
    return "old TRAIN" if a else ("old TEST" if b else "neither")
for name, df in (("new TEST", nte), ("new TRAIN", ntr)):
    c = df.Sequence.map(where).value_counts()
    n = len(df)
    print(f"{name} (n={n}):  in old TRAIN {c.get('old TRAIN',0)} ({100*c.get('old TRAIN',0)/n:.1f}%) | in old TEST {c.get('old TEST',0)} ({100*c.get('old TEST',0)/n:.1f}%) | in neither {c.get('neither',0)} ({100*c.get('neither',0)/n:.1f}%)")
# label comparison on every old peptide that is in the new files
nl = dict(zip(ntr.Sequence, ntr.pMIC)); nl.update(dict(zip(nte.Sequence, nte.pMIC)))
ol = dict(zip(otr.Sequence, otr.pMIC)); ol.update(dict(zip(ote.Sequence, ote.pMIC)))
shared = sorted(set(ol) & set(nl))
d = np.array([nl[s] - ol[s] for s in shared])
print(f"\nold peptides present in the new files: {len(shared)} of {len(ol)}")
print(f"|new - old| : median {np.median(np.abs(d)):.4f}, max {np.abs(d).max():.4f}")
for t in (1e-9, 0.01, 0.05, 0.1, 0.5, 1.0):
    print(f"   differ by more than {t:g}: {(np.abs(d)>t).sum()}")
print(f"signed: mean {d.mean():+.4f}; new higher (more potent) in {(d>1e-9).sum()}, lower in {(d<-1e-9).sum()}")
big = sorted([s for s in shared if abs(nl[s]-ol[s]) > 0.5], key=lambda s: -abs(nl[s]-ol[s]))
print(f"\n{len(big)} peptides differ by more than 0.5. Examples (old -> new, delta, length, side in new data):")
newside = {s:'TRAIN' for s in ntr.Sequence}; newside.update({s:'TEST' for s in nte.Sequence})
for s in big[:6] + big[len(big)//2:len(big)//2+2] + big[-3:]:
    print(f"   {ol[s]:>7.3f} -> {nl[s]:>7.4f}  ({nl[s]-ol[s]:+.3f})  len {len(s):2d}  {newside[s]:5s}  {s[:48]}")
if big:
    print(f"   direction among the {len(big)}: new higher {sum(nl[s]>ol[s] for s in big)}, new lower {sum(nl[s]<ol[s] for s in big)}")
