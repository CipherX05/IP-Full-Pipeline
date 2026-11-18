"""Extract the 1,190-column all-composition matrix for the FINAL dataset WITH Pfeature's column names, block by block, and cache it in the scratchpad (outside the repo)."""
import sys, json
sys.path.insert(0, r"C:\Users\tanis\OneDrive\Documents\Summer Sem 3\IP\Full Pipeline\tanish_pipeline")
import numpy as np, pandas as pd
import pfeature_features as pf
NEW = r"C:\Users\tanis\OneDrive\Documents\Summer Sem 3\IP\Full Pipeline\pMIC_split_Model_Datasets"
SP = r"C:\Users\tanis\AppData\Local\Temp\claude\61b9bfa3f751c6ea\a6f679e1-6cfd-47f7-95ea-dc116af17056\scratchpad"
fz = pf.make_all_composition()
assert list(fz.descriptors) == list(pf.ALL_COMPOSITION)
def named(seqs):
    frames, blocks = [], []
    for d in fz.descriptors:
        if d == "length":
            df = pd.DataFrame({"Length": [len(s) for s in seqs]}, dtype=float)
        else:
            df = pf.run_pfeature(fz._func(d), pf.SETTINGS[d][1], list(seqs)).reset_index(drop=True).astype(float)
        frames.append(df); blocks += [d] * df.shape[1]
    return pd.concat(frames, axis=1), blocks
out = {}
for split in ("TRAIN", "TEST"):
    df = pd.read_csv(f"{NEW}\Extracellular_Natural_{split}.csv")
    X, blocks = named(df.Sequence.tolist())
    np.save(f"{SP}\X_{split}_all.npy", X.to_numpy(float)); np.save(f"{SP}\y_{split}.npy", df.pMIC.to_numpy(float))
    out[split] = {"shape": list(X.shape), "nan": int(X.isna().sum().sum()), "inf": int(np.isinf(X.to_numpy()).sum())}
    if split == "TRAIN":
        json.dump({"columns": list(X.columns), "blocks": blocks}, open(f"{SP}\cols_all.json", "w"))
    print(split, out[split], flush=True)
print("done")
