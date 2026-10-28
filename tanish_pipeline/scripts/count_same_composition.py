"""Count the candidates whose amino-acid composition equals their seed's (swaps) in finished V2 / random runs. Reads the saved files only; nothing is rerun.
Usage: python scripts/count_same_composition.py --arm v2=runs/v2_vs_random/arms/v2 --arm random=runs/v2_vs_random/arms/random --out FILE.json
For every arm: how many of the candidates (loop1_candidates.csv), of the shortlist and of the top-N table (round1_top*.csv) have the seed's composition, which
ones they are, and the regressor value (pmic_pred) the pipeline gave them next to the seed's own TRAIN label."""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
from ampdesign.generators.esm_lm import same_composition


def count_arm(d: str, train: pd.DataFrame | None = None) -> dict:
    cand = pd.read_csv(os.path.join(d, "loop1_candidates.csv"))
    seed_of = cand.set_index("sequence")["seed"]
    flag = cand.apply(lambda r: same_composition(r.seed, r.sequence), axis=1)
    out = {"candidates": int(len(cand)), "same_composition_in_candidates": int(flag.sum()),
           "by_n_mut": {str(k): int(v) for k, v in cand[flag].groupby("n_mut").size().items()}, "sequences": cand[flag]["sequence"].tolist()}
    for name, pattern in (("shortlist", "round1_shortlist.csv"), ("top", "round1_top*.csv")):
        files = glob.glob(os.path.join(d, pattern))
        if not files:
            continue
        t = pd.read_csv(files[0])
        t["seed"] = t["sequence"].map(seed_of)
        f = t.apply(lambda r: isinstance(r.seed, str) and same_composition(r.seed, r.sequence), axis=1)
        out[f"same_composition_in_{name}"] = {"n": int(len(t)), "count": int(f.sum()),
                                              "rows": [{"rank": int(r["rank"]) if "rank" in t else None, "sequence": r["sequence"], "seed": r["seed"], "pmic_pred": float(r["pmic_pred"])}
                                                       for _, r in t[f].iterrows()]}
    if train is not None:
        lab = train.set_index("sequence")["pMIC"]
        for k in ("shortlist", "top"):
            for row in out.get(f"same_composition_in_{k}", {}).get("rows", []):
                row["seed_train_label"] = float(lab.get(row["seed"], float("nan")))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", action="append", required=True, help="name=dir"); ap.add_argument("--train", default=None)
    ap.add_argument("--seq-col", default="Sequence"); ap.add_argument("--y-col", default="pMIC"); ap.add_argument("--out", default=None); a = ap.parse_args()
    train = None
    if a.train:
        train = pd.read_csv(a.train).rename(columns={a.seq_col: "sequence", a.y_col: "pMIC"})
    res = {name: count_arm(path, train) for name, path in (x.split("=", 1) for x in a.arm)}
    text = json.dumps(res, indent=2)
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)
