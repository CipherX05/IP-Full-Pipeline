"""Train and report the pMIC regressor (Module 1, Sa). Usage: python scripts/train_regressor.py --config config.yaml
Reports pooled 5-fold CV (train) and test R2 / PCC and whether the gap is <= 0.02. The test set is scored once.
Features: composition | esm2 | prot_bert | custom (your own Pfeature / Ankh / ESM3 extraction: see ampdesign/features.py).
The featurizer used is stored with the model and checked again by run_loop.py."""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ampdesign.config import load_config
from ampdesign.data import load_split
from ampdesign.features import build_featurizer, featurizer_spec
from ampdesign.regressor import PMICRegressor


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config.yaml"); a = ap.parse_args()
    cfg = load_config(a.config); rc = cfg["regressor"]
    tr, te = load_split(cfg["data"]["train_csv"], cfg["data"]["test_csv"], seq_col=cfg["data"]["seq_col"], y_col=cfg["data"]["y_col"])
    reg = PMICRegressor(build_featurizer(rc, cfg["esm2"]["model"]), rc["estimator"])
    rep = reg.evaluate_and_fit(tr["sequence"], tr["pMIC"], te["sequence"], te["pMIC"])
    rep["featurizer"] = featurizer_spec(rc, cfg["esm2"]["model"])
    print(json.dumps(rep, indent=2))
    if not rep["qualifies"]:
        print("WARNING: |train - test| R2 gap > 0.02; by the project rule this result does not qualify.")
    os.makedirs(os.path.dirname(rc["path"]) or ".", exist_ok=True)
    reg.save(rc["path"], meta={"featurizer": rep["featurizer"]})
    with open(rc["path"] + ".report.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
