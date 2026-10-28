"""Run every real tool of the MAC-AMP port on 5 peptides and print what comes back, or the error. Nothing is faked here.
Usage:  python scripts/check_real_tools.py --config configs/repro_paac_soc_etr.yaml [--peptides SEQ ...] [--out report.json] [--omegafold]

The 5 peptides (unless --peptides): from the training set, the most potent, the 90th-percentile, the median, the least potent, and the
shortest (< 10 residues, which exercises ToxinPred3's dummy-peptide rule). pMIC is HIGHER = MORE POTENT.

Environment (see macamp_port/evaluation_service.py):
  AMPTOOLS_PYTHON   python.exe of the venv with scikit-learn 1.2.2 + macrel (Macrel's model cannot be loaded by scikit-learn 1.8)
  TOXINPRED3_CMD    toxinpred3 executable of that venv;  AMP_TOOLS_PATH  folders added to PATH for it (a perl, or the WSL perl shim)
  FOLDSEEK_EXE / FOLDSEEK_WSL=1   Foldseek has no Windows build: run it through WSL
  OMEGAFOLD_EXE     only with --omegafold
  PFEATURE_PARENT   if the regressor uses the Pfeature featurizer
Each tool runs in its own try/except, so one failure does not hide the others.
"""
import argparse, json, os, sys, tempfile, time, traceback
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
from ampdesign.config import load_config
from ampdesign.data import load_table
from ampdesign.factory import load_regressor
from ampdesign.macamp_port import boundary, evaluation_service as es
from ampdesign.macamp_port.evaluation_biopython import biopython_protein_analysis


def pick_peptides(train: pd.DataFrame) -> list:
    t = train.sort_values("pMIC", ascending=False).reset_index(drop=True)
    picks = [t.loc[0, "sequence"], t.loc[int(0.10 * len(t)), "sequence"], t.loc[len(t) // 2, "sequence"], t.loc[len(t) - 1, "sequence"],
             train.loc[train["sequence"].str.len().idxmin(), "sequence"]]
    return list(dict.fromkeys(picks))


class Report:
    def __init__(self): self.tools = {}
    def run(self, name, fn):
        t0 = time.time()
        try:
            out = fn()
            self.tools[name] = {"status": "ok", "seconds": round(time.time() - t0, 1), "output": out}
            print(f"[ OK    ] {name} ({self.tools[name]['seconds']} s)")
        except Exception as e:
            self.tools[name] = {"status": "ERROR", "seconds": round(time.time() - t0, 1), "error": f"{type(e).__name__}: {e}",
                                "traceback_tail": traceback.format_exc().strip().splitlines()[-4:]}
            print(f"[ ERROR ] {name}: {type(e).__name__}: {str(e)[:300]}")
        return self.tools[name]


def numbers(name, value, n):
    """A tool 'returning' a JSON string / error dicts means it failed: surface that text instead of pretending."""
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) == n and all(isinstance(v, (int, float, np.floating)) for v in value):
        return [float(v) for v in value]
    raise RuntimeError(f"{name} returned {str(value)[:600]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config.yaml"); ap.add_argument("--peptides", nargs="*")
    ap.add_argument("--out", default="check_real_tools_report.json"); ap.add_argument("--omegafold", action="store_true"); a = ap.parse_args()
    cfg = load_config(a.config); d = cfg["data"]
    train = load_table(d["train_csv"], d["seq_col"], d["y_col"])
    seqs = a.peptides or pick_peptides(train)
    n = len(seqs)
    work = tempfile.mkdtemp(prefix="real_tools_")
    print(f"{n} peptides:"); [print(f"  X{i + 1}  {s}  (len {len(s)})") for i, s in enumerate(seqs)]
    print(f"work folder: {work}\n")
    R = Report()
    res = {}

    def protparam():
        rows = json.loads(biopython_protein_analysis(seqs))["biopython_protein_analysis"]
        bad = [r for r in rows if "error" in r]
        if bad: raise RuntimeError(f"{len(bad)} records are errors, e.g. {bad[0]}")
        return [{"sequence": r["sequence"], "MW": round(r["molecular_weight"], 2), "gravy": round(r["gravy"], 3), "charge_7.4": round(r["charge_at_pH_7.4"], 2),
                 "instability": round(r["instability_index"], 1)} for r in rows]
    R.run("ProtParam", protparam)

    def macrel():
        res["macrel"] = numbers("macrel_predict", es.macrel_predict(seqs), n); return res["macrel"]
    R.run("Macrel (AMP probability, Sb)", macrel)

    def toxin():
        res["tox"] = numbers("toxinpred3_predict", es.toxinpred3_predict(seqs), n); return res["tox"]
    R.run("ToxinPred3 (model 2, threshold 0.38, Hybrid Score)", toxin)

    def mic():
        reg = load_regressor(cfg); boundary.set_regressor(reg)
        pmic = np.asarray(reg.predict(seqs), float)
        mic_ug = es.predict_mic(seqs, None, -1); sa = es.predict_mic_score(seqs, None, -1)
        res["sa"] = [float(x) for x in sa]
        return [{"sequence": s, "pMIC_pred": round(float(p), 3), "MW": round(boundary.molecular_weight(s), 1), "MIC_ug_per_ml": round(float(m), 3), "Sa": round(float(x), 4)}
                for s, p, m, x in zip(seqs, pmic, mic_ug, sa)]
    R.run("pMIC regressor -> MIC (ug/mL) -> Hill Sa", mic)

    def esmfold():
        from ampdesign.macamp_port.esmfold_structure import esmfold_pdb_files, esmfold_predict
        out = esmfold_predict(seqs, tmp_dir=os.path.join(work, "esmfold"))
        res["plddt"] = out; res["pdbs"] = esmfold_pdb_files(os.path.join(work, "esmfold"), n)
        if not all(res["pdbs"]) or any(v == 0.0 for v in out):
            raise RuntimeError(f"ESMFold failed for some peptides: pLDDT {out}, files {res['pdbs']}")
        return out
    R.run("ESMFold (pLDDT 0-1)", esmfold)

    if a.omegafold:
        R.run("OmegaFold (pLDDT 0-1)", lambda: numbers("omegafold_predict", es.omegafold_predict(seqs, tmp_dir=os.path.join(work, "omegafold")), n))

    def templates():
        from ampdesign.macamp_round import build_template_structures
        res["ref"] = build_template_structures(train.rename(columns={}), os.path.join(work, "templates"), n=10, structure="esmfold", workspace=work)
        return {"ref_pdbs": res["ref"], "files": sorted(os.listdir(res["ref"]))}
    if R.tools["ESMFold (pLDDT 0-1)"]["status"] == "ok":
        R.run("Foldseek templates: ESMFold of the 10 most potent training peptides", templates)

    def foldseek():
        if "ref" not in res: raise RuntimeError("no template structures (see the step above)")
        out = es.foldseek_compare(seqs, res["ref"], os.path.join(work, "foldseek"), query_pdbs=res["pdbs"])
        res["sim"] = out
        return out
    R.run("Foldseek (similarity to the templates)", foldseek)

    print("\n=== results ===")
    for name, t in R.tools.items():
        print(f"\n{name}: {t['status']}")
        if t["status"] == "ok": print(json.dumps(t["output"], indent=1)[:2500])
        else: print("  ", t["error"][:900])
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"peptides": seqs, "tools": R.tools}, f, indent=2, default=str)
    print(f"\nreport written to {a.out}")
