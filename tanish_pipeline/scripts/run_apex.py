"""Score peptides with APEX (Wan et al., Nat Biomed Eng 2024), an independent MIC predictor. Usage (in the venv that has the APEX clone's requirements):
    python scripts/run_apex.py --input FILE.csv --seq-col sequence --out FILE_apex.csv [--apex-dir C:/Users/tanis/tools/apex] [--device auto|cpu|cuda] [--batch-size 500]
APEX is NOT part of this repo (Penn licence: non-profit research use; its code and weights stay in the clone, `apex.dir` in config.yaml). This script imports the clone's own
model class and sequence encoder (AMP_DL_model_twohead.py, utils.py) and loads its 40 pickled models (8 configurations x 5 repeats, best_key_list) with torch.load(weights_only=False)
after the pickles were checked statically (only APEX's own classes and torch layers are referenced).
Per sequence (every input row is kept, in order):
  apex_flag     'ok', or ';'-joined 'too_short' (< min_len, 8), 'too_long' (> max_len, 50), 'non_standard' (a letter outside the 20 amino acids), 'empty'. Nothing is truncated or dropped:
                a flagged sequence is not sent to the model and gets NaN everywhere. Letters are upper-cased and the ends stripped (APEX does the same), nothing else is changed.
  pmic_<strain> pMIC = -log10(MIC in uM) for each of the 34 strains of APEX. The network outputs `pred` with MIC[uM] = 10**(6 - pred) (predict.py of the clone), so per model
                pMIC = pred - 6. APEX's own ensemble output is the MEAN OF THE 40 MICs; this script does the same (MIC averaged in uM, then -log10), as the upstream predict.py does.
                (The mean of pred - 6 over the models is also computed and only its largest difference is reported in run_info.json.)
  apex_primary  PRIMARY aggregate, fixed on 2 Nov 2026 before any run: the mean of the 34 strain pMIC values.
  apex_ecoli    SECONDARY aggregate, fixed on 2 Nov 2026: the mean over the strains whose name starts with 'E. coli' (4 of the 34: ATCC11775, AIG221, AIG222, Nissle).
Higher = more potent, the same sign and unit as our pMIC. The network ends in a ReLU, so pred >= 0 and pMIC >= -6.
Writes the input columns + the new ones to --out and run_info.json next to it (device, torch version, APEX commit, sha1 of every model file, timings)."""
import argparse, ast, hashlib, importlib.util, json, os, subprocess, sys, time
import numpy as np
import pandas as pd

STANDARD = frozenset("ACDEFGHIKLMNPQRSTVWY")
MIN_LEN, MAX_LEN = 8, 50                                       # fixed 2 Nov 2026: the range APEX was built for (paper: 8 to 50 residues; README: <= 50)
ECOLI_PREFIX = "E. coli"
PRIMARY, SECONDARY = "apex_primary", "apex_ecoli"
MAX_LEN_TOKENS = 52                                            # 50 residues + start and end token (utils.onehot_encoding of the clone)


def flag_sequence(seq, min_len: int = MIN_LEN, max_len: int = MAX_LEN) -> str:
    """'ok' or ';'-joined reasons. Several can apply (e.g. 'too_short;non_standard')."""
    if seq is None or (isinstance(seq, float) and seq != seq) or not str(seq).strip():
        return "empty"
    s = str(seq).strip().upper()
    out = []
    if len(s) < min_len:
        out.append("too_short")
    if len(s) > max_len:
        out.append("too_long")
    if any(c not in STANDARD for c in s):
        out.append("non_standard")
    return ";".join(out) or "ok"


def pmic_from_outputs(outputs):
    """outputs: iterable of arrays [n, strains], the raw network output `pred` of each model. Returns (pMIC from the mean of the MICs [upstream], pMIC from the mean of pred - 6).
    MIC[uM] = 10**(6 - pred) per model (float64); the ensemble MIC is the arithmetic mean over models."""
    sum_mic = sum_pred = None
    k = 0
    for o in outputs:
        o = np.asarray(o, dtype=np.float64)
        sum_mic = 10.0 ** (6.0 - o) if sum_mic is None else sum_mic + 10.0 ** (6.0 - o)
        sum_pred = o.copy() if sum_pred is None else sum_pred + o
        k += 1
    if not k:
        raise ValueError("no model output")
    return -np.log10(sum_mic / k), sum_pred / k - 6.0


def score_table(seqs, strains, outputs_fn, min_len: int = MIN_LEN, max_len: int = MAX_LEN):
    """One row per input sequence, in order. outputs_fn(unique valid sequences, upper-cased) -> iterable of [n_valid, len(strains)] arrays (one per model).
    Returns (DataFrame, stats) where stats holds the largest difference between the two ensemble averages."""
    seqs = list(seqs)
    flags = [flag_sequence(s, min_len, max_len) for s in seqs]
    norm = [("" if f == "empty" else str(s).strip().upper()) for s, f in zip(seqs, flags)]
    valid = sorted({n for n, f in zip(norm, flags) if f == "ok"})
    cols = [f"pmic_{s}" for s in strains]
    ecoli = [i for i, s in enumerate(strains) if s.startswith(ECOLI_PREFIX)]
    table = np.full((len(seqs), len(strains)), np.nan)
    diff = 0.0
    if valid:
        pm, pa = pmic_from_outputs(outputs_fn(valid))
        assert pm.shape == (len(valid), len(strains)), pm.shape
        diff = float(np.abs(pm - pa).max())
        row = {s: i for i, s in enumerate(valid)}
        for i, (n, f) in enumerate(zip(norm, flags)):
            if f == "ok":
                table[i] = pm[row[n]]
    df = pd.DataFrame(table, columns=cols)
    df[PRIMARY] = table.mean(axis=1)                                       # NaN stays NaN
    df[SECONDARY] = table[:, ecoli].mean(axis=1) if ecoli else np.nan
    df.insert(0, "apex_flag", flags)
    return df, {"n_valid_unique": len(valid), "max_abs_diff_mic_mean_vs_pred_mean": diff, "ecoli_strains": [strains[i] for i in ecoli]}


def torch_outputs_fn(models, encode, device, batch_size: int = 500):
    """Returns outputs_fn for score_table: for each model (moved to `device` for its turn, in eval mode, no gradients) the raw outputs for all sequences, batch by batch."""
    import torch

    def fn(seqs):
        for m in models:
            m = m.to(device).eval()
            parts = []
            with torch.no_grad():
                for i in range(0, len(seqs), batch_size):
                    x = torch.as_tensor(np.asarray(encode(seqs[i:i + batch_size])), dtype=torch.long, device=device)
                    parts.append(m(x).detach().cpu().numpy())
            m.cpu()
            yield np.concatenate(parts, axis=0)
    return fn


def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod                                                # the pickles refer to AMP_DL_model_twohead.AMP_model by this module name
    spec.loader.exec_module(mod)
    return mod


def strain_names(apex_dir: str) -> list:
    """The `col` list of the clone's predict.py, read with ast (predict.py itself is not executed)."""
    tree = ast.parse(open(os.path.join(apex_dir, "predict.py"), encoding="utf-8").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "col" for t in node.targets):
            return list(ast.literal_eval(node.value))
    raise RuntimeError("no `col` list in predict.py of the APEX clone")


def load_apex(apex_dir: str, device):
    """-> (models, encode, strains, info). encode(list of upper-case sequences) -> int array [n, 52] (the clone's own utils.onehot_encoding)."""
    import torch
    t0 = time.time()
    model_mod = _load_module("AMP_DL_model_twohead", os.path.join(apex_dir, "AMP_DL_model_twohead.py"))        # noqa: F841 (registers the class for unpickling)
    utils = _load_module("apex_utils", os.path.join(apex_dir, "utils.py"))
    word2idx, _ = utils.make_vocab()
    keys = [l.strip() for l in open(os.path.join(apex_dir, "best_key_list"), encoding="utf-8") if l.strip()]
    files = [f"trained_all_model_{k}_ensemble_{r}" for k in keys for r in range(5)]                          # 8 configurations x 5 repeats, as predict.py
    mdir = os.path.join(apex_dir, "trained_models")
    present = sorted(os.listdir(mdir))
    assert sorted(files) == present and len(files) == 40, ("model files differ from best_key_list x 5", len(files), len(present))
    models, shas = [], {}
    for f in files:
        p = os.path.join(mdir, f)
        shas[f] = hashlib.sha1(open(p, "rb").read()).hexdigest()
        try:
            m = torch.load(p, map_location="cpu", weights_only=False)
        except TypeError:                                                  # torch < 1.13 has no weights_only
            m = torch.load(p, map_location="cpu")
        models.append(m.eval())

    def encode(batch):
        x, _, _ = utils.onehot_encoding(list(batch), MAX_LEN_TOKENS, word2idx)
        return x
    commit = ""
    try:
        commit = subprocess.run(["git", "-C", apex_dir, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    return models, encode, strain_names(apex_dir), {"apex_commit": commit, "model_sha1": shas, "n_models": len(models), "seconds_load": round(time.time() - t0, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--seq-col", default="sequence"); ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "config.yaml")); ap.add_argument("--apex-dir", default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"]); ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--min-len", type=int, default=None); ap.add_argument("--max-len", type=int, default=None); a = ap.parse_args(argv)
    cfg = {}
    if os.path.exists(a.config):
        import yaml
        cfg = (yaml.safe_load(open(a.config, encoding="utf-8")) or {}).get("apex", {}) or {}
    apex_dir = a.apex_dir or cfg.get("dir") or r"C:\Users\tanis\tools\apex"
    batch = a.batch_size or int(cfg.get("batch_size", 500))
    min_len, max_len = a.min_len or int(cfg.get("min_len", MIN_LEN)), a.max_len or int(cfg.get("max_len", MAX_LEN))
    import torch
    device = torch.device("cuda" if (a.device == "cuda" or (a.device == "auto" and torch.cuda.is_available())) else "cpu")
    df_in = pd.read_csv(a.input)
    if a.seq_col not in df_in:
        raise SystemExit(f"column {a.seq_col!r} not in {a.input}: {list(df_in.columns)}")
    models, encode, strains, info = load_apex(apex_dir, device)
    t0 = time.time()
    scored, st = score_table(df_in[a.seq_col].tolist(), strains, torch_outputs_fn(models, encode, device, batch), min_len, max_len)
    secs = round(time.time() - t0, 1)
    out = pd.concat([df_in.reset_index(drop=True), scored], axis=1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False)
    n_ok = int((scored["apex_flag"] == "ok").sum())
    run = {**info, **st, "input": os.path.basename(a.input), "n_rows": len(out), "n_scored": n_ok, "n_flagged": len(out) - n_ok,
           "flag_counts": scored["apex_flag"].value_counts().to_dict(), "device": str(device), "torch": torch.__version__, "batch_size": batch,
           "min_len": min_len, "max_len": max_len, "primary": "mean of the 34 strain pMIC", "secondary": "mean of the strains starting with 'E. coli'", "seconds_predict": secs,
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None}
    with open(os.path.splitext(a.out)[0] + "_run_info.json", "w", encoding="utf-8") as f:
        json.dump(run, f, indent=2)
    print(f"scored {n_ok} of {len(out)} ({len(out) - n_ok} flagged) on {device} in {secs} s; wrote {a.out}")


if __name__ == "__main__":
    main()
