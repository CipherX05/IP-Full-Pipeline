"""Latent sweep for the V1 VAE on TRAIN only (no test file, no LLM, no pipeline result). Usage:
    python scripts/vae_sweep.py --config runs/v1_sweep/config_sweep.yaml --all        # every (beta_max, word_dropout) of the grid, one after the other
    python scripts/vae_sweep.py --config ... --run 0.3 0.0                             # one configuration
    python scripts/vae_sweep.py --config ... --collect                                 # table, selection, and (only if a configuration qualifies) retrain + diagnostics

The grid, the held-out and prior-sample settings and the selection rule are read from the `sweep:` block of the config; they were written before the first run
and are not changed afterwards. For each configuration (ampdesign/generators/vae_sweep.py): epoch search on the 90/10 split of TRAIN, then the model at the chosen
epoch is evaluated on the 10% held out and on 1,000 prior samples.
--collect: sweep_table.csv / .md / .json and selection.json in --out-dir. If a configuration qualifies, it is retrained on ALL of TRAIN with its chosen epoch
count (scripts/train_vae.py with that fixed epoch count), 1,000 samples are drawn and scripts/vae_diagnostics.py is run, all in <out-dir>/selected/.
If none qualifies, nothing is retrained and the existing V1 model stays as it is. The samples are computational candidates; nothing has been synthesised or tested."""
import argparse, json, os, shutil, subprocess, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
import yaml
from ampdesign.config import load_config
from ampdesign.data import load_table
from ampdesign.generators.vae import VAEParams, split_holdout
from ampdesign.generators.vae_sweep import CRITERION_KEY, config_name, run_config, select_config

HERE = os.path.dirname(os.path.abspath(__file__))


def grid(cfg):
    return [(b, w) for b in cfg["sweep"]["beta_max"] for w in cfg["sweep"]["word_dropout"]]


def load_train(cfg):
    d = cfg["data"]
    assert "test_csv" not in d, "the sweep config must not name a test file"
    return load_table(d["train_csv"], d["seq_col"], d["y_col"])["sequence"].tolist()


def run_one(cfg, out_dir, beta, wd):
    seqs = load_train(cfg)
    p = VAEParams.from_config({**cfg["vae"], "beta_max": beta, "word_dropout": wd})
    print(f"=== beta_max {beta:g}, word_dropout {wd:g}: {len(seqs)} TRAIN peptides, epoch search up to {p.max_epochs}", flush=True)
    prev = os.path.join("runs", "v1_vae", "train_info.json")                       # the first V1 run's held-out part: the sweep must use the same 158 peptides
    held = split_holdout(seqs, p)[1]
    if os.path.exists(prev):
        info = json.load(open(prev, encoding="utf-8"))
        if info.get("n_all") == len(seqs):
            print(f"held-out peptides identical to the first V1 run's: {set(info['heldout_sequences']) == set(held)}", flush=True)
    row, hist, _ = run_config(seqs, p, cfg["sweep"], device=cfg["vae"].get("device"))
    d = os.path.join(out_dir, config_name(beta, wd))
    os.makedirs(d, exist_ok=True)
    pd.DataFrame(hist).to_csv(os.path.join(d, "history_select.csv"), index=False)
    with open(os.path.join(d, "row.json"), "w", encoding="utf-8") as f:
        json.dump(row, f, indent=2)
    print(f"done in {row['seconds']:.0f} s: epoch {row['epoch']}, own-other at sigma 0.5 = {row[CRITERION_KEY]:+.4f} (se {row[CRITERION_KEY + '_se']:.4f}), "
          f"valid {row['valid_fraction']:.3f}, composition TV {row['composition_tv']:.4f}, length KS {row['length_ks']:.4f}", flush=True)
    return row


def table_rows(cfg, out_dir):
    rows = []
    for b, w in grid(cfg):
        path = os.path.join(out_dir, config_name(b, w), "row.json")
        if not os.path.exists(path):
            raise SystemExit(f"missing result for beta_max {b:g}, word_dropout {w:g}: run it first ({path})")
        rows.append(json.load(open(path, encoding="utf-8")))
    return rows


def md_table(rows, rule, qualifies):
    f = lambda v, n=3: f"{v:.{n}f}"
    head = ["beta_max", "word dropout", "epoch", "own (sigma 0)", "other (sigma 0)", "own (sigma 0.5)", "other (sigma 0.5)", "own - other (sigma 0.5) +- se", "token acc (posterior mean)",
            "% valid", "nn-TRAIN identity, median", "length KS", "composition TV", "net-charge KS", "qualifies"]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for r, q in zip(rows, qualifies):
        lines.append("| " + " | ".join([f"{r['beta_max']:g}", f"{r['word_dropout']:g}", str(r["epoch"]), f(r["own_sigma_0"]), f(r["other_sigma_0"]), f(r["own_sigma_0.5"]), f(r["other_sigma_0.5"]),
                                         f"{r[CRITERION_KEY]:+.4f} +- {r[CRITERION_KEY + '_se']:.4f}", f(r["heldout_token_acc"]), f"{100 * r['valid_fraction']:.1f}",
                                         f(r["nn_identity_median"]), f(r["length_ks"]), f(r["composition_tv"], 4), f(r["charge_ks"]), "yes" if q else "no"]) + " |")
    return "\n".join(lines) + "\n"


def collect(cfg, out_dir):
    rows = table_rows(cfg, out_dir)
    rule = cfg["sweep"]["selection"]
    chosen, qualifying = select_config(rows, rule["min_valid_fraction"], rule["max_composition_tv"], rule["max_length_ks"])
    qset = {config_name(r["beta_max"], r["word_dropout"]) for r in qualifying}
    flags = [config_name(r["beta_max"], r["word_dropout"]) in qset for r in rows]
    pd.DataFrame([{k: v for k, v in r.items() if k != "params"} for r in rows]).to_csv(os.path.join(out_dir, "sweep_table.csv"), index=False)
    text = md_table(rows, rule, flags)
    why = []
    for r, q in zip(rows, flags):
        reasons = [m for ok, m in ((r["valid_fraction"] >= rule["min_valid_fraction"], f"valid {100 * r['valid_fraction']:.1f}% < {100 * rule['min_valid_fraction']:.0f}%"),
                                   (r["composition_tv"] <= rule["max_composition_tv"], f"composition TV {r['composition_tv']:.4f} > {rule['max_composition_tv']}"),
                                   (r["length_ks"] <= rule["max_length_ks"], f"length KS {r['length_ks']:.4f} > {rule['max_length_ks']}")) if not ok]
        why.append({"config": config_name(r["beta_max"], r["word_dropout"]), "qualifies": q, "fails": reasons, CRITERION_KEY: r[CRITERION_KEY]})
    sel = {"rule": rule, "criterion": CRITERION_KEY, "configs": why, "chosen": config_name(chosen["beta_max"], chosen["word_dropout"]) if chosen else None,
           "chosen_epoch": chosen["epoch"] if chosen else None}
    with open(os.path.join(out_dir, "selection.json"), "w", encoding="utf-8") as f:
        json.dump(sel, f, indent=2)
    with open(os.path.join(out_dir, "sweep_table.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    for w in why:
        print(f"  {w['config']}: {'qualifies' if w['qualifies'] else 'does NOT qualify (' + '; '.join(w['fails']) + ')'}")
    if chosen is None:
        print("\nNO configuration qualifies under the fixed rule: nothing is retrained, the existing V1 model stays as it is.")
        return sel
    name = sel["chosen"]
    print(f"\nselected: {name} (own - other at sigma 0.5 = {chosen[CRITERION_KEY]:+.4f}), epoch {chosen['epoch']}")
    sdir = os.path.join(out_dir, "selected")
    os.makedirs(sdir, exist_ok=True)
    scfg = {"data": cfg["data"], "vae": {**cfg["vae"], "beta_max": chosen["beta_max"], "word_dropout": chosen["word_dropout"], "epochs": int(chosen["epoch"]),
                                         "path": os.path.join(sdir, "vae.pt")}}
    cpath = os.path.join(sdir, "config_selected.yaml")
    with open(cpath, "w", encoding="utf-8") as f:
        yaml.safe_dump(scfg, f, sort_keys=False)
    shutil.copy(os.path.join(out_dir, name, "history_select.csv"), os.path.join(sdir, "history_select.csv"))      # the epoch search of this configuration, for the diagnostics script
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
    env.pop("GEMINI_API_KEY", None)
    for label, args, log in (("retrain on ALL of TRAIN", [os.path.join(HERE, "train_vae.py"), "--config", cpath, "--out-dir", sdir], "train.log"),
                             ("diagnostics", [os.path.join(HERE, "vae_diagnostics.py"), "--config", cpath, "--out-dir", sdir, "--n", "1000", "--show", "15"], "diagnostics_stdout.txt")):
        t = time.time()
        r = subprocess.run([sys.executable] + args, capture_output=True, text=True, encoding="utf-8", env=env)
        with open(os.path.join(sdir, log), "w", encoding="utf-8") as f:
            f.write(r.stdout + ("\n--- stderr ---\n" + r.stderr if r.returncode else ""))
        print(f"{label}: exit {r.returncode}, {time.time() - t:.0f} s -> {os.path.join(sdir, log)}")
        if r.returncode:
            raise SystemExit(r.stderr[-1500:])
    return sel


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out-dir", default=None)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--all", action="store_true"); g.add_argument("--run", nargs=2, type=float, metavar=("BETA_MAX", "WORD_DROPOUT")); g.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    out_dir = a.out_dir or os.path.dirname(os.path.abspath(a.config))
    os.makedirs(out_dir, exist_ok=True)
    if a.run:
        run_one(cfg, out_dir, a.run[0], a.run[1])
    elif a.all:
        t = time.time()
        for b, w in grid(cfg):
            run_one(cfg, out_dir, b, w)
        print(f"all {len(grid(cfg))} configurations done in {time.time() - t:.0f} s")
    else:
        collect(cfg, out_dir)
