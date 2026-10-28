"""Train the Version 1 VAE on the TRAIN file only (all pMIC values; the label is not used). Usage:
    python scripts/train_vae.py --config config.yaml [--out-dir DIR]

Procedure (vae: block of the config; every number except latent 32, holdout 10% and lengths 5-50 is a placeholder):
  1. check the TRAIN sequences (canonical residues, length min_len..max_len); the script stops, it never drops rows
  2. epoch search: hold out 10% of TRAIN, train on the other 90% for up to vae.max_epochs epochs, record the held-out loss per epoch
  3. the epoch count is the epoch with the lowest held-out loss after the KL annealing has finished
  4. train again from scratch on ALL of TRAIN for that many epochs; save the checkpoint (vae.path)
If vae.epochs is an integer, steps 2-3 are skipped and that many epochs are trained on all of TRAIN.
The test file is never read. Writes into --out-dir (default: the folder of vae.path): train_info.json, history_select.csv, history_final.csv.
Nothing here calls an LLM. The VAE generates computational candidates; nothing has been synthesised or tested."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
from ampdesign.config import load_config
from ampdesign.data import load_table
from ampdesign.generators.vae import VAEParams, check_training_sequences, fit, save_vae, select_and_train

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config.yaml"); ap.add_argument("--out-dir", default=None); a = ap.parse_args()
    cfg = load_config(a.config)
    v = cfg["vae"]
    p = VAEParams.from_config(v)
    device = v.get("device") or None
    tr = load_table(cfg["data"]["train_csv"], cfg["data"]["seq_col"], cfg["data"]["y_col"])      # TRAIN only
    seqs = tr["sequence"].tolist()
    chk = check_training_sequences(seqs, p)
    print(f"TRAIN: {chk['n']} peptides, length {chk['min']} to {chk['max']} (median {chk['median']:g}), {chk['n_noncanonical']} non-canonical, {chk['n_outside_length']} outside {p.min_len}-{p.max_len}")
    if chk["n_noncanonical"] or chk["n_outside_length"]:
        raise SystemExit("the TRAIN file has sequences the VAE cannot use; nothing is dropped automatically: fix the config (min_len / max_len) or ask")
    out_dir = a.out_dir or os.path.dirname(v["path"]) or "."
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(v["path"]) or ".", exist_ok=True)
    t0 = time.time()
    if v.get("epochs") is None:
        model, info = select_and_train(seqs, p, device=device)
        hist_sel, hist_fin = info.pop("history_select"), info.pop("history_final")
        pd.DataFrame(hist_sel).to_csv(os.path.join(out_dir, "history_select.csv"), index=False)
    else:
        model, hist_fin = fit(seqs, int(v["epochs"]), p, device=device)
        info = {"epochs_chosen": int(v["epochs"]), "epochs_fixed_by_config": True, "n_all": len(seqs), "params": p.__dict__}
        hist_sel = None
    total = time.time() - t0
    pd.DataFrame(hist_fin).to_csv(os.path.join(out_dir, "history_final.csv"), index=False)
    info.update(seconds_total=total, train_file=cfg["data"]["train_csv"], n_params=sum(x.numel() for x in model.parameters()), device=str(next(model.parameters()).device),
                heldout_sequences=info.get("heldout_sequences"))
    save_vae(model, v["path"], p, extra={"epochs": info["epochs_chosen"], "n_train": len(seqs)})
    with open(os.path.join(out_dir, "train_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, default=str)
    last = hist_fin[-1]
    print(f"epochs chosen: {info['epochs_chosen']}" + (" (fixed by config)" if hist_sel is None else f" (searched up to {p.max_epochs} on {info['n_heldout']} held-out peptides)"))
    print(f"final model on all {len(seqs)} TRAIN peptides: rec {last['train_rec']:.2f} nats, KL {last['train_kl']:.2f} nats, token accuracy {last['train_token_acc']:.3f}, "
          f"active latent units {last['train_active_units']}/{p.latent}")
    if hist_sel is not None:
        print(f"training time: epoch search {info['seconds_select']:.1f} s + final model {info['seconds_final']:.1f} s = {total:.1f} s on {info['device']}")
    else:
        print(f"training time: {total:.1f} s on {info['device']}")
    print(f"saved {v['path']}")
