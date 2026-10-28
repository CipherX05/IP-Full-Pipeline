"""Fine-tune ESM2 as a masked LM on the ENTIRE training set (all pMIC values; never the test set).
Usage: python scripts/finetune_esm2.py --config config.yaml [--epochs 3]. Not run in the build environment (no model access)."""
import argparse, os, random, sys
import torch
from transformers import AutoTokenizer, EsmForMaskedLM
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ampdesign.config import load_config
from ampdesign.data import load_table

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config.yaml"); ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--bs", type=int, default=16); a = ap.parse_args()
    cfg = load_config(a.config)
    seqs = load_table(cfg["data"]["train_csv"], cfg["data"]["seq_col"], cfg["data"]["y_col"])["sequence"].tolist()
    tok = AutoTokenizer.from_pretrained(cfg["esm2"]["model"]); model = EsmForMaskedLM.from_pretrained(cfg["esm2"]["model"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"; model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr); random.seed(42); torch.manual_seed(42)
    for ep in range(a.epochs):
        random.shuffle(seqs); tot = 0.0
        for i in range(0, len(seqs), a.bs):
            enc = tok(seqs[i:i + a.bs], return_tensors="pt", padding=True).to(dev)
            labels = enc["input_ids"].clone()
            special = (labels == tok.cls_token_id) | (labels == tok.eos_token_id) | (labels == tok.pad_token_id)
            mask = (torch.rand(labels.shape, device=dev) < 0.15) & ~special
            labels[~mask] = -100
            inp = enc["input_ids"].clone(); inp[mask] = tok.mask_token_id
            loss = model(input_ids=inp, attention_mask=enc["attention_mask"], labels=labels).loss
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(seqs[i:i + a.bs])
        print(f"epoch {ep + 1}: mlm loss {tot / len(seqs):.4f}")
    os.makedirs(cfg["esm2"]["finetuned_dir"], exist_ok=True)
    model.save_pretrained(cfg["esm2"]["finetuned_dir"]); tok.save_pretrained(cfg["esm2"]["finetuned_dir"])
