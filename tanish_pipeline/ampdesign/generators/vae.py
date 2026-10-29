"""Version 1: de novo design with an unconditional sequence VAE. Outputs are COMPUTATIONAL CANDIDATES: nothing here has been synthesised or tested.

Model: embedding + bidirectional GRU encoder -> (mu, logvar) of a 32-dimensional latent -> GRU decoder (the latent is the decoder's initial state and is also
fed at every step). Trained on the TRAIN file only (all pMIC values, not only potent peptides; the label is not used at all). Never sees test peptides.
KL annealing: beta rises linearly from beta_max / anneal_epochs to beta_max over `anneal_epochs` epochs.

Epoch count (select_and_train): 10% of TRAIN is held out ONLY to choose the number of epochs (the epoch, among those after the annealing has finished,
with the lowest held-out loss rec + beta_max * KL, both with z = posterior mean); then the model is trained again from scratch on ALL of TRAIN for that
many epochs, so the generator that is used has seen the entire training set.

Sampling (VAEGenerator): (a) z from the standard normal prior; (b) for loop 2+, the previous winners are encoded and z = mu(winner) + sigma * N(0, I) is
decoded (a perturbed decode around the winner; no weight update, no reward). Filters: length min_len..max_len (5..50), canonical residues only, no
duplicates, nothing in `known` (TRAIN and everything seen earlier in the run). The V2 edit rules (position 0, Met, Cys) do NOT apply: this is de novo.
The generator counts what it drew and what each filter removed (`last_stats`), so memorisation (exact copies of TRAIN) can be measured.

Word dropout (VAEParams.word_dropout, default 0.0 = off): during training each decoder INPUT token (not the start token, not padding) is replaced by an
unknown token with that probability, so the decoder cannot rely only on the previous residues and has to use the latent. The unknown token exists only in
models built with use_unk=True (word_dropout > 0): models with word_dropout 0 keep the original 23-token vocabulary, so older checkpoints still load.

Every number in VAEParams except latent = 32, holdout = 0.10 and min_len / max_len = 5 / 50 is a PLACEHOLDER (config.yaml, vae:).
"""
from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import AA

PAD, BOS, EOS = 0, 1, 2
VOCAB = ["<pad>", "<bos>", "<eos>"] + list(AA)
IDX = {c: i for i, c in enumerate(VOCAB)}
UNK = len(VOCAB)                       # 23, only in models built with use_unk=True (word dropout); never a target, never sampled


def encode(seqs, max_len):
    x = torch.full((len(seqs), max_len + 1), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids = [IDX[c] for c in s] + [EOS]
        x[i, :len(ids)] = torch.tensor(ids)
    return x  # residues then EOS, then PAD


def decode(ids) -> str:
    out = []
    for t in ids:
        t = int(t)
        if t == EOS:
            break
        if EOS < t < len(VOCAB):                     # the unknown token (id >= len(VOCAB)) is skipped
            out.append(VOCAB[t])
    return "".join(out)


@dataclass(frozen=True)
class VAEParams:
    """All placeholders (config.yaml, vae:) except latent, holdout and min_len / max_len, which were specified by Tanish."""
    hidden: int = 128
    emb: int = 32
    latent: int = 32                 # specified
    min_len: int = 5                 # specified (lengths 5-50)
    max_len: int = 50                # specified
    batch_size: int = 64
    lr: float = 1e-3
    clip: float = 1.0                # gradient-norm clip
    beta_max: float = 1.0            # KL weight at the end of the annealing (1.0 = the plain ELBO)
    anneal_epochs: int = 20          # linear annealing length
    max_epochs: int = 100            # upper limit of the epoch search on the held-out 10%
    holdout: float = 0.10            # specified
    seed: int = 42                   # training seed and holdout split seed
    temperature: float = 1.0         # decoder sampling temperature
    noise: float = 0.5               # sigma of the perturbed decodes around the winners' latent codes
    near_fraction: float = 0.5       # share of the draws that are perturbed decodes when there are winners (loop 2+)
    word_dropout: float = 0.0        # probability that a decoder input token is replaced by the unknown token during training (0 = off)
    active_unit_threshold: float = 0.01   # a latent dimension is "active" if the variance of mu over the data exceeds this

    @classmethod
    def from_config(cls, v: dict | None) -> "VAEParams":
        v = v or {}
        names = {f.name for f in fields(cls)}
        return cls(**{k: val for k, val in v.items() if k in names and val is not None})


class SeqVAE(nn.Module):
    def __init__(self, hidden: int = 128, latent: int = 32, emb: int = 32, max_len: int = 50, use_unk: bool = False):
        super().__init__()
        self.max_len, self.latent, self.hidden, self.emb_dim, self.use_unk = max_len, latent, hidden, emb, use_unk
        n_vocab = len(VOCAB) + (1 if use_unk else 0)
        self.emb = nn.Embedding(n_vocab, emb, padding_idx=PAD)
        self.enc = nn.GRU(emb, hidden, batch_first=True, bidirectional=True)
        self.mu = nn.Linear(2 * hidden, latent)
        self.logvar = nn.Linear(2 * hidden, latent)
        self.z2h = nn.Linear(latent, hidden)
        self.dec = nn.GRU(emb + latent, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_vocab)

    @property
    def arch(self) -> dict:
        return {"hidden": self.hidden, "latent": self.latent, "emb": self.emb_dim, "max_len": self.max_len, "use_unk": self.use_unk}

    def encode(self, x):
        lens = (x != PAD).sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.emb(x), lens, batch_first=True, enforce_sorted=False)
        _, h = self.enc(packed)                       # h: [2, B, H]
        h = torch.cat([h[0], h[1]], dim=-1)
        return self.mu(h), self.logvar(h)

    def decode_train(self, z, x, word_dropout: float = 0.0):
        B = x.size(0)
        inp = torch.cat([torch.full((B, 1), BOS, dtype=torch.long, device=x.device), x[:, :-1]], dim=1)
        if word_dropout > 0:                         # training only: replace decoder input tokens (not the start token, not padding) by the unknown token
            if not self.use_unk:
                raise ValueError("word dropout needs a model built with use_unk=True")
            drop = (torch.rand(inp.shape, device=inp.device) < word_dropout) & (inp != PAD) & (inp != BOS)
            inp = inp.masked_fill(drop, UNK)
        e = torch.cat([self.emb(inp), z.unsqueeze(1).expand(-1, inp.size(1), -1)], dim=-1)
        h0 = torch.tanh(self.z2h(z)).unsqueeze(0)
        o, _ = self.dec(e, h0)
        return self.out(o)

    def forward(self, x, word_dropout: float = 0.0):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        logits = self.decode_train(z, x, word_dropout)
        rec = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x.reshape(-1), ignore_index=PAD, reduction="sum") / x.size(0)
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
        return rec, kl

    @torch.no_grad()
    def sample_from_z(self, z, temperature: float = 1.0):
        B = z.size(0)
        tok = torch.full((B, 1), BOS, dtype=torch.long, device=z.device)
        h = torch.tanh(self.z2h(z)).unsqueeze(0)
        outs = []
        for _ in range(self.max_len + 1):
            e = torch.cat([self.emb(tok), z.unsqueeze(1)], dim=-1)
            o, h = self.dec(e, h)
            logits = self.out(o[:, -1]) / temperature
            logits[:, [PAD, BOS]] = -1e9               # never emit pad or bos
            if self.use_unk:
                logits[:, UNK] = -1e9                  # nor the unknown token
            tok = torch.multinomial(F.softmax(logits, dim=-1), 1)
            outs.append(tok)
        ids = torch.cat(outs, dim=1)
        return [decode(r) for r in ids.cpu()]


# ----------------------------------------------------------------------------------------------------------------------------- training
def beta_at(epoch0: int, p: VAEParams) -> float:
    """KL weight in (0-based) epoch `epoch0`: linear from beta_max / anneal_epochs up to beta_max at the end of epoch anneal_epochs - 1."""
    return p.beta_max * min(1.0, (epoch0 + 1) / max(1, p.anneal_epochs))


def _set_seed(seed: int):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


@torch.no_grad()
def evaluate(model: SeqVAE, data: torch.Tensor, beta: float, batch_size: int = 256, active_unit_threshold: float = 0.01) -> dict:
    """Deterministic evaluation with z = the posterior mean. rec and kl are nats PER SEQUENCE (rec includes the EOS token); loss = rec + beta * kl;
    token_acc = fraction of non-pad target tokens (residues + EOS) that the teacher-forced argmax gets right; active_units = number of latent dimensions
    whose mean (over `data`) varies by more than the threshold (variance of mu), the usual posterior-collapse indicator."""
    was_training = model.training
    model.eval()
    rec = kl = 0.0
    right = total = 0
    mus = []
    for i in range(0, len(data), batch_size):
        x = data[i:i + batch_size]
        mu, logvar = model.encode(x)
        logits = model.decode_train(mu, x)
        rec += F.cross_entropy(logits.reshape(-1, logits.size(-1)), x.reshape(-1), ignore_index=PAD, reduction="sum").item()
        kl += (-0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())).item()
        mask = x != PAD
        right += ((logits.argmax(-1) == x) & mask).sum().item()
        total += mask.sum().item()
        mus.append(mu)
    n = max(1, len(data))
    var = torch.cat(mus).var(dim=0, unbiased=False) if len(data) > 1 else torch.zeros(model.latent)
    model.train(was_training)
    return {"rec": rec / n, "kl": kl / n, "loss": rec / n + beta * kl / n, "token_acc": right / max(1, total), "active_units": int((var > active_unit_threshold).sum().item())}


@torch.no_grad()
def token_accuracy_with_random_z(model: SeqVAE, data: torch.Tensor, batch_size: int = 256, seed: int = 0) -> float:
    """Teacher-forced token accuracy when the latent is drawn from the PRIOR instead of being the sequence's own posterior mean. If this is about as high as
    the accuracy with the posterior mean, the decoder ignores z (posterior collapse)."""
    was_training = model.training
    model.eval()
    g = torch.Generator().manual_seed(seed)
    right = total = 0
    for i in range(0, len(data), batch_size):
        x = data[i:i + batch_size]
        z = torch.randn(len(x), model.latent, generator=g).to(x.device)
        logits = model.decode_train(z, x)
        mask = x != PAD
        right += ((logits.argmax(-1) == x) & mask).sum().item()
        total += mask.sum().item()
    model.train(was_training)
    return right / max(1, total)


def fit(train_seqs, epochs: int, params: VAEParams = VAEParams(), val_seqs=None, device: str | None = None, log=print,
        on_epoch=None) -> tuple[SeqVAE, list[dict]]:
    """Train from scratch for `epochs` epochs. Returns (model in eval mode, one dict per epoch). Each row has the KL weight beta, the training-batch averages
    (sampled z) and the deterministic evaluation (z = mean) on the training set and, if given, on val_seqs: rec, kl, loss, token_acc, active_units.
    on_epoch(epoch, model, row), if given, is called after every epoch (e.g. to keep a snapshot of the best epoch). Word dropout (params.word_dropout) is
    applied to the decoder inputs during training only, never in the evaluation."""
    _set_seed(params.seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = SeqVAE(params.hidden, params.latent, params.emb, params.max_len, use_unk=params.word_dropout > 0).to(device)
    data = encode(list(train_seqs), params.max_len).to(device)
    val = encode(list(val_seqs), params.max_len).to(device) if val_seqs is not None and len(val_seqs) else None
    opt = torch.optim.Adam(model.parameters(), lr=params.lr)
    history = []
    for ep in range(epochs):
        beta = beta_at(ep, params)
        model.train()
        perm = torch.randperm(len(data), device=device)
        tot_r = tot_k = 0.0
        for i in range(0, len(data), params.batch_size):
            x = data[perm[i:i + params.batch_size]]
            rec, kl = model(x, word_dropout=params.word_dropout)
            loss = rec + beta * kl
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), params.clip)
            opt.step()
            tot_r += rec.item() * len(x)
            tot_k += kl.item() * len(x)
        row = {"epoch": ep + 1, "beta": beta, "batch_rec": tot_r / len(data), "batch_kl": tot_k / len(data)}
        row.update({f"train_{k}": v for k, v in evaluate(model, data, params.beta_max, active_unit_threshold=params.active_unit_threshold).items()})
        if val is not None:
            row.update({f"val_{k}": v for k, v in evaluate(model, val, params.beta_max, active_unit_threshold=params.active_unit_threshold).items()})
        history.append(row)
        if on_epoch is not None:
            on_epoch(ep + 1, model, row)
        if (ep + 1) % 10 == 0 or ep == 0 or ep + 1 == epochs:
            log(f"epoch {ep + 1}/{epochs}: beta {beta:.2f}  train rec {row['train_rec']:.2f} kl {row['train_kl']:.2f} acc {row['train_token_acc']:.3f} "
                f"active {row['train_active_units']}" + (f"  | val loss {row['val_loss']:.2f} acc {row['val_token_acc']:.3f}" if val is not None else ""))
    return model.eval(), history


def check_training_sequences(seqs, p: VAEParams) -> dict:
    """Counts only (nothing is dropped): sequences with a non-canonical residue or a length outside min_len..max_len."""
    seqs = list(seqs)
    lens = [len(x) for x in seqs]
    return {"n": len(seqs), "min": min(lens) if lens else None, "max": max(lens) if lens else None, "median": float(np.median(lens)) if lens else None,
            "n_noncanonical": sum(1 for x in seqs if not x or not set(x) <= set(AA)), "n_outside_length": sum(1 for n in lens if not p.min_len <= n <= p.max_len)}


def split_holdout(seqs, params: VAEParams) -> tuple[list[str], list[str]]:
    """(fit, held-out) with `holdout` of the sequences held out, chosen with a seeded permutation. The held-out part is used ONLY to choose the epoch count."""
    seqs = list(seqs)
    order = np.random.RandomState(params.seed).permutation(len(seqs))
    n_val = int(round(params.holdout * len(seqs)))
    val_idx = set(order[:n_val].tolist())
    return [s for i, s in enumerate(seqs) if i not in val_idx], [s for i, s in enumerate(seqs) if i in val_idx]


def choose_epochs(history: list[dict], anneal_epochs: int) -> int:
    """The epoch with the lowest held-out loss among the epochs after the annealing has finished (so beta = beta_max); ties go to the earlier epoch."""
    eligible = [h for h in history if h["epoch"] >= anneal_epochs and "val_loss" in h]
    if not eligible:
        raise ValueError(f"no epoch >= anneal_epochs ({anneal_epochs}) with a held-out loss: raise max_epochs above anneal_epochs")
    return int(min(eligible, key=lambda h: (h["val_loss"], h["epoch"]))["epoch"])


def select_and_train(seqs, params: VAEParams = VAEParams(), device: str | None = None, log=print) -> tuple[SeqVAE, dict]:
    """1. hold out 10% of `seqs`, train max_epochs epochs on the other 90%, record the held-out loss per epoch; 2. pick the epoch count (choose_epochs);
    3. train again from scratch on ALL of `seqs` for that many epochs. Returns (final model, info dict with both histories, sizes and seconds)."""
    seqs = list(seqs)
    fit_seqs, val_seqs = split_holdout(seqs, params)
    log(f"epoch search: {len(fit_seqs)} sequences to fit, {len(val_seqs)} held out (used only to choose the epoch count), up to {params.max_epochs} epochs")
    t0 = time.time()
    _, hist_sel = fit(fit_seqs, params.max_epochs, params, val_seqs=val_seqs, device=device, log=log)
    t_sel = time.time() - t0
    best = choose_epochs(hist_sel, params.anneal_epochs)
    log(f"epoch count chosen: {best} (held-out loss {next(h for h in hist_sel if h['epoch'] == best)['val_loss']:.3f})")
    t1 = time.time()
    model, hist_fin = fit(seqs, best, params, val_seqs=None, device=device, log=log)
    t_fin = time.time() - t1
    info = {"epochs_chosen": best, "n_all": len(seqs), "n_fit_for_selection": len(fit_seqs), "n_heldout": len(val_seqs), "history_select": hist_sel, "history_final": hist_fin,
            "seconds_select": t_sel, "seconds_final": t_fin, "heldout_sequences": val_seqs, "params": asdict(params)}
    return model, info


def train_vae(seqs, epochs: int = 100, batch_size: int = 64, lr: float = 1e-3, beta_max: float = 1.0, anneal_epochs: int = 20, max_len: int = 50, seed: int = 42,
              device: str | None = None, log=print) -> SeqVAE:
    """Train for exactly `epochs` epochs on all of `seqs` (no held-out part). Kept for callers that want a fixed epoch count."""
    p = VAEParams(batch_size=batch_size, lr=lr, beta_max=beta_max, anneal_epochs=anneal_epochs, max_len=max_len, seed=seed)
    model, _ = fit(seqs, epochs, p, device=device, log=log)
    return model


def save_vae(model: SeqVAE, path: str, params: VAEParams | None = None, extra: dict | None = None):
    torch.save({"state_dict": model.state_dict(), "arch": model.arch, "params": asdict(params) if params else None, "extra": extra or {}}, path)


def load_vae(path: str, device: str = "cpu") -> tuple[SeqVAE, dict]:
    """(model in eval mode, saved info). Also reads an older file that holds only a state_dict (then the default architecture is assumed)."""
    obj = torch.load(path, map_location=device)
    if isinstance(obj, dict) and "state_dict" in obj:
        m = SeqVAE(**obj["arch"])
        m.load_state_dict(obj["state_dict"])
        return m.to(device).eval(), obj
    m = SeqVAE()
    m.load_state_dict(obj)
    return m.to(device).eval(), {"arch": m.arch, "params": None, "extra": {}}


# ----------------------------------------------------------------------------------------------------------------------------- sampling
class VAEGenerator:
    def __init__(self, model: SeqVAE, temperature: float = 1.0, noise: float = 0.5, min_len: int = 5, max_len: int = 50, near_fraction: float = 0.5):
        self.m, self.temp, self.noise, self.min_len, self.max_len, self.near_fraction = model, temperature, noise, min_len, max_len, near_fraction
        self.dev = next(model.parameters()).device
        self.last_stats: dict = {}

    @classmethod
    def from_params(cls, model: SeqVAE, p: VAEParams) -> "VAEGenerator":
        return cls(model, temperature=p.temperature, noise=p.noise, min_len=p.min_len, max_len=p.max_len, near_fraction=p.near_fraction)

    def is_valid(self, s: str) -> bool:
        return self.min_len <= len(s) <= self.max_len and set(s) <= set(AA)

    def _encodable(self, s: str) -> bool:
        return 0 < len(s) <= self.m.max_len and set(s) <= set(AA)

    @torch.no_grad()
    def sample_prior_raw(self, n: int) -> list[str]:
        """n decodes of z ~ N(0, I), unfiltered (may be too short, too long or empty)."""
        z = torch.randn(n, self.m.latent, device=self.dev)
        return self.m.sample_from_z(z, self.temp)

    def sample_prior(self, n: int) -> list[str]:
        return [s for s in self.sample_prior_raw(n) if self.is_valid(s)]

    @torch.no_grad()
    def latent_near(self, winners: list[str], n: int) -> torch.Tensor:
        """z = mu(winner) + sigma * N(0, I) for n winners picked at random (with replacement)."""
        x = encode(winners, self.m.max_len).to(self.dev)
        mu, _ = self.m.encode(x)
        z = mu[torch.randint(len(mu), (n,), device=self.dev)]
        return z + self.noise * torch.randn_like(z)

    @torch.no_grad()
    def sample_near_raw(self, winners: list[str], n: int) -> list[str]:
        """Encode the winners and decode their latent means plus Gaussian noise (feedback without any training), unfiltered."""
        return self.m.sample_from_z(self.latent_near(winners, n), self.temp)

    def sample_near(self, winners: list[str], n: int) -> list[str]:
        return [s for s in self.sample_near_raw(winners, n) if self.is_valid(s)]

    def generate(self, n_target: int, winners: list[str] | None = None, near_fraction: float | None = None,
                 known: set[str] | None = None, max_rounds: int = 50) -> list[str]:
        """Collect up to n_target unique valid sequences that are not in `known`. With winners (loop 2+) about near_fraction of the draws are perturbed decodes
        around the winners' latent codes, the rest come from the prior. `last_stats` counts every draw and what removed it."""
        frac = self.near_fraction if near_fraction is None else near_fraction
        winners = [w for w in (winners or []) if self._encodable(w)]
        known = set(known or ())
        out, seen = [], set(known)
        st = {"n_target": n_target, "n_winners_used": len(winners), "near_fraction": frac if winners else 0.0, "n_raw": 0, "n_raw_prior": 0, "n_raw_near": 0,
              "n_invalid_length": 0, "n_noncanonical": 0, "n_valid": 0, "n_in_known": 0, "n_duplicate": 0, "n_kept": 0, "rounds": 0}
        t0 = time.time()
        for _ in range(max_rounds):
            need = n_target - len(out)
            if need <= 0:
                break
            st["rounds"] += 1
            batch = []
            if winners:
                near = self.sample_near_raw(winners, int(need * frac * 2) + 8)
                batch += [(s, "near") for s in near]
            batch += [(s, "prior") for s in self.sample_prior_raw(need * 2 + 8)]
            for s, src in batch:
                st["n_raw"] += 1
                st["n_raw_near" if src == "near" else "n_raw_prior"] += 1
                if not (self.min_len <= len(s) <= self.max_len):
                    st["n_invalid_length"] += 1
                    continue
                if not set(s) <= set(AA):
                    st["n_noncanonical"] += 1
                    continue
                st["n_valid"] += 1
                if s in known:
                    st["n_in_known"] += 1
                    continue
                if s in seen:
                    st["n_duplicate"] += 1
                    continue
                seen.add(s)
                out.append(s)
        out = out[:n_target]
        st.update(n_kept=len(out), target_reached=len(out) >= n_target, seconds=time.time() - t0)
        self.last_stats = st
        return out
