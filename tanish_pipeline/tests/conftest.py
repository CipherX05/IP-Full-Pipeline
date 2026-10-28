import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import random
import numpy as np
import pandas as pd
import pytest
from ampdesign import AA


def toy_df(n=300, seed=0):
    """Synthetic peptides; pMIC rises with the fraction of K and R (a made-up rule, only to exercise the code)."""
    rng = random.Random(seed)
    rows, seen = [], set()
    while len(rows) < n:
        L = rng.randint(8, 30)
        s = "".join(rng.choice(AA) for _ in range(L))
        if s in seen:
            continue
        seen.add(s)
        y = 4.0 * (s.count("K") + s.count("R")) / L - 1.0 + rng.gauss(0, 0.15)
        rows.append((s, y))
    return pd.DataFrame(rows, columns=["sequence", "pMIC"])


@pytest.fixture
def toy():
    return toy_df()


ESM_VOCAB = ["<cls>", "<pad>", "<eos>", "<unk>", "L", "A", "G", "V", "S", "E", "R", "T", "I", "D", "P", "K", "Q", "N", "F", "Y", "M", "H", "W", "C", "B", "U", "Z", "O", ".", "-", "<null_1>", "<mask>"]


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory):
    """A tiny randomly initialised ESM2 masked LM + tokenizer on disk (no download)."""
    torch = pytest.importorskip("torch"); tr = pytest.importorskip("transformers")
    d = tmp_path_factory.mktemp("tiny_esm")
    (d / "vocab.txt").write_text("\n".join(ESM_VOCAB) + "\n")
    tok = tr.EsmTokenizer(str(d / "vocab.txt")); tok.save_pretrained(str(d))
    cfg = tr.EsmConfig(vocab_size=len(ESM_VOCAB), hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                       pad_token_id=1, mask_token_id=31, max_position_embeddings=128, position_embedding_type="rotary")
    torch.manual_seed(0); tr.EsmForMaskedLM(cfg).save_pretrained(str(d))
    return str(d)
