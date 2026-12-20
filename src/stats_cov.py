"""Second moment E[k k^T] of the MLP down-projection input at one layer (ROME's C), from wikitext-103 text.
Needed for every AlphaEdit layer of a model (src/se/config.py MODELS); HERMIT uses the file of its own layer.

  usage   SE_MODEL=<model> python src/stats_cov.py <layer> <n_tokens> data/<model>/cov_l<layer>.npz"""
import sys

import numpy as np
import torch
from datasets import load_dataset

from se.config import DTYPE, MODEL, new_file
from se.model import down_module, load

layer, n_tokens, out = int(sys.argv[1]), int(sys.argv[2]), new_file(sys.argv[3])
model, tok, arch = load(MODEL, dtype=DTYPE)
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
texts = [t for t in ds["text"] if len(t) > 400]
mod = down_module(model, arch, layer)
acc = {"m": None, "n": 0}


def hook(_m, inp, _out):
    k = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
    acc["m"] = k.T @ k if acc["m"] is None else acc["m"] + k.T @ k
    acc["n"] += k.shape[0]


h = mod.register_forward_hook(hook)
i = 0
with torch.no_grad():
    while acc["n"] < n_tokens and i < len(texts):
        enc = tok(texts[i:i + 8], return_tensors="pt", truncation=True, max_length=256, padding=True,
                  add_special_tokens=True).to(model.device)        # BOS for Llama, nothing added for Qwen
        # only count real tokens: zero-out padded rows via attention mask by running unpadded per row
        for r in range(enc["input_ids"].shape[0]):
            n_real = int(enc["attention_mask"][r].sum())
            model(input_ids=enc["input_ids"][r:r + 1, :n_real])
        i += 8
h.remove()
C = acc["m"].cpu().numpy().astype(np.float32)
np.savez(out, **{"mom2.mom2": C, "mom2.count": np.int64(acc["n"]), "sample_size": np.int64(acc["n"])})
print("saved", out, "tokens", acc["n"], "dim", C.shape)
