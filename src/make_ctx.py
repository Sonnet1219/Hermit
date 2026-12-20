"""AlphaEdit's own context templates for a model: "{}" + 5 continuations (10 tokens, top-5 sampling) of
"The", "Therefore", "Because", "I", "You". Written once to data/<model>/contexts.json (kept if it exists)."""
import json
import os

import torch
import torch.nn.functional as F

from se.config import CONTEXTS, DTYPE, MODEL
from se.model import load

path = CONTEXTS
if not os.path.exists(path):
    torch.manual_seed(0)
    model, tok, arch = load(MODEL, dtype=DTYPE)
    SPECIAL = sorted(set(tok.all_special_ids) | set(tok.added_tokens_decoder.keys()))
    SPECIAL = [i for i in SPECIAL if i < model.config.vocab_size]
    ctx = ["{}"]
    for w in ["The", "Therefore", "Because", "I", "You"]:
        x = torch.tensor([tok(w, add_special_tokens=False)["input_ids"]], device=model.device)
        with torch.no_grad():
            for _ in range(10):
                lg = model(input_ids=x).logits[0, -1].float()
                lg[SPECIAL] = -float("inf")          # never sample control tokens (instruct models drift into chat format)
                p = F.softmax(lg, -1)
                top = torch.topk(p, 5)
                x = torch.cat([x, top.indices[torch.multinomial(top.values / top.values.sum(), 1)][None]], 1)
        ctx.append(tok.decode(x[0]).replace("{", " ").replace("}", " ") + ". {}")
    json.dump(ctx, open(path, "w"), indent=1)
print(path, json.load(open(path)))
