"""zsRE locality on the UNEDITED model: AlphaEdit's metric (teacher-forced token accuracy of the gold NQ answer after
"nq question: ...?") and first-token accuracy; also stores the unedited model's own greedy answer (8 tokens) for an
agreement-with-the-unedited-model metric (neigh_agree of src/bench.py).

  usage   python src/nq_unedited.py data/<model>/nq_unedited.json                  (the first 2000 records)
          SE_N=10000 python src/nq_unedited.py data/<model>/nq_unedited_n10000.json   (10,000-edit runs, SE_NQREF)"""
import json
import os
import sys

import torch

from se.config import DTYPE, MODEL, benchmark, new_file
from se.model import bos_prefix, load

path = new_file(sys.argv[1])

model, tok, arch = load(MODEL, dtype=DTYPE)
dev = model.device
PRE = bos_prefix(tok)
ids = lambda s: tok(s, add_special_tokens=False)["input_ids"]
raw = json.load(open(benchmark("zsre_mend_eval.json")))[:int(os.environ.get("SE_N", 2000))]   # SE_N: more records (10k runs)
acc, first, greedy = [], [], []
with torch.no_grad():
    for r in raw:
        p, t = ids(PRE + r["loc"] + "?"), ids(" " + r["loc_ans"])
        lg = model(input_ids=torch.tensor([p + t], device=dev)).logits[0].float()
        pred = lg[torch.arange(len(p) - 1, len(p) - 1 + len(t), device=dev)].argmax(-1).tolist()
        acc.append(sum(a == b for a, b in zip(pred, t)) / len(t))
        first.append(pred[0] == t[0])
        out = model.generate(torch.tensor([p], device=dev), max_new_tokens=8, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        greedy.append(out[0, len(p):].tolist())
print(f"unedited zsRE locality (AlphaEdit metric, gold NQ answer): {100 * sum(acc) / len(acc):.2f}; "
      f"first-token accuracy {100 * sum(first) / len(first):.2f}")
print("e.g. greedy answers:", [tok.decode(g[:6]) for g in greedy[:6]])
json.dump({"acc": acc, "first": first, "greedy": greedy}, open(path, "w"))
print("done")
