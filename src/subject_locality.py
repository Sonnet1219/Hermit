"""Same subject, other relations: does an edit change the edited subject's OTHER properties?

For SE_N edited CounterFact subjects (every SE_STRIDE-th of the first SE_EDITED records, the records the run edited),
SE_M cloze prompts about other, unrelated relations (one subject-first CounterFact template per relation,
src/se/relbank.py; relations in the edited relation's group are excluded) and the unedited model's greedy continuation
(6 tokens). After a saved weight change (<run>_dW<n>.pt, SE_SAVE_AT) is put in: teacher-forced agreement with the
unedited continuation (all tokens / first token) and KL of the first answer token.
Control: the same prompts with subjects that were never edited.

  SE_EDITED  how many records the run edited (default 2000)      SE_STRIDE  take every SE_STRIDE-th of them (default 1)
  SE_N       number of subjects (default 400)                    SE_M       prompts per subject (default 4)

  usage   python src/subject_locality.py out.json a_dW2000.pt [b_dW2000.pt ...]"""
import collections
import json
import os
import random
import sys

import torch
import torch.nn.functional as F

from se.config import DTYPE, MODEL, benchmark
from se.model import apply_weight_file, bos_prefix, load
from se.relbank import BANK, GROUP

N = int(os.environ.get("SE_N", 400))
M = int(os.environ.get("SE_M", 4))
model, tok, arch = load(MODEL, dtype=DTYPE)
dev = model.device
PRE = bos_prefix(tok)
ids = lambda s: tok(s, add_special_tokens=False)["input_ids"]
cf = json.load(open(benchmark("multi_counterfact.json")))
_E, _S = int(os.environ.get("SE_EDITED", 2000)), int(os.environ.get("SE_STRIDE", 1))
edited = [{"subject": r["requested_rewrite"]["subject"], "relation": r["requested_rewrite"]["relation_id"],
           "prompt": r["requested_rewrite"]["prompt"]} for r in cf[:_E:_S][:N]]
all_edited = {r["requested_rewrite"]["subject"] for r in cf[:_E]}
rng = random.Random(0)
controls = [r["requested_rewrite"]["subject"] for r in cf[15000:]]
controls = [s for s in dict.fromkeys(controls) if s not in all_edited][:N]
items = []                                   # (prompt text, kind)
for e, cs in zip(edited, controls):
    rel = e["relation"]
    cand = [r for r in BANK if r != rel and GROUP.get(r, -1) != GROUP.get(rel, -2)]
    for r in rng.sample(cand, min(M, len(cand))):
        items.append((BANK[r].format(e["subject"]), "edited"))
        items.append((BANK[r].format(cs), "control"))


@torch.no_grad()
def greedy(text):
    x = torch.tensor([ids(PRE + text)], device=dev)
    out = model.generate(x, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
    return out[0, x.shape[1]:].tolist()


@torch.no_grad()
def score(text, g):
    p = ids(PRE + text)
    lg = model(input_ids=torch.tensor([p + g], device=dev)).logits.float()[0]
    lp = F.log_softmax(lg[torch.arange(len(p) - 1, len(p) - 1 + len(g), device=dev)], -1)
    return lp


ref = [greedy(t) for t, _ in items]
base = [score(t, g)[0].cpu() for (t, _), g in zip(items, ref)]
res = {}
for path in sys.argv[2:]:
    restore = apply_weight_file(model, arch, torch.load(path))
    out = collections.defaultdict(list)
    for (t, kind), g, b in zip(items, ref, base):
        lp = score(t, g)
        agree = (lp.argmax(-1).cpu() == torch.tensor(g)).float()
        out[kind + "_agree"].append(float(agree.mean())); out[kind + "_agree1"].append(float(agree[0]))
        out[kind + "_kl"].append(float((b.exp() * (b - lp[0].cpu())).sum()))
    restore()
    res[path] = {k: sum(v) / len(v) for k, v in out.items()}
    res[path]["items"] = {k: v for k, v in out.items()}
    r = res[path]
    print(f"{path}: same subject, other relations: agreement {100 * r['edited_agree']:.1f} (first token "
          f"{100 * r['edited_agree1']:.1f}) KL {r['edited_kl']:.3f} | never-edited subjects: agreement "
          f"{100 * r['control_agree']:.1f} ({100 * r['control_agree1']:.1f}) KL {r['control_kl']:.3f}", flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
print("done")
