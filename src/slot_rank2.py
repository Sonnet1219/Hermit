"""Which neurons may HERMIT take?  Builds the neuron ranking the editor uses (data/<model>/neuron_rank_l<L>.pt, read by
src/se/step.py with ST_RANK=var_mix) from the editor's statistics file (data/<model>/xstats_l<L>.pt, written by the
first HERMIT run of a model, which therefore has to be made with ST_RANK=imp).

Background: a ranking by energy on wikitext alone hands over neurons that carry the zero-shot QA format, which wikitext
does not contain.

Rankings compared (lowest first = taken first), all at one layer, replacement by the neuron's mean output:
  energy_wiki : E[k^2] |w|^2 on wikitext, every position                 (ST_RANK=imp, from the statistics file)
  var_wiki    : E[(k - m)^2] |w|^2 on wikitext, positions >= 1
  var_mix     : max over corpora of E_c[(k - m)^2] |w|^2, positions >= 1; corpora = wikitext + three prompt formats built
                from NQ questions that are in no evaluation set ("Question:/Answer:", "Q:/A:", the chat template)
  var_mix_noqa: the same without the "Question:/Answer:" corpus          (does the criterion transfer to an unseen format?)
m = mean of k over all corpora together (what the removed neuron is replaced by).
Damage = KL(unedited || ablated) at the answer position of: the 300 locality cloze prompts, held-out MQuAKE facts as
zero-shot QA, the same behind 4 demonstrations, and as a chat-template question; plus the NLL change of the true answer.
An existing ranking file is never rewritten; the damage is then that of the orders computed now.

  usage   python src/slot_rank2.py out.json        (SE_MODEL, ST_LAYER as for the editor)"""
import json
import os
import sys

import torch
import torch.nn.functional as F
from datasets import load_dataset

from se.config import DTYPE, MODEL, STEP_LAYER, TAG, benchmark, model_file
from se.model import bos_prefix, down_module, load

L = STEP_LAYER
NS = [int(x) for x in os.environ.get("NS_N", "200,500,1000,2000,3000").split(",")]
model, tok, arch = load(MODEL, dtype=DTYPE)
dev = model.device
PRE = bos_prefix(tok)
W = down_module(model, arch, L).weight
wn2 = W.float().norm(dim=0) ** 2
seen, mode = {}, {"kill": None, "rep": None}


def hook(m, inp):
    seen["k"] = inp[0]
    if mode["kill"] is None:
        return None
    k = inp[0].clone()
    k[..., mode["kill"]] = mode["rep"][mode["kill"]].to(k.dtype)
    return (k,)


down_module(model, arch, L).register_forward_pre_hook(hook)


def chat(q, a=None):
    msgs = [{"role": "user", "content": q}] + ([{"role": "assistant", "content": a}] if a else [])
    kw = {"enable_thinking": False} if "qwen3" in TAG.lower() else {}
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=a is None, **kw)


nq = json.load(open(benchmark("zsre_mend_eval.json")))[11000:12200]
wt = [t for t in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")["text"] if len(t) > 400]
CORP = {"wiki": [PRE + t for t in wt[:1200]],
        "qa": [f"{PRE}Question: {r['loc'].replace('nq question: ', '')}?\nAnswer: {r['loc_ans']}" for r in nq[:400]],
        "q_a": [f"{PRE}Q: {r['loc'].replace('nq question: ', '')}?\nA: {r['loc_ans']}" for r in nq[400:800]],
        "chat": [chat(r["loc"].replace("nq question: ", "") + "?", r["loc_ans"]) for r in nq[800:1200]]}
S1, S2, NC = {}, {}, {}
with torch.no_grad():
    for c, texts in CORP.items():
        s1 = torch.zeros(W.shape[1], dtype=torch.float64, device=dev); s2 = torch.zeros_like(s1); n = 0
        for s in range(0, len(texts), 32):
            enc = tok(texts[s:s + 32], return_tensors="pt", truncation=True, max_length=128, padding=True, add_special_tokens=False).to(dev)
            model(**enc)
            m = enc["attention_mask"].bool()
            m[:, 0] = False
            k = seen["k"][m].double()
            s1 += k.sum(0); s2 += (k * k).sum(0); n += len(k)
        S1[c], S2[c], NC[c] = s1, s2, n
        print(f"corpus {c}: {len(texts)} texts, {n} positions", flush=True)
mean = (sum(S1.values()) / sum(NC.values())).float()                    # replacement value: mean over everything
var = {c: (S2[c] / NC[c] - 2 * mean.double() * S1[c] / NC[c] + mean.double() ** 2).float() for c in CORP}   # E_c[(k - m)^2]
st = torch.load(model_file(f"xstats_l{L}.pt"))
score = {"energy_wiki": st["imp"].to(dev).float(), "var_wiki": var["wiki"] * wn2,
         "var_mix": torch.stack([var[c] for c in CORP]).max(0).values * wn2,
         "var_mix_noqa": torch.stack([var[c] for c in CORP if c != "qa"]).max(0).values * wn2}
order = {k: v.argsort() for k, v in score.items()}
old = set(order["energy_wiki"][:2000].tolist())
print("overlap of the first 2000 with energy_wiki: " + ", ".join(f"{k} {len(old & set(v[:2000].tolist())) / 2000:.2f}" for k, v in order.items()))
if os.path.exists(model_file(f"neuron_rank_l{L}.pt")):           # never rewritten in place: edit runs read this file
    print(f"{model_file(f'neuron_rank_l{L}.pt')} exists and is kept; the damage below is that of the orders computed now")
else:
    torch.save({"order": {k: v.cpu() for k, v in order.items()}, "mean": mean.cpu(), "score": {k: v.cpu() for k, v in score.items()}},
               model_file(f"neuron_rank_l{L}.pt"))

# ---------------------------------------------------------------- damage
data = json.load(open(benchmark("mquake_seq.json")))
subj = {x["subject"] for x in data["stream"][:1000]}
held = [e for e in data["stream"][1000:1500] if e["subject"] not in subj][:300]
DEMOS = [("Who painted the Mona Lisa?", "Leonardo da Vinci"), ("What is the largest planet in the Solar System?", "Jupiter"),
         ("Who developed the theory of general relativity?", "Albert Einstein"), ("What is the tallest mountain on Earth?", "Mount Everest")]
FS = "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in DEMOS)
SETS = {"cloze": [(PRE + l["cloze"], l["answer"]) for l in data["locality"]],
        "qa0": [(f"{PRE}Question: {e['question']}\nAnswer:", e["true"]) for e in held],
        "qa4": [(f"{PRE}{FS}Question: {e['question']}\nAnswer:", e["true"]) for e in held],
        "chat": [(chat(e["question"]), e["true"]) for e in held]}


def ids(s):
    return tok(s, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def run(pairs, bs=8):
    nll, dist = [], []
    for s in range(0, len(pairs), bs):
        rows = [(ids(p), ids((" " if not p.endswith("\n") else "") + t)) for p, t in pairs[s:s + bs]]
        T = max(len(a) + len(b) for a, b in rows)
        x = torch.full((len(rows), T), tok.pad_token_id, dtype=torch.long)
        m = torch.zeros((len(rows), T), dtype=torch.long)
        for j, (a, b) in enumerate(rows):
            x[j, :len(a) + len(b)] = torch.tensor(a + b); m[j, :len(a) + len(b)] = 1
        lg = model(input_ids=x.to(dev), attention_mask=m.to(dev)).logits
        for j, (a, b) in enumerate(rows):
            pos = torch.arange(len(a) - 1, len(a) - 1 + len(b), device=dev)
            lp = F.log_softmax(lg[j, pos].float(), -1)
            nll.append(float(-lp[torch.arange(len(b)), torch.tensor(b, device=dev)].mean())); dist.append(lp[0])
    return torch.tensor(nll), torch.stack(dist)


base = {k: run(v) for k, v in SETS.items()}
out = {"layer": L, "rows": []}
for name, od in order.items():
    for n in NS:
        mode["kill"], mode["rep"] = od[:n], (st["kmean"].to(dev).float() if name == "energy_wiki" else mean)
        row = {"rank": name, "n": n}
        for k, v in SETS.items():
            nll, dist = run(v)
            row[k] = {"kl": float((base[k][1].exp() * (base[k][1] - dist)).sum(-1).mean()), "dnll": float((nll - base[k][0]).mean()),
                      "top1_same": float((dist.argmax(-1) == base[k][1].argmax(-1)).float().mean())}
        mode["kill"] = None
        out["rows"].append(row)
        print(f"{name:13s} N {n:5d} | " + " | ".join(f"{k}: KL {row[k]['kl']:.4f} dNLL {row[k]['dnll']:+.3f}" for k in SETS), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
print("done")
