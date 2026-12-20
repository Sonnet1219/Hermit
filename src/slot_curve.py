"""The cost of vacating N neurons, predicted before any edit and measured.

HERMIT takes the N lowest neurons of a ranking at one layer and replaces their activation k_j by its mean m_j. The layer's
input does not depend on its own MLP, so the output of the layer changes by exactly
    delta(x) = sum_{j in S} (m_j - k_j(x)) w_j ,          E ||delta||^2 = sum_{i,j in S} Cov(k_i, k_j) (w_i . w_j)
(w_j = column j of the down matrix). The ranking score var * |w|^2 is the diagonal of that double sum.

For the stored var_mix order, its reverse and three random orders, and each N of NS_N, this script writes
  pred   E ||delta||^2 from the second moments of the RANKING corpora (wikitext train + three NQ prompt formats, the
         corpora of src/slot_rank2.py), full double sum and diagonal only                      -> known before editing
  real   the same double sum from the second moments of HELD-OUT inputs (the evaluation prompts below, every
         position >= 1), i.e. the true mean squared change of the layer's output there; with E ||MLP output||^2 and
         E ||residual after the layer||^2 of the same positions for scale
  kl     KL(unedited || vacated) of the next-token distribution: at the answer position of the 300 locality cloze
         prompts and of held-out MQuAKE questions (zero-shot, 4-shot, chat), as in src/slot_rank2.py, and at every
         position of 256 wikitext-103 TEST passages (64 tokens)

  usage   NS_N=250,500,... python src/slot_curve.py out.json        (SE_MODEL, ST_LAYER as for the editor)"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from datasets import load_dataset

from se.config import DTYPE, MODEL, STEP_LAYER, TAG, benchmark, model_file
from se.model import bos_prefix, down_module, load

L = STEP_LAYER
NS = [int(x) for x in os.environ["NS_N"].split(",")]
T0 = time.time()
model, tok, arch = load(MODEL, dtype=DTYPE)
dev = model.device
PRE = bos_prefix(tok)
W = down_module(model, arch, L).weight
M_NEUR = W.shape[1]
assert max(NS) <= M_NEUR
rk = torch.load(model_file(f"neuron_rank_l{L}.pt"))
mean, vm = rk["mean"].to(dev), rk["order"]["var_mix"].to(dev)
ORDER = {"var_mix": vm, "reversed": vm.flip(0)}
for sd in (0, 1, 2):                    # random0 is the order ST_RANK=random takes in the editor (same call, seed 0)
    ORDER[f"random{sd}"] = torch.randperm(M_NEUR, generator=torch.Generator().manual_seed(sd)).to(dev)
GRAM = (W.double().T @ W.double())      # w_i . w_j
seen, mode = {}, {"kill": None}


def hook(m, inp):
    seen["k"] = inp[0]
    if mode["kill"] is None:
        return None
    k = inp[0].clone()
    k[..., mode["kill"]] = mean[mode["kill"]].to(k.dtype)
    return (k,)


down_module(model, arch, L).register_forward_pre_hook(hook)


def chat(q, a=None):
    msgs = [{"role": "user", "content": q}] + ([{"role": "assistant", "content": a}] if a else [])
    kw = {"enable_thinking": False} if "qwen3" in TAG.lower() else {}
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=a is None, **kw)


def ids(s):
    return tok(s, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def energies(texts, resid=False):
    """the double sum of the docstring for every order and N, from the second moments of k on these texts"""
    s1 = torch.zeros(M_NEUR, dtype=torch.float64, device=dev)
    s2 = torch.zeros(M_NEUR, M_NEUR, dtype=torch.float64, device=dev)
    n, hh = 0, 0.0
    for s in range(0, len(texts), 32):
        enc = tok(texts[s:s + 32], return_tensors="pt", truncation=True, max_length=128, padding=True, add_special_tokens=False).to(dev)
        out = model(**enc, output_hidden_states=resid)
        m = enc["attention_mask"].bool()
        m[:, 0] = False
        k = seen["k"][m].double()
        s1 += k.sum(0); s2 += k.T @ k; n += len(k)
        if resid:
            hh += float(out.hidden_states[L + 1][m].float().pow(2).sum())
    mu, md = s1 / n, mean.double()
    row = {"positions": n, "mlp_out": float((s2 / n * GRAM).sum())}
    if resid:
        row["resid"] = hh / n
    A = (s2 / n - torch.outer(md, mu) - torch.outer(mu, md) + torch.outer(md, md)) * GRAM   # E[(k-m)(k-m)^T] o Gram
    del s2
    for name, od in ORDER.items():
        Ap = A[od[:max(NS)]][:, od[:max(NS)]]
        dg = Ap.diagonal().cumsum(0)
        row[name] = {str(N): {"full": float(Ap[:N, :N].sum()), "diag": float(dg[N - 1])} for N in NS}
        del Ap
    return row


@torch.no_grad()
def answers(pairs, bs=8):
    """log-probabilities of the first answer token of every (prompt, answer) pair"""
    dist = []
    for s in range(0, len(pairs), bs):
        rows = [(ids(p), ids((" " if not p.endswith("\n") else "") + t)) for p, t in pairs[s:s + bs]]
        T = max(len(a) + len(b) for a, b in rows)
        x = torch.full((len(rows), T), tok.pad_token_id, dtype=torch.long)
        m = torch.zeros((len(rows), T), dtype=torch.long)
        for j, (a, b) in enumerate(rows):
            x[j, :len(a) + len(b)] = torch.tensor(a + b); m[j, :len(a) + len(b)] = 1
        lg = model(input_ids=x.to(dev), attention_mask=m.to(dev)).logits
        dist.append(torch.stack([F.log_softmax(lg[j, len(a) - 1].float(), -1) for j, (a, b) in enumerate(rows)]))
    return torch.cat(dist)


# ---------------------------------------------------------------- texts
nq = json.load(open(benchmark("zsre_mend_eval.json")))[11000:12200]
wt = [t for t in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")["text"] if len(t) > 400]
CORP = {"wiki": [PRE + t for t in wt[:1200]],
        "qa": [f"{PRE}Question: {r['loc'].replace('nq question: ', '')}?\nAnswer: {r['loc_ans']}" for r in nq[:400]],
        "q_a": [f"{PRE}Q: {r['loc'].replace('nq question: ', '')}?\nA: {r['loc_ans']}" for r in nq[400:800]],
        "chat": [chat(r["loc"].replace("nq question: ", "") + "?", r["loc_ans"]) for r in nq[800:1200]]}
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
wtest = [t.strip() for t in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")["text"] if len(t) > 400][:256]
WIKI = [torch.tensor(ids(PRE + t)[:65]) for t in wtest]
WIKI = torch.stack([w for w in WIKI if len(w) == 65]).to(dev)

out = {"model": TAG, "layer": L, "neurons": M_NEUR, "NS": NS, "pred": {}, "real": {}, "kl": [],
       "score_cum": {name: {str(N): float(rk["score"]["var_mix"].to(dev)[od[:N]].double().sum()) for N in NS} for name, od in ORDER.items()}}
for c, texts in CORP.items():
    out["pred"][c] = energies(texts)
    print(f"ranking corpus {c}: {out['pred'][c]['positions']} positions | {time.time() - T0:.0f} s", flush=True)
for c, pairs in SETS.items():
    out["real"][c] = energies([p for p, _ in pairs], resid=True)
out["real"]["wiki_test"] = energies([PRE + t for t in wtest], resid=True)
for c, r in out["real"].items():
    print(f"held-out {c}: {r['positions']} positions, E|MLP out|^2 {r['mlp_out']:.4g}, E|resid|^2 {r['resid']:.4g}; var_mix "
          + " ".join(f"N{N} {r['var_mix'][str(N)]['full'] / r['mlp_out']:.4f}" for N in NS) + f" of the MLP output energy | {time.time() - T0:.0f} s",
          flush=True)
del GRAM
torch.cuda.empty_cache()

# ---------------------------------------------------------------- downstream KL
base = {k: answers(v) for k, v in SETS.items()}
rows = {}
for name, od in ORDER.items():
    for N in NS:
        mode["kill"] = od[:N]
        row = rows[(name, N)] = {"order": name, "n": N}
        for k, v in SETS.items():
            d = answers(v)
            row[k] = {"kl": float((base[k].exp() * (base[k] - d)).sum(-1).mean()),
                      "top1_same": float((d.argmax(-1) == base[k].argmax(-1)).float().mean())}
        mode["kill"] = None
        print(f"{name:9s} N {N:5d} | " + " | ".join(f"{k} KL {row[k]['kl']:.4f}" for k in SETS) + f" | {time.time() - T0:.0f} s", flush=True)
del base
acc = {key: [0.0, 0.0] for key in rows}                    # generic text: every position of held-out wikitext passages
cnt = 0
with torch.no_grad():
    for s in range(0, len(WIKI), 32):
        b = F.log_softmax(model(input_ids=WIKI[s:s + 32]).logits[:, 1:].float(), -1)
        pb, top = b.exp(), b.argmax(-1)
        cnt += top.numel()
        for (name, N) in rows:
            mode["kill"] = ORDER[name][:N]
            d = F.log_softmax(model(input_ids=WIKI[s:s + 32]).logits[:, 1:].float(), -1)
            acc[(name, N)][0] += float((pb * (b - d)).sum()); acc[(name, N)][1] += float((d.argmax(-1) == top).sum())
        mode["kill"] = None
        print(f"wikitext test passages {s + 32} / {len(WIKI)} | {time.time() - T0:.0f} s", flush=True)
for key, row in rows.items():
    row["wiki_test"] = {"kl": acc[key][0] / cnt, "top1_same": acc[key][1] / cnt}
    print(f"{key[0]:9s} N {key[1]:5d} | wiki_test KL {row['wiki_test']['kl']:.5f} top-1 same {row['wiki_test']['top1_same']:.4f}", flush=True)
out["kl"] = list(rows.values())
json.dump(out, open(sys.argv[1], "x"), indent=1)
print(f"peak GPU {torch.cuda.max_memory_reserved() / 2 ** 20:.0f} MiB")
print("done")
