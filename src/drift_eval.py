"""How far does an edited model move on inputs that no edit concerns, and how far where an edit was asked for?

Works on the saved weight change of any editor (<run>_dW<n>.pt, SE_SAVE_AT), so the same inputs measure HERMIT and the
linear editors along a long edit stream. For every checkpoint, against the unedited model:

  passage  PASS_N wikitext-103 TEST passages of 64 tokens. At every token: relative change of the residual stream after
           the last edited layer, |h' - h| / |h|. At every 8th token: KL(unedited || edited) of the next-token
           distribution and whether the top token changed.
  far      FAR_N CounterFact request prompts whose subjects no run edits (records from 20,000 on; subjects that occur
           among the first 10,000 records are left out): relative change at the subject's last token, KL and top-token
           change at the answer position.
  own      OWN_N of the checkpoint's own edited requests (evenly spaced over its first n records): relative change at the
           subject's last token. This is the change the edit asked for; own / far is the editor's selectivity.

The unedited reference is computed with the same precision layout as the edited models (fp32 down projections of the
linear editors' layers, fp32 gate / up of HERMIT's layer), so that rounding does not count as change.

  usage   python src/drift_eval.py OUT.json name=run_dW1000.pt name2=run_dW2000.pt ...     (n is read from _dW<n>.pt)"""
import json
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

from se.config import DTYPE, LAYERS, MODEL, STEP_LAYER, benchmark
from se.model import FP32Linear, apply_weight_file, bos_prefix, ensure_fp32_down, load, mlp_module, subject_last_index

PASS_N, FAR_N, OWN_N = (int(os.environ.get(k, d)) for k, d in (("PASS_N", 256), ("FAR_N", 400), ("OWN_N", 400)))
T0 = time.time()
RUNS = [a.split("=", 1) for a in sys.argv[2:]]
NS = {name: int(re.search(r"_dW(\d+)\.pt$", path).group(1)) for name, path in RUNS}
model, tok, arch = load(MODEL, dtype=DTYPE)
dev = model.device
PRE = bos_prefix(tok)
for l in LAYERS:                                                  # the precision layout of every editor at once
    ensure_fp32_down(model, arch, l)
_mlp = mlp_module(model, arch, STEP_LAYER)
for _n in ("gate_proj", "up_proj"):
    if getattr(_mlp, _n).weight.dtype != torch.float32:
        setattr(_mlp, _n, FP32Linear(getattr(_mlp, _n)))
HS = LAYERS[-1] + 1                                               # hidden state after the last edited layer


def ids(s):
    return tok(s, add_special_tokens=False)["input_ids"]


# ---------------------------------------------------------------- inputs
wtest = [t.strip() for t in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")["text"] if len(t) > 400]
P_IDS = [x for x in (ids(PRE + t)[:64] for t in wtest) if len(x) == 64][:PASS_N]
T_OFF = len(ids(PRE)) if PRE else 0                               # positions of the BOS text are not measured
KL_POS = list(range(7, 64, 8))
data = json.load(open(benchmark("multi_counterfact.json")))
recs = [r["requested_rewrite"] for r in data]
edited_subj = {r["subject"].casefold() for r in recs[:10000]}
far, seen = [], set()
for r in recs[20000:]:
    s = r["subject"].casefold()
    if "{}" in r["prompt"] and s not in edited_subj and s not in seen:
        seen.add(s); far.append(r)
    if len(far) == FAR_N:
        break
own_of = {}
for n in sorted(set(NS.values())):
    ok = [r for r in recs[:n] if "{}" in r["prompt"]]
    own_of[n] = [ok[i] for i in np.linspace(0, len(ok) - 1, min(OWN_N, len(ok))).round().astype(int)]
print(f"{len(P_IDS)} passages, {len(far)} far prompts, own sets for n = {sorted(own_of)}", flush=True)


@torch.no_grad()
def run_passages():
    """(residual [n_tok, d] on the CPU in half precision, next-token log-probs at KL_POS [n_pass * 8, V] on the GPU)"""
    hs, lps = [], []
    for b in range(0, len(P_IDS), 64):
        out = model(input_ids=torch.tensor(P_IDS[b:b + 64], device=dev), output_hidden_states=True)
        hs.append(out.hidden_states[HS][:, T_OFF:].float())
        lps.append(F.log_softmax(out.logits[:, KL_POS].float(), -1).flatten(0, 1))
    return torch.cat(hs).flatten(0, 1), torch.cat(lps)


@torch.no_grad()
def run_prompts(rs):
    """(residual at the subject's last token [n, d], next-token log-probs at the last position [n, V])"""
    hs, lps = [], []
    for b in range(0, len(rs), 50):
        enc = [ids((PRE + r["prompt"]).format(r["subject"])) for r in rs[b:b + 50]]
        sp = [subject_last_index(tok, PRE + r["prompt"], r["subject"]) for r in rs[b:b + 50]]
        T = max(map(len, enc))
        X = torch.full((len(enc), T), tok.pad_token_id, dtype=torch.long, device=dev)
        A = torch.zeros((len(enc), T), dtype=torch.long, device=dev)
        for i, e in enumerate(enc):
            X[i, :len(e)] = torch.tensor(e); A[i, :len(e)] = 1
        out = model(input_ids=X, attention_mask=A, output_hidden_states=True)
        ar = torch.arange(len(enc), device=dev)
        hs.append(out.hidden_states[HS][ar, torch.tensor(sp, device=dev)].float())
        lps.append(F.log_softmax(out.logits[ar, torch.tensor([len(e) - 1 for e in enc], device=dev)].float(), -1))
    return torch.cat(hs), torch.cat(lps)


def rel(h1, h0):
    return ((h1 - h0).norm(dim=-1) / h0.norm(dim=-1)).cpu().numpy()


def kl(lp0, lp1):
    return (lp0.exp() * (lp0 - lp1)).sum(-1).clamp(min=0).cpu().numpy()


def stats(x):
    q = np.quantile(x, [0.1, 0.5, 0.9, 0.99, 0.999])
    return {"mean": float(x.mean()), "q10": float(q[0]), "median": float(q[1]), "q90": float(q[2]), "q99": float(q[3]),
            "q999": float(q[4]), "max": float(x.max()), "over_0.1": float((x > 0.1).mean()), "over_0.5": float((x > 0.5).mean())}


# ---------------------------------------------------------------- reference, then every checkpoint
p_h0, p_lp0 = run_passages()
f_h0, f_lp0 = run_prompts(far)
o_h0 = {n: run_prompts(rs)[0] for n, rs in own_of.items()}
res = {"model": MODEL, "layer": HS - 1, "passages": len(P_IDS), "far": len(far), "ckpts": {}}
for name, path in RUNS:
    n = NS[name]
    restore = apply_weight_file(model, arch, torch.load(path))
    p_h, p_lp = run_passages()
    f_h, f_lp = run_prompts(far)
    o_h, _ = run_prompts(own_of[n])
    restore()
    pr, pk = rel(p_h, p_h0), kl(p_lp0, p_lp)
    fr, fk = rel(f_h, f_h0), kl(f_lp0, f_lp)
    orr = rel(o_h, o_h0[n])
    r = {"path": path, "n": n,
         "passage_rel": stats(pr), "passage_kl": stats(pk), "passage_top_changed": float((p_lp.argmax(-1) != p_lp0.argmax(-1)).float().mean()),
         "far_rel": stats(fr), "far_kl": stats(fk), "far_top_changed": float((f_lp.argmax(-1) != f_lp0.argmax(-1)).float().mean()),
         "own_rel": stats(orr), "selectivity": float(np.median(orr) / max(np.median(fr), 1e-12)),
         "arrays": {"far_rel": [round(float(v), 5) for v in fr], "far_kl": [round(float(v), 6) for v in fk],
                    "own_rel": [round(float(v), 5) for v in orr],
                    "passage_rel_hist": np.histogram(np.log10(np.maximum(pr, 1e-6)), bins=np.linspace(-6, 1, 71))[0].tolist(),
                    "passage_kl": [round(float(v), 6) for v in pk]}}
    res["ckpts"][name] = r
    print(f"{name:28s} n {n:6d}  passage rel median {r['passage_rel']['median']:.4f} q99 {r['passage_rel']['q99']:.4f} "
          f"max {r['passage_rel']['max']:.3f} KL {r['passage_kl']['mean']:.4f} top {r['passage_top_changed']:.3f} | "
          f"far rel {r['far_rel']['median']:.4f} KL {r['far_kl']['mean']:.4f} top {r['far_top_changed']:.3f} | "
          f"own rel {r['own_rel']['median']:.3f} | selectivity {r['selectivity']:.1f}", flush=True)
    json.dump(res, open(sys.argv[1], "w"))
    del p_h, p_lp, f_h, f_lp, o_h
    torch.cuda.empty_cache()
print(f"done in {(time.time() - T0) / 60:.1f} min")
