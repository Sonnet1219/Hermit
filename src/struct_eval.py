"""Read-out structure of HERMIT's switches on frozen checkpoints: the same detectors, thresholds and values, a different
read-out of the switch neuron. Nothing is edited and nothing is saved.

  flat    the checkpoint as written: gate alpha (d - theta c), up (1 + beta) c - beta d  -> response ~ r (2 - r), flat top
  ramp    up row = c (a plain gate): response ~ r, grows with the detector reading; same down columns
  step2   the two-neuron saturating step (gates at theta and theta + ST_T2 - ST_T1, up = c), simulated in the forward pass
          with its peak matched to the flat top's; a real one needs two neurons per fact
  linear  the detector read out linearly, no threshold, peak matched (diagnostic only: not a trained linear editor)

In r = (f / b - theta) / (1 - theta) (f = d.x detector, b = c.x pseudo-bias) all four give the same write at r = b = 1.
theta_j is read back from each switch's rows (gate_j = L_j (2c - up_j), L_j = alpha (1 - theta_j)); c is the up row of the
mean neuron (the first neuron of the ranking).

CounterFact scoring as in src/bench.py (teacher-forced: rewrite = P(new) > P(true) on the request, rewrite_str = every
token of the new object is the arg-max, paraphrase / neighborhood likewise on their prompts), batched over shared
prefixes. Compare modes only inside this scorer; "flat" is checked against the checkpoint's own src/bench.py result
when one is given.

  usage   python src/struct_eval.py OUT.jsonl flat,ramp,step2,linear SPEC [SPEC ...]
  SPEC = N,checkpoint.pt[,bench_result.jsonl]   N edits were made; the cases scored are those of the bench result,
                                                or all N when none is given"""
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from se.config import DTYPE, MODEL, STEP_LAYER, benchmark, model_file
from se.model import FP32Linear, bos_prefix, load, mlp_module

L = STEP_LAYER
ALPHA = float(os.environ.get("ST_ALPHA", 50))
GAP = ALPHA * (float(os.environ.get("ST_T2", 0.6)) - float(os.environ.get("ST_T1", 0.45)))   # second gate of the step
KEYS = ["rewrite", "rewrite_str", "paraphrase", "neighborhood"]
T0 = time.time()


def prompts(tok, records):
    """every (prefix -> next token) query of the records, grouped by identical prefix"""
    pre = bos_prefix(tok)
    ids = lambda text: tuple(tok(text, add_special_tokens=False)["input_ids"])
    work = defaultdict(list)
    for i, r in enumerate(records):
        rw = r["requested_rewrite"]
        seq = [rw["prompt"].format(rw["subject"])] + r["paraphrase_prompts"] + r["neighborhood_prompts"]
        assert len(seq) == 13
        for t, k in enumerate(["target_new", "target_true"]):
            tokens = ids(" " + rw[k]["str"])
            for j, p in enumerate(seq):
                x = ids(pre + p)
                for a, z in enumerate(tokens):
                    work[x + tokens[:a]].append((i, j, t, z, len(tokens)))
    return sorted(work.items(), key=lambda q: len(q[0]))


@torch.inference_mode()
def score(model, work, n):
    nll = np.zeros((n, 13, 2), dtype=np.float64)                # mean token NLL of the new / the true object
    miss = np.zeros(n, dtype=np.int32)                          # tokens of the new object that are not the arg-max
    i = 0
    while i < len(work):
        bs = min(96, max(4, 2048 // len(work[i][0])))
        batch = work[i:i + bs]
        x = torch.nn.utils.rnn.pad_sequence([torch.tensor(p) for p, _ in batch], batch_first=True).to(model.device)
        last = torch.tensor([len(p) - 1 for p, _ in batch], device=model.device)   # right padding: causal, harmless
        h = model.model(input_ids=x, use_cache=False).last_hidden_state[torch.arange(len(last), device=model.device), last]
        lp = F.log_softmax(model.lm_head(h).float(), dim=1)
        q, ii, jj, tt, zz, den = np.array([(b, *a) for b, (_, aa) in enumerate(batch) for a in aa]).T
        np.add.at(nll, (ii, jj, tt), -lp[q, zz].cpu().numpy() / den)
        np.add.at(miss, ii, (jj == 0) & (tt == 0) & ~(lp.argmax(1).cpu().numpy()[q] == zz))
        i += bs
    gap = nll[:, :, 1] - nll[:, :, 0]                           # > 0: the new object is the more likely one
    assert np.isfinite(gap).all()
    return np.stack([gap[:, 0] > 0, miss == 0, (gap[:, 1:3] > 0).mean(1), (gap[:, 3:] < 0).mean(1)], 1).astype(np.float64)


class Readout:
    def __init__(self, model, arch, order):
        self.mlp = mlp_module(model, arch, L)
        for key in ("gate_proj", "up_proj", arch.down):
            if not isinstance(getattr(self.mlp, key), FP32Linear):
                setattr(self.mlp, key, FP32Linear(getattr(self.mlp, key)))
        self.lin = [getattr(self.mlp, key) for key in ("gate_proj", "up_proj", arch.down)]
        self.orig = [w.weight.clone() for w in self.lin]
        self.fwd, self.order, self.dev = self.mlp.forward, order.to(model.device), model.device

    @torch.no_grad()
    def set(self, ckpt, mode):
        g, u, d = self.lin
        self.mlp.forward = self.fwd
        for lin, w in zip(self.lin, self.orig):
            lin.weight.copy_(w)
        st = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=True)["step"]
        assert int(st["layer"]) == L, (st["layer"], L)
        idx = st["idx"].to(self.dev)
        g.weight[idx] = st["Wg"].to(self.dev)
        u.weight[idx] = st["Wu"].to(self.dev)
        d.weight.copy_(st["Wd"].to(self.dev))
        assert torch.equal(self.order[:len(idx)].sort()[0], idx), "the checkpoint did not take the first neurons of this ranking"
        s = self.order[1:len(idx)]                              # the switches; order[0] is the mean neuron (gate 8c, up c)
        c = u.weight[self.order[0]].clone()
        assert float((g.weight[self.order[0]] - 8 * c).abs().max()) < 1e-4
        G, U = g.weight[s], u.weight[s]
        Lj = G.norm(dim=1) / (2 * c - U).norm(dim=1)            # alpha (1 - theta_j)
        res = float((G / Lj[:, None] + U - 2 * c).abs().max())
        assert res < 1e-3, res
        if mode == "ramp":
            u.weight[s] = c
        elif mode in ("step2", "linear"):
            gain = F.silu(Lj) / (F.silu(Lj) - F.silu(Lj - GAP))
            act = self.mlp.act_fn

            def fwd(x):
                y = act(g(x)) * u(x)
                xf = x.float()
                v, b = F.linear(xf, G), xf @ c[:, None]         # gate pre-activation L_j b r, pseudo-bias
                if mode == "linear":
                    val = F.silu(Lj) * (v / ALPHA + b * (1 - Lj / ALPHA))        # silu(L_j) * d.x
                else:
                    val = (F.silu(v) - F.silu(v - GAP * b)) * b * gain
                y[..., s] = val.to(y.dtype)
                return d(y)
            self.mlp.forward = fwd
        else:
            assert mode == "flat", mode
        th = 1 - Lj / ALPHA
        return {"switches": len(s), "theta_mean": float(th.mean()), "theta_max": float(th.max()),
                "theta_raised": int((th > float(os.environ.get("ST_T1", 0.45)) + 1e-3).sum()), "row_residual": res}


def boot(a, b, n=5000, seed=0):
    """paired bootstrap over cases: mean(a - b) in points with a 95% interval"""
    dlt = (a - b) * 100
    rs = np.random.default_rng(seed)
    m = dlt[rs.integers(0, len(dlt), size=(n, len(dlt)))].mean(1)
    return f"{dlt.mean():+.3f} [{np.percentile(m, 2.5):+.3f}, {np.percentile(m, 97.5):+.3f}]"


def main():
    out, modes, specs = sys.argv[1], sys.argv[2].split(","), sys.argv[3:]
    model, tok, arch = load(MODEL, dtype=DTYPE)
    ro = Readout(model, arch, torch.load(model_file(f"neuron_rank_l{L}.pt"))["order"]["var_mix"])
    data = json.load(open(benchmark("multi_counterfact.json")))
    with open(out, "x") as f:
        for spec in specs:
            n, ckpt, *ref = spec.split(",")
            n = int(n)
            records = data[:n]
            ref = {r["case_id"]: r for r in map(json.loads, open(ref[0]))} if ref else None
            if ref:
                records = [r for r in records if r["case_id"] in ref]
                assert len(records) == len(ref), (len(records), len(ref))
            work = prompts(tok, records)
            print(f"N {n}: {len(records)} cases, {len(work)} distinct prefixes, checkpoint {ckpt}", flush=True)
            res = {}
            for mode in modes:
                info = ro.set(ckpt, mode)
                res[mode] = pred = score(model, work, len(records))
                for r, y in zip(records, pred):
                    print(json.dumps(dict(n=n, case_id=r["case_id"], mode=mode, **dict(zip(KEYS, y.tolist())))), file=f)
                f.flush()
                line = f"  N {n} {mode:7s} " + " ".join(f"{k} {100 * v:.3f}" for k, v in zip(KEYS, pred.mean(0)))
                if mode == modes[0]:
                    line += f" | switches {info['switches']}, theta mean {info['theta_mean']:.3f} max {info['theta_max']:.2f}, raised {info['theta_raised']}"
                if mode == "flat" and ref:
                    orig = np.array([[ref[r["case_id"]][k] for k in KEYS] for r in records])
                    line += " | vs src/bench.py " + " ".join(f"{100 * v:+.3f}" for v in (pred - orig).mean(0)) \
                            + f", cases that differ {(pred != orig).any(1).sum()}"
                print(line + f" | {time.time() - T0:.0f} s, peak GPU {torch.cuda.max_memory_reserved() / 2 ** 20:.0f} MiB", flush=True)
            if "flat" in res:
                for other in modes:
                    if other != "flat":
                        print(f"  N {n} flat - {other:7s} " + " ".join(f"{k} {boot(res['flat'][:, i], res[other][:, i])}"
                                                                         for i, k in enumerate(KEYS)), flush=True)
    print("done")


if __name__ == "__main__":
    main()
