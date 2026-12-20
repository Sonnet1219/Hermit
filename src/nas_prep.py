"""Norm-Anchor Scaling's anchor norm (arXiv 2602.02543; the procedure of the authors' util/vstar_stats.py, no code
imported): the mean norm of the edited MLP output v* = v0 + delta over pilot edits on the unedited model.

  pilot edits   1,000 CounterFact requests drawn with random.Random(0).sample from the whole file
  each          MEMIT's value optimisation (budget 0.75, 25 steps, step size 0.1) on the plain prompt alone: no context
                templates; the KL row "{} is a" stays. Nothing is written to the model.
  statistic     the mean of |v*| after dropping the largest 5% (upper-trimmed mean)

The anchor is a property of the model and the layer; edit runs with SE_BASELINE=nas read it.
Writes data/<model>/nas_anchor.json (nas_anchor_l<layer>.json when SE_AE_LAYERS names other layers than the model's usual ones).   SE_MODEL=... python src/nas_prep.py [n_pilot]"""
import json
import random
import sys

import numpy as np
import torch

from se.alphaedit import AlphaEdit
from se.baselines import nas_file
from se.config import COV_TPL, DTYPE, LAYERS, MODEL, benchmark, new_file
from se.model import load

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
out_path = new_file(nas_file(LAYERS[-1]))
torch.manual_seed(0)
model, tok, arch = load(MODEL, dtype=DTYPE)
ed = AlphaEdit(model, tok, arch, LAYERS, [COV_TPL.format(l) for l in LAYERS], ["{}"], clamp=0.75, method="memit",
               null_space=False)
pool = [r["requested_rewrite"] for r in json.load(open(benchmark("multi_counterfact.json")))]
pool = [r for r in pool if "{}" in r["prompt"] and r["target_new"]["str"]]
sample = random.Random(0).sample(pool, N) if N < len(pool) else pool
norms, v0s, ds = [], [], []
for j, r in enumerate(sample):
    req = {"prompt": r["prompt"], "subject": r["subject"]}
    z, info = ed.compute_z(req, tok(" " + r["target_new"]["str"].strip(), add_special_tokens=False)["input_ids"])
    v0 = ed.mlp_out(req)
    norms.append(float((v0 + (z - ed.resid(req))).norm()))
    v0s.append(float(v0.norm())); ds.append(info["delta_norm"])
    if (j + 1) % 100 == 0:
        print(f"{j + 1} / {len(sample)}: mean |v*| {np.mean(norms):.4f}  |v0| {np.mean(v0s):.4f}  |delta| {np.mean(ds):.4f}",
              flush=True)
a = np.sort(np.asarray(norms, dtype=np.float64))
drop = int(np.floor(0.05 * a.size))
kept = a[:-drop] if drop else a
res = {"tau": float(kept.mean()), "layer": LAYERS[-1], "n": int(a.size), "kept": int(kept.size), "raw_mean": float(a.mean()),
       "drop_above": float(kept[-1]), "mean_v0": float(np.mean(v0s)), "mean_delta": float(np.mean(ds)),
       "quantiles_5_50_95": [float(np.quantile(a, q)) for q in (0.05, 0.5, 0.95)]}
json.dump(res, open(out_path, "w"), indent=1)
print(json.dumps(res))
print("done", out_path)
