"""SUIT's entity-agnostic key subspace (Park et al., ICLR 2026; the procedure of the authors' repository, no code
imported): the keys of 10,000 (prompt, subject) pairs at each edited layer, projected by AlphaEdit's null-space
projector P, then an SVD. At edit time the leading left singular vectors that hold a share tau of the squared singular
values are removed from every key (src/se/baselines.py).

The pairs are CounterFact records 10000-19999, which no run edits or evaluates (the authors use ParaRel). P is the
projector of the setting SUIT runs with: absolute threshold (se.baselines.scale_ref).

Writes data/<model>/suit_U.pt = {"U": {layer: singular vectors up to 90% of the energy}, "S": {layer: all singular
values}, "null_th": per-layer thresholds of P, "n": number of pairs}.

  SE_MODEL=... SE_BASELINE=suit python src/suit_prep.py"""
import json

import torch

from se.alphaedit import AlphaEdit
from se.baselines import BASELINE, scale_ref
from se.config import CONTEXTS, COV_TPL, DTYPE, LAYERS, MODEL, SCALE_REF, benchmark, model_file, new_file
from se.model import load

assert BASELINE == "suit", "run with SE_BASELINE=suit: the projector must be the one SUIT edits with"
out_path = new_file(model_file("suit_U.pt"))
model, tok, arch = load(MODEL, dtype=DTYPE)
ae = AlphaEdit(model, tok, arch, LAYERS, [COV_TPL.format(l) for l in LAYERS], json.load(open(CONTEXTS)),
               scale_ref=scale_ref(SCALE_REF))
recs = json.load(open(benchmark("multi_counterfact.json")))[10000:20000]
reqs = [{"prompt": r["requested_rewrite"]["prompt"], "subject": r["requested_rewrite"]["subject"]} for r in recs]
out = {"U": {}, "S": {}, "n": len(reqs), "null_th": [float(x) for x in ae.null_ths]}
for i, layer in enumerate(LAYERS):
    K = ae.keys_many(layer, reqs).T                                   # [d_in, n]
    PK = ae.P[i].to(K.device) @ K
    U, S, _ = torch.linalg.svd(PK, full_matrices=False)
    e = torch.cumsum(S.double() ** 2, 0) / (S.double() ** 2).sum()
    m = int((e < 0.9).sum()) + 1
    out["U"][layer], out["S"][layer] = U[:, :m].cpu(), S.cpu()
    print(f"layer {layer}: keys {tuple(K.shape)}, null dims of P {int(round(float(ae.P[i].diagonal().sum())))}, "
          f"columns for 40 / 60 / 90% of the energy: {int((e < 0.4).sum()) + 1} / {int((e < 0.6).sum()) + 1} / {m}",
          flush=True)
    del K, PK, U
    torch.cuda.empty_cache()
torch.save(out, out_path)
print("done", out_path)
