"""The published baselines, as settings of the linear editor in src/se/alphaedit.py. They share its keys, context
templates, value optimisation and evaluation, and differ only where their papers differ:

  SE_BASELINE unset   AlphaEdit
  SE_BASELINE=memit   MEMIT: no null-space projection, no protection of earlier edits (SE_MOM2_W, default 15000)
  + SE_RECT_K=0.2     RECT:  MEMIT whose update keeps only the share SE_RECT_K of entries with the largest |dW / W|
  + SE_PRUNE=log      PRUNE: MEMIT whose cumulative update has its large singular values restrained before evaluation
                             (prune_restrain below; Ma et al., ICLR 2025)

Editors published after AlphaEdit, each with the hyper-parameters of its authors' Llama-3 configuration (the algorithms
are described in src/se/alphaedit.py):

  SE_BASELINE=encore    ENCORE: SE_MOM2_W 15000, ridge SE_L2N 20, value step size SE_V_LR 0.5, early stopping SE_MPES 2
  SE_BASELINE=lyaplock  LyapLock: SE_MOM2_W 1000, threshold SE_LY_ALPHA 60 x the preservation loss after the first batch
  SE_BASELINE=nas       Norm-Anchor Scaling: AlphaEdit + the anchor norm of data/<model>/nas_anchor.json (src/nas_prep.py)
  SE_BASELINE=suit      SUIT: AlphaEdit's solve + data/<model>/suit_U.pt (src/suit_prep.py). SE_SUIT_TAU = share of the
                        key energy removed, SE_V_LR, SE_SUIT_BREAK: 0.4 / 0.1 / 0.01 on LLaMA (the authors' Llama-3
                        file), 0.6 / 0.2 / 0 on the Qwen models (their Qwen2.5 file); 60 value steps, no KL term, no
                        decay, no budget (SE_CLAMP does not apply), residuals above 5 x the batch median reduced to it
  SE_BASELINE=neuraldb  NeuralDB (re-implemented from the paper): a key-residual memory read by a cosine gate, threshold
                        SE_NDB_GAMMA 0.65; no weight is changed, (d_in + d_model) numbers are added per fact. One layer:
                        run with SE_AE_LAYERS=<layer> (the paper's layer 7 on Llama-3). Checkpoints (SE_SAVE_AT) do not
                        hold its memory.

These editors are run with their papers' absolute hyper-parameters on every model: the conversion of AlphaEdit's ridge
and null-space threshold to a reference key energy (SE_SCALE_REF, the LLaMA default of se.config) is not applied to them
unless SE_SCALE_REF is set by hand (scale_ref below)."""
import json
import math
import os

import torch

from se.config import MODELS, TAG, model_file
from se.model import down_module

BASELINE = os.environ.get("SE_BASELINE", "")
PRUNE = os.environ.get("SE_PRUNE", "")          # log | log1_2 | log1_5 | log2 (the base of the restraint)
NEW = ("encore", "lyaplock", "nas", "suit", "neuraldb")
assert BASELINE in ("", "memit") + NEW, f"unknown SE_BASELINE={BASELINE}"
_SUIT = {"Llama-3.1-8B-Instruct": (0.4, 0.1, 0.01)}      # share of key energy removed, value step size, loss to stop at
_SUIT_QWEN = (0.6, 0.2, 0.0)


def _env(name, default):
    return float(os.environ.get(name, default))


def nas_file(layer):
    """the anchor norm measured at `layer`: nas_anchor.json for the model's usual last layer, else nas_anchor_l<layer>.json"""
    usual = MODELS.get(TAG, {}).get("layers", [None])[-1]
    return model_file("nas_anchor.json" if layer == usual else f"nas_anchor_l{layer}.json")


def scale_ref(default):
    """the reference key energy handed to AlphaEdit: none for the editors published after it (absolute values)"""
    return None if BASELINE in NEW and not os.environ.get("SE_SCALE_REF") else default


def baseline_kwargs():
    """constructor arguments of AlphaEdit for the chosen baseline"""
    if BASELINE == "memit":
        return {"method": "memit", "null_space": False, "mom2_w": float(os.environ.get("SE_MOM2_W", 15000)),
                "rect_k": float(os.environ["SE_RECT_K"]) if os.environ.get("SE_RECT_K") else None}
    if BASELINE == "encore":
        return {"method": "encore", "null_space": False, "mom2_w": _env("SE_MOM2_W", 15000), "l2n": _env("SE_L2N", 20),
                "v_lr": _env("SE_V_LR", 0.5)}
    if BASELINE == "neuraldb":
        assert not os.environ.get("SE_SAVE_AT"), "a weight file does not hold NeuralDB's memory"
        return {"method": "neuraldb", "null_space": False, "ndb_gamma": _env("SE_NDB_GAMMA", 0.65)}
    if BASELINE == "lyaplock":
        return {"method": "lyaplock", "null_space": False, "mom2_w": _env("SE_MOM2_W", 1000),
                "ly_alpha": _env("SE_LY_ALPHA", 60)}
    return {}


def describe(ed):
    """finishes the editor's setting for the chosen baseline (the parts that are not constructor arguments) and prints it"""
    mpes = os.environ.get("SE_MPES", "2" if BASELINE == "encore" else "")
    if mpes:
        ed.mpes = int(mpes)
        print(f"MPES: the value optimisation stops at step {ed.mpes} at which all target tokens are the arg-max", flush=True)
    if BASELINE == "nas":
        a = json.load(open(nas_file(ed.layers[-1])))
        assert a["layer"] == ed.layers[-1], f"the anchor norm was measured at layer {a['layer']}"
        ed.nas_tau = float(os.environ.get("SE_NAS_TAU", a["tau"]))
        print(f"baseline nas: anchor norm {ed.nas_tau:.4f} ({a['kept']} of {a['n']} pilot edits)", flush=True)
    elif BASELINE == "suit":
        tau, v_lr, brk = _SUIT.get(TAG, _SUIT_QWEN)
        tau, v_lr, brk = _env("SE_SUIT_TAU", tau), _env("SE_V_LR", v_lr), _env("SE_SUIT_BREAK", brk)
        blob, U = torch.load(model_file("suit_U.pt")), []
        assert blob["null_th"] == [float(x) for x in ed.null_ths], "suit_U.pt was built with another null-space threshold"
        for l in ed.layers:
            e = torch.cumsum(blob["S"][l].double() ** 2, 0)
            k = max(int(torch.searchsorted(e, tau * e[-1], right=True)), 1)
            assert k <= blob["U"][l].shape[1], f"layer {l}: {k} columns needed, {blob['U'][l].shape[1]} stored"
            U.append(blob["U"][l][:, :k].float())
        ed.enable_suit(U, v_lr, int(os.environ.get("SE_V_STEPS", 60)), brk)
        print(f"baseline suit: share {tau} of the key energy removed = {[u.shape[1] for u in U]} directions per layer; "
              f"value: {ed.v_steps} steps, step size {v_lr}, stops below loss {brk}", flush=True)
    elif BASELINE:
        print(f"baseline {BASELINE}: method {ed.method} track_hist {ed.track_hist} mom2_w {ed.mom2_w} "
              f"rect_k {ed.rect_k} prune {PRUNE or '-'} l2n {ed.l2ns if BASELINE == 'encore' else '-'} "
              f"v_lr {ed.v_lr} ly_alpha {ed.ly_alpha if BASELINE == 'lyaplock' else '-'} "
              f"ndb_gamma {ed.ndb_gamma if BASELINE == 'neuraldb' else '-'}", flush=True)


def prune_restrain(model, arch, layers, W0):
    """PRUNE: in every edited layer, the singular values s of the cumulative update W - W0 that exceed the largest
    singular value s_max of the original matrix become log_a(s) - log_a(s_max) + s_max. Applied once, to the model
    that is evaluated. W0: {layer: original weight (CPU)}."""
    base = {"log": math.e, "log1_2": 1.2, "log1_5": 1.5, "log2": 2.0}[PRUNE]
    dev, n_res, s0_all = model.device, 0, []
    for l in layers:
        W = down_module(model, arch, l).weight
        w0 = W0[l].to(dev).float()
        s0 = float(torch.linalg.matrix_norm(w0, ord=2))
        U, S, Vh = torch.linalg.svd(W.data.float() - w0, full_matrices=False)
        big = S >= s0
        S2 = torch.where(big, torch.log(S.clamp(min=1e-12)) / math.log(base) - math.log(s0, base) + s0, S)
        n_res += int(big.sum())
        W.data.copy_((w0 + (U * S2) @ Vh).to(W.dtype))
        s0_all.append(s0)
    print(f"PRUNE ({PRUNE}): {n_res} singular values restrained over {len(layers)} layers; largest original "
          f"{max(s0_all):.2f}", flush=True)
