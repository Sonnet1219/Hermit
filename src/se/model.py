"""Model loading and the few places where the code touches the model's structure (SwiGLU MLPs of Llama / Qwen)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from se.config import DEVICE


@dataclass
class Arch:
    blocks: str          # attribute path to the list of blocks
    mlp: str             # name of the MLP submodule inside a block
    down: str            # name of the down projection inside the MLP
    n_layers: int
    d_model: int


def load(name: str, dtype=torch.bfloat16, device=None):
    """(model, tokenizer, Arch); the model is frozen and in eval mode, padding on the right"""
    device = device or DEVICE
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = model.config
    return model, tok, Arch("model.layers", "mlp", "down_proj", cfg.num_hidden_layers, cfg.hidden_size)


def get_blocks(model, arch: Arch):
    obj = model
    for part in arch.blocks.split("."):
        obj = getattr(obj, part)
    return obj


def mlp_module(model, arch, layer):
    return getattr(get_blocks(model, arch)[layer], arch.mlp)


def down_module(model, arch, layer):
    return getattr(mlp_module(model, arch, layer), arch.down)


def bos_prefix(tok) -> str:
    """the BOS string to prepend when encoding with add_special_tokens=False, if the tokenizer adds one by default
    (Llama: '<|begin_of_text|>'; Qwen: '' -- without it Llama turns the first token into an attention sink)."""
    d = tok("a")["input_ids"]
    return tok.bos_token if tok.bos_token is not None and d and d[0] == tok.bos_token_id else ""


def subject_last_index(tok, template: str, subject: str) -> int:
    """Index of the subject's last token in template.format(subject) (ROME convention)."""
    pre = template[: template.index("{}")] + subject
    return len(tok(pre, add_special_tokens=False)["input_ids"]) - 1


class FP32Linear(torch.nn.Module):
    """Keeps one projection in fp32 inside a bf16 model so that small weight edits are not rounded away."""

    def __init__(self, lin):
        super().__init__()
        self.weight = torch.nn.Parameter(lin.weight.data.float().clone(), requires_grad=False)
        self.bias = None if lin.bias is None else torch.nn.Parameter(lin.bias.data.float().clone(), requires_grad=False)

    def forward(self, x):
        return torch.nn.functional.linear(x.float(), self.weight, self.bias).to(x.dtype)


def ensure_fp32_down(model, arch, layer):
    mlp = mlp_module(model, arch, layer)
    lin = getattr(mlp, arch.down)
    if lin.weight.dtype != torch.float32:
        setattr(mlp, arch.down, FP32Linear(lin))


def apply_weight_file(model, arch, blob):
    """Put a saved weight change (src/bench.py save_weights) into the model; returns a function that takes it out again.

    A linear editor's file holds dW of every edited layer. A HERMIT file holds the gate / up rows it rewrote and the
    full down matrix of its layer (the "step" entry); it changes that layer only. To reproduce a HERMIT edit run
    exactly, load its file with SE_EDITOR=step and the run's ST_* settings: the HERMIT editor keeps the other layers in
    bf16, a linear editor turns the down matrices of all its layers into fp32 (same weights, different rounding of the
    forward pass)."""
    dev, undo = model.device, []
    st = blob.get("step")
    if st:
        L, idx = int(st["layer"]), st["idx"].to(dev)
        mlp = mlp_module(model, arch, L)
        for name in ("gate_proj", "up_proj"):
            if getattr(mlp, name).weight.dtype != torch.float32:
                setattr(mlp, name, FP32Linear(getattr(mlp, name)))
        ensure_fp32_down(model, arch, L)
        Wg, Wu, Wd = mlp.gate_proj.weight, mlp.up_proj.weight, down_module(model, arch, L).weight
        undo += [(Wg, idx, Wg.data[idx].clone()), (Wu, idx, Wu.data[idx].clone()), (Wd, None, Wd.data.clone())]
        Wg.data[idx] = st["Wg"].to(dev)
        Wu.data[idx] = st["Wu"].to(dev)
        Wd.data.copy_(st["Wd"].to(dev))
    else:
        for layer, d in blob["dW"].items():
            ensure_fp32_down(model, arch, int(layer))
            W = down_module(model, arch, int(layer)).weight
            undo.append((W, None, W.data.clone()))
            W.data += d.to(dev).to(W.dtype)

    def restore():
        for W, idx, old in undo:
            if idx is None:
                W.data.copy_(old)
            else:
                W.data[idx] = old

    return restore


def save_weight_file(path, model, arch, layers, W0, step_state=None):
    """Save what an editor changed. W0: {layer: down weight before editing (CPU)}. A linear editor's change is kept in
    fp32, so that the file reproduces the edited model. HERMIT's change is its `step_state` (StepEdit.state()); its dW
    entries are kept in half precision for inspection only."""
    cast = (lambda t: t.half()) if step_state else (lambda t: t.float())
    blob = {"layers": list(layers),
            "dW": {l: cast(down_module(model, arch, l).weight.data - W0[l].to(model.device)).cpu() for l in layers}}
    if step_state:
        blob["step"] = step_state
    torch.save(blob, path)
