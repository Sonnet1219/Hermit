"""Configuration shared by every script: the model, where its data files are, and the project's paths.

All settings come from environment variables; the defaults are the paper's setting, so a command needs to name only what
it changes.

  SE_MODEL   a name from MODELS (default "Qwen3-4B"), or a path to a model directory. A path that leads to the same
             directory as models/<name> is recognised as that model.
  SE_DTYPE   bf16 (default, as in every reported run) | fp32
  SE_DEVICE  cuda (default) | cpu
  SE_CLAMP   edit budget of every editor, as a fraction of the residual norm at the edit site (default 0.75)
  ST_LAYER   HERMIT's layer (default: the last of the model's layers below)

Per-model files live in data/<model name>/, benchmark files in data/benchmarks/ (README.md says how each is made).
"""
import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]

# layers: the MLP layers the AlphaEdit-family editors write to (HERMIT writes to the last of them).
# scale_ref: AlphaEdit's absolute hyper-parameters (null-space threshold, ridge) assume a key scale; with scale_ref they
#            are expressed relative to this reference key energy (SE_SCALE_REF). None = the published absolute values.
MODELS = {
    "Qwen3-4B": {"layers": [6, 7, 8, 9, 10], "scale_ref": None},
    "Llama-3.1-8B-Instruct": {"layers": [4, 5, 6, 7, 8], "scale_ref": 0.023026},
    "Qwen2.5-7B-Instruct": {"layers": [4, 5, 6, 7, 8], "scale_ref": None},
}


def _resolve(spec):
    """(path to load, model name) for SE_MODEL"""
    if spec in MODELS:
        return str(ROOT / "models" / spec), spec
    real = os.path.realpath(spec)
    for name in MODELS:
        if os.path.realpath(ROOT / "models" / name) == real:
            return spec, name
    return spec, spec.strip("/").split("/")[-1]


MODEL, TAG = _resolve(os.environ.get("SE_MODEL", "Qwen3-4B"))
DTYPE = {"fp32": torch.float32, "bf16": torch.bfloat16}[os.environ.get("SE_DTYPE", "bf16")]
DEVICE = os.environ.get("SE_DEVICE", "cuda")
_M = MODELS.get(TAG, {"layers": [6, 7, 8, 9, 10], "scale_ref": None})

# SE_AE_LAYERS / SE_COV_TPL / SE_SCALE_REF override the model's entry (layer sensitivity runs, a new model)
LAYERS = [int(x) for x in os.environ["SE_AE_LAYERS"].split(",")] if os.environ.get("SE_AE_LAYERS") else list(_M["layers"])
SCALE_REF = float(os.environ["SE_SCALE_REF"]) if os.environ.get("SE_SCALE_REF") else _M["scale_ref"]
STEP_LAYER = int(os.environ.get("ST_LAYER", LAYERS[-1]))             # HERMIT's layer: the last of the model's layers
CLAMP = float(os.environ.get("SE_CLAMP", 0.75))                      # edit budget: ||delta|| <= CLAMP * ||h||


def model_file(name, tag=None):
    """data/<model>/<name>: a file derived from one model (statistics, templates, reference answers)"""
    return str(ROOT / "data" / (tag or TAG) / name)


def benchmark(name):
    """data/benchmarks/<name>: CounterFact, zsRE and MQuAKE files"""
    return str(ROOT / "data" / "benchmarks" / name)


def new_file(path):
    """path, after checking that it is not an existing file under data/: files under data/ are inputs of every run
    that read them, so they are never rewritten in place"""
    p = Path(os.path.abspath(path))
    assert not (p.exists() and ROOT / "data" in p.parents), f"{path} exists; move it away first if it is to be rebuilt"
    return path


COV_TPL = os.environ.get("SE_COV_TPL") or model_file("cov_l{}.npz")   # second moment of the MLP keys, one file per layer
CONTEXTS = model_file("contexts.json")                                # AlphaEdit's context templates (src/make_ctx.py)
