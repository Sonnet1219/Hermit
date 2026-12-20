"""General ability after editing (AlphaEdit reports GLUE and MMLU): the unedited model and every given weight-change
file (<run>_dW<n>.pt, saved by src/bench.py with SE_SAVE_AT) on SST-2, MRPC, CoLA, RTE, MNLI and
MMLU. 3-shot prompts from the train split; answer = the label word with the highest next-token log-probability.
Metrics: accuracy (all), F1 (MRPC), Matthews correlation (CoLA). SE_GEN_N: test items per GLUE task (default 300;
MMLU takes twice as many).

  usage   python src/general_eval.py out.json a_dW2000.pt b_dW2000.pt ..."""
import json
import os
import sys

import numpy as np
import torch
from datasets import load_dataset

from se.config import DTYPE, MODEL
from se.model import apply_weight_file, load

N = int(os.environ.get("SE_GEN_N", 300))
model, tok, arch = load(MODEL, dtype=DTYPE)
dev = model.device
rng = np.random.default_rng(0)


def pick(ds, n):
    idx = rng.choice(len(ds), size=min(n, len(ds)), replace=False)
    return [ds[int(i)] for i in idx]


def glue(name, split="validation"):
    return load_dataset("nyu-mll/glue", name, split=split), load_dataset("nyu-mll/glue", name, split="train")


TASKS = {}
ev, tr = glue("sst2")
TASKS["sst2"] = (pick(ev, N), pick(tr, 3), lambda x: f"Review: {x['sentence'].strip()}\nSentiment (positive or negative):",
                 [" negative", " positive"], lambda x: x["label"])
ev, tr = glue("mrpc")
TASKS["mrpc"] = (pick(ev, N), pick(tr, 3), lambda x: f"Sentence 1: {x['sentence1']}\nSentence 2: {x['sentence2']}\n"
                 "Do both sentences mean the same thing? Answer yes or no:", [" no", " yes"], lambda x: x["label"])
ev, tr = glue("cola")
TASKS["cola"] = (pick(ev, N), pick(tr, 3), lambda x: f"Sentence: {x['sentence']}\nIs this sentence grammatically "
                 "acceptable? Answer yes or no:", [" no", " yes"], lambda x: x["label"])
ev, tr = glue("rte")
TASKS["rte"] = (pick(ev, N), pick(tr, 3), lambda x: f"Premise: {x['sentence1']}\nHypothesis: {x['sentence2']}\n"
                "Does the premise entail the hypothesis? Answer yes or no:", [" yes", " no"], lambda x: x["label"])
ev, tr = glue("mnli", "validation_matched")
TASKS["mnli"] = (pick(ev, N), pick(tr, 3), lambda x: f"Premise: {x['premise']}\nHypothesis: {x['hypothesis']}\n"
                 "Is the hypothesis entailed by, neutral to, or contradicted by the premise? Answer:",
                 [" entailed", " neutral", " contradicted"], lambda x: x["label"])
mm = load_dataset("cais/mmlu", "all", split="test")
mm_dev = load_dataset("cais/mmlu", "all", split="dev")
TASKS["mmlu"] = (pick(mm, 2 * N), pick(mm_dev, 3),
                 lambda x: f"{x['question'].strip()}\n" + "".join(f"{l}. {c}\n" for l, c in zip("ABCD", x["choices"])) + "Answer:",
                 [" A", " B", " C", " D"], lambda x: x["answer"])


@torch.no_grad()
def run_task(name):
    ev_, shots, fmt, words, gold = TASKS[name]
    wid = [tok(w, add_special_tokens=False)["input_ids"][0] for w in words]
    head = "".join(fmt(s) + words[gold(s)] + "\n\n" for s in shots)
    pred, ys = [], []
    for x in ev_:
        enc = tok(head + fmt(x), return_tensors="pt", add_special_tokens=False).to(dev)
        lg = model(**enc).logits[0, -1].float()
        pred.append(int(lg[wid].argmax())); ys.append(gold(x))
    pred, ys = np.array(pred), np.array(ys)
    out = {"acc": float((pred == ys).mean()), "items": (pred == ys).astype(int).tolist()}
    if name == "mrpc":
        tp, fp, fn = ((pred == 1) & (ys == 1)).sum(), ((pred == 1) & (ys == 0)).sum(), ((pred == 0) & (ys == 1)).sum()
        out["f1"] = float(2 * tp / max(2 * tp + fp + fn, 1))
    if name == "cola":
        tp, tn = ((pred == 1) & (ys == 1)).sum(), ((pred == 0) & (ys == 0)).sum()
        fp, fn = ((pred == 1) & (ys == 0)).sum(), ((pred == 0) & (ys == 1)).sum()
        den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))) or 1.0
        out["mcc"] = float((tp * tn - fp * fn) / den)
    return out


def evaluate(tag):
    res = {t: run_task(t) for t in TASKS}
    print(tag, " | ".join(f"{t} " + " ".join(f"{k} {v:.3f}" for k, v in r.items() if k != "items")
                          for t, r in res.items()), flush=True)
    return res


results = {"unedited": evaluate("unedited")}
for path in sys.argv[2:]:
    restore = apply_weight_file(model, arch, torch.load(path, map_location="cpu"))
    results[path] = evaluate(os.path.basename(path))
    restore()
json.dump(results, open(sys.argv[1], "w"), indent=1)
print("done")
