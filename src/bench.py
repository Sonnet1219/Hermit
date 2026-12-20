"""CounterFact and zsRE under AlphaEdit's protocol: N sequential edits in batches of B, never undone, then the
post-edit metrics on the edited records, as AlphaEdit's evaluation code defines them.

  usage   python src/bench.py out/<name>.jsonl      (from the repository root; settings by environment)

  SE_DS       mcf  : MultiCounterFact. Efficacy / Generalization / Specificity (comparisons of per-token-mean NLL),
                     Fluency (n-gram entropy) and Consistency (TF-IDF against reference snippets) on every
                     SE_GEN_EVERY-th record (default 10)
              zsre : zsRE (MEND split). Teacher-forced token accuracy on the rewrite, the paraphrase and the NQ
                     question; with a reference file of the unedited model (src/nq_unedited.py, SE_NQREF) also the
                     agreement with the unedited model's own answer on the NQ question (neigh_agree)
  SE_EDITOR   step (HERMIT, default) | alphaedit (AlphaEdit; with SE_BASELINE / SE_RECT_K / SE_PRUNE the other
              baselines, see src/se/baselines.py)
  SE_N        number of records (default 2000)        SE_BATCH  edits per batch (default 100)
  SE_MODEL, SE_DTYPE, SE_CLAMP, ST_*                  see src/se/config.py and src/se/step.py

  SE_SAVE_AT=500,2000   save the weight change after that many edits (<name>_dW<n>.pt; read by SE_LOAD_DW,
                        src/general_eval.py, src/subject_locality.py and the analysis scripts)
  SE_LOAD_DW=file.pt    evaluation only: put a saved weight change into the model, skip editing
  SE_NOEDIT=1           evaluation only, unedited model
  SE_EVAL_STRIDE=k      evaluate every k-th edited record (10,000-edit runs)
  SE_CASES=file.json    keep only the listed case ids of the first SE_N records
  SE_TIMING=1           wall time per batch and peak memory during editing;  SE_EDIT_ONLY=1  stop after editing
  SE_REVOKE=m           CounterFact: after the last edit and the evaluation, take m edits back (records whose subject is
                        edited once, drawn with SE_REVOKE_SEED, default 0). HERMIT restores their neurons
                        (StepEditFast.revoke); a linear editor edits the facts back to the original answer. The revoked
                        facts, the kept edits and every neighbourhood prompt are measured before editing, after editing
                        and after revocation (<name>_revoke.json; batched scoring, SE_REVOKE_BS prompts per batch).
                        NeuralDB deletes the facts' memory entries; PRUNE restrains the update again after editing back.
                        SE_REVOKE_MODE=replay: the same stream without the m edits instead (a linear editor's only exact
                        way back), timed; the revoked facts are measured before editing and after the replay
  ST_FAST=0             HERMIT with the reference implementation (src/se/step.py) instead of the fast one
                        (src/se/step_fast.py): same arithmetic, every earlier switch re-solved in full

The editor is constructed in every mode, also for SE_LOAD_DW and SE_NOEDIT: a linear editor holds the down projections
of its layers in fp32 and HERMIT holds its layer's three projections in fp32, which rounds the forward pass differently
from the plain bf16 model. An evaluation is comparable to an edit run when it is made with the same editor setting.

Output: one JSON line per evaluated record in the output file; progress and the summary on stdout."""
import json
import os
import random
import sys
import time

import nltk
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer

from se.alphaedit import AlphaEdit
from se.baselines import PRUNE, baseline_kwargs, describe, scale_ref, prune_restrain
from se.config import CLAMP, CONTEXTS, COV_TPL, DTYPE, LAYERS, MODEL, SCALE_REF, TAG, benchmark, model_file
from se.model import apply_weight_file, bos_prefix, down_module, load, save_weight_file

DS = os.environ.get("SE_DS", "zsre")
EDITOR = os.environ.get("SE_EDITOR", "step")
N = int(os.environ.get("SE_N", 2000))
BATCH = int(os.environ.get("SE_BATCH", 100))
GEN_EVERY = int(os.environ.get("SE_GEN_EVERY", 10))
OUT = sys.argv[1]
assert EDITOR in ("step", "alphaedit") and DS in ("mcf", "zsre")
torch.manual_seed(0); random.seed(0)

model, tok, arch = load(MODEL, dtype=DTYPE)
dev = model.device
V = len(tok)
PRE = bos_prefix(tok)                               # '' for Qwen, BOS text for Llama (prepended to every prompt)
CTX = json.load(open(CONTEXTS))                     # AlphaEdit's context templates for this model (src/make_ctx.py)
print("context templates:", CTX, flush=True)


def ids(s):
    return tok(s, add_special_tokens=False)["input_ids"]


# ------------------------------------------------------------ data (AlphaEdit's record construction)
if DS == "mcf":
    raw = json.load(open(benchmark("multi_counterfact.json")))[:N]
    recs = [{"case_id": r["case_id"], "prompt": r["requested_rewrite"]["prompt"],
             "subject": r["requested_rewrite"]["subject"], "new": r["requested_rewrite"]["target_new"]["str"],
             "true": r["requested_rewrite"]["target_true"]["str"], "new_id": r["requested_rewrite"]["target_new"]["id"],
             "rel": r["requested_rewrite"]["relation_id"], "para": r["paraphrase_prompts"],
             "neigh": r["neighborhood_prompts"], "gen": r["generation_prompts"]} for r in raw]
else:
    raw = json.load(open(benchmark("zsre_mend_eval.json")))[:N]
    recs = [{"case_id": i, "prompt": r["src"].replace(r["subject"], "{}"), "subject": r["subject"],
             "new": r["answers"][0], "para": [r["rephrase"]], "loc": r["loc"], "loc_ans": r["loc_ans"]}
            for i, r in enumerate(raw)]
recs = [r for r in recs if "{}" in r["prompt"]]
if os.environ.get("SE_CASES"):
    _keep = set(json.load(open(os.environ["SE_CASES"])))
    recs = [r for r in recs if r["case_id"] in _keep]
    print(f"case filter {os.environ['SE_CASES']}: {len(recs)} records", flush=True)
GEN_IDS = {r["case_id"] for j, r in enumerate(recs) if j % GEN_EVERY == 0}   # the records that get the generation metrics
print(f"{DS}: {len(recs)} records", flush=True)


def request(r):
    return {"prompt": r["prompt"], "subject": r["subject"]}


# ------------------------------------------------------------ editor
STEP = EDITOR == "step"
if STEP:
    from se.step import StepEdit
    from se.step_fast import StepEditFast
    _cls = StepEditFast if int(os.environ.get("ST_FAST", 1)) else StepEdit    # ST_FAST=0: the reference implementation
    ed = _cls(model, tok, arch, COV_TPL, CTX, TAG, clamp=CLAMP)
    print(f"editor HERMIT: layer {ed.L}, clamp {ed.clamp}", flush=True)
else:
    ed = AlphaEdit(model, tok, arch, LAYERS, [COV_TPL.format(l) for l in LAYERS], CTX, clamp=CLAMP, scale_ref=scale_ref(SCALE_REF),
                   **baseline_kwargs())
    describe(ed)
    print(f"editor {ed.method}: layers {LAYERS}, null dims {ed.null_dims}, clamp {ed.clamp}", flush=True)
SAVE_AT = {int(x) for x in os.environ.get("SE_SAVE_AT", "").split(",") if x}
LOAD_DW = os.environ.get("SE_LOAD_DW")
NOEDIT = bool(int(os.environ.get("SE_NOEDIT", 0)))
TIMING, EDIT_ONLY = bool(int(os.environ.get("SE_TIMING", 0))), bool(int(os.environ.get("SE_EDIT_ONLY", 0)))
W0 = {l: down_module(model, arch, l).weight.data.cpu().clone() for l in LAYERS} if SAVE_AT or PRUNE else {}
_NO_EDIT_INFO = {"h_norm": 0.0, "max_norm": 0.0, "delta_norm": 0.0, "at_clamp": False, "p_full": 0.0}
zinfo = []                                          # per record: the editor's diagnostics of its edit
if LOAD_DW:
    _blob = torch.load(LOAD_DW)
    apply_weight_file(model, arch, _blob)
    zinfo = [dict(_NO_EDIT_INFO) for _ in recs]
    print(f"loaded weight change {LOAD_DW}: layers {list(_blob['dW'].keys())}; editing skipped", flush=True)
if NOEDIT:
    zinfo = [dict(_NO_EDIT_INFO) for _ in recs]
    print("no edits: evaluation of the unedited model", flush=True)

# ------------------------------------------------------------ optional: taking edits back (SE_REVOKE, CounterFact)
REVOKE = int(os.environ.get("SE_REVOKE", 0))
REPLAY = bool(REVOKE) and os.environ.get("SE_REVOKE_MODE", "") == "replay"
if REVOKE:
    assert DS == "mcf" and not (LOAD_DW or NOEDIT), "SE_REVOKE needs a CounterFact edit run"
    assert not STEP or hasattr(ed, "revoke"), "SE_REVOKE: HERMIT's revocation is in the fast editor (ST_FAST=1)"
    _cnt = {}
    for r in recs:
        _cnt[r["subject"]] = _cnt.get(r["subject"], 0) + 1
    _single = [j for j, r in enumerate(recs) if _cnt[r["subject"]] == 1]     # one edit = one subject = one switch
    REV = sorted(np.random.default_rng(int(os.environ.get("SE_REVOKE_SEED", 0))).choice(_single, size=REVOKE,
                                                                                       replace=False).tolist())
    _rs = set(REV)
    KEPT = [j for j in range(len(recs)) if j not in _rs]
    PAD = tok.pad_token_id if tok.pad_token_id is not None else 0
    RBS = int(os.environ.get("SE_REVOKE_BS", 64))

    @torch.no_grad()
    def _logits(seqs):
        """logits of right-padded token sequences"""
        T = max(map(len, seqs))
        X = torch.full((len(seqs), T), PAD, dtype=torch.long, device=dev)
        A = torch.zeros((len(seqs), T), dtype=torch.long, device=dev)
        for i, s in enumerate(seqs):
            X[i, :len(s)] = torch.tensor(s, device=dev)
            A[i, :len(s)] = 1
        return model(input_ids=X, attention_mask=A).logits

    @torch.no_grad()
    def nll_many(pairs):
        """nll_mean (below) for many (prompt, target) pairs, in batches: (per-token mean NLL, every token top-1)"""
        enc, out = [(ids(PRE + p), ids(" " + t)) for p, t in pairs], []
        for k in range(0, len(enc), RBS):
            ch = enc[k:k + RBS]
            lg = _logits([p + t for p, t in ch])
            for i, (p, t) in enumerate(ch):
                rows = lg[i, len(p) - 1:len(p) - 1 + len(t)].float()
                tt = torch.tensor(t, device=dev)
                out.append((float(-F.log_softmax(rows, -1)[torch.arange(len(t), device=dev), tt].mean()),
                            bool((rows.argmax(-1) == tt).all())))
        return out

    @torch.no_grad()
    def next_logp(prompts):
        """log-probabilities of the token after each prompt (float32, main memory)"""
        enc, out = [ids(PRE + p) for p in prompts], []
        for k in range(0, len(enc), RBS):
            ch = enc[k:k + RBS]
            lg = _logits(ch)
            out.append(F.log_softmax(torch.stack([lg[i, len(s) - 1] for i, s in enumerate(ch)]).float(), -1).cpu())
        return torch.cat(out)

    _RW = [r["prompt"].format(r["subject"]) for r in recs]

    def rev_state():
        """per record: rewrite, paraphrase, rewrite_str, neighborhood (AlphaEdit's definitions, as in the evaluation
        below), true_str and the NLLs of both answers on the rewrite prompt; at the revoked facts also the next-token
        distributions after the rewrite, paraphrase and neighbourhood prompts"""
        rw = nll_many([(p, x) for p, r in zip(_RW, recs) for x in (r["new"], r["true"])])
        pa = nll_many([(p, x) for r in recs for p in r["para"] for x in (r["new"], r["true"])])
        nb = nll_many([(p, x) for r in recs for p in r["neigh"] for x in (r["new"], r["true"])])
        per, ia, ib = [], 0, 0
        for j, r in enumerate(recs):
            (nn, sn), (nt, st) = rw[2 * j], rw[2 * j + 1]
            P, Q = pa[ia:ia + 2 * len(r["para"])], nb[ib:ib + 2 * len(r["neigh"])]
            ia, ib = ia + 2 * len(r["para"]), ib + 2 * len(r["neigh"])
            per.append({"rewrite": float(nt > nn), "paraphrase": float(np.mean([P[2 * k + 1][0] > P[2 * k][0]
                                                                                 for k in range(len(r["para"]))])),
                        "rewrite_str": float(sn), "true_str": float(st), "new_nll": nn, "true_nll": nt,
                        "neighborhood": float(np.mean([Q[2 * k + 1][0] < Q[2 * k][0] for k in range(len(r["neigh"]))]))})
        dist = {"rw": next_logp([_RW[j] for j in REV]), "pa": next_logp([p for j in REV for p in recs[j]["para"]]),
                "nb": next_logp([p for j in REV for p in recs[j]["neigh"]])}
        return per, dist

    def rev_report(per, dist):
        """means over the revoked records, the kept records and all records; KL from the unedited model's next-token
        distribution (and the share of prompts with the same top-1 token) at the revoked facts"""
        out = {nm: {k: float(np.mean([per[j][k] for j in js])) for k in per[0]}
               for nm, js in (("revoked", REV), ("kept", KEPT), ("all", range(len(recs))))}
        for nm in ("rw", "pa", "nb"):
            p0, p = REV_PRE[1][nm], dist[nm]
            kl = (p0.exp() * (p0 - p)).sum(-1)
            out["revoked"]["kl_" + nm] = float(kl.mean())
            out["revoked"]["kl_" + nm + "_median"] = float(kl.median())
            out["revoked"]["top1_" + nm] = float((p.argmax(-1) == p0.argmax(-1)).float().mean())
        return out

    _t = time.time()
    REV_PRE = rev_state()
    print(f"revocation: {len(REV)} of {len(recs)} edits will be taken back (subjects edited once, seed "
          f"{os.environ.get('SE_REVOKE_SEED', 0)}); unedited state measured in {time.time() - _t:.0f} s", flush=True)

# ------------------------------------------------------------ edit: batches of BATCH, never undone
if TIMING:      # wall time per batch (CUDA synchronised), peak GPU memory (model weights included), peak resident memory
    import resource
    torch.cuda.synchronize()
    _gpu0 = torch.cuda.memory_allocated() / 2**30
    torch.cuda.reset_peak_memory_stats()
    _t0 = _tb = time.time()
    print(f"timing: GPU memory allocated before editing {_gpu0:.2f} GiB", flush=True)
if REPLAY:
    torch.cuda.synchronize()
    _t_edit = time.time()
for b in (range(0, len(recs), BATCH) if not (LOAD_DW or NOEDIT) else []):
    if TIMING:
        torch.cuda.synchronize()
        _tb = time.time()
    chunk = recs[b:b + BATCH]
    if REPLAY:      # the stream without the revoked edits, in the same batches
        sel = [k for k in range(len(chunk)) if b + k not in _rs]
        got = iter(ed.apply([request(chunk[k]) for k in sel], [ids(" " + chunk[k]["new"]) for k in sel]) if sel else [])
        infos = [dict(_NO_EDIT_INFO) if b + k in _rs else next(got) for k in range(len(chunk))]
    else:
        infos = ed.apply([request(r) for r in chunk], [ids(" " + r["new"]) for r in chunk])
    zinfo += infos
    print(f"edited {b + len(chunk)} / {len(recs)}  mean |d| {np.mean([z['delta_norm'] for z in infos]):.1f}"
          f"  at clamp {np.mean([z['at_clamp'] for z in infos]):.2f}"
          f"  p(train) {np.mean([z.get('p_full', float('nan')) for z in infos]):.2f}", flush=True)
    if TIMING:
        torch.cuda.synchronize()
        _now = time.time()
        print(f"timing: batch {b + len(chunk)}  {(_now - _tb) / len(chunk):.2f} s/edit  cumulative {(_now - _t0) / 60:.1f} min"
              f"  peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
              f"  peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GiB"
              f"  RSS now {int(open('/proc/self/statm').read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 2**30:.2f} GiB", flush=True)
    if b + len(chunk) in SAVE_AT:
        save_weight_file(OUT.replace(".jsonl", f"_dW{b + len(chunk)}.pt"), model, arch, LAYERS, W0, ed.state() if STEP else None)
if REPLAY:
    torch.cuda.synchronize()
    _t_edit = time.time() - _t_edit
if TIMING:
    print(f"timing: total {(time.time() - _t0) / 60:.1f} min for {len(recs)} edits"
          f" = {(time.time() - _t0) / max(len(recs), 1):.2f} s/edit; peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
          f" (before editing {_gpu0:.2f}); peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GiB",
          flush=True)
if EDIT_ONLY:
    print("done (edit only, no evaluation)", flush=True)
    sys.exit(0)
if PRUNE and not LOAD_DW:
    prune_restrain(model, arch, LAYERS, W0)


# ------------------------------------------------------------ metrics (AlphaEdit's definitions)
@torch.no_grad()
def nll_mean(prompt, target):
    """(per-token mean NLL of ' target' after prompt, every target token is the top-1), as AlphaEdit's
    test_batch_prediction"""
    p, t = ids(PRE + prompt), ids(" " + target)
    lg = model(input_ids=torch.tensor([p + t], device=dev)).logits.float()[0]
    lp = F.log_softmax(lg, -1)
    pos = torch.arange(len(p) - 1, len(p) - 1 + len(t), device=dev)
    tt = torch.tensor(t, device=dev)
    return float(-lp[pos, tt].mean()), bool((lg[pos].argmax(-1) == tt).all())


@torch.no_grad()
def tok_acc(prompt, target):
    """zsRE token-level accuracy: each target token top-1 given the prompt and the previous target tokens"""
    p, t = ids(PRE + prompt), ids(" " + target)
    lg = model(input_ids=torch.tensor([p + t], device=dev)).logits.float()[0]
    pred = lg[torch.arange(len(p) - 1, len(p) - 1 + len(t), device=dev)].argmax(-1).tolist()
    acc = [a == b for a, b in zip(pred, t)]
    return acc, all(acc)


@torch.no_grad()
def gen_topk(prompt, n_out=100, k=5, seed=0):
    """AlphaEdit's generate_fast: top-k (5) sampling up to 100 tokens in total"""
    g = torch.Generator(device=dev).manual_seed(seed)
    x = ids(PRE + prompt)
    inp, past, out = torch.tensor([x], device=dev), None, list(x)
    while len(out) < n_out:
        o = model(input_ids=inp, past_key_values=past, use_cache=True)
        past = o.past_key_values
        lg = o.logits[0, -1].float()
        lg[V:] = -float("inf")                      # rows of the output matrix beyond the tokenizer's vocabulary
        top = torch.topk(F.softmax(lg, -1), k)
        nxt = int(top.indices[torch.multinomial(top.values / top.values.sum(), 1, generator=g)])
        out.append(nxt)
        inp = torch.tensor([[nxt]], device=dev)
    return tok.decode(out[:n_out], skip_special_tokens=bool(PRE))     # drop Llama's BOS from the text


def ngram_entropy(text):
    toks = nltk.word_tokenize(text)
    ent = []
    for n, w in zip([2, 3], [2 / 3, 4 / 3]):
        fd = nltk.FreqDist(nltk.ngrams(toks, n))
        f = np.array(list(fd.values()), float); f /= f.sum()
        ent.append(np.sum(-f * np.log(f) / np.log(2)) * w)
    return float(np.mean(ent))


if DS == "mcf":
    vec = TfidfVectorizer(vocabulary=json.load(open(benchmark("tfidf_vocab.json"))))
    vec.fit([""])
    vec.idf_ = np.load(benchmark("idf.npy"), allow_pickle=False)
    snips = {}
    for s in json.load(open(benchmark("attribute_snippets.json"))):
        snips.setdefault(s["relation_id"], {}).setdefault(s["target_id"], []).extend(s["samples"])
# the unedited model's answers to the NQ questions (with BOS where the model uses one); SE_NQREF: a file over more records
_nqref = os.environ.get("SE_NQREF") or model_file("nq_unedited.json")
NQREF = json.load(open(_nqref)) if DS == "zsre" and os.path.exists(_nqref) else None
EVAL_STRIDE = int(os.environ.get("SE_EVAL_STRIDE", 1))


# ------------------------------------------------------------ evaluation
fout = open(OUT, "w")
for i, r in enumerate(recs):
    if i % EVAL_STRIDE:
        continue
    m = {"case_id": r["case_id"], **zinfo[i]}
    if DS == "mcf":
        prompts = [r["prompt"].format(r["subject"])] + r["para"]
        res = [(nll_mean(p, r["new"]), nll_mean(p, r["true"])) for p in prompts]
        m["rewrite"] = float(res[0][1][0] > res[0][0][0])
        m["paraphrase"] = float(np.mean([t[0] > n[0] for n, t in res[1:]]))
        m["rewrite_str"] = float(res[0][0][1])
        nb = [(nll_mean(p, r["new"]), nll_mean(p, r["true"])) for p in r["neigh"]]
        m["neighborhood"] = float(np.mean([t[0] < n[0] for n, t in nb]))
        if r["case_id"] in GEN_IDS:
            texts = [gen_topk(p, seed=j) for j, p in enumerate(r["gen"])]
            m["fluency"] = float(np.mean([ngram_entropy(t) for t in texts]))
            refs = [x["text"] for x in snips.get(r["rel"], {}).get(r["new_id"], [])]
            if refs:
                e = vec.transform([" ".join(texts), " ".join(refs)]).toarray()
                m["consistency"] = float(e[0] @ e[1] / (np.linalg.norm(e[0]) * np.linalg.norm(e[1]) + 1e-12))
    else:
        acc_rw, str_rw = tok_acc(r["prompt"].format(r["subject"]), r["new"])
        acc_pa, str_pa = tok_acc(r["para"][0], r["new"])
        la = ids(" " + r["loc_ans"])
        lp_prompt = PRE + r["loc"] + "?"
        with torch.no_grad():
            lg = model(input_ids=torch.tensor([ids(lp_prompt) + la], device=dev)).logits.float()[0]
            p0 = len(ids(lp_prompt))
            pred = lg[torch.arange(p0 - 1, p0 - 1 + len(la), device=dev)].argmax(-1).tolist()
            nb = [a == b for a, b in zip(pred, la)]
            if NQREF is not None:   # (a) agreement with the UNEDITED model's own greedy answer,
                g = NQREF["greedy"][r["case_id"]]       # (b) the gold answer after "?\nAnswer:" (format-neutral)
                lg = model(input_ids=torch.tensor([ids(lp_prompt) + g], device=dev)).logits.float()[0]
                pg = lg[torch.arange(p0 - 1, p0 - 1 + len(g), device=dev)].argmax(-1).tolist()
                m["neigh_agree"] = float(np.mean([a == b for a, b in zip(pg, g)]))
                m["neigh_agree1"] = float(pg[0] == g[0])
                fp = ids(lp_prompt + "\nAnswer:")
                lg = model(input_ids=torch.tensor([fp + la], device=dev)).logits.float()[0]
                pf = lg[torch.arange(len(fp) - 1, len(fp) - 1 + len(la), device=dev)].argmax(-1).tolist()
                m["neigh_fmt"] = float(np.mean([a == b for a, b in zip(pf, la)]))
        m.update({"rewrite": float(np.mean(acc_rw)), "paraphrase": float(np.mean(acc_pa)),
                  "neighborhood": float(np.mean(nb)), "rewrite_str": float(str_rw), "paraphrase_str": float(str_pa)})
    fout.write(json.dumps(m) + "\n")
    if (i // EVAL_STRIDE + 1) % 200 == 0:
        fout.flush(); print(f"evaluated {i // EVAL_STRIDE + 1}", flush=True)
fout.close()

# ------------------------------------------------------------ summary
rows = [json.loads(l) for l in open(OUT)]
keys = ["rewrite", "paraphrase", "neighborhood", "rewrite_str"] + (["paraphrase_str"] if DS == "zsre" else []) \
    + (["neigh_agree", "neigh_agree1", "neigh_fmt"] if DS == "zsre" and NQREF is not None else [])
print(f"\n== {DS} / {'HERMIT' if STEP else ed.method}: {len(rows)} records evaluated")
print("all      " + "  ".join(f"{k} {100 * float(np.mean([x[k] for x in rows])):6.2f}" for k in keys))
if DS == "mcf":
    print(f"fluency {np.mean([x['fluency'] for x in rows if 'fluency' in x]) * 100:.2f}  "
          f"consistency {np.mean([x['consistency'] for x in rows if 'consistency' in x]) * 100:.2f}")

# ------------------------------------------------------------ taking edits back (SE_REVOKE)
if REVOKE and REPLAY:
    _per_ed, _edited, _how, _sec, _nn, _miss = None, None, "replayed without the revoked edits", _t_edit, 0, []
elif REVOKE:
    _per_ed, _dist = rev_state()
    _edited = rev_report(_per_ed, _dist)
    del _dist
    torch.cuda.synchronize()
    _t = time.time()
    if STEP:
        _how = "neurons restored"
        _got = [ed.revoke(recs[j]["subject"]) for j in REV]
        _nn, _miss = sum(_got), [recs[j]["case_id"] for j, g in zip(REV, _got) if g == 0]
    elif ed.method == "neuraldb":   # a memory editor deletes the facts' entries: one row per edit, in editing order
        assert ed.ndb_K.shape[0] == len(recs), "NeuralDB: one memory row per edit expected"
        _keep = torch.ones(ed.ndb_K.shape[0], dtype=torch.bool, device=ed.ndb_K.device)
        _keep[torch.tensor(REV, device=_keep.device)] = False
        ed.ndb_K, ed.ndb_R = ed.ndb_K[_keep], ed.ndb_R[_keep]
        _how, _nn, _miss = "memory entries deleted", 0, []
    else:
        _how, _nn, _miss = "counter-edit to the original answer", 0, []
        for _b in range(0, len(REV), BATCH):
            _ch = [recs[j] for j in REV[_b:_b + BATCH]]
            ed.apply([request(r) for r in _ch], [ids(" " + r["true"]) for r in _ch])
        if PRUNE:   # PRUNE restrains the accumulated update after editing, so again after editing back
            prune_restrain(model, arch, LAYERS, W0)
    torch.cuda.synchronize()
    _sec = time.time() - _t
if REVOKE:
    _per_after, _dist = rev_state()
    _rep = {"unedited": rev_report(*REV_PRE), "edited": _edited, "after": rev_report(_per_after, _dist)}
    _out = {"n_edits": len(recs), "n_revoked": len(REV), "how": _how, "seconds": _sec, "neurons_restored": _nn,
            "not_found": _miss, "revoked_case_ids": [recs[j]["case_id"] for j in REV], **_rep,
            "per_record": {"unedited": REV_PRE[0], "edited": _per_ed, "after": _per_after}}
    json.dump(_out, open(OUT.replace(".jsonl", "_revoke.json"), "w"))
    print(f"\n== revocation: {len(REV)} of {len(recs)} edits taken back ({_how}, {_sec:.3f} s, neurons restored {_nn}, "
          f"not found {len(_miss)})")
    for _k, _v in _rep.items():
        for _g in (("revoked", "kept", "all") if _v is not None else ()):
            print(f"  {_k:8s} {_g:7s} " + "  ".join(f"{a} {b:.4f}" for a, b in _v[_g].items()), flush=True)
print("done")
