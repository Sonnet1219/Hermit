"""HERMIT: every edited subject gets its own switch, an existing MLP neuron of one layer rewritten in closed form.

A linear write dW = delta a^T gives every input a share a.k of delta, so unlisted inputs receive cross-talk that no
preservation statistic removes. HERMIT writes with a gate instead. At layer L, with x the MLP input (post-norm residual)
at a token, a SwiGLU neuron computes  down * silu(gate.x) * (up.x).  For a subject:

  detector   f(x) = d.x, with f = 1 on the subject's positives and f = 0 on its negatives, and the least response
             energy on generic text among all such d:  d = C^-1 U^T (U C^-1 U^T + ridge)^-1 t,  C = second moment of x
             on generic text, U = the listed states, t = their targets.
  bias       b(x) = c.x ~ 1 everywhere:  c = C^-1 mean(x), scaled to mean 1 (the residual stream has a constant
             direction; sd of c.x ~ 0.03). It stands in for the bias a SwiGLU neuron does not have.
  one neuron gate row alpha (d - theta c),  up row (1 + beta) c - beta d,  beta = 1 / (1 - theta),
             down column delta / (mean response on the positives).
             Response  silu(alpha (f - theta b)) * ((1 + beta) b - beta f):  0 below f = theta b, a flat maximum at
             f = b (the positives), back to 0 at f = (2 - theta) b.  delta is the value: AlphaEdit's objective for the
             residual change at the subject's last token (joint_z), written only where the detector fires.

The neuron is taken from the least important ones of the layer (ranking of src/slot_rank2.py); one further neuron
emits the mean output of all neurons given up so far (ST_MEAN). Edits at one layer do not change each other's inputs, so
there is no history matrix and no null-space projector; what an edit costs is the function of the neuron it takes.

What the detector is solved against (each group guards against one kind of misfire):
  positives   the request under the context templates; ST_CAR carrier phrases ("Tell me about {}": the subject in the
              middle of a sentence); ST_RAG cut passages ("<generic text cut at a word> {}": no sentence break before
              the subject). A state at the first position of a text is never a positive (ST_DROP0): it barely depends
              on its token, so a switch keyed on it would fire at the start of every text.
  negatives   ST_FIRST generic first-position states;
              template negatives: the request and the carriers with a fake subject (random capitalised words, then
              the true subject's last word if it has several), every position after the first (ST_SUF), and the
              positions after the subject in the edit's own rows (ST_LATER): a switch fires at one token only;
              mined negatives (ST_MINE rounds): the rows of a bank of generic text on which the current d reads above
              ST_TM; they remove the direction of the subject's class (France / Italy, one F.C. / every F.C.);
              history (ST_HIST): positives of earlier edits on which d reads above ST_TM. In return, an earlier
              detector that reads above ST_TM on the new positives is re-solved with them as negatives (_retrofit;
              its gate and up rows are rewritten, its value stays).
  threshold   theta = clip(highest reading on ST_SUF fake-subject prompts the detector has not seen + ST_MARGIN,
              ST_T1, ST_TMAX) (ST_ADAPT), and at least ST_KSIG x the RMS of d's reading on the bank (ST_KSIG).
  one switch per subject (ST_MERGE): the detector reads the subject's last token, before the relation is seen. A
              later fact of an edited subject reuses the neuron; one value is recomputed for all its facts, with budget
              sqrt(n) x the budget of one.

Environment (default = the paper's setting):
  ST_LAYER   layer (default: the model's last AlphaEdit layer, src/se/config.py)
  ST_T1 0.45, ST_ALPHA 50, ST_TMAX 0.8, ST_MARGIN 0.1, ST_KSIG 5 (0 = off), ST_KSIG_MAX 0.9, ST_ADAPT 1
  ST_CAR 12, ST_RAG 12, ST_DROP0 1, ST_FIRST 64, ST_SUF 8, ST_LATER 1, ST_RS 1e-2 (ridge of the template negatives)
  ST_MINE 2, ST_TM 0.2, ST_M 32 (rows per round), ST_RN 1e-2 (their ridge), ST_BANK 4000 (passages), ST_HIST 1
  ST_RANK var_mix | imp (the first importance estimate, kept in the statistics file) | random (ST_RANK_SEED)
  ST_MEAN 1, ST_MERGE 1, ST_MERGE_BUDGET sqrt | 1
Variants:
  ST_METRIC=eucl   the detector is the minimum-norm solution of the same constraints (no C; ablation)
  ST_FAKE_DUP=1    the fake-subject sampler of the earliest runs, which could draw the true subject itself (see __init__)
  ST_PRIMAL=1      a detector system with more rows than dimensions (U: n x D, n > D) is solved in the D x D form, every
                   product in float64: the same d (push-through identity), without the n x n matrix whose size and cubic
                   cost grow with the re-solves of a long stream (used for the 10,000-edit run on Qwen2.5-7B).
                   ST_PRIMAL=2: every system (a check). Default 0: the n x n form, as in every other reported run.
                   _solve_primal says more.
The statistics C, mean(x), the bank's source text and the first-position states are computed once per model and layer
from wikitext-103 and cached in data/<model>/xstats_l<L>.pt."""
import os
import re
import zlib

import numpy as np
import torch
from datasets import load_dataset

from se.alphaedit import AlphaEdit
from se.config import STEP_LAYER, model_file
from se.model import FP32Linear, down_module, mlp_module, subject_last_index


class _Stop(Exception):
    pass


CARRIERS = ["Tell me about {}", "What do you know about {}", "I was reading about {}", "Here is a fact about {}",
            "Many people have heard of {}", "The following text is about {}", "Let us talk about {}", "some information on {}",
            "It is often said of {}", "This reminds me of {}", "In the case of {}", "They asked me about {}"]


def rag_templates(bank_txt, subject, n):
    """n templates "<passage cut at an arbitrary word> {}" for a subject, seeded by the subject (ST_RAG)"""
    rr = np.random.default_rng(zlib.crc32(("rag " + subject).encode()))
    out = []
    for k in rr.integers(0, len(bank_txt), size=n):
        w = bank_txt[int(k)].replace("{", " ").replace("}", " ").replace(" @-@ ", "-").replace(" @,@ ", ",") \
            .replace(" @.@ ", ".").replace(" ,", ",").replace(" .", ".").replace(" 's", "'s").split()
        s0, m = int(rr.integers(0, max(1, len(w) - 16))), int(rr.integers(3, 13))
        out.append(" ".join(w[s0:s0 + m]) + " {}")
    return out


class StepEdit:
    primal, _K = 0, None                                        # ST_PRIMAL; _K = Ci^-1 in float64, made on first use

    def __init__(self, model, tok, arch, cov_tpl, contexts, tag, clamp=0.75):
        self.model, self.tok, self.arch, self.ctx, self.dev = model, tok, arch, contexts, model.device
        L = self.L = STEP_LAYER
        self.t1 = float(os.environ.get("ST_T1", 0.45))
        self.alpha = float(os.environ.get("ST_ALPHA", 50))
        self.clamp = clamp
        self.V = AlphaEdit(model, tok, arch, [L], [cov_tpl.format(L)], contexts, clamp=clamp, null_space=False)
        self.pre = self.V.pre
        mlp = mlp_module(model, arch, L)
        for name in ("gate_proj", "up_proj"):
            lin = getattr(mlp, name)
            if lin.weight.dtype != torch.float32:
                setattr(mlp, name, FP32Linear(lin))
        self.Wg, self.Wu, self.Wd = mlp.gate_proj.weight, mlp.up_proj.weight, down_module(model, arch, L).weight
        self._x, self._stop = None, False
        mlp.register_forward_pre_hook(self._tap)
        # ---- statistics of x and k on generic text (cached)
        path = model_file(f"xstats_l{L}.pt", tag)
        if os.path.exists(path):
            st = torch.load(path)
        else:
            st = self._stats()
            torch.save(st, path)
        C, mu = st["C"].to(self.dev), st["mu"].to(self.dev)
        self.Ci = torch.linalg.inv((C + 1e-2 * C.diagonal().mean() * torch.eye(C.shape[0], device=self.dev)).double()).float()
        c = self.Ci @ mu
        self.c = c / (c @ mu)                                   # mean of c.x = 1
        # ST_METRIC=eucl (ablation): the detector is the minimum-NORM solution of its constraints instead of the one with
        # the least response energy on generic text (the C^-1 metric). The pseudo-bias c and everything else are unchanged.
        self.eucl = os.environ.get("ST_METRIC", "energy") == "eucl"
        if self.eucl:
            print("step write: ABLATION, detector solved in the Euclidean metric (no second moment of generic text)", flush=True)
        self.order = st["imp"].argsort().tolist()               # least important neurons first
        self.kmean = st["kmean"].to(self.dev)
        _rn = os.environ.get("ST_RANK", "var_mix")
        if _rn != "imp":                                        # the ranking of src/slot_rank2.py (default var_mix)
            rk = torch.load(model_file(f"neuron_rank_l{L}.pt", tag))
            if _rn == "random":                                 # control: neurons taken in random order (ST_RANK_SEED)
                _g = torch.Generator().manual_seed(int(os.environ.get("ST_RANK_SEED", 0)))
                self.order = torch.randperm(len(rk["mean"]), generator=_g).tolist()
            else:
                self.order = rk["order"][_rn].tolist()
            self.kmean = rk["mean"].to(self.dev)
            print(f"step write: neuron ranking {_rn}", flush=True)
        self.used = 0
        nf = int(os.environ.get("ST_FIRST", 64))                # generic first-position states (hard negatives)
        self.Xfirst = st["xfirst"][:nf].to(self.dev)
        self.mean_on = bool(int(os.environ.get("ST_MEAN", 1)))   # one neuron emits the mean output of the rewritten ones
        self.mean_neuron, self.mean_out = None, None
        self.drop0 = bool(int(os.environ.get("ST_DROP0", 1)))
        self.mine, self.tm = int(os.environ.get("ST_MINE", 2)), float(os.environ.get("ST_TM", 0.2))
        self.mm, self.rn = int(os.environ.get("ST_M", 32)), float(os.environ.get("ST_RN", 1e-2))
        self.hist = bool(int(os.environ.get("ST_HIST", 1)))
        self.merge = bool(int(os.environ.get("ST_MERGE", 1)))
        self.primal = int(os.environ.get("ST_PRIMAL", 0))
        if self.primal:
            print(f"step write: detector systems with {'more rows than dimensions' if self.primal == 1 else 'any number of rows'}"
                  " solved in the D x D form in float64 (ST_PRIMAL)", flush=True)
        self.H = []                                             # per switch: subject, facts, Xp, extra negatives, neuron, d, delta
        self.bank = None
        if self.mine:
            self._bank(int(os.environ.get("ST_BANK", 4000)))
        self.suf, self.later = int(os.environ.get("ST_SUF", 8)), bool(int(os.environ.get("ST_LATER", 1)))
        self.rs = float(os.environ.get("ST_RS", 1e-2))
        # ST_FAKE_DUP=1: the fake-subject sampler of the earliest runs, which could draw the true subject itself (the word
        # "Pleasant" before the kept last word of "Pleasant Nights"): the same state is then a positive and a negative, or
        # a held-out impostor that puts the threshold at its cap. 7 of the first 10,000 CounterFact requests (none of the
        # first 2,000) and 1 of the first 2,000 zsRE requests. Default 0: such a draw is repeated; every other draw is as
        # before (checked request by request on those 12,000). Of the reported runs it changes only the 10,000-edit
        # CounterFact run on LLaMA-3.1-8B, which was made with the old sampler.
        self.fake_dup = bool(int(os.environ.get("ST_FAKE_DUP", 0)))
        self.car = int(os.environ.get("ST_CAR", 12))
        self.adapt = bool(int(os.environ.get("ST_ADAPT", 1)))
        self.margin, self.tmax = float(os.environ.get("ST_MARGIN", 0.1)), float(os.environ.get("ST_TMAX", 0.8))
        # noise-calibrated threshold: theta >= ST_KSIG x (RMS of the detector's reading on the generic-text bank).
        # A detector that had to separate near-identical subjects is long, reads generic states with a large
        # spread, and the fixed threshold then sits inside that spread. Capped at ST_KSIG_MAX (0.9). 0 = off
        self.ksig, self.kmax = float(os.environ.get("ST_KSIG", 5)), float(os.environ.get("ST_KSIG_MAX", 0.9))
        if self.suf:
            if self.bank is None:
                self._bank(int(os.environ.get("ST_BANK", 4000)))
            self.words = sorted({w for t in self.bank_txt[:1500] for w in re.findall(r"\b[A-Z][a-z]{3,}\b", t)})
        # ST_RAG=n: n more positives per edit, the subject right after a generic passage cut at an arbitrary word (no
        # sentence break before it), e.g. "... populated places in Doboj {subject}". 0 = off.
        self.rag = int(os.environ.get("ST_RAG", 12))
        if self.rag and self.bank is None:
            self._bank(int(os.environ.get("ST_BANK", 4000)))
        print(f"step write: template negatives {self.suf} fake prompts, later positions {self.later}, ridge {self.rs}", flush=True)
        print(f"step write: drop first-position positives {self.drop0}, mining {self.mine} rounds (> {self.tm}, {self.mm} "
              f"per round, ridge {self.rn}) on {0 if self.bank is None else len(self.bank)} bank rows, history {self.hist}", flush=True)
        print(f"step write: layer {L}, threshold {self.t1}, alpha {self.alpha}, pseudo-bias sd {st['c_sd']:.3f}, "
              f"mean-ablation neuron {self.mean_on}, first-position negatives {len(self.Xfirst)}", flush=True)

    # ------------------------------------------------------------------ taps and statistics
    def _tap(self, _m, inp):
        self._x = inp[0]
        if self._stop:
            raise _Stop

    @torch.no_grad()
    def _stats(self, n_seq=2400):
        wt = [t for t in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")["text"] if len(t) > 400]
        d, m = self.arch.d_model, self.Wd.shape[1]
        C = torch.zeros(d, d, dtype=torch.float64, device=self.dev)
        mu = torch.zeros(d, dtype=torch.float64, device=self.dev)
        k1, k2 = torch.zeros(m, dtype=torch.float64, device=self.dev), torch.zeros(m, dtype=torch.float64, device=self.dev)
        store, xf, n = {}, [], 0
        h = down_module(self.model, self.arch, self.L).register_forward_hook(lambda mod, i, o: store.__setitem__("k", i[0]))
        for s in range(0, n_seq, 32):
            enc = self.tok(wt[s:s + 32], return_tensors="pt", truncation=True, max_length=128, padding=True,
                           add_special_tokens=False).to(self.dev)
            self.model(**enc)
            msk = enc["attention_mask"].bool()
            x, k = self._x[msk].double(), store["k"][msk].double()
            C += x.T @ x; mu += x.sum(0); k1 += k.sum(0); k2 += k.pow(2).sum(0)
            xf.append(self._x[:, 0].float().cpu())
            n += int(msk.sum())
        h.remove()
        C, mu = (C / n).float(), (mu / n).float()
        Ci = torch.linalg.inv((C + 1e-2 * C.diagonal().mean() * torch.eye(d, device=self.dev)).double()).float()
        c = Ci @ mu
        c = c / (c @ mu)
        # spread of the pseudo-bias on fresh text
        enc = self.tok(wt[n_seq:n_seq + 64], return_tensors="pt", truncation=True, max_length=128, padding=True,
                       add_special_tokens=False).to(self.dev)
        self.model(**enc)
        cx = self._x[enc["attention_mask"].bool()].float() @ c
        xf = torch.cat(xf)
        xf = xf[torch.randperm(len(xf), generator=torch.Generator().manual_seed(0))]
        imp = (k2 / n).float() * self.Wd.data.float().pow(2).sum(0)
        return {"C": C.cpu(), "mu": mu.cpu(), "imp": imp.cpu(), "kmean": (k1 / n).float().cpu(), "xfirst": xf[:512],
                "c_sd": float(cx.std()), "n": n}

    @torch.no_grad()
    def _bank(self, n_txt):
        """x at every position of generic passages (wikitext-103 train, disjoint from the statistics)"""
        wt = [t.strip() for t in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")["text"] if len(t) > 400]
        self.bank_txt = wt[4000:4000 + n_txt]
        X, own, pos = [], [], []
        for s in range(0, len(self.bank_txt), 64):
            enc = self.tok([self.pre + t for t in self.bank_txt[s:s + 64]], return_tensors="pt", truncation=True, max_length=128,
                           padding=True, add_special_tokens=False).to(self.dev)
            self._stop = True
            try:
                self.model(**enc)
            except _Stop:
                pass
            finally:
                self._stop = False
            m = enc["attention_mask"].bool()
            X.append(self._x[m].half())
            own.append((torch.arange(len(m), device=self.dev)[:, None] + s).expand_as(m)[m])
            pos.append(torch.arange(m.shape[1], device=self.dev)[None].expand_as(m)[m])
        self.bank, self.bank_own, self.bank_pos = torch.cat(X), torch.cat(own), torch.cat(pos)

    def _bank_fire(self, d, subject):
        f = torch.cat([(self.bank[s:s + 65536].float() @ d) for s in range(0, len(self.bank), 65536)])
        # passages that mention the subject are not negatives. Only the full name: banning its last word would ban the
        # whole class ("F.C.", "Basket"), exactly the negatives a detector needs
        banned = [i for i, t in enumerate(self.bank_txt) if subject in t]
        if banned:
            f[torch.isin(self.bank_own, torch.tensor(banned, device=self.dev))] = -9
        return f

    def _solve(self, Xp, negs, rhos):
        U = torch.cat([Xp] + negs)
        tgt = torch.zeros(len(U), device=self.dev, dtype=torch.float64)
        tgt[:len(Xp)] = 1.0
        rho = torch.cat([torch.full((len(Xp),), 1e-4, device=self.dev)] + [torch.full((len(n),), r, device=self.dev)
                                                                              for n, r in zip(negs, rhos)]).double()
        if self.eucl:                                            # ablation: minimum-norm solution of the same constraints
            G = (U @ U.T).double()
            return U.T @ torch.linalg.solve(G + torch.diag(rho) * G.diagonal().mean(), tgt).float()
        if self.primal and len(U) > (U.shape[1] if self.primal == 1 else 0):
            return self._solve_primal(U, tgt, rho)
        G = (U @ self.Ci @ U.T).double()
        w = torch.linalg.solve(G + torch.diag(rho) * G.diagonal().mean(), tgt).float()
        return self.Ci @ (U.T @ w)

    def _solve_primal(self, U, tgt, rho):
        """_solve's d from the D x D system (ST_PRIMAL). With R = diag(rho) * mean diag(U Ci U^T), as in _solve,
             Ci U^T (U Ci U^T + R)^-1 t  =  (Ci^-1 + U^T R^-1 U)^-1 U^T R^-1 t
        (push-through identity). The left side, _solve's form, holds an n x n matrix: at n ~ 15,000 rows one copy takes
        1.65 GiB, and the changing sizes fragmented PyTorch's cache until a 10,000-edit run on Qwen2.5-7B ran out of
        memory; its solve grows as n^3. The right side holds D x D matrices and costs n D^2. Its products are all in
        float64; _solve forms U Ci U^T in float32, which on systems of thousands of rows moves d.x by up to 1e-2, while
        this form agrees with a float64 evaluation of _solve's to ~1e-6."""
        if self._K is None:
            self._K = torch.linalg.inv(self.Ci.double())        # the inverse of the Ci that _solve uses, as it is
        m = ((U @ self.Ci) * U).sum(1).double().mean()          # mean diag(U Ci U^T): _solve's ridge scale
        w = 1.0 / (rho * m)
        A, b = self._K.clone(), torch.zeros(U.shape[1], device=U.device, dtype=torch.float64)
        for s in range(0, len(U), 8192):                        # in blocks of rows: memory stays ~D x 8192
            X, ws = U[s:s + 8192].double(), w[s:s + 8192]
            A += (X * ws[:, None]).T @ X
            b += X.T @ (ws * tgt[s:s + 8192])
        return torch.linalg.solve(A, b).float()

    def _set_gates(self, j, d, th1):
        """gate and up rows of switch neuron j for detector d and threshold th1"""
        self.Wg[j] = self.alpha * (d - th1 * self.c)
        beta = 1.0 / (1.0 - th1)
        self.Wu[j] = (1 + beta) * self.c - beta * d

    def _bump(self, f, b, th1):
        """response of a switch before the down column (f: detector, b: pseudo-bias)"""
        beta = 1.0 / (1.0 - th1)
        return torch.nn.functional.silu(self.alpha * (f - th1 * b)) * ((1 + beta) * b - beta * f)

    def _set_down(self, rec):
        """down column of a subject's switch from its record (d, th1, delta, Xp): the value divided by the mean
        response on the positives"""
        Xp = rec["Xp"]
        scale = float(self._bump(Xp @ rec["d"], Xp @ self.c, rec["th1"]).mean())
        self.Wd[:, rec["neurons"][0]] = rec["delta"] / scale

    def _sig(self, d):
        """RMS of the detector's reading over the bank (positions after the first): its noise level on generic text"""
        if self.bank is None:
            return float("nan")
        ss, n = 0.0, 0
        for s0 in range(0, len(self.bank), 65536):
            f = (self.bank[s0:s0 + 65536].float() @ d)[self.bank_pos[s0:s0 + 65536] > 0]
            ss, n = ss + float(f.square().sum()), n + len(f)
        return (ss / max(n, 1)) ** 0.5

    def _th1(self, d, hold):
        """the edit's threshold: above its held-out impostors by a margin (and, ST_KSIG, above its noise level)"""
        th = self.t1
        if self.adapt and hold is not None and len(hold):
            th = float(((hold @ d).max() + self.margin).clamp(self.t1, self.tmax))
        if self.ksig:
            th = max(th, min(self.kmax, self.ksig * self._sig(d)))
        return th

    @torch.no_grad()
    def xs(self, texts, pos):
        """MLP input of the layer at one position per text"""
        out = []
        for s in range(0, len(texts), 96):
            enc = self.tok(texts[s:s + 96], return_tensors="pt", padding=True, add_special_tokens=False).to(self.dev)
            self._stop = True
            try:
                self.model(**enc)
            except _Stop:
                pass
            finally:
                self._stop = False
            p = torch.tensor(pos[s:s + 96], device=self.dev)
            out.append(self._x[torch.arange(len(p), device=self.dev), p].float())
        return torch.cat(out)

    @torch.no_grad()
    def xs_after(self, texts, after):
        """MLP input of the layer at every position > after[i] of text i"""
        out = []
        for s in range(0, len(texts), 96):
            enc = self.tok(texts[s:s + 96], return_tensors="pt", padding=True, add_special_tokens=False).to(self.dev)
            self._stop = True
            try:
                self.model(**enc)
            except _Stop:
                pass
            finally:
                self._stop = False
            m = enc["attention_mask"].bool()
            m &= torch.arange(m.shape[1], device=self.dev)[None] > torch.tensor(after[s:s + 96], device=self.dev)[:, None]
            out.append(self._x[m].float())
        return torch.cat(out)

    def _fakes(self, rng, subject, n):
        """n fake subjects: one or two random capitalised words, then the true subject's last word if it has several"""
        ws, out = subject.split(), []
        for r in range(n):
            for _ in range(8):
                f = " ".join([self.words[k] for k in rng.integers(0, len(self.words), size=1 + r % 2)] + ws[-1:] * (len(ws) > 1))
                if self.fake_dup or f.casefold() != subject.casefold():
                    break
            out.append(f)
        return out

    def _rows(self, tpls, subject):
        tpls = self.V._with_pre(tpls)
        return [t.format(subject) for t in tpls], [subject_last_index(self.tok, t, subject) for t in tpls]

    # ------------------------------------------------------------------ detector
    @torch.no_grad()
    def detector(self, req, Xp_prev=None):
        """d with d.x = 1 on the positives and ~0 on the negatives, minimal generic firing (C^-1 metric).
        Xp_prev: positives of earlier facts of the same subject (merged switch)."""
        t, p = self._rows([c.format(req["prompt"]) for c in self.ctx], req["subject"])
        Xp = self.xs(t, p)
        hold = None
        if self.drop0 and any(q > 0 for q in p):                 # a first-position state is never a positive
            Xp = Xp[torch.tensor([q > 0 for q in p], device=self.dev)]
        if self.car:                                             # the subject in the middle of a sentence
            ct, cp = self._rows(CARRIERS[:self.car], req["subject"])
            Xp = torch.cat([Xp, self.xs(ct, cp)])
        if self.rag:                                             # the subject right after a cut passage
            rt, rp = self._rows(rag_templates(self.bank_txt, req["subject"], self.rag), req["subject"])
            Xp = torch.cat([Xp, self.xs(rt, rp)])
        if Xp_prev is not None:                                  # rows that differ only after the subject are identical
            for x in Xp:
                if float(torch.nn.functional.cosine_similarity(Xp_prev, x[None], dim=1).max()) < 0.99999:
                    Xp_prev = torch.cat([Xp_prev, x[None]])
            Xp = Xp_prev
        negs, rhos = [], []
        if len(self.Xfirst):
            xf = self.Xfirst
            if not self.drop0:   # a first-position negative that is (almost) one of the positives is not a negative
                cos = torch.nn.functional.normalize(xf, dim=1) @ torch.nn.functional.normalize(Xp, dim=1).T
                xf = xf[cos.max(1).values < 0.98]
            negs.append(xf); rhos.append(1e-4)
        if self.suf:                                             # the edit's own prompt with a fake subject
            rng = np.random.default_rng(zlib.crc32(req["subject"].encode()))
            tpls = self.V._with_pre([c.format(req["prompt"]) for c in self.ctx])
            fake = self._fakes(rng, req["subject"], self.suf)
            negs.append(self.xs_after([tpls[r % len(tpls)].format(f) for r, f in enumerate(fake)], [0] * self.suf))
            rhos.append(self.rs)
            if self.car:                                         # the carriers with a fake subject
                ctp = self.V._with_pre(CARRIERS[:self.car])
                fk = self._fakes(rng, req["subject"], self.car)
                negs.append(self.xs_after([c_.format(f) for c_, f in zip(ctp, fk)], [0] * self.car))
                rhos.append(self.rs)
            if self.adapt:                                       # impostors kept out of the detector, for the threshold
                held = self._fakes(rng, req["subject"], self.suf)
                hold = self.xs_after([tpls[(r + 3) % len(tpls)].format(f) for r, f in enumerate(held)], [0] * self.suf)
        if self.later:                                           # a switch fires at one token only
            xl = self.xs_after(t, p)
            if len(xl):
                negs.append(xl); rhos.append(self.rs)
        n_fixed = len(negs)
        d = self._solve(Xp, negs, rhos)
        others = [h for h in self.H if h["subject"] != req["subject"]] if self.hist else []
        Hx = torch.cat([h["Xp"] for h in others]) if others else None
        got_b = torch.zeros(0, dtype=torch.long, device=self.dev)
        got_h = torch.zeros(0, dtype=torch.long, device=self.dev)
        for _ in range(self.mine if self.bank is not None else (1 if Hx is not None else 0)):
            new = 0
            if self.bank is not None:
                f = self._bank_fire(d, req["subject"])
                f[got_b] = -9
                top = f.topk(self.mm)
                add = top.indices[top.values > self.tm]
                got_b, new = torch.cat([got_b, add]), new + len(add)
            if Hx is not None:
                f = Hx @ d
                f[got_h] = -9
                top = f.topk(min(self.mm, len(f)))
                add = top.indices[top.values > self.tm]
                got_h, new = torch.cat([got_h, add]), new + len(add)
            if not new:
                break
            extra = ([self.bank[got_b].float()] if len(got_b) else []) + ([Hx[got_h]] if len(got_h) else [])
            d = self._solve(Xp, negs[:n_fixed] + extra, rhos[:n_fixed] + [self.rn] * len(extra))
        extra = torch.cat([n for n in negs[1 if len(self.Xfirst) else 0:n_fixed]]
                          + ([self.bank[got_b].float()] if len(got_b) else []) + ([Hx[got_h]] if len(got_h) else [])
                          + [torch.zeros(0, Xp.shape[1], device=self.dev)])
        self._det = {"mined": len(got_b), "hist": len(got_h), "extra": extra, "hold": hold, "th1": self._th1(d, hold)}
        return d, Xp

    @torch.no_grad()
    def _retrofit(self, new):
        """earlier detectors that fire on the new edit's positives are re-solved with them as negatives"""
        n = 0
        for h in self.H:
            if h["subject"] == new["subject"] or float((new["Xp"] @ h["d"]).max()) <= self.tm:
                continue
            h["extra"] = torch.cat([h["extra"], new["Xp"]])
            negs = ([self.Xfirst] if len(self.Xfirst) else []) + [h["extra"]]
            h["d"] = self._solve(h["Xp"], negs, ([1e-4] if len(self.Xfirst) else []) + [self.rn])
            h["th1"] = self._th1(h["d"], h.get("hold"))
            self._set_gates(*h["neurons"], h["d"], h["th1"])
            self._set_down(h)                                    # the bump's height depends on the threshold
            n += 1
        return n

    # ------------------------------------------------------------------ update
    def _mean_init(self):
        j = self.mean_neuron = self.order[self.used]
        self.used += 1
        with torch.no_grad():
            self.mean_out = self.Wd[:, j] * self.kmean[j]       # its own mean contribution
            self.Wg[j] = 8.0 * self.c                           # silu(8 b) ~ 8 b, b ~ 1
            self.Wu[j] = self.c
            self.Wd[:, j] = self.mean_out / 8.0

    def joint_z(self, facts, init=None):
        """One value for the facts of one subject: AlphaEdit's objective (compute_z, mode 'alphaedit') summed over the
        facts, each fact's rows averaged; the delta is added at the subject's last token after layer L. With one fact this
        is compute_z. Call with the subject's switch off: the delta is relative to the unedited state at the subject."""
        V, F = self.V, torch.nn.functional
        R, sp, tp, tg, fid = [], [], [], [], []
        for k, (req, tgt) in enumerate(facts):
            for t in V._value_tpls(req):
                ids_ = V.ids(t.format(req["subject"]))
                R.append(ids_ + list(tgt)); sp.append(subject_last_index(self.tok, t, req["subject"]))
                tp.append(list(range(len(ids_) - 1, len(ids_) - 1 + len(tgt)))); tg.append(list(tgt)); fid.append(k)
        n_f = [fid.count(k) for k in range(len(facts))]
        kl_t = V.pre + "{} is a"
        subj = facts[0][0]["subject"]
        klr, ksp = V.ids(kl_t.format(subj)), subject_last_index(self.tok, kl_t, subj)

        def run(rows, delta, with_kl):
            seqs = [R[i] for i in rows] + ([klr] if with_kl else [])
            T = max(len(q) for q in seqs)
            ids = torch.full((len(seqs), T), self.tok.pad_token_id, dtype=torch.long, device=self.dev)
            att = torch.zeros((len(seqs), T), dtype=torch.long, device=self.dev)
            for i, q in enumerate(seqs):
                ids[i, :len(q)] = torch.tensor(q); att[i, :len(q)] = 1
            V.delta, V.pos = delta, [sp[i] for i in rows] + ([ksp] if with_kl else [])
            try:
                return F.log_softmax(self.model(input_ids=ids, attention_mask=att).logits.float(), -1)
            finally:
                V.delta = None

        with torch.no_grad():
            h0 = V.resid(facts[-1][0])
            kl0 = run([], None, True)[0, ksp]
        # n facts of one subject share one value. Stacked linear writes would spend n budgets; n orthogonal values of
        # full budget have norm sqrt(n) x budget, which is what the shared value is allowed (ST_MERGE_BUDGET=1: one budget)
        grow = 1.0 if os.environ.get("ST_MERGE_BUDGET", "sqrt") == "1" else len(facts) ** 0.5
        max_norm = self.clamp * h0.norm() * grow
        delta = (torch.zeros(self.arch.d_model, device=self.dev) if init is None else init.clone()).requires_grad_(True)
        opt = torch.optim.Adam([delta], lr=V.v_lr)
        parts = [list(range(i, min(i + V.chunk, len(R)))) for i in range(0, len(R), V.chunk)]
        for it in range(V.v_steps):
            opt.zero_grad()
            total = 0.0
            for ci, rows in enumerate(parts):
                last = ci == len(parts) - 1
                lp = run(rows, delta, last)
                part = sum(-lp[j, torch.tensor(tp[i], device=self.dev), torch.tensor(tg[i], device=self.dev)].mean() / n_f[fid[i]]
                           for j, i in enumerate(rows))
                if last:
                    part = part + V.kl * F.kl_div(kl0, lp[len(rows), ksp], log_target=True, reduction="sum")
                part.backward()
                total += part.item()
            wd = V.wd * delta.norm() / h0.norm() ** 2
            if total + wd.item() < 5e-2 * len(facts) or it == V.v_steps - 1:
                break
            wd.backward()
            opt.step()
            with torch.no_grad():
                if delta.norm() > max_norm:
                    delta.mul_(max_norm / delta.norm())
        delta = delta.detach()
        return delta, h0, {"h_norm": float(h0.norm()), "max_norm": float(max_norm), "delta_norm": float(delta.norm()),
                           "at_clamp": bool(delta.norm() >= 0.99 * max_norm), "n_facts": len(facts)}

    def _alloc(self):
        """the next neuron of the ranking, emptied: its mean output moves to the mean neuron"""
        if self.used >= len(self.order):
            raise RuntimeError("no neurons left at this layer")
        js = tuple(self.order[self.used:self.used + 1])
        self.used += 1
        with torch.no_grad():
            for j in js:
                if self.mean_neuron is not None:                 # keep the mean output of the rewritten neurons
                    self.mean_out = self.mean_out + self.Wd[:, j] * self.kmean[j]
                    self.Wd[:, self.mean_neuron] = self.mean_out / 8.0
                self.Wd[:, j] = 0.0
        return js

    def apply(self, reqs, targets):
        """reqs: [{"prompt": template with {}, "subject": str}], targets: token-id lists. Writes the batch into the
        model and returns one diagnostics dict per request."""
        infos = []
        if self.mean_on and self.mean_neuron is None:
            self._mean_init()
        for req, tgt in zip(reqs, targets):
            rec = next((h for h in self.H if h["subject"] == req["subject"]), None) if self.merge else None
            new = rec is None
            with torch.no_grad():
                if new:
                    rec = {"subject": req["subject"], "facts": [], "neurons": self._alloc(), "Xp": None, "delta": None}
                else:                                            # the subject is unedited while its value is recomputed
                    for j in rec["neurons"]:
                        self.Wd[:, j] = 0.0
            rec["facts"].append((req, list(tgt)))
            d, Xp = self.detector(req, rec["Xp"])
            delta, h0, info = self.joint_z(rec["facts"], init=rec["delta"])
            with torch.no_grad():
                self._set_gates(*rec["neurons"], d, self._det["th1"])
                rec.update(Xp=Xp, extra=self._det["extra"], d=d, delta=delta, hold=self._det["hold"], th1=self._det["th1"])
                self._set_down(rec)
                f = Xp @ d
                retro = self._retrofit(rec) if self.hist else 0
                if new:
                    self.H.append(rec)
                got = self.V.resid(req) - h0
            infos.append(dict(info, realised=float(got @ delta / (delta @ delta)), fire_min=float(f.min()),
                              fire_max=float(f.max()), det_norm=float(d.norm()), det_sig=self._sig(d), neurons=list(rec["neurons"]),
                              mined=self._det["mined"], hist=self._det["hist"], retro=retro, merged=not new,
                              th1=self._det["th1"]))
        A = lambda k: sum(i[k] for i in infos) / len(infos)
        print(f"  step: {len(reqs)} edits, neurons used {self.used}, realised {A('realised'):.3f}, positives fire "
              f"[{min(i['fire_min'] for i in infos):.2f}, {max(i['fire_max'] for i in infos):.2f}], |delta|/|h| "
              f"{A('delta_norm') / A('h_norm'):.3f}, negatives mined {A('mined'):.1f} from history {A('hist'):.1f}, "
              f"earlier detectors re-solved {sum(i['retro'] for i in infos)}, merged into an earlier switch "
              f"{sum(i['merged'] for i in infos)}, theta1 mean {A('th1'):.2f} max {max(i['th1'] for i in infos):.2f}", flush=True)
        return infos

    def state(self):
        """what a weight file keeps of this editor (se.model.save_weight_file): the rewritten gate / up rows and the
        full down matrix of the layer, in fp32"""
        idx = torch.tensor(sorted(set(self.order[:self.used])))
        return {"layer": self.L, "idx": idx, "Wg": self.Wg.data[idx].float().cpu(), "Wu": self.Wu.data[idx].float().cpu(),
                "Wd": self.Wd.data.float().cpu()}
