"""HERMIT's editor as the benchmarks run it: src/se/step.py with the same arithmetic, a faster retrofit test and the
switches' negatives kept in main memory.

step.py asks every earlier switch in a Python loop whether it responds to the new subject; each question is a GPU
round trip (`float(...)`), so the edit step slows down with the number of earlier switches. Here one matrix product
over all earlier detectors picks the candidates (with a slack below the threshold), and only the candidates go through
step.py's own test and re-solve, unchanged. The decisions and the weights are the ones step.py produces.

A switch's negatives are its own (step.py's h["extra"] when it was solved) and then, in the order they came, the
positives of every later edit it was re-solved against. Those later positives are held by reference (h["refs"]): they
are the later edits' own Xp, one tensor however many switches take them. Copying them into each switch's block of
negatives at every re-solve makes main memory grow with the square of the number of edits (18.75 GB after 4,000 edits
on Qwen2.5-7B). The rows and their order are the same either way, so the systems and the weights are the same.

revoke(subject) takes the edits of one subject back exactly: its neuron gets its original rows and column back
(SE_REVOKE of src/bench.py).

  ST_STORE       cpu (default) | gpu: where the switches' own negatives wait between re-solves. On the GPU they take ~4 MB
                 per edit on Qwen3-4B and ~6.5 MB on LLaMA-3.1-8B.
  ST_STORE_BF16  1 (default): kept as bfloat16 whenever that is exact (they are activations of a bf16 model cast up),
                 otherwise in single precision. Half the memory, the same numbers.
  ST_TIME=1      prints, per call of apply(), the time spent in the detector, the value optimisation and the retrofit."""
import os
import time

import torch

from se.step import StepEdit


class StepEditFast(StepEdit):
    slack = 1e-3                                                # float32 rounding of the two ways to compute d.x is ~1e-6

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._timing = bool(int(os.environ.get("ST_TIME", 0)))
        self._t = {}
        self._orig = {}                                         # neuron -> its gate row, up row, down column before it was taken
        self.store = self.dev if os.environ.get("ST_STORE", "cpu") == "gpu" else "cpu"
        self.store_bf16, self._kept = bool(int(os.environ.get("ST_STORE_BF16", 1))), [0, 0]
        print("step write: fast retrofit test (src/se/step_fast.py)", flush=True)

    def _keep(self, x):
        if self.store_bf16:
            y = x.to(torch.bfloat16)
            exact = bool((y.float() == x).all())
            self._kept[0 if exact else 1] += 1
            return (y if exact else x).to(self.store)
        return x.to(self.store, torch.float32)

    def _negatives(self, h):
        """a switch's negatives as step.py holds them in h["extra"]: its own, then the later positives it was re-solved against"""
        return torch.cat([h["extra"].to(self.dev, torch.float32)] + h.get("refs", []))

    def _retrofit(self, new):
        new["refs"] = []                                        # apply() has just (re)set its own negatives
        n = self._timed("retrofit", self._retrofit_fast, new)
        # A switch's negatives are needed again only if it is re-solved: they wait in main memory (same numbers). On the
        # GPU they were ~4 MB per edit on Qwen3-4B and ~6.5 MB on LLaMA-3.1-8B, 12 GB after 2785 edits.
        new["extra"] = self._keep(new["extra"])
        return n

    @torch.no_grad()
    def _retrofit_fast(self, new):
        """earlier detectors that fire on the new edit's positives are re-solved with them as negatives"""
        if not self.H:
            return 0
        fire = (torch.stack([h["d"] for h in self.H]) @ new["Xp"].T).amax(1)
        n = 0
        for i in (fire > self.tm - self.slack).nonzero().flatten().tolist():
            h = self.H[i]
            # from here on: step.py's loop body, with the new positives appended by reference (_negatives)
            if h["subject"] == new["subject"] or float((new["Xp"] @ h["d"]).max()) <= self.tm:
                continue
            h.setdefault("refs", []).append(new["Xp"])
            negs = ([self.Xfirst] if len(self.Xfirst) else []) + [self._negatives(h)]
            h["d"] = self._solve(h["Xp"], negs, ([1e-4] if len(self.Xfirst) else []) + [self.rn])
            h["th1"] = self._th1(h["d"], h.get("hold"))
            self._set_gates(*h["neurons"], h["d"], h["th1"])
            self._set_down(h)                                    # the bump's height depends on the threshold
            n += 1
        return n

    # ------------------------------------------------------------------ revocation of single edits
    def _alloc(self):
        with torch.no_grad():
            orig = {j: (self.Wg[j].clone(), self.Wu[j].clone(), self.Wd[:, j].clone()) for j in self.order[self.used:self.used + 1]}
        js = super()._alloc()
        self._orig.update(orig)
        return js

    @torch.no_grad()
    def revoke(self, subject):
        """Undo the edits of one subject exactly: its neuron gets its original rows and column back (and leaves the mean
        neuron's sum). Nothing is optimised and no other switch is touched; the neuron is not reused. Returns the number
        of neurons restored, 0 if the subject has no switch."""
        rec = next((h for h in self.H if h["subject"] == subject), None)
        if rec is None:
            return 0
        js = tuple(rec["neurons"])
        for j in js:
            g, u, w = self._orig.pop(j)
            self.Wg[j] = g; self.Wu[j] = u; self.Wd[:, j] = w
            if self.mean_neuron is not None:
                self.mean_out = self.mean_out - w * self.kmean[j]
                self.Wd[:, self.mean_neuron] = self.mean_out / 8.0
        self.H.remove(rec)
        return len(js)

    # ------------------------------------------------------------------ optional timing (no effect on the numbers)
    def _timed(self, name, fn, *a, **k):
        if not self._timing:
            return fn(*a, **k)
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn(*a, **k)
        torch.cuda.synchronize()
        self._t[name] = self._t.get(name, 0.0) + time.perf_counter() - t
        return out

    def detector(self, *a, **k):
        return self._timed("detector", super().detector, *a, **k)

    def joint_z(self, *a, **k):
        return self._timed("value", super().joint_z, *a, **k)

    def apply(self, reqs, targets):
        if not self._timing:
            return super().apply(reqs, targets)
        self._t = {}
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = super().apply(reqs, targets)
        torch.cuda.synchronize()
        tot = time.perf_counter() - t
        rest = tot - sum(self._t.values())
        print(f"    time per edit: total {tot / len(reqs):.2f} s = detector {self._t.get('detector', 0) / len(reqs):.2f} + value "
              f"{self._t.get('value', 0) / len(reqs):.2f} + retrofit {self._t.get('retrofit', 0) / len(reqs):.2f} + rest "
              f"{rest / len(reqs):.2f}   ({len(self.H)} switches)"
              + (f"   stored as bf16 exactly {self._kept[0]}, kept in single precision {self._kept[1]}" if self.store_bf16 else ""), flush=True)
        return out
