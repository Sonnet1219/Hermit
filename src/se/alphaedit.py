"""AlphaEdit (Fang et al., ICLR 2025) and MEMIT (Meng et al., ICLR 2023) on our model helpers. The algorithms follow
the authors' public code; no code is imported from it.

A batch of requests is written into the MLP down projections of `layers`:
  z  : target residual after the last edited layer, at the subject's last token. z = h + delta, delta shared over the
       context prompts; loss = NLL(target) + kl * KL at "{subject} is a" + wd * ||delta|| / ||h||^2, with
       ||delta|| <= clamp * ||h|| and early stop below 5e-2 (the authors' compute_z).
  dW : per layer, the residual R = (z - h_now) / (layers left) is fitted at the requests' keys K:
       AlphaEdit  dW^T = (P (K K^T + C_p) + l2 I)^-1 P K R^T, P = projector onto the null space of the keys' second
                  moment on generic text (eigenvalues < null_th), C_p = sum of K K^T of all earlier edits;
       MEMIT      dW^T = (mom2_w C0 + K K^T)^-1 K R^T, C0 = that second moment itself; no null space, no history.
       RECT (Gu et al., EMNLP 2024) is MEMIT with rect_k set: of each update only the share rect_k of entries with the
       largest relative change |dW / W| is kept.

HERMIT (src/se/step.py) uses this class for its value only: the same objective for z, written by a switch instead of dW.

Later editors of the same family, each following its authors' public code or paper (no code is imported) and
switched on by src/se/baselines.py:
  ENCORE   (Gupta et al., 2025; method="encore"): MEMIT's solve with the earlier edits' keys and a ridge in the
           preservation term, dW^T = (mom2_w C0 + C_p + l2n I + K K^T)^-1 K R^T, and most-probable early stopping of
           the value optimisation (self.mpes: stop at the mpes-th step at which every target token is the arg-max).
  LyapLock (Wang et al., EMNLP 2025; method="lyaplock"): the preservation loss PL(W) = E|(W - W0) k|^2 on generic text
           is held near alpha x its value after the first batch by a virtual queue Z. Per layer, with w = a Z mom2_w,
           dW (K K^T + w C0 + C_p) = R K^T - w (W - W0) C0 + (V_p - W C_p),  V_p = sum of (W K) K^T over earlier batches;
           after the write Z <- max(Z + a (PL(W) - alpha D), z_max), a = 1 / sqrt(alpha D), z_max = Z_0 = sqrt(alpha D).
  NAS      (Norm-Anchor Scaling, arXiv 2602.02543; self.nas_tau): AlphaEdit whose value is rescaled before it is
           written: with v0 the MLP output at the edit site, v* = v0 + delta is set to the norm nas_tau (the mean
           |v*| of pilot edits on the unedited model, src/nas_prep.py); a v* longer than 2 nas_tau is not written.
  NeuralDB (arXiv 2507.18028; method="neuraldb"; re-implemented from the paper, no code is public): no weight is
           changed. Per fact the key k_i (as above, one layer) and the residual r_i (the optimised delta) are stored;
           at every token of every later forward pass the layer's MLP output gets r_j if cos(k, k_j) > ndb_gamma, where
           k is the token's key and j the stored key nearest to it. Adds (d_in + d_model) numbers per fact to the model.
  SUIT     (Park et al., ICLR 2026; z_mode="suit", self.suit_U): AlphaEdit's solve on keys without the leading
           directions shared by many entities' keys (src/suit_prep.py), and a rank-2 value: two directions w0, w1
           are learned such that swapping the state's coordinates along them yields the new answer."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from se.model import bos_prefix, down_module, ensure_fp32_down, get_blocks, mlp_module, subject_last_index


class AlphaEdit:
    def __init__(self, model, tok, arch, layers, cov_paths, contexts, clamp=0.75, v_lr=0.1, v_steps=25, wd=0.5,
                 kl=0.0625, l2=10.0, null_th=2e-2, null_space=True, scale_ref=None, method="alphaedit", mom2_w=15000.0,
                 rect_k=None, l2n=20.0, ly_alpha=60.0, ndb_gamma=0.65):
        assert method in ("alphaedit", "memit", "encore", "lyaplock", "neuraldb")
        self.model, self.tok, self.arch, self.layers = model, tok, arch, list(layers)
        self.ctx, self.dev = contexts, model.device
        self.pre = bos_prefix(tok)           # '' for Qwen; BOS text for Llama (prepended to every template)
        self.clamp, self.v_lr, self.v_steps, self.wd, self.kl = clamp, v_lr, v_steps, wd, kl
        self.method, self.mom2_w, self.rect_k = method, mom2_w, rect_k
        self.chunk = 8                      # rows per forward / backward pass (memory bound)
        self.track_hist = method not in ("memit", "neuraldb")    # C_p: the earlier edits' keys; MEMIT keeps none
        self.ndb_gamma, self.ndb_K, self.ndb_R = ndb_gamma, None, None     # NeuralDB: unit keys [m, d_in], residuals [m, d_model]
        self.mpes = None                    # ENCORE: early stopping count (None = AlphaEdit's stopping rule only)
        self.nas_tau = None                 # NAS: anchor norm of the written MLP output (None = off)
        self.z_mode, self.suit_U, self.suit_w = "alphaedit", None, None            # SUIT (enable_suit)
        self.suit_ortho, self.suit_break, self.resid_clamp = 0.3, 0.0, None
        self.ly_alpha = ly_alpha            # LyapLock: threshold D = ly_alpha x (preservation loss after batch 1)
        self.ly = [{"D": None, "a": None, "Z": None, "zmax": None, "VK": None} for _ in self.layers]
        self.l2ns, self.null_ths = [], []
        for l in self.layers:
            ensure_fp32_down(model, arch, l)
        # per-layer matrices live on the CPU and visit the GPU one layer at a time
        self.P, self.C, self.C0, self.l2s, self.null_dims, self.W0 = [], [], [], [], 0, []
        for path in cov_paths:
            d = np.load(path)
            cov = torch.tensor(d["mom2.mom2"] / float(d["mom2.count"]), dtype=torch.float32, device=self.dev)
            # scale_ref: AlphaEdit's absolute threshold and ridge assume a key scale; express both in units of this
            # layer's mean key energy relative to the reference (keys rescaled -> identical solution)
            sc = float(cov.diagonal().mean()) / scale_ref if scale_ref else 1.0
            self.l2s.append(l2 * sc)
            self.l2ns.append(l2n * sc)
            self.null_ths.append(null_th * sc)
            if method != "alphaedit":
                self.C0.append(cov.cpu())
            if null_space:
                ev, U = torch.linalg.eigh(cov)
                Un = U[:, ev < null_th * sc]
                self.P.append((Un @ Un.T).cpu())
                self.null_dims = Un.shape[1]
                del U, Un
            self.C.append(torch.zeros(cov.shape, dtype=torch.float32) if self.track_hist else None)
            del cov
            torch.cuda.empty_cache()
        if method == "lyaplock":            # the original down projections: PL is measured against them
            self.W0 = [down_module(model, arch, l).weight.data.float().cpu().clone() for l in self.layers]
        self.delta, self.pos = None, None
        mlp_module(model, arch, self.layers[-1]).register_forward_hook(self._hook)
        if method == "neuraldb":
            assert len(self.layers) == 1, "NeuralDB works in one layer (SE_AE_LAYERS)"
            down_module(model, arch, self.layers[0]).register_forward_hook(self._ndb_hook)

    def enable_suit(self, suit_U, v_lr, v_steps, loss_break):
        """SUIT: per-layer bases of the key directions to remove, and the rank-2 value optimisation"""
        self.z_mode, self.suit_U = "suit", suit_U
        self.v_lr, self.v_steps, self.suit_break, self.resid_clamp = v_lr, v_steps, loss_break, 5.0
        get_blocks(self.model, self.arch)[self.layers[-1]].register_forward_hook(self._block_hook)

    # ------------------------------------------------------------------ helpers
    def _hook(self, _m, _i, out):
        """adds self.delta to the MLP output of the last edited layer at one position per row (self.pos)"""
        if self.delta is None:
            return out
        add = torch.zeros_like(out)
        for b, p in enumerate(self.pos):
            if 0 <= p < out.shape[1]:
                add[b, p] = self.delta.to(out.dtype)
        return out + add

    def _ndb_hook(self, _m, inp, out):
        """NeuralDB's gated retrieval: the residual of the nearest stored key, where its cosine exceeds ndb_gamma"""
        if self.ndb_K is None:
            return out
        k = F.normalize(inp[0].float(), dim=-1)
        best, arg = torch.zeros(k.shape[:-1], device=k.device), torch.zeros(k.shape[:-1], dtype=torch.long, device=k.device)
        for s0 in range(0, self.ndb_K.shape[0], 4096):          # chunks of stored keys bound the memory
            c, a = (k @ self.ndb_K[s0:s0 + 4096].T).max(-1)
            arg = torch.where(c > best, a + s0, arg)
            best = torch.maximum(best, c)
        return out + ((best > self.ndb_gamma)[..., None] * self.ndb_R[arg]).to(out.dtype)

    def _block_hook(self, _m, _i, out):
        """SUIT: at one position per row, the block output's coordinates along w0 and w1 are swapped"""
        if self.suit_w is None:
            return out
        hs = (out[0] if isinstance(out, tuple) else out).clone()
        wn = F.normalize(self.suit_w, dim=1)
        for b, p in enumerate(self.pos):
            if 0 <= p < hs.shape[1]:
                v = hs[b, p].float()
                a = wn @ v
                hs[b, p] = (v + (a[1] - a[0]) * (wn[0] - wn[1])).to(hs.dtype)
        return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs

    def ids(self, s):
        return self.tok(s, add_special_tokens=False)["input_ids"]

    def _batch(self, texts):
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        return {k: v.to(self.dev) for k, v in enc.items()}

    def _with_pre(self, tpls):
        return [t if t.startswith(self.pre) else self.pre + t for t in tpls] if self.pre else tpls

    def _value_tpls(self, req):
        """the request's prompt under every context template (the rows the value is optimised on)"""
        return [c.format(req["prompt"]) for c in self._with_pre(self.ctx)]

    @torch.no_grad()
    def keys_many(self, layer, reqs, bs=96):
        """[n_reqs, d_in]: the down-projection input at the subject's last token, averaged over the context templates
        (AlphaEdit's compute_ks). Batched across requests; the forward pass stops at `layer`."""
        texts, idx, owner = [], [], []
        for j, req in enumerate(reqs):
            for t in self._value_tpls(req):
                texts.append(t.format(req["subject"]))
                idx.append(subject_last_index(self.tok, t, req["subject"]))
                owner.append(j)
        store = {}

        class _Stop(Exception):
            pass

        def hook(m, i, o):
            store["k"] = i[0]
            raise _Stop

        h = down_module(self.model, self.arch, layer).register_forward_hook(hook)
        out = []
        try:
            for s0 in range(0, len(texts), bs):
                try:
                    self.model(**self._batch(texts[s0:s0 + bs]))
                except _Stop:
                    pass
                k = store["k"]
                out.append(k[torch.arange(k.shape[0], device=k.device),
                             torch.tensor(idx[s0:s0 + bs], device=k.device)].float())
        finally:
            h.remove()
        allk = torch.cat(out)
        own = torch.tensor(owner, device=allk.device)
        K = torch.zeros(len(reqs), allk.shape[1], device=allk.device).index_add_(0, own, allk)
        return K / torch.bincount(own, minlength=len(reqs)).clamp(min=1).float()[:, None]

    @torch.no_grad()
    def resid(self, req):
        """residual stream after the last edited layer at the subject's last token of the plain prompt"""
        tpl = self.pre + req["prompt"]
        hs = self.model(**self._batch([tpl.format(req["subject"])]), output_hidden_states=True).hidden_states
        return hs[self.layers[-1] + 1][0, subject_last_index(self.tok, tpl, req["subject"])].float()

    @torch.no_grad()
    def mlp_out(self, req):
        """output of the last edited layer's MLP at the subject's last token of the plain prompt (NAS's v0)"""
        tpl, store = self.pre + req["prompt"], {}
        h = mlp_module(self.model, self.arch, self.layers[-1]).register_forward_hook(
            lambda _m, _i, o: store.__setitem__("v", o))
        try:
            self.model(**self._batch([tpl.format(req["subject"])]))
        finally:
            h.remove()
        return store["v"][0, subject_last_index(self.tok, tpl, req["subject"])].float()

    # ------------------------------------------------------------------ z
    def _rows(self, req, tgt):
        """token ids of the value rows (template + target) and of the KL row "{subject} is a" (last)"""
        rows, sp, tp = [], [], []
        for t in self._value_tpls(req):
            p = self.ids(t.format(req["subject"]))
            sp.append(subject_last_index(self.tok, t, req["subject"]))
            tp.append(list(range(len(p) - 1, len(p) - 1 + len(tgt))))
            rows.append(p + list(tgt))
        kl_t = self.pre + "{} is a"
        rows.append(self.ids(kl_t.format(req["subject"])))
        sp.append(subject_last_index(self.tok, kl_t, req["subject"]))
        n = max(len(r) for r in rows)
        ids = torch.full((len(rows), n), self.tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(rows), n), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, :len(r)] = torch.tensor(r)
            att[i, :len(r)] = 1
        return ids.to(self.dev), att.to(self.dev), sp, tp

    def _lp_sub(self, ids, att, sp, tp, tgt, rows, with_kl, delta):
        """target-token log-probs of a subset of value rows (+ the KL row's distribution): chunked to bound memory"""
        sel = list(rows) + ([ids.shape[0] - 1] if with_kl else [])
        sub_att = att[sel]
        T = int(sub_att.sum(1).max())
        self.delta, self.pos = delta, [sp[i] for i in sel]
        try:
            lp = F.log_softmax(self.model(input_ids=ids[sel, :T], attention_mask=sub_att[:, :T]).logits.float(), -1)
        finally:
            self.delta = None
        t = torch.tensor(tgt, device=self.dev)
        tok_lp = torch.stack([lp[j, torch.tensor(tp[b], device=self.dev), t] for j, b in enumerate(rows)])
        if self.mpes is not None:     # per row: is every target token the arg-max (teacher forced)?
            self._hits = [bool((lp[j, torch.tensor(tp[b], device=self.dev)].argmax(-1) == t).all())
                          for j, b in enumerate(rows)]
        return tok_lp, (lp[-1, sp[-1]] if with_kl else None)   # as in ROME / AlphaEdit: KL at the subject's last token

    def _parts(self, n):
        idx = list(range(n))
        return [idx[i:i + self.chunk] for i in range(0, n, self.chunk)]

    @torch.no_grad()
    def _eval(self, ids, att, sp, tp, tgt, delta):
        parts = self._parts(len(tp))
        out, kl = [], None
        for ci, rows in enumerate(parts):
            tl, k = self._lp_sub(ids, att, sp, tp, tgt, rows, ci == len(parts) - 1, delta)
            out.append(tl)
            kl = k if k is not None else kl
        return torch.cat(out), kl

    def _suit_delta(self, ids, att, sp, tp, tgt, parts, n, h0):
        """SUIT's value: delta = (a1 - a0)(w0 - w1) with a = [w0; w1] @ state (unit rows), i.e. the state's coordinates
        along w0 and w1 are swapped. w is trained on the target's NLL alone (no KL row, no clamp, no decay) plus
        suit_ortho (w0 . w1)^2; the swap is applied to each row's own state while training, to h0 for the result."""
        gen = torch.Generator(device=self.dev).manual_seed(0)
        w = torch.randn(2, self.arch.d_model, device=self.dev, generator=gen).requires_grad_(True)
        opt = torch.optim.Adam([w], lr=self.v_lr)
        for it in range(self.v_steps):
            opt.zero_grad()
            total = 0.0
            self.suit_w = w
            try:
                for rows in parts:
                    tl, _ = self._lp_sub(ids, att, sp, tp, tgt, rows, False, None)
                    part = -tl.mean(1).sum() / n
                    part.backward()
                    total += part.item()
            finally:
                self.suit_w = None
            wn = F.normalize(w, dim=1)
            ortho = self.suit_ortho * (wn[0] @ wn[1]) ** 2
            if total + ortho.item() < self.suit_break or it == self.v_steps - 1:
                break
            ortho.backward()
            opt.step()
        wn = F.normalize(w.detach(), dim=1)
        a = wn @ h0
        return (a[1] - a[0]) * (wn[0] - wn[1])

    def compute_z(self, req, tgt):
        """(target residual z = h + delta, diagnostics) for one request; tgt: token ids of the new answer"""
        ids, att, sp, tp = self._rows(req, tgt)
        n = len(tp)
        h0 = self.resid(req)
        max_norm = self.clamp * h0.norm()
        delta = torch.zeros(self.arch.d_model, device=self.dev, requires_grad=True)
        _, kl0 = self._eval(ids, att, sp, tp, tgt, None)
        parts = self._parts(n)
        opt = torch.optim.Adam([delta], lr=self.v_lr)
        n_hit = 0
        for it in range(self.v_steps if self.z_mode == "alphaedit" else 0):
            opt.zero_grad()
            total, hits = 0.0, []
            for ci, rows in enumerate(parts):                # gradient accumulation over row chunks
                last = ci == len(parts) - 1
                tl, klp = self._lp_sub(ids, att, sp, tp, tgt, rows, last, delta)
                if self.mpes is not None:
                    hits += self._hits
                part = -tl.mean(1).sum() / n                    # per-token mean NLL, as in AlphaEdit
                if last:
                    part = part + self.kl * F.kl_div(kl0, klp, log_target=True, reduction="sum")
                part.backward()
                total += part.item()
            if self.mpes is not None and all(hits[1:]):      # ENCORE (its compute_z leaves the first row out)
                n_hit += 1
                if n_hit == self.mpes:
                    break
            wd = self.wd * delta.norm() / h0.norm() ** 2
            if total + wd.item() < 5e-2 or it == self.v_steps - 1:
                break
            wd.backward()
            opt.step()
            with torch.no_grad():
                if delta.norm() > max_norm:
                    delta.mul_(max_norm / delta.norm())
        delta = delta.detach()
        if self.z_mode == "suit":
            delta = self._suit_delta(ids, att, sp, tp, tgt, parts, n, h0).detach()
        extra = {}
        if self.nas_tau is not None:                         # NAS: the written MLP output gets the anchor norm
            v0 = self.mlp_out(req)
            v = v0 + delta
            nv = float(v.norm())
            skip = nv > 2 * self.nas_tau
            delta = torch.zeros_like(delta) if skip else v * (self.nas_tau / (nv + 1e-10)) - v0
            extra = {"vstar_norm": nv, "nas_skip": bool(skip)}
        tok_lp, _ = self._eval(ids, att, sp, tp, tgt, delta)
        info = {"h_norm": float(h0.norm()), "max_norm": float(max_norm), "delta_norm": float(delta.norm()),
                "at_clamp": bool(delta.norm() >= 0.99 * max_norm), "p_full": float(tok_lp.sum(1).exp().mean()), **extra}
        return h0 + delta, info

    # ------------------------------------------------------------------ update
    def apply(self, reqs, targets):
        """reqs: [{"prompt": template with {}, "subject": str}], targets: token-id lists.
        Writes the batch into the model and returns one diagnostics dict per request."""
        zs, infos = [], []
        for r, t in zip(reqs, targets):
            z, info = self.compute_z(r, t)
            zs.append(z); infos.append(info)
        if self.method == "neuraldb":                            # store (key, residual) of the batch; no weight changes
            K = F.normalize(self.keys_many(self.layers[0], reqs), dim=1)
            R = torch.stack([z - self.resid(r) for r, z in zip(reqs, zs)])
            self.ndb_K = K if self.ndb_K is None else torch.cat([self.ndb_K, K])
            self.ndb_R = R if self.ndb_R is None else torch.cat([self.ndb_R, R])
            return infos
        # the target of every request: its residual moved by its delta
        Z = torch.stack([self.resid(r) + (z - self.resid(r)) for r, z in zip(reqs, zs)], 1)       # [d_model, n]
        q = (lambda i, K: K - self.suit_U[i].to(self.dev) @ (self.suit_U[i].to(self.dev).T @ K)) \
            if self.suit_U is not None else (lambda i, K: K)      # SUIT: keys without the entity-shared directions
        for i, layer in enumerate(self.layers):
            K = q(i, self.keys_many(layer, reqs).T)                                              # [d_in, n]
            cur = torch.stack([self.resid(r) for r in reqs], 1)
            R = (Z - cur) * (1.0 / (len(self.layers) - i))
            if self.resid_clamp is not None and R.shape[1] > 1:  # SUIT: residuals above c x the median -> the median
                rn = R.norm(dim=0)
                big = rn > rn.median() * self.resid_clamp
                if big.any():
                    R = R * torch.where(big, rn.median() / (rn + 1e-8), torch.ones_like(rn))[None]
            W = down_module(self.model, self.arch, layer).weight
            if self.method in ("memit", "encore"):
                A = self.mom2_w * self.C0[i].to(self.dev).double()
                A += (K @ K.T).double()
                if self.method == "encore":                     # earlier edits' keys and the norm constraint
                    A += self.C[i].to(self.dev).double()
                    A += self.l2ns[i] * torch.eye(K.shape[0], device=self.dev, dtype=torch.float64)
                upd = torch.linalg.solve(A, (K @ R.T).double()).float()                          # [d_in, d_model]
                del A
                if self.rect_k:                                 # RECT: keep the entries with the largest |dW / W|
                    rel = (upd.T / W.float()).abs()
                    n_zero = int(rel.numel() * (1 - self.rect_k))
                    if n_zero > 0:
                        th = rel.flatten().kthvalue(n_zero).values
                        upd = upd * (rel > th).T
                    del rel
            elif self.method == "lyaplock":
                upd = self._lyap_update(i, K, R, W)
            else:
                P = self.P[i].to(self.dev)
                G = K @ K.T + self.C[i].to(self.dev)
                A = P @ G + self.l2s[i] * torch.eye(K.shape[0], device=self.dev)
                upd = torch.linalg.solve(A, P @ K @ R.T)
                del A, P
            with torch.no_grad():
                W += upd.T.to(W.dtype)
            if self.method == "lyaplock":
                self._lyap_after(i, K, W)
            elif self.method == "encore":                        # as in its code: the keys the solve has just used
                self.C[i] += (K @ K.T).cpu()
        if self.method == "alphaedit":                           # the keys of this batch join the protected history
            for i, layer in enumerate(self.layers):
                K = q(i, self.keys_many(layer, reqs).T)
                self.C[i] += (K @ K.T).cpu()
        torch.cuda.empty_cache()
        return infos

    # ------------------------------------------------------------------ LyapLock
    def _lyap_pl(self, i, W):
        """(preservation loss tr(dW C0 dW^T) = E|(W - W0) k|^2 on generic text, dW C0)"""
        dW = W.data.float().double() - self.W0[i].to(self.dev).double()
        dWC = dW @ self.C0[i].to(self.dev).double()
        return float((dWC * dW).sum()), dWC

    def _lyap_update(self, i, K, R, W):
        st, Kd = self.ly[i], K.double()
        _, dWC = self._lyap_pl(i, W)
        C0 = self.C0[i].to(self.dev).double()
        if st["D"] is None:                                      # first batch: a MEMIT step with weight mom2_w
            A = Kd @ Kd.T + self.mom2_w * C0
            left = R.double() @ Kd.T - self.mom2_w * dWC
        else:
            w = st["a"] * st["Z"] * self.mom2_w
            Cp = self.C[i].to(self.dev).double()
            A = Kd @ Kd.T + w * C0 + Cp
            left = R.double() @ Kd.T - w * dWC + (st["VK"].to(self.dev).double() - W.data.float().double() @ Cp)
            del Cp
        del C0, dWC
        upd = torch.linalg.solve(A, left.T).float()              # A is symmetric: dW^T = A^-1 left^T
        del A, left
        return upd

    def _lyap_after(self, i, K, W):
        """queue update with the preservation loss of the new weights; this batch joins the history"""
        st, Kd = self.ly[i], K.double()
        pl, _ = self._lyap_pl(i, W)
        if st["D"] is None:
            st["D"] = self.ly_alpha * pl
            st["a"] = 1.0 / st["D"] ** 0.5
            st["Z"] = st["zmax"] = st["D"] ** 0.5
        st["Z"] = max(st["Z"] + st["a"] * (pl - st["D"]), st["zmax"])
        st["pl"] = pl
        VK = ((W.data.float().double() @ Kd) @ Kd.T).float().cpu()
        st["VK"] = VK if st["VK"] is None else st["VK"] + VK
        self.C[i] += (K @ K.T).cpu()
