"""Track head (M2): which memory node is each detection, or is it new?

Current detections and memory nodes become tokens. Three blocks of
  self-attention among detections -> detections attend to memory -> memory attends to detections,
where every detection-memory attention logit gets a per-head bias computed from the pair's 2D/3D cues (cues.py).
Final scores S_ij = <q_i, k_j> / sqrt(d) + w . cues_ij, then log-domain Sinkhorn with a learned "new object" row and
"not found" column (SuperGlue's dustbin). Output: log assignment matrix [Nd + 1, Nm + 1].

mode="tokens": detection / memory tokens are built from each object's own appearance token + geometry.
mode="pair":   no object ever shows its own appearance. Node tokens hold geometry and state only; appearance enters
               only as comparisons of the two tokens of a pair: cosine per grid cell (16, which parts match), cosine of
               the mask means, and |p_i - p_j|, p_i * p_j of a fixed PCA projection (256) squeezed to 64 numbers. These
               join the 2D/3D cues in a pair embedding e_ij (64) that biases every detection-memory attention head and
               adds to the final score. The head can learn "how alike are these two", not "this is that room's sofa".
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinkhorn(scores: torch.Tensor, alpha: torch.Tensor, iters: int = 20) -> torch.Tensor:
    """Log-domain optimal transport with dustbins (SuperGlue). scores [m, n] -> log P [m + 1, n + 1]."""
    m, n = scores.shape
    one = scores.new_tensor(1.0)
    ms, ns = m * one, n * one
    Z = torch.cat([torch.cat([scores, alpha.expand(m, 1)], 1), alpha.expand(1, n + 1)], 0)
    norm = -(ms + ns).log()
    log_mu = torch.cat([norm.expand(m), ns.log()[None] + norm])
    log_nu = torch.cat([norm.expand(n), ms.log()[None] + norm])
    u, v = torch.zeros_like(log_mu), torch.zeros_like(log_nu)
    for _ in range(iters):
        u = log_mu - torch.logsumexp(Z + v[None], 1)
        v = log_nu - torch.logsumexp(Z + u[:, None], 0)
    return Z + u[:, None] + v[None] - norm


class BiasedAttention(nn.Module):
    def __init__(self, d: int, heads: int, n_bias: int = 0):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.bias = nn.Linear(n_bias, heads) if n_bias else None

    def forward(self, x, ctx, cue=None, return_logits=False):
        """x [n, d], ctx [m, d], cue [n, m, C] -> [n, d] (and the logits [h, n, m])."""
        n, m = x.shape[0], ctx.shape[0]
        q = self.q(x).view(n, self.h, self.dh).transpose(0, 1)
        k = self.k(ctx).view(m, self.h, self.dh).transpose(0, 1)
        v = self.v(ctx).view(m, self.h, self.dh).transpose(0, 1)
        logits = q @ k.transpose(1, 2) / math.sqrt(self.dh)                  # [h, n, m]
        if self.bias is not None and cue is not None:
            logits = logits + self.bias(cue).permute(2, 0, 1)
        out = self.o((logits.softmax(-1) @ v).transpose(0, 1).reshape(n, -1))
        return (out, logits) if return_logits else out


class Block(nn.Module):
    """edge_update (3DMOTFormer's edge-augmented attention): after the two cross-attentions, each pair's embedding is
    rewritten from that pair's attention logits (both directions, all heads): e <- e + MLP(LN([logits_d2m, logits_m2d])).
    What a block found out about a pair (e.g. "this node is already claimed by a better detection") reaches the pair."""

    def __init__(self, d: int, heads: int, n_cue: int, edge_update: bool = False):
        super().__init__()
        self.edge_update = edge_update
        if edge_update:
            self.e_upd = nn.Sequential(nn.LayerNorm(2 * heads), nn.Linear(2 * heads, n_cue), nn.GELU(),
                                       nn.Linear(n_cue, n_cue))
            self.e_norm = nn.LayerNorm(n_cue)
        self.self_d = BiasedAttention(d, heads)
        self.d2m = BiasedAttention(d, heads, n_cue)
        self.m2d = BiasedAttention(d, heads, n_cue)
        self.n = nn.ModuleList(nn.LayerNorm(d) for _ in range(6))
        self.ff_d = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.ff_m = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, a, m, cue):
        a = a + self.self_d(self.n[0](a), self.n[0](a))
        if m.shape[0]:
            da, l_dm = self.d2m(self.n[1](a), self.n[2](m), cue, return_logits=True)
            a = a + da
            dm, l_md = self.m2d(self.n[3](m), self.n[1](a), cue.transpose(0, 1), return_logits=True)
            m = m + dm
            m = m + self.ff_m(self.n[5](m))
            if self.edge_update:
                lg = torch.cat([l_dm.permute(1, 2, 0), l_md.permute(2, 1, 0)], -1)          # [n, m, 2h]
                cue = self.e_norm(cue + self.e_upd(lg))
        a = a + self.ff_d(self.n[4](a))
        return a, m, cue


class TrackHead(nn.Module):
    def __init__(self, tok_dim: int, n_cue: int, n_det_geo: int = 5, n_mem_geo: int = 9, d: int = 256,
                 heads: int = 4, layers: int = 3, mode: str = "tokens", n_cells: int = 16, cell_dim: int = 384,
                 pca_dim: int = 256, pair_dim: int = 64, edge_update: bool = False):
        super().__init__()
        self.mode, self.n_cells, self.cell_dim = mode, n_cells, cell_dim
        self.edge_update = edge_update
        self.register_buffer("cue_mu", torch.zeros(n_cue))      # cue standardisation, set from training data
        self.register_buffer("cue_sd", torch.ones(n_cue))
        if mode == "pair":
            self.register_buffer("pca_mu", torch.zeros(tok_dim))           # fixed whitened PCA, set from training data
            self.register_buffer("pca_W", torch.zeros(tok_dim, pca_dim))
            self.tok_cmp = nn.Linear(2 * pca_dim, pair_dim)
            self.pair_enc = nn.Sequential(nn.Linear(n_cue + n_cells + 1 + pair_dim, pair_dim), nn.GELU(),
                                          nn.Linear(pair_dim, pair_dim), nn.LayerNorm(pair_dim))
            self.det_in = nn.Sequential(nn.Linear(n_det_geo, d), nn.LayerNorm(d))
            self.mem_in = nn.Sequential(nn.Linear(n_mem_geo, d), nn.LayerNorm(d))
            n_bias = pair_dim
        else:
            self.det_in = nn.Sequential(nn.Linear(tok_dim + n_det_geo, d), nn.LayerNorm(d))
            self.mem_in = nn.Sequential(nn.Linear(tok_dim + n_mem_geo, d), nn.LayerNorm(d))
            n_bias = n_cue
        self.blocks = nn.ModuleList(Block(d, heads, n_bias, edge_update) for _ in range(layers))
        self.fq, self.fk = nn.Linear(d, d), nn.Linear(d, d)
        self.cue_score = nn.Linear(n_bias, 1)
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.d = d
        self.register_buffer("tok_scale", torch.ones(()))   # 0 = cue/geometry-only head
        self.tok_drop = 0.0                                  # training: drop all appearance tokens of a frame with this p

    def forward(self, det_tok, det_geo, mem_tok, mem_geo, cue):
        """det_tok [Nd, T], det_geo [Nd, 5], mem_tok [Nm, T], mem_geo [Nm, 9], cue [Nd, Nm, C] -> log P [Nd+1, Nm+1]."""
        cue = (cue - self.cue_mu) / self.cue_sd
        if self.mode == "pair":
            e = self.pair_features(det_tok, mem_tok, cue)
            a, m = self.det_in(det_geo), self.mem_in(mem_geo)
            for blk in self.blocks:
                a, m, e = blk(a, m, e)
            S = self.fq(a) @ self.fk(m).T / math.sqrt(self.d) + self.cue_score(e)[..., 0]
            return sinkhorn(S, self.alpha)
        s = self.tok_scale
        if self.training and self.tok_drop and torch.rand(()) < self.tok_drop:
            s = s * 0
        det_tok, mem_tok = det_tok * s, mem_tok * s
        a = self.det_in(torch.cat([det_tok, det_geo], -1))
        m = self.mem_in(torch.cat([mem_tok, mem_geo], -1))
        for blk in self.blocks:
            a, m, cue = blk(a, m, cue)
        S = self.fq(a) @ self.fk(m).T / math.sqrt(self.d) + self.cue_score(cue)[..., 0]
        return sinkhorn(S, self.alpha)

    def pair_features(self, dt, mt, cue):
        """Comparisons only: [Nd, Nm, pair_dim]."""
        g = self.n_cells * self.cell_dim
        gd = F.normalize(dt[:, :g].view(len(dt), self.n_cells, self.cell_dim), dim=-1)
        gm = F.normalize(mt[:, :g].view(len(mt), self.n_cells, self.cell_dim), dim=-1)
        cell = torch.einsum("icd,jcd->ijc", gd, gm)
        mc = (F.normalize(dt[:, g:], dim=-1) @ F.normalize(mt[:, g:], dim=-1).T)[..., None]
        pd, pm = (dt - self.pca_mu) @ self.pca_W, (mt - self.pca_mu) @ self.pca_W
        tc = self.tok_cmp(torch.cat([(pd[:, None] - pm[None]).abs(), pd[:, None] * pm[None]], -1))
        return self.pair_enc(torch.cat([cue, cell, mc, tc], -1))
