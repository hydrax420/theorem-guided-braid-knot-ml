#!/usr/bin/env python3
"""
embed/model.py -- the contrastive knot encoder (Summer_V2 proposal).

Encoder = the project's proven P1 backbone: each signed generator maps
through a bias-free MLP + matrix exponential to an invertible matrix, the
word evaluates to the matrix product, and the readout is the power traces
+ log|det| -- so the embedding is EXACTLY invariant under (M1)
conjugation (hence cyclic rotation) by construction. What training must
teach is invariance to (M2) stabilization and to the braid relations,
which the trace readout does NOT give for free: that is precisely the
learnable content of Markov equivalence.

A projection MLP maps the trace features to a unit-norm embedding
f(beta) in R^d used with a supervised-contrastive (SupCon) loss.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TraceKnotEncoder(nn.Module):
    def __init__(self, num_generators=8, matrix_size=8, hidden_rep_size=128,
                 n_trace_powers=8, proj_hidden=128, embed_dim=64):
        super().__init__()
        self.num_generators = num_generators
        self.matrix_size = matrix_size
        self.n_trace_powers = n_trace_powers

        # bias-free so padding (zero vector) maps to exp(0) = I
        self.linear1 = nn.Linear(num_generators, hidden_rep_size, bias=False)
        self.linear2 = nn.Linear(hidden_rep_size,
                                 matrix_size * matrix_size, bias=False)
        self.tanh = nn.Tanh()

        n_feats = n_trace_powers + 1                    # + log|det|
        # Whiten the trace features: near initialization every word's
        # product is ~I, so raw features are nearly constant across braids
        # and SupCon collapses to the constant-embedding fixed point
        # (loss frozen at ln(N-1)). BatchNorm rescales the between-braid
        # differences to unit scale so they carry gradient.
        self.feat_norm = nn.BatchNorm1d(n_feats)
        self.proj = nn.Sequential(
            nn.Linear(n_feats, proj_hidden),
            nn.ReLU(),
            nn.Linear(proj_hidden, proj_hidden),
            nn.ReLU(),
            nn.Linear(proj_hidden, embed_dim),
        )

    def matrix_block(self, x):
        x = self.linear2(self.linear1(x))
        x = self.tanh(x)
        x = x.reshape(-1, self.matrix_size, self.matrix_size)
        return torch.matrix_exp(x)

    def trace_features(self, x):
        """x: (B, L, num_generators) signed one-hot. -> (B, n_feats)."""
        B, L, _ = x.shape
        Mi = self.matrix_block(x.reshape(-1, self.num_generators))
        Mi = Mi.reshape(B, L, self.matrix_size, self.matrix_size)
        # float64 for the product/power chain: products of ~50 matrices and
        # their 8th powers overflow float32 long before float64, and a
        # single inf here nan-poisons contrastive training.
        Mi = Mi.to(torch.float64)
        M = Mi[:, 0]
        for i in range(1, L):
            M = torch.matmul(M, Mi[:, i])
        traces, Mp = [], M
        for k in range(self.n_trace_powers):
            traces.append(torch.diagonal(Mp, dim1=-2, dim2=-1).sum(-1))
            if k < self.n_trace_powers - 1:
                Mp = torch.matmul(Mp, M)
        traces = torch.stack(traces, dim=-1)
        # Signed-log squash: power traces of long (possibly stabilized)
        # products overflow float32, and normalize(inf) = nan kills
        # contrastive training. sign(x)*log1p(|x|) is monotone and
        # information-preserving while bounding the dynamic range.
        traces = torch.sign(traces) * torch.log1p(traces.abs())
        traces = torch.nan_to_num(traces, nan=0.0, posinf=90.0, neginf=-90.0)
        _, logdet = torch.linalg.slogdet(M)
        logdet = torch.clamp(torch.nan_to_num(logdet), -50.0, 50.0)
        out = torch.cat([traces, logdet.unsqueeze(-1)], dim=-1)
        return out.to(torch.float32)

    def forward(self, x):
        """-> unit-norm embedding (B, embed_dim)."""
        z = self.proj(self.feat_norm(self.trace_features(x)))
        return F.normalize(z, dim=-1)


def supcon_loss(emb, labels, temperature=0.15):
    """Supervised contrastive loss (Khosla et al. 2020, L^sup_out).

    emb: (N, d) unit-norm; labels: (N,) int -- same label = same knot.
    Anchors with no positive in the batch are skipped.
    """
    N = emb.size(0)
    sim = emb @ emb.t() / temperature                     # (N, N)
    eye = torch.eye(N, dtype=torch.bool, device=emb.device)
    sim = sim.masked_fill(eye, float("-inf"))

    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~eye
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)

    n_pos = pos_mask.sum(dim=1)
    has_pos = n_pos > 0
    if not has_pos.any():
        return emb.sum() * 0.0
    mean_log_prob_pos = (log_prob.masked_fill(~pos_mask, 0.0).sum(dim=1)
                         / n_pos.clamp(min=1))
    return -(mean_log_prob_pos[has_pos]).mean()
