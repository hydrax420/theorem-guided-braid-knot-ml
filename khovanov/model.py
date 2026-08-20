#!/usr/bin/env python3
"""
khovanov/model.py -- Phase 3 architecture.

Three ideas carried over from paper 1 and adapted to a structured target.

**1. A grading-covariant head.** The network predicts the table in the
writhe-normalised frame ``i' = i + n_-``, ``j' = j - n_+ + 2 n_-``, and the
shifts are re-applied analytically from the word's own crossing signs. So
the part of the answer that is pure bookkeeping is computed, not learned.
It also shrinks the target hard: of 779 grid cells, only 224 are ever
nonzero once normalised.

**2. A complete conjugation-invariant readout.** Paper 1's matrix expert
pooled a *truncated* list of power traces, and its own post-mortem found the
truncation to be the bottleneck. Here the expert takes all ``d`` power traces
``Tr(M^k)``, k = 1..d, of the word's matrix product. By Newton's identities
those determine the characteristic polynomial, i.e. the complete conjugacy
invariants of M -- the upgrade paper 1 named as its primary next step.
Because every ``Tr(M^k)`` is exactly conjugation-invariant, this expert is
exactly invariant under conjugation and cyclic rotation of the braid word,
which is a genuine symmetry of Khovanov homology.

**3. A logit-space gate.** Paper 1 found that blending two experts' features
hurt while letting a small gate choose between their separate outputs helped.
Same structure here.

The invariance in (2) is exact and is asserted by a test, not hoped for.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def signed_log(x):
    """Monotone squashing that keeps sign and tames magnitude.

    Power traces of an 18-fold matrix product span many orders of magnitude.
    This is applied elementwise and so preserves the exact conjugation
    invariance of the traces themselves.
    """
    return torch.sign(x) * torch.log1p(x.abs())


class TraceExpert(nn.Module):
    """Matrix-product expert with a complete power-trace readout."""

    def __init__(self, n_generators, dim=8, hidden=256, out_cells=224,
                 parameterisation='orthogonal', init_scaling='fixed'):
        super().__init__()
        self.dim = dim
        self.parameterisation = parameterisation
        self.init_scaling = init_scaling
        self.n_positive = n_generators // 2
        # Parameterise only the positive generators, as matrix exponentials:
        # sigma_i -> exp(A_i) and sigma_i^{-1} -> exp(-A_i).
        #
        # Giving sigma_i and sigma_i^{-1} independent matrices does NOT work.
        # Conjugation invariance needs Tr((M_g M M_g^{-1})^k) = Tr(M^k), which
        # requires the inverse generator to map to the actual matrix inverse;
        # with free parameters it does not, and the invariance test fails
        # outright (measured spread 4.5e-2 against a 1e-4 tolerance).
        # exp(-A) is exactly exp(A)^{-1}, so this also makes the expert
        # invariant to free insertion of a cancelling pair, and guarantees
        # every generator matrix is invertible.
        # A fixed init std does not give comparable models across d: the
        # rotation angle of exp(skew) grows like sqrt(d), so the same 0.05
        # produces angle 0.21 at d=4 and 1.09 at d=64. Measured, that drives
        # the mean |Tr(M^k)|/d from 0.59 down to 0.07, with 47% of traces
        # near zero at d=64 -- the readout is fed noise. 'sqrt' holds the
        # angle fixed at the d=8 value, which is the only width the fixed
        # init happened to place in a workable range.
        std = 0.05 if init_scaling == 'fixed' else 0.05 * math.sqrt(8.0 / dim)
        self.log_generator = nn.Parameter(
            std * torch.randn(self.n_positive, dim, dim))
        self.head = nn.Sequential(
            nn.Linear(dim + 2, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, out_cells),
        )

    def generator_matrices(self):
        raw = self.log_generator
        if self.parameterisation == 'orthogonal':
            # exp of a skew-symmetric matrix is orthogonal, so every
            # eigenvalue has modulus 1 and |Tr(M^k)| <= d at every power.
            #
            # The unconstrained version overflows. The readout needs powers up
            # to M^d, and M is a product of 18 generator matrices with
            # eigenvalues above 1, so ||M^d|| reaches 1.5e21 at d=32 and is
            # inf at d=64 -- both of those runs were NaN from the first epoch.
            # Even d=16 reaches 2.2e8, which is enough to poison gradients.
            # Constraining to the orthogonal group removes the failure mode at
            # every d, and is a defensible prior rather than only numerical
            # hygiene: the braid representations Khovanov homology is built
            # from are unitary in the relevant settings.
            raw = raw - raw.transpose(-2, -1)
        positive = torch.linalg.matrix_exp(raw)
        negative = torch.linalg.matrix_exp(-raw)
        return torch.cat([positive, negative], dim=0)

    def forward(self, tokens, mask, scalars):
        batch, length = tokens.shape
        matrices = self.generator_matrices()[tokens]      # B, L, d, d
        product = torch.eye(self.dim, device=tokens.device)
        product = product.expand(batch, self.dim, self.dim).clone()
        for step in range(length):
            step_matrix = matrices[:, step]
            keep = mask[:, step].view(batch, 1, 1)
            identity = torch.eye(self.dim, device=tokens.device).expand_as(
                step_matrix)
            product = torch.bmm(product,
                                torch.where(keep.bool(), step_matrix, identity))

        # All d power traces: complete conjugacy invariants via Newton.
        traces = []
        power = product
        for _ in range(self.dim):
            traces.append(power.diagonal(dim1=-2, dim2=-1).sum(-1))
            power = torch.bmm(power, product)
        features = signed_log(torch.stack(traces, dim=1))
        return self.head(torch.cat([features, scalars], dim=1))


class LKBExpert(nn.Module):
    """A head over *fixed* Lawrence-Krammer-Bigelow trace features.

    Unlike ``TraceExpert`` there is nothing to learn about the representation:
    the generator matrices come from the LKB formulas, so the Artin relations,
    far commutation and inverses hold by construction rather than by
    optimisation. The features are therefore precomputed once per word and
    this module is only the readout.

    A consequence worth noting: cyclic-rotation augmentation is provably
    useless here, since the features are already invariant to it -- and to
    Artin respelling and free insertion, which the learned expert is not.
    """

    def __init__(self, n_features, hidden=256, out_cells=224):
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(n_features + 2),
            nn.Linear(n_features + 2, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, out_cells),
        )

    def forward(self, features, scalars):
        return self.head(torch.cat([features, scalars], dim=1))


class SequenceExpert(nn.Module):
    """Transformer encoder over the signed generator sequence."""

    def __init__(self, n_generators, d_model=96, layers=3, heads=4,
                 max_len=64, out_cells=224):
        super().__init__()
        self.token = nn.Embedding(n_generators + 1, d_model, padding_idx=0)
        self.position = nn.Embedding(max_len, d_model)
        encoder = nn.TransformerEncoderLayer(
            d_model, heads, 4 * d_model, batch_first=True,
            dropout=0.1, activation='gelu', norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder, layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model + 2),
            nn.Linear(d_model + 2, 4 * d_model), nn.GELU(),
            nn.Linear(4 * d_model, out_cells),
        )

    def forward(self, tokens, mask, scalars):
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        hidden = self.token(tokens + 1) + self.position(positions)[None]
        hidden = self.encoder(hidden, src_key_padding_mask=(mask == 0))
        pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        return self.head(torch.cat([pooled, scalars], dim=1))


class GatedKhovanovNet(nn.Module):
    """Two experts and a per-sample gate over their outputs.

    Outputs nonnegative cell dimensions in the normalised frame. The gate is
    computed from the sequence expert's own summary and mixes the two experts'
    predictions, rather than their features -- paper 1 found feature blending
    made things worse while output gating beat both experts.
    """

    def __init__(self, n_generators, out_cells=224, dim=8, d_model=96,
                 layers=3, experts='both', parameterisation='orthogonal',
                 init_scaling='fixed', n_lkb_features=60):
        super().__init__()
        if experts not in ('both', 'trace', 'sequence', 'lkb'):
            raise ValueError(f'unknown experts setting: {experts}')
        self.experts = experts
        # Each expert emits two channels per cell: a support logit and a
        # magnitude, hence 2 * out_cells.
        wide = 2 * out_cells
        self.trace = (TraceExpert(n_generators, dim=dim, out_cells=wide,
                                  parameterisation=parameterisation,
                                  init_scaling=init_scaling)
                      if experts in ('both', 'trace') else None)
        self.sequence = (SequenceExpert(n_generators, d_model=d_model,
                                        layers=layers, out_cells=wide)
                         if experts in ('both', 'sequence') else None)
        self.lkb = (LKBExpert(n_lkb_features, out_cells=wide)
                    if experts == 'lkb' else None)
        self.gate = (nn.Sequential(nn.Linear(2 + 2 * wide, 64), nn.GELU(),
                                   nn.Linear(64, 1))
                     if experts == 'both' else None)

    def forward(self, tokens, mask, scalars, features=None):
        # Single-expert ablations bypass the gate entirely rather than
        # feeding it a constant, so the ablated model is genuinely the one
        # expert and not the fusion with a dead input.
        if self.experts == 'lkb':
            if features is None:
                raise ValueError('lkb expert requires precomputed features')
            mixed = trace_out = self.lkb(features, scalars)
            sequence_out = trace_out
            weight = torch.ones(scalars.shape[0], 1, device=scalars.device)
        elif self.experts == 'trace':
            mixed = trace_out = self.trace(tokens, mask, scalars)
            sequence_out = trace_out
            weight = torch.ones(tokens.shape[0], 1, device=tokens.device)
        elif self.experts == 'sequence':
            mixed = sequence_out = self.sequence(tokens, mask, scalars)
            trace_out = sequence_out
            weight = torch.zeros(tokens.shape[0], 1, device=tokens.device)
        else:
            trace_out = self.trace(tokens, mask, scalars)
            sequence_out = self.sequence(tokens, mask, scalars)
            weight = torch.sigmoid(
                self.gate(torch.cat([scalars, trace_out, sequence_out], dim=1)))
            mixed = weight * trace_out + (1 - weight) * sequence_out

        def split(raw):
            # First half: is this cell in the support. Second half: how big.
            #
            # Regressing the counts directly does not work here. About 96% of
            # grid cells are zero for any given knot, so plain L1 on counts is
            # minimised by predicting zero everywhere -- which is exactly what
            # it did: support F1 0.000 after two epochs. Separating "which
            # cells are occupied" from "how much is in them" lets the support
            # head be class-balanced while the magnitude head sees only the
            # cells that actually carry homology.
            half = raw.shape[1] // 2
            return raw[:, :half], torch.nn.functional.softplus(raw[:, half:])

        support, magnitude = split(mixed)
        trace_support, trace_magnitude = split(trace_out)
        seq_support, seq_magnitude = split(sequence_out)
        return {
            'support_logit': support,
            'magnitude': magnitude,
            'expected': torch.sigmoid(support) * magnitude,
            'trace': (trace_support, trace_magnitude),
            'sequence': (seq_support, seq_magnitude),
            'gate': weight.squeeze(-1),
        }


def euler_signs(cell_index_i, n_minus, device):
    """(-1)^i for each cell.

    In the raw frame the cell index *is* the homological grading, so the sign
    is (-1)^i and ``n_minus`` is not needed -- pass None. In the normalised
    frame the raw grading is i = i' - n_-, so the sign picks up a per-row
    factor (-1)^{n_-}.
    """
    parity = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in cell_index_i],
                          device=device)
    if n_minus is None:
        return parity.unsqueeze(0)
    row_sign = torch.where(n_minus % 2 == 0, 1.0, -1.0).unsqueeze(1)
    return parity.unsqueeze(0) * row_sign


def euler_consistency_loss(prediction, target, cell_i, cell_j, n_minus,
                           n_quantum):
    """L1 between the predicted and true graded Euler characteristics.

    Khovanov homology decategorifies to the Jones polynomial, so the
    alternating column sums of the table are not free parameters -- they are
    pinned by an invariant the model should respect. Penalising the mismatch
    is auxiliary supervision now; the same quantity is what makes a
    prediction checkable without ground truth later, since a table whose
    Euler characteristic is not (q + q^-1) times a Laurent polynomial is
    provably wrong.
    """
    signs = euler_signs(cell_i, n_minus, prediction.device)
    index = torch.as_tensor(cell_j, device=prediction.device)
    batch = prediction.shape[0]

    def collapse(values):
        out = torch.zeros(batch, n_quantum, device=prediction.device)
        return out.index_add(1, index, values * signs)

    return (collapse(prediction) - collapse(target)).abs().mean()
