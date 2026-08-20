"""
Tests for the Phase 3 architecture.

The load-bearing claim is that the trace expert is *exactly* invariant under
conjugation and cyclic rotation of the braid word -- a genuine symmetry of
Khovanov homology. Paper 1's whole thesis was that building a symmetry in
beats learning it, so the invariance is asserted here rather than assumed.
"""

import torch

from khovanov.model import (
    GatedKhovanovNet,
    TraceExpert,
    euler_consistency_loss,
)
from khovanov.train import encode


MAX_GEN = 4
MAX_LEN = 18


def make_batch(words):
    tokens = torch.zeros(len(words), MAX_LEN, dtype=torch.long)
    mask = torch.zeros(len(words), MAX_LEN)
    for k, word in enumerate(words):
        t, m = encode(word, MAX_GEN, MAX_LEN)
        tokens[k] = torch.from_numpy(t)
        mask[k] = torch.from_numpy(m)
    scalars = torch.zeros(len(words), 2)
    return tokens, mask, scalars


def test_trace_expert_is_cyclic_invariant():
    """Rotating the word must not change the trace expert's output at all."""
    torch.manual_seed(0)
    expert = TraceExpert(2 * MAX_GEN, dim=6, out_cells=12).eval()
    word = [1, -2, 3, 1, -4, 2, -1, 3]
    rotations = [word[i:] + word[:i] for i in range(len(word))]
    tokens, mask, scalars = make_batch(rotations)
    with torch.no_grad():
        out = expert(tokens, mask, scalars)
    spread = (out - out[0]).abs().max().item()
    assert spread < 1e-4, f'cyclic invariance broken, spread {spread}'


def test_trace_expert_is_conjugation_invariant():
    """w and g w g^-1 close to the same knot, so must give the same output."""
    torch.manual_seed(0)
    expert = TraceExpert(2 * MAX_GEN, dim=6, out_cells=12).eval()
    word = [1, -2, 3, 1, -4, 2]
    conjugates = [word] + [[g] + word + [-g] for g in (1, -1, 2, 3, -4)]
    # Pad to equal length is handled by the mask; compare against the base.
    tokens, mask, scalars = make_batch(conjugates)
    with torch.no_grad():
        out = expert(tokens, mask, scalars)
    spread = (out - out[0]).abs().max().item()
    assert spread < 1e-4, f'conjugation invariance broken, spread {spread}'


def test_trace_expert_is_not_trivially_constant():
    """Invariance must not be achieved by ignoring the input."""
    torch.manual_seed(0)
    expert = TraceExpert(2 * MAX_GEN, dim=6, out_cells=12).eval()
    tokens, mask, scalars = make_batch([[1, 1, 1, 1], [1, -2, 3, -4]])
    with torch.no_grad():
        out = expert(tokens, mask, scalars)
    assert (out[0] - out[1]).abs().max().item() > 1e-3


def test_full_model_shapes_and_nonnegativity():
    """The two-head contract: a support logit and a nonnegative magnitude."""
    torch.manual_seed(0)
    model = GatedKhovanovNet(2 * MAX_GEN, out_cells=20, dim=6,
                             d_model=32, layers=1).eval()
    tokens, mask, scalars = make_batch([[1, -2, 3], [2, 2, -1, 4]])
    with torch.no_grad():
        out = model(tokens, mask, scalars)
    assert out['support_logit'].shape == (2, 20)
    assert out['magnitude'].shape == (2, 20)
    assert (out['magnitude'] >= 0).all()
    assert out['expected'].shape == (2, 20)
    assert (out['expected'] >= 0).all()
    assert out['gate'].shape == (2,)
    assert ((out['gate'] >= 0) & (out['gate'] <= 1)).all()
    for expert in ('trace', 'sequence'):
        support, magnitude = out[expert]
        assert support.shape == (2, 20)
        assert magnitude.shape == (2, 20)
        assert (magnitude >= 0).all()


def test_ablation_modes_drop_the_other_expert():
    """A single-expert ablation must actually remove the other expert.

    Otherwise the "ablation" is the full fusion with one input held constant,
    which is a different and much weaker claim.
    """
    both = GatedKhovanovNet(2 * MAX_GEN, out_cells=10, dim=6, d_model=32,
                            layers=1, experts='both')
    trace_only = GatedKhovanovNet(2 * MAX_GEN, out_cells=10, dim=6,
                                  d_model=32, layers=1, experts='trace')
    sequence_only = GatedKhovanovNet(2 * MAX_GEN, out_cells=10, dim=6,
                                     d_model=32, layers=1, experts='sequence')
    assert trace_only.sequence is None and trace_only.gate is None
    assert sequence_only.trace is None and sequence_only.gate is None
    size = lambda m: sum(p.numel() for p in m.parameters())
    assert size(trace_only) < size(both)
    assert size(sequence_only) < size(both)


def test_ablation_modes_still_produce_valid_output():
    torch.manual_seed(0)
    tokens, mask, scalars = make_batch([[1, -2, 3], [2, -1, 4, 4]])
    for mode in ('trace', 'sequence'):
        model = GatedKhovanovNet(2 * MAX_GEN, out_cells=10, dim=6,
                                 d_model=32, layers=1, experts=mode).eval()
        with torch.no_grad():
            out = model(tokens, mask, scalars)
        assert out['support_logit'].shape == (2, 10)
        assert (out['magnitude'] >= 0).all()
        expected_gate = 1.0 if mode == 'trace' else 0.0
        assert torch.allclose(out['gate'],
                              torch.full((2,), expected_gate))


def test_trace_only_ablation_keeps_cyclic_invariance():
    """The ablation must not quietly lose the architecture's symmetry."""
    torch.manual_seed(0)
    model = GatedKhovanovNet(2 * MAX_GEN, out_cells=10, dim=6, d_model=32,
                             layers=1, experts='trace').eval()
    word = [1, -2, 3, 1, -4, 2]
    rotations = [word[i:] + word[:i] for i in range(len(word))]
    tokens, mask, scalars = make_batch(rotations)
    with torch.no_grad():
        out = model(tokens, mask, scalars)['support_logit']
    assert (out - out[0]).abs().max().item() < 1e-4


def test_euler_loss_is_zero_on_exact_prediction():
    target = torch.tensor([[1.0, 1.0, 2.0], [0.0, 3.0, 1.0]])
    cell_i = [0, 1, 2]
    cell_j = [0, 0, 1]
    n_minus = torch.tensor([1, 2])
    loss = euler_consistency_loss(target, target, cell_i, cell_j, n_minus, 2)
    assert loss.item() == 0.0


def test_euler_loss_ignores_sign_cancelling_errors_but_catches_others():
    """The loss sees the alternating column sums, which is the point.

    Two errors that cancel within a column leave the Euler characteristic
    unchanged and are invisible here -- correctly, since that is exactly the
    constraint being enforced. An error that shifts a column sum must show up.
    """
    cell_i = [0, 1]          # same quantum column, opposite signs
    cell_j = [0, 0]
    n_minus = torch.tensor([0])
    target = torch.tensor([[1.0, 1.0]])
    cancelling = torch.tensor([[2.0, 2.0]])     # both up: sum unchanged
    shifting = torch.tensor([[2.0, 1.0]])       # sum changes
    assert euler_consistency_loss(cancelling, target, cell_i, cell_j,
                                  n_minus, 1).item() == 0.0
    assert euler_consistency_loss(shifting, target, cell_i, cell_j,
                                  n_minus, 1).item() > 0.0


def test_raw_frame_is_invariant_under_the_moves_that_shift_normalised():
    """Conjugation and free-pair insertion translate the normalised frame.

    Both add one positive and one negative crossing, so n_+ and n_- each rise
    by one and the normalised table moves by (1,1) while the raw table -- the
    actual knot invariant -- does not. A model with exactly invariant features
    therefore cannot be right on both spellings while predicting normalised,
    which is why invariance experiments must use the raw frame.
    """
    from khovanov.metrics import to_normalised, to_raw
    kh = [[0, 1, 1], [2, 5, 1]]
    base_raw = to_raw(kh)
    base_norm = to_normalised(kh, n_plus=3, n_minus=1)
    # same closure, one conjugation or free pair later: n_+ and n_- both +1
    after_norm = to_normalised(kh, n_plus=4, n_minus=2)

    assert to_raw(kh) == base_raw                      # raw unmoved
    assert after_norm != base_norm                     # normalised moved
    assert set(after_norm) == {(i + 1, j + 1) for i, j in base_norm}


def test_euler_signs_need_no_row_factor_in_the_raw_frame():
    from khovanov.model import euler_signs
    raw = euler_signs([0, 1, 2], None, torch.device('cpu'))
    assert raw.shape == (1, 3)
    assert raw.tolist() == [[1.0, -1.0, 1.0]]
    normalised = euler_signs([0, 1, 2], torch.tensor([1]), torch.device('cpu'))
    assert normalised.tolist() == [[-1.0, 1.0, -1.0]]
