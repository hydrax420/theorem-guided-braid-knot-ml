"""Exact references, parametrized models, audits, and rung registry."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from .core import (
    ExactReference,
    ParametrizedModel,
    RungConfig,
    RungDefinition,
    TargetSpec,
)


KASSEL_TURAEV_URL = (
    "https://web.math.ucsb.edu/~bigelow/books/kasselturaev.pdf")
KRAMMER_URL = "https://arxiv.org/pdf/math/0405198"
BIGELOW_URL = "https://arxiv.org/pdf/math/0005038"
BIGELOW_ERRATA_URL = "https://web.math.ucsb.edu/~bigelow/publications/"


def _parameter(config, name):
    parameters = dict(config.parameter_values)
    if name not in parameters:
        raise KeyError(f"rung {config.key} has no parameter {name}")
    return float(parameters[name])


class IntegerReference(ExactReference):
    def __init__(self, index):
        if index != 2:
            raise ValueError("the integer rung is B2 only")

    def evaluate(self, encoded_words):
        return np.sign(encoded_words).sum(axis=1, dtype=np.int64)[:, None]

    def metadata(self):
        return {
            "implementation": "numpy_integer_exponent_sum",
            "group": "B2_isomorphic_to_Z",
        }


class IntegerParameterizedModel(ParametrizedModel):
    def __init__(self, index, generator_image=1.0):
        super().__init__()
        if index != 2:
            raise ValueError("the integer rung is B2 only")
        self.generator_image = nn.Parameter(torch.tensor(
            float(generator_image), dtype=torch.float64))

    def forward(self, encoded_words):
        return (
            torch.sign(encoded_words).sum(dim=1, dtype=torch.float64)
            * self.generator_image)[:, None]

    def metadata(self):
        return {
            "implementation": "torch_learnable_generator_image",
            "generator_image": float(self.generator_image.detach().item()),
            "output_dimension": 1,
        }


def _integer_audit(config):
    model = IntegerParameterizedModel(2, _parameter(config, "generator_image"))
    words = torch.tensor([[1, -1, 1], [-1, -1, 1]], dtype=torch.long)
    output = model(words).detach().numpy().ravel()
    expected = np.asarray([1.0, -1.0])
    error = float(np.max(np.abs(output - expected)))
    return {
        "group_isomorphism": "B2 ~= Z",
        "free_inverse_cancellation_error": error,
        "passed": error == 0.0,
    }


class PermutationReference(ExactReference):
    """Reference by direct adjacent transpositions of permutation values."""

    def __init__(self, index):
        self.index = int(index)

    def evaluate(self, encoded_words):
        encoded_words = np.asarray(encoded_words, dtype=np.int64)
        permutation = np.broadcast_to(
            np.arange(self.index, dtype=np.int64),
            (len(encoded_words), self.index)).copy()
        for position in range(encoded_words.shape[1]):
            generator = np.abs(encoded_words[:, position]) - 1
            active = generator >= 0
            if not active.any():
                continue
            for row in np.flatnonzero(active):
                left = int(generator[row])
                values = permutation[row]
                left_mask = values == left
                right_mask = values == left + 1
                values[left_mask] = left + 1
                values[right_mask] = left
        return permutation

    def metadata(self):
        return {
            "implementation": "numpy_direct_adjacent_value_swaps",
            "output": f"permutation_vector_length_{self.index}",
        }


class PermutationParameterizedModel(ParametrizedModel):
    """Model by products of exact adjacent permutation matrices."""

    def __init__(self, index):
        super().__init__()
        self.index = int(index)
        generators = []
        for generator in range(self.index - 1):
            matrix = torch.eye(self.index, dtype=torch.float64)
            matrix[generator, generator] = 0.0
            matrix[generator + 1, generator + 1] = 0.0
            matrix[generator, generator + 1] = 1.0
            matrix[generator + 1, generator] = 1.0
            generators.append(matrix)
        self.register_buffer("generators", torch.stack(generators))

    def forward(self, encoded_words):
        encoded_words = encoded_words.to(dtype=torch.long)
        batch = encoded_words.shape[0]
        matrix = torch.eye(
            self.index, dtype=torch.float64,
            device=encoded_words.device).expand(batch, -1, -1).clone()
        generators = self.generators.to(encoded_words.device)
        identity = torch.eye(
            self.index, dtype=torch.float64,
            device=encoded_words.device).expand(batch, -1, -1)
        for position in range(encoded_words.shape[1]):
            token = encoded_words[:, position]
            active = token != 0
            safe_index = torch.clamp(torch.abs(token) - 1, min=0)
            step = generators[safe_index]
            step = torch.where(active[:, None, None], step, identity)
            matrix = matrix @ step
        return torch.argmax(matrix, dim=-1).to(torch.int64)

    def metadata(self):
        return {
            "implementation": "torch_exact_adjacent_permutation_matrices",
            "output_dimension": self.index,
            "trainable_parameters": 0,
        }


def _permutation_audit(config):
    maximum_residual = 0.0
    rows = []
    for index in config.indices:
        model = PermutationParameterizedModel(index)
        generators = model.generators
        identity = torch.eye(index, dtype=torch.float64)
        local = 0.0
        for left in range(index - 1):
            local = max(local, float(torch.linalg.matrix_norm(
                generators[left] @ generators[left] - identity).item()))
        for left in range(index - 2):
            right = left + 1
            local = max(local, float(torch.linalg.matrix_norm(
                generators[left] @ generators[right] @ generators[left]
                - generators[right] @ generators[left]
                @ generators[right]).item()))
        for left in range(index - 1):
            for right in range(left + 2, index - 1):
                local = max(local, float(torch.linalg.matrix_norm(
                    generators[left] @ generators[right]
                    - generators[right] @ generators[left]).item()))
        rows.append({"braid_index": index, "maximum_residual": local})
        maximum_residual = max(maximum_residual, local)
    return {
        "rows": rows,
        "maximum_relation_involution_residual": maximum_residual,
        "passed": maximum_residual == 0.0,
    }


def _reference_reduced_burau_generators(index, q):
    """Derive project-convention generators via unreduced Burau quotient.

    Kassel--Turaev use U_i with block [[1-t,t],[1,0]], conjugate by the
    cumulative-column basis C, and take the top-left reduced block.  The
    project convention is the transpose of that reduced action.
    """
    index = int(index)
    q = complex(q)
    if index == 2:
        return (np.asarray([[-q]], dtype=np.complex128),)
    cumulative_basis = np.triu(np.ones(
        (index, index), dtype=np.complex128))
    inverse_basis = np.linalg.inv(cumulative_basis)
    generators = []
    for generator in range(index - 1):
        unreduced = np.eye(index, dtype=np.complex128)
        unreduced[generator:generator + 2,
                  generator:generator + 2] = np.asarray([
                      [1.0 - q, q], [1.0, 0.0]], dtype=np.complex128)
        conjugated = inverse_basis @ unreduced @ cumulative_basis
        reduced = conjugated[:index - 1, :index - 1]
        generators.append(reduced.T.copy())
    return tuple(generators)


def _numpy_lookup(generators):
    dimension = generators[0].shape[0]
    offset = len(generators)
    lookup = np.empty(
        (2 * offset + 1, dimension, dimension), dtype=generators[0].dtype)
    lookup[offset] = np.eye(dimension, dtype=generators[0].dtype)
    for position, generator in enumerate(generators, start=1):
        lookup[offset + position] = generator
        lookup[offset - position] = np.linalg.inv(generator)
    return lookup


def _numpy_running_matrix_features(encoded_words, lookup, complex_output=True):
    encoded_words = np.asarray(encoded_words, dtype=np.int64)
    batch = len(encoded_words)
    dimension = lookup.shape[-1]
    offset = (lookup.shape[0] - 1) // 2
    matrix = np.broadcast_to(
        np.eye(dimension, dtype=lookup.dtype),
        (batch, dimension, dimension)).copy()
    log_scale = np.zeros(batch, dtype=np.float64)
    for position in range(encoded_words.shape[1]):
        token = encoded_words[:, position]
        active = token != 0
        if not active.any():
            continue
        product = matrix @ lookup[token + offset]
        norm = np.linalg.norm(product, ord="fro", axis=(1, 2))
        matrix[active] = product[active] / norm[active, None, None]
        log_scale[active] += np.log(norm[active])
    if complex_output:
        return np.concatenate((
            matrix.real.reshape(batch, -1),
            matrix.imag.reshape(batch, -1),
            log_scale[:, None]), axis=1)
    return np.concatenate((matrix.reshape(batch, -1), log_scale[:, None]),
                          axis=1)


class BurauReference(ExactReference):
    def __init__(self, index, theta):
        self.index = int(index)
        self.theta = float(theta)
        self.q = complex(math.cos(theta), math.sin(theta))
        self.generators = _reference_reduced_burau_generators(
            self.index, self.q)
        self.lookup = _numpy_lookup(self.generators)

    def evaluate(self, encoded_words):
        return _numpy_running_matrix_features(
            encoded_words, self.lookup, complex_output=True)

    def metadata(self):
        return {
            "implementation": (
                "numpy_unreduced_Burau_then_cumulative_basis_quotient_"
                "and_transpose"),
            "matrix_dimension": self.index - 1,
            "q_real": self.q.real,
            "q_imag": self.q.imag,
            "normalization": "per_letter_frobenius_plus_log_scale",
        }


class BurauParameterizedModel(ParametrizedModel):
    """Direct source-verified reduced blocks with learnable unit-circle q."""

    def __init__(self, index, theta):
        super().__init__()
        self.index = int(index)
        self.theta = nn.Parameter(torch.tensor(float(theta), dtype=torch.float64))

    @property
    def q(self):
        return torch.exp(torch.complex(
            torch.zeros_like(self.theta), self.theta)).to(torch.complex128)

    def generator_matrices(self):
        dimension = self.index - 1
        q = self.q
        if self.index == 2:
            return (-q).reshape(1, 1, 1)
        generators = []
        for generator in range(self.index - 1):
            matrix = torch.eye(
                dimension, dtype=torch.complex128, device=q.device)
            if generator == 0:
                matrix[0, 0] = -q
                matrix[0, 1] = 1.0
            elif generator == self.index - 2:
                matrix[-1, -2] = q
                matrix[-1, -1] = -q
            else:
                matrix[generator, generator - 1] = q
                matrix[generator, generator] = -q
                matrix[generator, generator + 1] = 1.0
            generators.append(matrix)
        return torch.stack(generators)

    def _lookup(self):
        generators = self.generator_matrices()
        dimension = self.index - 1
        identity = torch.eye(
            dimension, dtype=torch.complex128, device=self.theta.device)
        rows = []
        for token in range(-(self.index - 1), self.index):
            if token < 0:
                rows.append(torch.linalg.inv(generators[-token - 1]))
            elif token == 0:
                rows.append(identity)
            else:
                rows.append(generators[token - 1])
        return torch.stack(rows)

    def forward(self, encoded_words):
        encoded_words = encoded_words.to(device=self.theta.device,
                                         dtype=torch.long)
        batch = encoded_words.shape[0]
        dimension = self.index - 1
        lookup = self._lookup()
        offset = self.index - 1
        matrix = torch.eye(
            dimension, dtype=torch.complex128,
            device=encoded_words.device).expand(batch, -1, -1).clone()
        log_scale = torch.zeros(
            batch, dtype=torch.float64, device=encoded_words.device)
        for position in range(encoded_words.shape[1]):
            token = encoded_words[:, position]
            active = token != 0
            if not bool(active.any()):
                continue
            product = matrix @ lookup[token + offset]
            norm = torch.linalg.matrix_norm(
                product, ord="fro", dim=(-2, -1))
            matrix = torch.where(
                active[:, None, None], product / norm[:, None, None], matrix)
            log_scale = log_scale + torch.where(
                active, torch.log(norm), torch.zeros_like(norm))
        return torch.cat((
            matrix.real.reshape(batch, -1),
            matrix.imag.reshape(batch, -1),
            log_scale[:, None]), dim=1)

    def metadata(self):
        q = self.q.detach()
        return {
            "implementation": (
                "torch_direct_Kassel_Turaev_transposed_boundary_interior_"
                "reduced_blocks"),
            "matrix_dimension": self.index - 1,
            "learnable_parameters": ["theta"],
            "q_real": float(q.real.item()),
            "q_imag": float(q.imag.item()),
            "normalization": "per_letter_frobenius_plus_log_scale",
        }


def _burau_audit(config):
    theta = _parameter(config, "theta")
    maximum_generator_error = 0.0
    maximum_relation_residual = 0.0
    maximum_inverse_residual = 0.0
    maximum_determinant_error = 0.0
    rows = []
    for index in config.indices:
        reference = BurauReference(index, theta)
        model = BurauParameterizedModel(index, theta)
        generators = model.generator_matrices().detach().numpy()
        generator_error = max(float(np.linalg.norm(
            generators[position] - reference.generators[position]))
            for position in range(index - 1))
        identity = np.eye(index - 1, dtype=np.complex128)
        relation = 0.0
        inverse = 0.0
        determinant = 0.0
        q = reference.q
        for position, generator in enumerate(generators):
            inverse = max(inverse, float(np.linalg.norm(
                generator @ np.linalg.inv(generator) - identity)))
            determinant = max(determinant, float(abs(
                np.linalg.det(generator) + q)))
            if position + 1 < len(generators):
                left, right = generator, generators[position + 1]
                relation = max(relation, float(np.linalg.norm(
                    left @ right @ left - right @ left @ right)))
            for far in range(position + 2, len(generators)):
                relation = max(relation, float(np.linalg.norm(
                    generator @ generators[far]
                    - generators[far] @ generator)))
        rows.append({
            "braid_index": index,
            "matrix_dimension": index - 1,
            "generator_reference_error": generator_error,
            "maximum_relation_residual": relation,
            "maximum_inverse_residual": inverse,
            "maximum_determinant_error": determinant,
            "generator_types": (
                ["B2_scalar"] if index == 2 else
                ["left_boundary", *(["interior"] * max(index - 3, 0)),
                 "right_boundary"]),
        })
        maximum_generator_error = max(
            maximum_generator_error, generator_error)
        maximum_relation_residual = max(
            maximum_relation_residual, relation)
        maximum_inverse_residual = max(maximum_inverse_residual, inverse)
        maximum_determinant_error = max(
            maximum_determinant_error, determinant)
    maximum = max(
        maximum_generator_error, maximum_relation_residual,
        maximum_inverse_residual, maximum_determinant_error)
    return {
        "source_convention": (
            "transpose of Kassel--Turaev Theorem 3.9 reduced matrices"),
        "independent_reference_construction": (
            "unreduced Burau -> cumulative basis quotient -> transpose"),
        "rows": rows,
        "maximum_generator_reference_error": maximum_generator_error,
        "maximum_relation_residual": maximum_relation_residual,
        "maximum_inverse_residual": maximum_inverse_residual,
        "maximum_determinant_error": maximum_determinant_error,
        "passed": maximum < 1e-11,
    }


def _lkb_basis(index):
    return tuple(
        (left, right)
        for left in range(1, index + 1)
        for right in range(left + 1, index + 1))


def _reference_lkb_v_generators(index, q, t):
    """Bigelow Theorem 4.1 in its standard-fork ``v_ij`` basis.

    Bigelow's parameter called ``t`` has the opposite sign to Krammer's
    Section-3 convention used by the model, so ``bigelow_t = -t`` here.  The
    corrected Theorem-4.1 sign is used in the penultimate branch; Bigelow's
    author errata explicitly flags the sign error in the printed theorem.
    This construction is deliberately independent of the model's seven
    Krammer ``x_ij`` branches.
    """
    basis = _lkb_basis(index)
    location = {pair: position for position, pair in enumerate(basis)}
    dimension = len(basis)
    bigelow_t = -float(t)
    generators = []
    for k in range(1, index):
        matrix = np.zeros((dimension, dimension), dtype=np.float64)
        for column, (left, right) in enumerate(basis):
            if k not in {left - 1, left, right - 1, right}:
                terms = [((left, right), 1.0)]
            elif k == left - 1:
                terms = [
                    ((k, right), q),
                    ((k, left), q ** 2 - q),
                    ((left, right), 1.0 - q),
                ]
            elif k == left and k != right - 1:
                terms = [((left + 1, right), 1.0)]
            elif k == right - 1 and k != left:
                terms = [
                    ((left, k), q),
                    ((left, right), 1.0 - q),
                    ((k, right), -(q ** 2 - q) * bigelow_t),
                ]
            elif k == right:
                terms = [((left, right + 1), 1.0)]
            elif k == left == right - 1:
                terms = [
                    ((left, right), -bigelow_t * q ** 2),
                ]
            else:
                raise AssertionError("Bigelow generator cases are incomplete")
            for pair, coefficient in terms:
                matrix[location[pair], column] += coefficient
        generators.append(matrix)
    return tuple(generators)


def _reference_lkb_generators(index, q, t):
    """Independently derive Krammer-basis generators from Bigelow's action.

    The lower-triangular coordinate alignment is derived by equating the two
    published generator actions.  For Bigelow's standard fork ``v_ij``, its
    column in Krammer coordinates is

    ``q^(2(i-1)) * (q^(j-i-1) x_ij
       + (1-q) sum_{i<k<j} q^(k-i-1) x_ik)``.

    If ``S`` stores those columns, an action ``B`` in Bigelow's basis becomes
    ``S @ B @ inv(S)`` in the model's basis.  This reference never calls or
    reuses the model's seven-case generator constructor.
    """
    basis = _lkb_basis(index)
    location = {pair: position for position, pair in enumerate(basis)}
    change = np.zeros((len(basis), len(basis)), dtype=np.float64)
    for column, (left, right) in enumerate(basis):
        scale = q ** (2 * (left - 1))
        change[location[(left, right)], column] = (
            scale * q ** (right - left - 1))
        for middle in range(left + 1, right):
            change[location[(left, middle)], column] = (
                scale * (1.0 - q) * q ** (middle - left - 1))
    inverse_change = np.linalg.inv(change)
    return tuple(
        change @ generator @ inverse_change
        for generator in _reference_lkb_v_generators(index, q, t))


class LKBReference(ExactReference):
    def __init__(self, index, q, t):
        self.index = int(index)
        self.q = float(q)
        self.t = float(t)
        self.generators = _reference_lkb_generators(
            self.index, self.q, self.t)
        self.lookup = _numpy_lookup(self.generators)

    def evaluate(self, encoded_words):
        return _numpy_running_matrix_features(
            encoded_words, self.lookup, complex_output=False)

    def metadata(self):
        dimension = self.index * (self.index - 1) // 2
        return {
            "implementation": (
                "numpy_Bigelow_Theorem_4_1_standard_fork_action_then_"
                "Krammer_triangular_basis_change"),
            "matrix_dimension": dimension,
            "q": self.q,
            "t": self.t,
            "normalization": "per_letter_frobenius_plus_log_scale",
            "faithfulness_scope": (
                "symbolic LKB representation; numeric specialization is a "
                "fidelity smoke test, not a proof of injectivity"),
        }


class LKBParameterizedModel(ParametrizedModel):
    def __init__(self, index, q, t):
        super().__init__()
        self.index = int(index)
        self.q = nn.Parameter(torch.tensor(float(q), dtype=torch.float64))
        self.t = nn.Parameter(torch.tensor(float(t), dtype=torch.float64))
        self.basis = _lkb_basis(self.index)
        self.location = {
            pair: position for position, pair in enumerate(self.basis)}

    def generator_matrices(self):
        dimension = len(self.basis)
        generators = []
        q, t = self.q, self.t
        for k in range(1, self.index):
            columns = []
            for i, j in self.basis:
                column = torch.zeros(
                    dimension, dtype=torch.float64, device=q.device)
                if i == k and j == k + 1:
                    column[self.location[(k, k + 1)]] = t * q ** 2
                elif j == k and i < k:
                    column[self.location[(i, k)]] = 1.0 - q
                    column[self.location[(i, k + 1)]] = q
                elif j == k + 1 and i < k:
                    column[self.location[(i, k)]] = 1.0
                    column[self.location[(k, k + 1)]] = (
                        t * q ** (k - i + 1) * (q - 1.0))
                elif i == k and j > k + 1:
                    column[self.location[(k, k + 1)]] = t * q * (q - 1.0)
                    column[self.location[(k + 1, j)]] = q
                elif i == k + 1 and j > k + 1:
                    column[self.location[(k, j)]] = 1.0
                    column[self.location[(k + 1, j)]] = 1.0 - q
                elif i < j < k or k + 1 < i < j:
                    column[self.location[(i, j)]] = 1.0
                elif i < k < k + 1 < j:
                    column[self.location[(i, j)]] = 1.0
                    column[self.location[(k, k + 1)]] = (
                        t * q ** (k - i) * (q - 1.0) ** 2)
                else:
                    raise AssertionError(
                        "Krammer generator cases are incomplete")
                columns.append(column)
            generators.append(torch.stack(columns, dim=1))
        return torch.stack(generators)

    def _lookup(self):
        generators = self.generator_matrices()
        dimension = len(self.basis)
        identity = torch.eye(
            dimension, dtype=torch.float64, device=self.q.device)
        rows = []
        for token in range(-(self.index - 1), self.index):
            if token < 0:
                rows.append(torch.linalg.inv(generators[-token - 1]))
            elif token == 0:
                rows.append(identity)
            else:
                rows.append(generators[token - 1])
        return torch.stack(rows)

    def forward(self, encoded_words):
        encoded_words = encoded_words.to(device=self.q.device, dtype=torch.long)
        batch = encoded_words.shape[0]
        dimension = len(self.basis)
        lookup = self._lookup()
        offset = self.index - 1
        matrix = torch.eye(
            dimension, dtype=torch.float64,
            device=encoded_words.device).expand(batch, -1, -1).clone()
        log_scale = torch.zeros(
            batch, dtype=torch.float64, device=encoded_words.device)
        for position in range(encoded_words.shape[1]):
            token = encoded_words[:, position]
            active = token != 0
            if not bool(active.any()):
                continue
            product = matrix @ lookup[token + offset]
            norm = torch.linalg.matrix_norm(
                product, ord="fro", dim=(-2, -1))
            matrix = torch.where(
                active[:, None, None], product / norm[:, None, None], matrix)
            log_scale = log_scale + torch.where(
                active, torch.log(norm), torch.zeros_like(norm))
        return torch.cat((matrix.reshape(batch, -1), log_scale[:, None]), dim=1)

    def metadata(self):
        dimension = len(self.basis)
        return {
            "implementation": "torch_Krammer_2002_section_3_seven_cases",
            "matrix_dimension": dimension,
            "learnable_parameters": ["q", "t"],
            "q": float(self.q.detach().item()),
            "t": float(self.t.detach().item()),
            "normalization": "per_letter_frobenius_plus_log_scale",
            "faithfulness_scope": (
                "symbolic LKB representation; numeric specialization is a "
                "fidelity smoke test, not a proof of injectivity"),
        }


def _lkb_audit(config):
    q = _parameter(config, "q")
    t = _parameter(config, "t")
    maximum_generator_error = 0.0
    maximum_relation = 0.0
    maximum_inverse = 0.0
    maximum_reference_relation = 0.0
    maximum_reference_inverse = 0.0
    rows = []
    for index in config.indices:
        reference = LKBReference(index, q, t)
        standard_fork_generators = _reference_lkb_v_generators(index, q, t)
        model = LKBParameterizedModel(index, q, t)
        generators = model.generator_matrices().detach().numpy()
        dimension = index * (index - 1) // 2
        generator_error = max(float(np.linalg.norm(
            generators[position] - reference.generators[position]))
            for position in range(index - 1))
        identity = np.eye(dimension)
        relation = 0.0
        inverse = 0.0
        reference_relation = 0.0
        reference_inverse = 0.0
        for position, generator in enumerate(generators):
            inverse = max(inverse, float(np.linalg.norm(
                generator @ np.linalg.inv(generator) - identity)))
            if position + 1 < len(generators):
                left, right = generator, generators[position + 1]
                relation = max(relation, float(np.linalg.norm(
                    left @ right @ left - right @ left @ right)))
            for far in range(position + 2, len(generators)):
                relation = max(relation, float(np.linalg.norm(
                    generator @ generators[far]
                    - generators[far] @ generator)))
        for position, generator in enumerate(standard_fork_generators):
            reference_inverse = max(reference_inverse, float(np.linalg.norm(
                generator @ np.linalg.inv(generator) - identity)))
            if position + 1 < len(standard_fork_generators):
                left = generator
                right = standard_fork_generators[position + 1]
                reference_relation = max(
                    reference_relation, float(np.linalg.norm(
                        left @ right @ left - right @ left @ right)))
            for far in range(position + 2, len(standard_fork_generators)):
                reference_relation = max(
                    reference_relation, float(np.linalg.norm(
                        generator @ standard_fork_generators[far]
                        - standard_fork_generators[far] @ generator)))
        rows.append({
            "braid_index": index,
            "matrix_dimension": dimension,
            "dimension_formula": "n(n-1)/2",
            "generator_reference_error": generator_error,
            "maximum_relation_residual": relation,
            "maximum_inverse_residual": inverse,
            "independent_reference_relation_residual": reference_relation,
            "independent_reference_inverse_residual": reference_inverse,
        })
        maximum_generator_error = max(
            maximum_generator_error, generator_error)
        maximum_relation = max(maximum_relation, relation)
        maximum_inverse = max(maximum_inverse, inverse)
        maximum_reference_relation = max(
            maximum_reference_relation, reference_relation)
        maximum_reference_inverse = max(
            maximum_reference_inverse, reference_inverse)
    maximum = max(
        maximum_generator_error, maximum_relation, maximum_inverse,
        maximum_reference_relation, maximum_reference_inverse)
    return {
        "source_formula": (
            "reference: corrected Bigelow Theorem 4.1 v_ij standard-fork "
            "basis plus an analytically derived coordinate alignment; model: "
            "Krammer Section-3 x_ij seven-case action"),
        "independent_reference_construction": True,
        "faithfulness_statement": (
            "Krammer Theorem 4.6 and Bigelow: symbolic LKB is faithful for "
            "all n"),
        "numeric_specialization_caveat": (
            "the executed q,t specialization validates formulas and fidelity; "
            "it is not itself an injectivity proof"),
        "rows": rows,
        "maximum_generator_reference_error": maximum_generator_error,
        "maximum_relation_residual": maximum_relation,
        "maximum_inverse_residual": maximum_inverse,
        "maximum_independent_reference_relation_residual": (
            maximum_reference_relation),
        "maximum_independent_reference_inverse_residual": (
            maximum_reference_inverse),
        "passed": maximum < 1e-9,
    }


def _integer_reference_factory(index, config):
    return IntegerReference(index)


def _integer_model_factory(index, config):
    return IntegerParameterizedModel(
        index, _parameter(config, "generator_image"))


def _permutation_reference_factory(index, config):
    return PermutationReference(index)


def _permutation_model_factory(index, config):
    return PermutationParameterizedModel(index)


def _burau_reference_factory(index, config):
    return BurauReference(index, _parameter(config, "theta"))


def _burau_model_factory(index, config):
    return BurauParameterizedModel(index, _parameter(config, "theta"))


def _lkb_reference_factory(index, config):
    return LKBReference(
        index, _parameter(config, "q"), _parameter(config, "t"))


def _lkb_model_factory(index, config):
    return LKBParameterizedModel(
        index, _parameter(config, "q"), _parameter(config, "t"))


def build_registry():
    """Return the ordered rung registry; adding a rung is one config entry."""
    configs = (
        RungDefinition(
            config=RungConfig(
                key="z_b2", order=1, label="Z (B2)", indices=(2,),
                full_examples_by_index=((2, 10_000),),
                smoke_examples_by_index=((2, 200),),
                minimum_length=5, maximum_length=60, batch_size=1024,
                seed=20_260_821,
                target=TargetSpec(
                    key="exponent_sum", kind="continuous",
                    description="the isomorphism B2 -> Z",
                    normalization="none", maximum_dimension=1),
                exact_reference="integer exponent sum in NumPy",
                parametrized_model="learnable scalar generator image in Torch",
                parameter_values=(("generator_image", 1.0),),
                source_urls=(KASSEL_TURAEV_URL,),
                execution_scope="full plumbing check"),
            reference_factory=_integer_reference_factory,
            model_factory=_integer_model_factory,
            algebra_audit=_integer_audit),
        RungDefinition(
            config=RungConfig(
                key="symmetric_group", order=2, label="S_n",
                indices=tuple(range(2, 10)),
                full_examples_by_index=tuple(
                    (index, 5_000) for index in range(2, 10)),
                smoke_examples_by_index=tuple(
                    (index, 100) for index in range(2, 10)),
                minimum_length=5, maximum_length=60, batch_size=1024,
                seed=20_260_822,
                target=TargetSpec(
                    key="forgetful_permutation", kind="discrete",
                    description="permutation vector under B_n -> S_n",
                    normalization="masked variable-length vector",
                    maximum_dimension=9),
                exact_reference="direct adjacent value swaps in NumPy",
                parametrized_model="exact adjacent permutation matrices in Torch",
                parameter_values=(), source_urls=(KRAMMER_URL,),
                execution_scope="all indices B2--B9; non-scalar discrete target"),
            reference_factory=_permutation_reference_factory,
            model_factory=_permutation_model_factory,
            algebra_audit=_permutation_audit),
        RungDefinition(
            config=RungConfig(
                key="reduced_burau", order=3, label="Reduced Burau (all n)",
                indices=tuple(range(2, 10)),
                full_examples_by_index=tuple(
                    (index, 100_000 if index == 9 else 5_000)
                    for index in range(2, 10)),
                smoke_examples_by_index=tuple(
                    (index, 100) for index in range(2, 10)),
                minimum_length=5, maximum_length=60, batch_size=512,
                seed=20_260_823,
                target=TargetSpec(
                    key="reduced_burau_matrix", kind="continuous",
                    description=(
                        "normalized complex reduced-Burau matrix plus log scale"),
                    normalization="per-letter Frobenius plus accumulated log scale",
                    maximum_dimension=2 * 8 * 8 + 1),
                exact_reference=(
                    "unreduced Burau conjugated into cumulative quotient basis, "
                    "then transposed"),
                parametrized_model=(
                    "source-verified direct reduced boundary/interior blocks "
                    "with learnable q=exp(i theta)"),
                parameter_values=(("theta", 0.7),),
                source_urls=(KASSEL_TURAEV_URL,),
                execution_scope=(
                    "B2--B8 calibration plus decisive 100k B9 length-60 gate")),
            reference_factory=_burau_reference_factory,
            model_factory=_burau_model_factory,
            algebra_audit=_burau_audit),
        RungDefinition(
            config=RungConfig(
                key="lkb", order=4, label="Lawrence--Krammer--Bigelow",
                indices=tuple(range(4, 10)),
                full_examples_by_index=(
                    (4, 16_667), (5, 16_667), (6, 16_667),
                    (7, 16_667), (8, 16_666), (9, 16_666)),
                smoke_examples_by_index=tuple(
                    (index, 12) for index in range(4, 10)),
                minimum_length=5, maximum_length=60, batch_size=128,
                seed=20_260_824,
                target=TargetSpec(
                    key="lkb_matrix", kind="continuous",
                    description="normalized LKB matrix plus log scale",
                    normalization="per-letter Frobenius plus accumulated log scale",
                    maximum_dimension=36 * 36 + 1),
                exact_reference=(
                    "corrected Bigelow Theorem-4.1 standard-fork action "
                    "followed by an analytically derived coordinate alignment "
                    "in NumPy"),
                parametrized_model=(
                    "Krammer Section-3 seven-case action with learnable q,t "
                    "in Torch"),
                parameter_values=(("q", 0.55), ("t", 1.3)),
                source_urls=(
                    KRAMMER_URL, BIGELOW_URL, BIGELOW_ERRATA_URL,
                    KASSEL_TURAEV_URL),
                execution_scope=(
                    "100k fresh words stratified over B4--B9 through length "
                    "60; symbolic theorem supplies faithfulness")),
            reference_factory=_lkb_reference_factory,
            model_factory=_lkb_model_factory,
            algebra_audit=_lkb_audit),
    )
    registry = {definition.config.key: definition for definition in configs}
    if list(registry) != [
            "z_b2", "symmetric_group", "reduced_burau", "lkb"]:
        raise AssertionError("fidelity ladder order changed")
    return registry
