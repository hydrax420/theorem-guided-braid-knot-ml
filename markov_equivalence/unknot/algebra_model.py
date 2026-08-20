"""Algebra-aware trace-matrix model for unknot detection."""

from __future__ import annotations

import torch
import torch.nn as nn

from markov_equivalence.embed.model import TraceKnotEncoder
from markov_equivalence.unknot.data import MAX_GENERATOR


def signed_onehot_batch(words, num_generators=MAX_GENERATOR):
    """Convert padded signed-generator tensors to signed one-hot tensors."""
    if words.ndim != 2:
        raise ValueError("words must have shape (batch, sequence_length)")
    invalid = (words != 0) & (
        (words < -num_generators) | (words > num_generators))
    if torch.any(invalid):
        raise ValueError(f"invalid generator {int(words[invalid][0].item())}")
    encoded = torch.zeros(
        *words.shape, num_generators, device=words.device,
        dtype=torch.float32)
    nonzero = words != 0
    if torch.any(nonzero):
        batch_index, position_index = nonzero.nonzero(as_tuple=True)
        generators = words[nonzero]
        generator_index = generators.abs() - 1
        signs = generators.sign().to(torch.float32)
        encoded[batch_index, position_index, generator_index] = signs
    return encoded


class AlgebraAwareUnknotClassifier(nn.Module):
    """Trace-conjugacy encoder plus braid-relation regularization."""

    def __init__(self, matrix_size=6, hidden_representation_size=64,
                 trace_powers=6, projection_hidden=64,
                 embedding_dimension=32):
        super().__init__()
        self.encoder = TraceKnotEncoder(
            num_generators=MAX_GENERATOR,
            matrix_size=matrix_size,
            hidden_rep_size=hidden_representation_size,
            n_trace_powers=trace_powers,
            proj_hidden=projection_hidden,
            embed_dim=embedding_dimension,
        )
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dimension, projection_hidden),
            nn.ReLU(),
            nn.Linear(projection_hidden, 1),
        )

    def embed(self, words):
        return self.encoder(signed_onehot_batch(words))

    def classify_embedding(self, embedding):
        return self.classifier(embedding)

    def forward(self, words):
        return self.classify_embedding(self.embed(words))

    def generator_matrices(self, sign=1):
        """Return matrices for all positive or negative Artin generators."""
        if sign not in (-1, 1):
            raise ValueError("sign must be -1 or 1")
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        basis = sign * torch.eye(
            MAX_GENERATOR, device=device, dtype=dtype)
        return self.encoder.matrix_block(basis)

    def inverse_residual(self):
        """Numerical residual of the exact-by-construction inverse property."""
        positive = self.generator_matrices(1)
        inverse = self.generator_matrices(-1)
        identity = torch.eye(
            self.encoder.matrix_size,
            device=positive.device,
            dtype=positive.dtype,
        ).unsqueeze(0)
        products = torch.cat(
            [positive @ inverse, inverse @ positive], dim=0)
        return torch.linalg.matrix_norm(
            products - identity, ord="fro").mean() / (
                self.encoder.matrix_size ** 0.5)

    def relation_loss(self):
        """Mean normalized residual of inverse and braid-group relations."""
        positive = self.generator_matrices(1)
        inverse = self.generator_matrices(-1)
        matrix_size = self.encoder.matrix_size
        identity = torch.eye(
            matrix_size, device=positive.device,
            dtype=positive.dtype).unsqueeze(0)
        scale = matrix_size ** 0.5
        residuals = []

        def add(left, right):
            residuals.append(
                torch.linalg.matrix_norm(left - right, ord="fro").mean()
                / scale)

        for generator, generator_inverse in zip(positive, inverse):
            add(generator @ generator_inverse, identity)
            add(generator_inverse @ generator, identity)

        for index in range(MAX_GENERATOR - 1):
            adjacent = index + 1
            add(
                positive[index] @ positive[adjacent] @ positive[index],
                positive[adjacent] @ positive[index] @ positive[adjacent],
            )
            add(
                inverse[index] @ inverse[adjacent] @ inverse[index],
                inverse[adjacent] @ inverse[index] @ inverse[adjacent],
            )

        for left in range(MAX_GENERATOR):
            for right in range(left + 2, MAX_GENERATOR):
                add(positive[left] @ positive[right],
                    positive[right] @ positive[left])
                add(inverse[left] @ inverse[right],
                    inverse[right] @ inverse[left])
        return torch.stack(residuals).mean()

    def generator_diversity_loss(self, margin=0.3):
        """Prevent the degenerate all-generators-equal representation."""
        matrices = self.generator_matrices(1).reshape(MAX_GENERATOR, -1)
        distances = torch.pdist(matrices) / self.encoder.matrix_size ** 0.5
        return torch.relu(margin - distances).square().mean()
