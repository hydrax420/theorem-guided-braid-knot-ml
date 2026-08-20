"""Stable unimodular trace encoder for the v3 unknot residual model."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as functional

from markov_equivalence.unknot.algebra_model import signed_onehot_batch
from markov_equivalence.unknot.data import MAX_GENERATOR


SCALE_MODES = frozenset({"preserve", "blind"})


def _stable_signed_log_trace(
        normalized_trace: torch.Tensor,
        accumulated_log_scale: torch.Tensor,
        power: int) -> torch.Tensor:
    """Return ``sign(tr) * log1p(abs(exp(scale)^k * tr))`` stably."""
    if power <= 0:
        raise ValueError("power must be positive")
    absolute = normalized_trace.abs()
    nonzero = absolute > 0
    safe_absolute = torch.where(nonzero, absolute, torch.ones_like(absolute))
    log_absolute = safe_absolute.log() + power * accumulated_log_scale
    magnitude = functional.softplus(log_absolute)
    return torch.where(
        nonzero, normalized_trace.sign() * magnitude,
        torch.zeros_like(normalized_trace))


class StableUnimodularTraceEncoder(nn.Module):
    """Conjugacy-invariant trace encoder with determinant-one generators.

    ``scale_mode='preserve'`` uses scalar running renormalization only as a
    numerical device and reconstructs the original signed-log power traces.
    ``scale_mode='blind'`` intentionally discards the accumulated Frobenius
    scale and reads traces from the unit-Frobenius product.
    """

    def __init__(
            self, num_generators=MAX_GENERATOR, matrix_size=6,
            hidden_rep_size=64, n_trace_powers=None, proj_hidden=64,
            embed_dim=32, running_renormalization=True,
            scale_mode="preserve"):
        super().__init__()
        if num_generators <= 0 or matrix_size <= 0:
            raise ValueError("generator count and matrix size must be positive")
        if scale_mode not in SCALE_MODES:
            raise ValueError(
                f"scale_mode must be one of {sorted(SCALE_MODES)}")
        n_trace_powers = matrix_size if n_trace_powers is None else int(
            n_trace_powers)
        if n_trace_powers <= 0:
            raise ValueError("n_trace_powers must be positive")
        self.num_generators = int(num_generators)
        self.matrix_size = int(matrix_size)
        self.n_trace_powers = n_trace_powers
        self.running_renormalization = bool(running_renormalization)
        self.scale_mode = scale_mode

        self.linear1 = nn.Linear(
            self.num_generators, hidden_rep_size, bias=False)
        self.linear2 = nn.Linear(
            hidden_rep_size, self.matrix_size * self.matrix_size, bias=False)
        self.tanh = nn.Tanh()
        self.feat_norm = nn.BatchNorm1d(self.n_trace_powers)
        self.proj = nn.Sequential(
            nn.Linear(self.n_trace_powers, proj_hidden),
            nn.ReLU(),
            nn.Linear(proj_hidden, proj_hidden),
            nn.ReLU(),
            nn.Linear(proj_hidden, embed_dim),
        )

    def generator_logs(self, x):
        """Map signed generator vectors to traceless real logarithms."""
        logs = self.tanh(self.linear2(self.linear1(x))).reshape(
            -1, self.matrix_size, self.matrix_size)
        scalar = torch.diagonal(
            logs, dim1=-2, dim2=-1).sum(-1) / self.matrix_size
        identity = torch.eye(
            self.matrix_size, dtype=logs.dtype,
            device=logs.device).unsqueeze(0)
        return logs - scalar[:, None, None] * identity

    def matrix_block(self, x):
        """Map signed generator vectors to determinant-one matrices."""
        return torch.matrix_exp(self.generator_logs(x))

    def _word_product(self, x):
        if x.ndim != 3 or x.shape[-1] != self.num_generators:
            raise ValueError(
                "x must have shape (batch, length, num_generators)")
        batch_size, length, _ = x.shape
        if length <= 0:
            raise ValueError("word length dimension must be positive")
        # A braid batch contains at most the 2g signed generators plus the
        # padding token.  Exponentiating those unique letters once is exactly
        # equivalent and avoids one matrix exponential per padded position.
        flat = x.reshape(-1, self.num_generators)
        unique_letters, inverse = torch.unique(
            flat, dim=0, return_inverse=True)
        unique_matrices = self.matrix_block(unique_letters)
        matrices = unique_matrices[inverse].reshape(
            batch_size, length, self.matrix_size, self.matrix_size)
        matrices = matrices.to(torch.float64)
        product = torch.eye(
            self.matrix_size, dtype=torch.float64,
            device=x.device).expand(batch_size, -1, -1).clone()
        accumulated_log_scale = torch.zeros(
            batch_size, dtype=torch.float64, device=x.device)
        for index in range(length):
            product = product @ matrices[:, index]
            if self.running_renormalization:
                scale = torch.linalg.matrix_norm(
                    product, ord="fro").clamp_min(
                        torch.finfo(product.dtype).tiny)
                product = product / scale[:, None, None]
                accumulated_log_scale = (
                    accumulated_log_scale + scale.log())
        return product, accumulated_log_scale

    def trace_features(self, x):
        """Return stable signed-log power traces without a determinant input."""
        product, accumulated_log_scale = self._word_product(x)
        traces = []
        power_matrix = product
        for power in range(1, self.n_trace_powers + 1):
            trace = torch.diagonal(
                power_matrix, dim1=-2, dim2=-1).sum(-1)
            if self.running_renormalization and self.scale_mode == "preserve":
                feature = _stable_signed_log_trace(
                    trace, accumulated_log_scale, power)
            else:
                feature = trace.sign() * torch.log1p(trace.abs())
            traces.append(feature)
            if power < self.n_trace_powers:
                power_matrix = power_matrix @ product
        features = torch.stack(traces, dim=-1)
        features = torch.nan_to_num(
            features, nan=0.0, posinf=90.0, neginf=-90.0)
        return features.to(torch.float32)

    def product_diagnostics(self, x):
        """Return differentiable product diagnostics for tests and audits."""
        product, log_scale = self._word_product(x)
        singular_values = torch.linalg.svdvals(product)
        condition = singular_values[:, 0] / singular_values[:, -1].clamp_min(
            torch.finfo(product.dtype).tiny)
        return {
            "normalized_product": product,
            "accumulated_log_scale": log_scale,
            "condition_number": condition,
            "all_finite": torch.isfinite(product).all(dim=-1).all(dim=-1),
        }

    def forward(self, x):
        embedding = self.proj(self.feat_norm(self.trace_features(x)))
        return functional.normalize(embedding, dim=-1)


class StableUnimodularUnknotClassifier(nn.Module):
    """Binary research classifier using the stable unimodular encoder."""

    def __init__(
            self, matrix_size=6, hidden_representation_size=64,
            trace_powers=None, projection_hidden=64,
            embedding_dimension=32, running_renormalization=True,
            scale_mode="preserve"):
        super().__init__()
        self.encoder = StableUnimodularTraceEncoder(
            num_generators=MAX_GENERATOR,
            matrix_size=matrix_size,
            hidden_rep_size=hidden_representation_size,
            n_trace_powers=trace_powers,
            proj_hidden=projection_hidden,
            embed_dim=embedding_dimension,
            running_renormalization=running_renormalization,
            scale_mode=scale_mode,
        )
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dimension, projection_hidden),
            nn.ReLU(),
            nn.Linear(projection_hidden, 1),
        )

    def embed(self, words):
        return self.encoder(signed_onehot_batch(
            words, num_generators=self.encoder.num_generators))

    def classify_embedding(self, embedding):
        return self.classifier(embedding)

    def forward(self, words):
        return self.classify_embedding(self.embed(words))

    def generator_matrices(self, sign=1):
        if sign not in {-1, 1}:
            raise ValueError("sign must be -1 or 1")
        parameter = next(self.parameters())
        basis = sign * torch.eye(
            self.encoder.num_generators,
            dtype=parameter.dtype, device=parameter.device)
        return self.encoder.matrix_block(basis)

    def inverse_residual(self):
        positive = self.generator_matrices(1)
        negative = self.generator_matrices(-1)
        identity = torch.eye(
            self.encoder.matrix_size, dtype=positive.dtype,
            device=positive.device).unsqueeze(0)
        products = torch.cat(
            [positive @ negative, negative @ positive], dim=0)
        return torch.linalg.matrix_norm(
            products - identity, ord="fro").mean() / (
                self.encoder.matrix_size ** 0.5)

    def determinant_residual(self):
        matrices = self.generator_matrices(1)
        _, log_absolute_determinant = torch.linalg.slogdet(matrices)
        return log_absolute_determinant.abs().mean()

    def relation_loss(self):
        """Return adjacent and far-commutation residuals.

        Inversion and determinant one are architectural properties and are
        exposed as diagnostics rather than optimized as relation terms.
        """
        positive = self.generator_matrices(1)
        negative = self.generator_matrices(-1)
        scale = self.encoder.matrix_size ** 0.5
        residuals = []

        def add(left, right):
            residuals.append(
                torch.linalg.matrix_norm(left - right, ord="fro").mean()
                / scale)

        for matrices in (positive, negative):
            for index in range(self.encoder.num_generators - 1):
                adjacent = index + 1
                add(
                    matrices[index] @ matrices[adjacent] @ matrices[index],
                    matrices[adjacent] @ matrices[index] @ matrices[adjacent],
                )
            for left in range(self.encoder.num_generators):
                for right in range(
                        left + 2, self.encoder.num_generators):
                    add(
                        matrices[left] @ matrices[right],
                        matrices[right] @ matrices[left])
        return torch.stack(residuals).mean()

    def generator_diversity_loss(self, margin=0.3):
        matrices = self.generator_matrices(1).reshape(
            self.encoder.num_generators, -1)
        distances = torch.pdist(matrices) / (
            self.encoder.matrix_size ** 0.5)
        return torch.relu(margin - distances).square().mean()

    def load_legacy_checkpoint(self, checkpoint_path, map_location="cpu"):
        """Warm-start a 6x6 v3 model while deliberately dropping logdet."""
        if self.encoder.matrix_size != 6 or self.encoder.n_trace_powers != 6:
            raise ValueError("legacy warm start requires a 6x6/six-trace model")
        checkpoint = torch.load(
            Path(checkpoint_path), map_location=map_location,
            weights_only=False)
        source = checkpoint["state_dict"]
        target = deepcopy(self.state_dict())
        copied = []
        for key in (
                "encoder.linear1.weight", "encoder.linear2.weight",
                "encoder.proj.2.weight", "encoder.proj.2.bias",
                "encoder.proj.4.weight", "encoder.proj.4.bias",
                "classifier.0.weight", "classifier.0.bias",
                "classifier.2.weight", "classifier.2.bias"):
            if source[key].shape != target[key].shape:
                raise ValueError(f"legacy tensor shape mismatch for {key}")
            target[key] = source[key].detach().clone()
            copied.append(key)
        for suffix in (
                "weight", "bias", "running_mean", "running_var"):
            source_key = f"encoder.feat_norm.{suffix}"
            target[source_key] = source[source_key][:6].detach().clone()
            copied.append(source_key)
        target["encoder.feat_norm.num_batches_tracked"] = source[
            "encoder.feat_norm.num_batches_tracked"].detach().clone()
        copied.append("encoder.feat_norm.num_batches_tracked")
        first_projection = "encoder.proj.0.weight"
        target[first_projection] = source[first_projection][
            :, :6].detach().clone()
        copied.append(first_projection)
        projection_bias = "encoder.proj.0.bias"
        target[projection_bias] = source[projection_bias].detach().clone()
        copied.append(projection_bias)
        self.load_state_dict(target, strict=True)
        return {
            "checkpoint": str(Path(checkpoint_path).resolve()),
            "copied_tensors": copied,
            "dropped_feature": "legacy_log_absolute_determinant",
        }


class TopologyFusedUnknotClassifier(nn.Module):
    """Fuse the stable learned representation with cached invariant values.

    ``topology_feature_dimension=0`` is the topology-free ablation.  Exact
    certificates must still run before this model at inference time: a neural
    readout of invariant values is never promoted to a proof.
    """

    def __init__(
            self, matrix_size=8, topology_feature_dimension=0,
            hidden_representation_size=64, trace_powers=None,
            projection_hidden=64, embedding_dimension=32,
            topology_hidden=32, running_renormalization=True,
            scale_mode="preserve"):
        super().__init__()
        self.topology_feature_dimension = int(topology_feature_dimension)
        if self.topology_feature_dimension < 0:
            raise ValueError("topology feature dimension cannot be negative")
        self.encoder = StableUnimodularTraceEncoder(
            num_generators=MAX_GENERATOR,
            matrix_size=matrix_size,
            hidden_rep_size=hidden_representation_size,
            n_trace_powers=trace_powers,
            proj_hidden=projection_hidden,
            embed_dim=embedding_dimension,
            running_renormalization=running_renormalization,
            scale_mode=scale_mode,
        )
        if self.topology_feature_dimension:
            self.topology_projection = nn.Sequential(
                nn.LayerNorm(self.topology_feature_dimension),
                nn.Linear(self.topology_feature_dimension, topology_hidden),
                nn.SiLU(),
                nn.Linear(topology_hidden, topology_hidden),
                nn.SiLU(),
            )
            fused_dimension = embedding_dimension + topology_hidden
        else:
            self.topology_projection = None
            fused_dimension = embedding_dimension
        self.classifier = nn.Sequential(
            nn.Linear(fused_dimension, projection_hidden),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(projection_hidden, 1),
        )

    def stable_embedding(self, words):
        return self.encoder(signed_onehot_batch(
            words, num_generators=self.encoder.num_generators))

    def embed(self, words, topology_features=None):
        stable = self.stable_embedding(words)
        if self.topology_projection is None:
            if topology_features is not None and topology_features.shape[-1]:
                raise ValueError(
                    "topology-free model received nonempty topology features")
            return stable
        if topology_features is None:
            raise ValueError("topology features are required by this model")
        if topology_features.ndim != 2 or topology_features.shape[-1] != (
                self.topology_feature_dimension):
            raise ValueError("topology features have the wrong shape")
        topology = self.topology_projection(topology_features)
        return torch.cat([stable, topology], dim=-1)

    def classify_embedding(self, embedding):
        return self.classifier(embedding)

    def forward(self, words, topology_features=None):
        return self.classify_embedding(
            self.embed(words, topology_features=topology_features))

    def generator_matrices(self, sign=1):
        if sign not in {-1, 1}:
            raise ValueError("sign must be -1 or 1")
        parameter = next(self.parameters())
        basis = sign * torch.eye(
            self.encoder.num_generators,
            dtype=parameter.dtype, device=parameter.device)
        return self.encoder.matrix_block(basis)

    def inverse_residual(self):
        positive = self.generator_matrices(1)
        negative = self.generator_matrices(-1)
        identity = torch.eye(
            self.encoder.matrix_size, dtype=positive.dtype,
            device=positive.device).unsqueeze(0)
        products = torch.cat(
            [positive @ negative, negative @ positive], dim=0)
        return torch.linalg.matrix_norm(
            products - identity, ord="fro").mean() / (
                self.encoder.matrix_size ** 0.5)

    def determinant_residual(self):
        matrices = self.generator_matrices(1)
        _, log_absolute_determinant = torch.linalg.slogdet(matrices)
        return log_absolute_determinant.abs().mean()

    def relation_loss(self):
        positive = self.generator_matrices(1)
        negative = self.generator_matrices(-1)
        scale = self.encoder.matrix_size ** 0.5
        residuals = []

        def add(left, right):
            residuals.append(
                torch.linalg.matrix_norm(
                    left - right, ord="fro").mean() / scale)

        for matrices in (positive, negative):
            for index in range(self.encoder.num_generators - 1):
                adjacent = index + 1
                add(
                    matrices[index] @ matrices[adjacent] @ matrices[index],
                    matrices[adjacent] @ matrices[index] @ matrices[adjacent],
                )
            for left in range(self.encoder.num_generators):
                for right in range(left + 2, self.encoder.num_generators):
                    add(
                        matrices[left] @ matrices[right],
                        matrices[right] @ matrices[left])
        return torch.stack(residuals).mean()

    def generator_diversity_loss(self, margin=0.3):
        matrices = self.generator_matrices(1).reshape(
            self.encoder.num_generators, -1)
        distances = torch.pdist(matrices) / (
            self.encoder.matrix_size ** 0.5)
        return torch.relu(margin - distances).square().mean()

    def load_alexander_pretrained_encoder(
            self, checkpoint_path, map_location="cpu",
            require_validation_gate=True):
        """Load only an auxiliary-pretrained encoder after its own gate."""
        checkpoint_path = Path(checkpoint_path)
        checkpoint = torch.load(
            checkpoint_path, map_location=map_location, weights_only=False)
        if checkpoint.get("protocol") != (
                "topology_unknot_v3_alexander_pretraining"):
            raise ValueError("checkpoint is not Alexander auxiliary pretraining")
        if require_validation_gate and not checkpoint.get(
                "validation_gate_passed", False):
            raise RuntimeError(
                "Alexander checkpoint failed its validation-only gate")
        self.encoder.load_state_dict(
            checkpoint["encoder_state_dict"], strict=True)
        return {
            "checkpoint": str(checkpoint_path.resolve()),
            "validation_gate_passed": bool(
                checkpoint.get("validation_gate_passed", False)),
            "unknot_test_evaluated": bool(
                checkpoint.get("unknot_test_evaluated", False)),
        }

    def load_jones_distilled_encoder(
            self, checkpoint_path, map_location="cpu",
            require_validation_gate=True):
        """Load a training-only Jones-distilled encoder, never its head.

        The checkpoint contract explicitly records that Jones was not supplied
        to unknot inference and that no unknot test split was evaluated during
        pretraining.  Both facts are checked before transfer.
        """
        checkpoint_path = Path(checkpoint_path)
        checkpoint = torch.load(
            checkpoint_path, map_location=map_location, weights_only=False)
        if checkpoint.get("protocol") != (
                "topology_unknot_v3_jones_distillation_v1"):
            raise ValueError("checkpoint is not Jones auxiliary distillation")
        if require_validation_gate and not checkpoint.get(
                "validation_gate_passed", False):
            raise RuntimeError("Jones checkpoint failed its validation-only gate")
        if checkpoint.get("unknot_test_evaluated", True):
            raise RuntimeError("Jones checkpoint exposed an unknot test split")
        if checkpoint.get("jones_used_at_deployment_inference", True):
            raise RuntimeError("Jones checkpoint is not deployment-input-free")
        self.encoder.load_state_dict(
            checkpoint["encoder_state_dict"], strict=True)
        return {
            "checkpoint": str(checkpoint_path.resolve()),
            "validation_gate_passed": bool(
                checkpoint.get("validation_gate_passed", False)),
            "unknot_test_evaluated": False,
            "jones_used_at_deployment_inference": False,
            "transferred_tensors": len(checkpoint["encoder_state_dict"]),
        }
