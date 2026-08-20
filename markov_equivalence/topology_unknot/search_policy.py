"""Learned guidance for mechanically verified bounded Markov-path search."""

from __future__ import annotations

import hashlib
import heapq
import random
from dataclasses import dataclass
from itertools import count

import torch
import torch.nn as nn
from torch.utils.data import Dataset

from markov_equivalence.unknot.path_search import (
    BraidMove,
    BraidState,
    PathCertificate,
    TRIVIAL_UNKNOT,
    bounded_shortest_path,
    enumerate_neighbors,
    verify_certificate,
)


MOVE_KINDS = (
    "free_cancel",
    "free_insert",
    "braid_relation",
    "far_commute",
    "cyclic",
    "conjugate",
    "stabilize",
    "destabilize",
)
MOVE_KIND_TO_INDEX = {
    name: index for index, name in enumerate(MOVE_KINDS)}


@dataclass(frozen=True)
class PolicyExample:
    state: BraidState
    distance: int
    next_move_kind: int


def policy_examples_from_certificate(certificate):
    if not verify_certificate(certificate, certificate.states[0]):
        raise ValueError("policy labels require a verified unknot certificate")
    examples = []
    path_length = certificate.length
    for index, state in enumerate(certificate.states):
        terminal = index == path_length
        examples.append(PolicyExample(
            state=state,
            distance=path_length - index,
            next_move_kind=(
                -100 if terminal else
                MOVE_KIND_TO_INDEX[certificate.moves[index].kind]),
        ))
    return examples


class SimplificationPolicy(nn.Module):
    """Predict remaining path length and the next verified move family."""

    def __init__(self, max_generator=8, max_strands=9, embedding_dim=48,
                 hidden_dim=64, layers=2):
        super().__init__()
        self.max_generator = int(max_generator)
        self.max_strands = int(max_strands)
        self.token_embedding = nn.Embedding(
            2 * self.max_generator + 1, embedding_dim, padding_idx=0)
        self.strand_embedding = nn.Embedding(
            self.max_strands + 1, embedding_dim)
        self.encoder = nn.GRU(
            embedding_dim, hidden_dim, num_layers=layers,
            batch_first=True, bidirectional=True,
            dropout=0.1 if layers > 1 else 0.0)
        feature_dim = 2 * hidden_dim + embedding_dim + 2
        self.shared = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.ReLU(),
            nn.LayerNorm(hidden_dim))
        self.policy_head = nn.Linear(hidden_dim, len(MOVE_KINDS))
        self.value_head = nn.Linear(hidden_dim, 1)

    def _token_indices(self, words):
        invalid = (words != 0) & (
            (words.abs() > self.max_generator))
        if torch.any(invalid):
            raise ValueError(
                f"generator exceeds model limit {self.max_generator}")
        return torch.where(
            words > 0,
            words,
            torch.where(
                words < 0, self.max_generator + words.abs(), words))

    def forward(self, words, strands):
        if words.ndim != 2 or strands.ndim != 1:
            raise ValueError("words/strands must have shapes (B,L)/(B,)")
        if words.shape[0] != strands.shape[0]:
            raise ValueError("words and strands must have equal batch size")
        if torch.any((strands < 1) | (strands > self.max_strands)):
            raise ValueError("strand count lies outside the model range")
        mask = words.ne(0)
        tokens = self.token_embedding(self._token_indices(words))
        encoded, _ = self.encoder(tokens)
        weights = mask.unsqueeze(-1).to(encoded.dtype)
        pooled = (encoded * weights).sum(dim=1) / weights.sum(
            dim=1).clamp_min(1.0)
        length_feature = mask.sum(dim=1, keepdim=True).to(
            encoded.dtype) / max(1, words.shape[1])
        strand_feature = strands.unsqueeze(1).to(
            encoded.dtype) / self.max_strands
        features = torch.cat([
            pooled,
            self.strand_embedding(strands),
            length_feature,
            strand_feature,
        ], dim=1)
        shared = self.shared(features)
        return {
            "policy_logits": self.policy_head(shared),
            "distance": self.value_head(shared).squeeze(1),
        }


def encode_states(states, max_word_length, device="cpu"):
    states = list(states)
    if not states:
        raise ValueError("at least one state is required")
    if any(len(state.word) > max_word_length for state in states):
        raise ValueError("a state exceeds max_word_length")
    words = torch.zeros(
        len(states), max_word_length, dtype=torch.long, device=device)
    for row, state in enumerate(states):
        if state.word:
            words[row, :len(state.word)] = torch.tensor(
                state.word, dtype=torch.long, device=device)
    strands = torch.tensor(
        [state.strands for state in states],
        dtype=torch.long, device=device)
    return words, strands


class PolicyDataset(Dataset):
    def __init__(self, examples, max_word_length):
        self.examples = list(examples)
        self.max_word_length = int(max_word_length)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        example = self.examples[index]
        words, strands = encode_states(
            [example.state], self.max_word_length)
        return {
            "word": words[0],
            "strands": strands[0],
            "distance": torch.tensor(
                example.distance, dtype=torch.float32),
            "next_move_kind": torch.tensor(
                example.next_move_kind, dtype=torch.long),
        }


def _random_walk_endpoint(
        rng, steps, max_word_length, max_strands, allow_expansions):
    state = TRIVIAL_UNKNOT
    trail = {state}
    for _ in range(steps):
        neighbors = enumerate_neighbors(
            state, max_word_length, max_strands, allow_expansions)
        fresh = [item for item in neighbors if item[1] not in trail]
        candidates = fresh or neighbors
        if not candidates:
            break
        # Prefer complexity-building steps without excluding simplifications.
        weights = []
        for move, next_state in candidates:
            growth = (
                len(next_state.word) - len(state.word)
                + next_state.strands - state.strands)
            weight = 4.0 if growth > 0 else 1.0
            if move.kind in {"braid_relation", "far_commute", "cyclic"}:
                weight += 1.0
            weights.append(weight)
        _, state = rng.choices(candidates, weights=weights, k=1)[0]
        trail.add(state)
    return state


def _case_id(state):
    payload = repr((state.word, state.strands)).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=10).hexdigest()


def build_verified_policy_corpus(
        train_cases=120, validation_cases=30, test_cases=30, seed=42,
        min_walk_steps=2, max_walk_steps=6, max_depth=8,
        max_word_length=8, max_strands=4, max_states=100_000,
        allow_expansions=True):
    """Generate disjoint endpoints and exact shortest-path supervision."""
    requested = {
        "train": int(train_cases),
        "validation": int(validation_cases),
        "test": int(test_cases),
    }
    if min(requested.values()) < 1:
        raise ValueError("all split case counts must be positive")
    if not 1 <= min_walk_steps <= max_walk_steps:
        raise ValueError("invalid random-walk step range")
    used_endpoints = set()
    splits = {}
    metadata = {}
    for split_offset, (split, target) in enumerate(requested.items()):
        rng = random.Random(seed + 104_729 * (split_offset + 1))
        cases = []
        examples = []
        attempts = 0
        while len(cases) < target and attempts < max(500, target * 100):
            attempts += 1
            endpoint = _random_walk_endpoint(
                rng, rng.randint(min_walk_steps, max_walk_steps),
                max_word_length, max_strands, allow_expansions)
            if endpoint == TRIVIAL_UNKNOT or endpoint in used_endpoints:
                continue
            certificate = bounded_shortest_path(
                endpoint, max_depth=max_depth,
                max_word_length=max_word_length,
                max_strands=max_strands, max_states=max_states,
                allow_expansions=allow_expansions)
            if certificate is None or not verify_certificate(
                    certificate, endpoint):
                continue
            case_examples = policy_examples_from_certificate(certificate)
            used_endpoints.add(endpoint)
            cases.append({
                "case_id": _case_id(endpoint),
                "start": endpoint,
                "certificate": certificate,
            })
            examples.extend(case_examples)
        if len(cases) < target:
            raise RuntimeError(
                f"generated only {len(cases)}/{target} {split} cases")
        splits[split] = {"cases": cases, "examples": examples}
        metadata[split] = {
            "cases": len(cases),
            "examples": len(examples),
            "attempts": attempts,
            "maximum_path_length": max(
                case["certificate"].length for case in cases),
        }
    state_sets = {
        split: {
            example.state for example in split_data["examples"]
            if example.state != TRIVIAL_UNKNOT
        }
        for split, split_data in splits.items()
    }
    state_overlap = {
        "train_validation": len(
            state_sets["train"] & state_sets["validation"]),
        "train_test": len(state_sets["train"] & state_sets["test"]),
        "validation_test": len(
            state_sets["validation"] & state_sets["test"]),
    }
    return {
        "splits": splits,
        "metadata": {
            "protocol": "verified_bounded_markov_shortest_paths",
            "seed": seed,
            "requested_cases": requested,
            "build": metadata,
            "endpoint_overlap": 0,
            "intermediate_state_overlap": state_overlap,
            "bounds": {
                "min_walk_steps": min_walk_steps,
                "max_walk_steps": max_walk_steps,
                "max_depth": max_depth,
                "max_word_length": max_word_length,
                "max_strands": max_strands,
                "max_states": max_states,
                "allow_expansions": allow_expansions,
            },
        },
    }


def _reconstruct_certificate(found, parents, explored):
    states = [found]
    moves = []
    cursor = found
    while parents[cursor] is not None:
        previous, move = parents[cursor]
        states.append(previous)
        moves.append(move)
        cursor = previous
    states.reverse()
    moves.reverse()
    certificate = PathCertificate(
        states=states,
        moves=moves,
        states_explored=explored,
        shortest_within_bounds=False)
    if not verify_certificate(certificate, states[0]):
        raise AssertionError("guided search produced an invalid certificate")
    return certificate


def guided_path_search(
        model, start, max_depth=8, max_word_length=8, max_strands=4,
        max_states=100_000, allow_expansions=True, device="cpu",
        value_weight=1.0, policy_weight=0.15):
    """Best-first search guided by a model, with exact legal moves/verifier."""
    if len(start.word) > max_word_length or start.strands > max_strands:
        raise ValueError("start lies outside the search bounds")
    if start == TRIVIAL_UNKNOT:
        return PathCertificate(
            states=[start], moves=[], states_explored=1,
            shortest_within_bounds=True)
    model.eval()
    parents = {start: None}
    depths = {start: 0}
    queue = [(0.0, next(count()), start)]
    counter = count(1)
    while queue:
        _, _, state = heapq.heappop(queue)
        depth = depths[state]
        if depth >= max_depth:
            continue
        neighbors = enumerate_neighbors(
            state, max_word_length, max_strands, allow_expansions)
        unseen = [
            (move, next_state) for move, next_state in neighbors
            if next_state not in parents
        ]
        if not unseen:
            continue
        current_words, current_strands = encode_states(
            [state], max_word_length, device)
        next_words, next_strands = encode_states(
            [next_state for _, next_state in unseen],
            max_word_length, device)
        with torch.no_grad():
            policy_log = torch.log_softmax(
                model(current_words, current_strands)["policy_logits"][0],
                dim=0)
            predicted_distances = model(
                next_words, next_strands)["distance"].clamp_min(0)
        for index, (move, next_state) in enumerate(unseen):
            parents[next_state] = (state, move)
            depths[next_state] = depth + 1
            if next_state == TRIVIAL_UNKNOT:
                return _reconstruct_certificate(
                    next_state, parents, len(parents))
            priority = (
                depth + 1
                + value_weight * float(predicted_distances[index].item())
                - policy_weight * float(
                    policy_log[MOVE_KIND_TO_INDEX[move.kind]].item()))
            heapq.heappush(
                queue, (priority, next(counter), next_state))
            if len(parents) >= max_states:
                return None
    return None
