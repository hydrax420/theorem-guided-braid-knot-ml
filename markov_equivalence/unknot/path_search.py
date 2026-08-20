"""Bounded shortest-path search with mechanically verified braid moves."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class BraidState:
    word: tuple[int, ...]
    strands: int

    def __post_init__(self):
        if self.strands < 1:
            raise ValueError("strand count must be positive")
        if any(
                generator == 0 or abs(generator) >= self.strands
                for generator in self.word):
            raise ValueError("word is not in the stated braid group")

    @classmethod
    def from_word(cls, word):
        word = tuple(int(generator) for generator in word)
        strands = max((abs(generator) for generator in word), default=0) + 1
        return cls(word, strands)


@dataclass(frozen=True)
class BraidMove:
    kind: str
    index: int | None = None
    generator: int | None = None
    direction: int | None = None


@dataclass
class PathCertificate:
    states: list[BraidState]
    moves: list[BraidMove]
    states_explored: int
    shortest_within_bounds: bool

    @property
    def length(self):
        return len(self.moves)

    def to_dict(self):
        return {
            "length": self.length,
            "states_explored": self.states_explored,
            "shortest_within_bounds": self.shortest_within_bounds,
            "states": [
                {"word": list(state.word), "strands": state.strands}
                for state in self.states
            ],
            "moves": [
                {
                    "kind": move.kind,
                    "index": move.index,
                    "generator": move.generator,
                    "direction": move.direction,
                }
                for move in self.moves
            ],
        }


TRIVIAL_UNKNOT = BraidState((), 1)


def apply_move(state, move):
    """Apply one fully specified move, rejecting an invalid certificate."""
    word = list(state.word)
    kind = move.kind
    if kind == "free_cancel":
        index = move.index
        if (index is None or not 0 <= index < len(word) - 1
                or word[index] != -word[index + 1]):
            raise ValueError("invalid free cancellation")
        del word[index:index + 2]
        return BraidState(tuple(word), state.strands)

    if kind == "free_insert":
        index, generator = move.index, move.generator
        if (index is None or not 0 <= index <= len(word)
                or generator is None or generator == 0
                or abs(generator) >= state.strands):
            raise ValueError("invalid free insertion")
        word[index:index] = [generator, -generator]
        return BraidState(tuple(word), state.strands)

    if kind == "braid_relation":
        index = move.index
        if index is None or not 0 <= index < len(word) - 2:
            raise ValueError("invalid braid-relation position")
        left, middle, right = word[index:index + 3]
        if not (
                left == right
                and abs(abs(left) - abs(middle)) == 1
                and (left > 0) == (middle > 0)):
            raise ValueError("letters do not form an Artin relation")
        word[index:index + 3] = [middle, left, middle]
        return BraidState(tuple(word), state.strands)

    if kind == "far_commute":
        index = move.index
        if (index is None or not 0 <= index < len(word) - 1
                or abs(abs(word[index]) - abs(word[index + 1])) < 2):
            raise ValueError("letters do not far-commute")
        word[index], word[index + 1] = word[index + 1], word[index]
        return BraidState(tuple(word), state.strands)

    if kind == "cyclic":
        if len(word) < 2 or move.direction not in (-1, 1):
            raise ValueError("invalid cyclic conjugation")
        if move.direction == 1:
            word = word[1:] + word[:1]
        else:
            word = word[-1:] + word[:-1]
        return BraidState(tuple(word), state.strands)

    if kind == "conjugate":
        generator = move.generator
        if (generator is None or generator == 0
                or abs(generator) >= state.strands):
            raise ValueError("invalid conjugating generator")
        return BraidState(
            (generator, *state.word, -generator), state.strands)

    if kind == "stabilize":
        if move.direction not in (-1, 1):
            raise ValueError("stabilization sign must be -1 or 1")
        generator = move.direction * state.strands
        return BraidState(
            (*state.word, generator), state.strands + 1)

    if kind == "destabilize":
        if state.strands == 1 or not word:
            raise ValueError("cannot destabilize the trivial 1-braid")
        top_generator = state.strands - 1
        if (abs(word[-1]) != top_generator
                or any(abs(generator) >= top_generator
                       for generator in word[:-1])):
            raise ValueError("top generator is not isolated at the end")
        return BraidState(tuple(word[:-1]), state.strands - 1)

    raise ValueError(f"unknown move kind {kind!r}")


def enumerate_neighbors(
        state, max_word_length, max_strands, allow_expansions=True):
    """Enumerate unique states reachable by one certified move."""
    word = state.word
    moves = []
    for index in range(len(word) - 1):
        if word[index] == -word[index + 1]:
            moves.append(BraidMove("free_cancel", index=index))
    for index in range(len(word) - 2):
        left, middle, right = word[index:index + 3]
        if (left == right
                and abs(abs(left) - abs(middle)) == 1
                and (left > 0) == (middle > 0)):
            moves.append(BraidMove("braid_relation", index=index))
    for index in range(len(word) - 1):
        if abs(abs(word[index]) - abs(word[index + 1])) >= 2:
            moves.append(BraidMove("far_commute", index=index))
    if len(word) >= 2:
        moves.extend([
            BraidMove("cyclic", direction=1),
            BraidMove("cyclic", direction=-1),
        ])
    try:
        apply_move(state, BraidMove("destabilize"))
    except ValueError:
        pass
    else:
        moves.append(BraidMove("destabilize"))

    if allow_expansions:
        if len(word) + 2 <= max_word_length:
            for generator_index in range(1, state.strands):
                for sign in (-1, 1):
                    generator = sign * generator_index
                    for index in range(len(word) + 1):
                        moves.append(BraidMove(
                            "free_insert", index=index,
                            generator=generator))
                    moves.append(BraidMove(
                        "conjugate", generator=generator))
        if (state.strands < max_strands
                and len(word) + 1 <= max_word_length):
            moves.extend([
                BraidMove("stabilize", direction=-1),
                BraidMove("stabilize", direction=1),
            ])

    unique = {}
    for move in moves:
        next_state = apply_move(state, move)
        if (len(next_state.word) <= max_word_length
                and next_state.strands <= max_strands
                and next_state != state):
            unique.setdefault(next_state, move)
    return [(move, next_state) for next_state, move in unique.items()]


def verify_certificate(certificate, start, goal=TRIVIAL_UNKNOT):
    """Independently replay every move in a returned certificate."""
    if not certificate.states or certificate.states[0] != start:
        return False
    if certificate.states[-1] != goal:
        return False
    if len(certificate.states) != len(certificate.moves) + 1:
        return False
    current = start
    try:
        for move, claimed_state in zip(
                certificate.moves, certificate.states[1:]):
            current = apply_move(current, move)
            if current != claimed_state:
                return False
    except ValueError:
        return False
    return current == goal


def bounded_shortest_path(
        start, goal=TRIVIAL_UNKNOT, max_depth=8,
        max_word_length=10, max_strands=4, max_states=100_000,
        allow_expansions=True):
    """Breadth-first search; optimal for the declared unit-cost move grammar."""
    if len(start.word) > max_word_length or start.strands > max_strands:
        raise ValueError("start lies outside the search bounds")
    queue = deque([start])
    parents = {start: None}
    depths = {start: 0}
    found = start if start == goal else None
    exhausted_by_state_cap = False

    while queue and found is None:
        state = queue.popleft()
        depth = depths[state]
        if depth >= max_depth:
            continue
        for move, next_state in enumerate_neighbors(
                state, max_word_length, max_strands, allow_expansions):
            if next_state in parents:
                continue
            parents[next_state] = (state, move)
            depths[next_state] = depth + 1
            if next_state == goal:
                found = next_state
                break
            queue.append(next_state)
            if len(parents) >= max_states:
                exhausted_by_state_cap = True
                queue.clear()
                break

    if found is None:
        return None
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
        states_explored=len(parents),
        shortest_within_bounds=not exhausted_by_state_cap,
    )
    if not verify_certificate(certificate, start, goal):
        raise AssertionError("search produced an invalid certificate")
    return certificate
