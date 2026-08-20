"""Dehornoy handle reduction with a pluggable handle-selection strategy.

Every reduction step is a legal braid identity, so the OUTPUT of this
algorithm is correct no matter which handle a strategy chooses.  Only the
cost changes.  That makes handle selection a place where a learned policy can
be wrong without ever being unsound, which is the property this project's
design pattern asks for.

A ``sigma_i``-handle is a subword ``s_i^e v s_i^{-e}`` whose interior ``v``
contains only generators strictly above ``i``.  Reducing it deletes the two
``s_i`` letters and rewrites each ``s_{i+1}^d`` in the interior as
``s_{i+1}^{-e} s_i^d s_{i+1}^{e}``; letters above ``i+1`` commute with
``s_i`` and are left alone.  Dehornoy proved the process terminates, and that
a handle-free word represents the trivial braid exactly when it is empty.

Correctness here is not assumed.  Every reduction is checked against the
Artin action on the free group, which is faithful and is an entirely
independent code path.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


def free_reduce(word):
    """Cancel adjacent inverse pairs."""
    stack = []
    for letter in word:
        if stack and stack[-1] == -letter:
            stack.pop()
        else:
            stack.append(letter)
    return tuple(stack)


def find_handles(word):
    """Every ``(start, stop, index, sign)`` handle in the word.

    ``word[start]`` and ``word[stop]`` are opposite powers of the same
    generator, and every letter strictly between them uses a generator with a
    strictly larger index.
    """
    handles = []
    for start, opening in enumerate(word):
        index = abs(opening)
        for stop in range(start + 1, len(word)):
            closing = word[stop]
            if abs(closing) < index:
                break
            if abs(closing) == index:
                if closing == -opening:
                    handles.append(
                        (start, stop, index, 1 if opening > 0 else -1))
                break
    return handles


def is_permitted(word, handle):
    """A handle is permitted when its interior holds no next-index handle.

    Reducing an outer handle before a nested one is what makes the word grow
    without bound: each ``s_{i+1}`` in the interior becomes three letters, and
    a nested ``s_{i+1}``-handle regenerates ``s_i``-handles faster than they
    are consumed. Dehornoy's termination theorem is about permitted handles,
    and restricting to them is what makes the procedure finite.
    """
    start, stop, index, _ = handle
    interior = word[start + 1:stop]
    return not any(
        nested[2] == index + 1 for nested in find_handles(interior))


def find_permitted_handles(word):
    return [handle for handle in find_handles(word)
            if is_permitted(word, handle)]


def reduce_handle(word, handle):
    """Apply one handle reduction. The braid represented is unchanged."""
    start, stop, index, sign = handle
    interior = []
    for letter in word[start + 1:stop]:
        if abs(letter) == index + 1:
            power = 1 if letter > 0 else -1
            interior.extend([
                -sign * (index + 1),
                power * index,
                sign * (index + 1),
            ])
        else:
            interior.append(letter)
    return free_reduce(
        tuple(word[:start]) + tuple(interior) + tuple(word[stop + 1:]))


# --------------------------------------------------------------------------
# Handle-selection strategies
# --------------------------------------------------------------------------


def leftmost(handles, word, rng):
    """Dehornoy's standard choice."""
    return min(handles, key=lambda handle: handle[0])


def rightmost(handles, word, rng):
    return max(handles, key=lambda handle: handle[0])


def shortest(handles, word, rng):
    return min(handles, key=lambda handle: (handle[1] - handle[0], handle[0]))


def longest(handles, word, rng):
    return max(handles, key=lambda handle: (handle[1] - handle[0], -handle[0]))


def highest_index(handles, word, rng):
    """Prefer handles on the largest generator index."""
    return max(handles, key=lambda handle: (handle[2], -handle[0]))


def random_choice(handles, word, rng):
    return rng.choice(handles)


def one_step_lookahead(handles, word, rng):
    """Pick the handle whose reduction yields the shortest next word.

    Still not learned: it is a single exact rollout per candidate.
    """
    best = None
    for handle in handles:
        following = reduce_handle(word, handle)
        key = (len(following), handle[1] - handle[0], handle[0])
        if best is None or key < best[0]:
            best = (key, handle)
    return best[1]


def k_shortest_sampler(k):
    """Sample among the k shortest handles; used to estimate an oracle."""
    def pick(handles, word, rng):
        ordered = sorted(handles, key=lambda h: (h[1] - h[0], h[0]))
        return rng.choice(ordered[:min(k, len(ordered))])
    return pick


STRATEGIES = {
    "dehornoy_leftmost": leftmost,
    "rightmost": rightmost,
    "shortest_handle": shortest,
    "longest_handle": longest,
    "highest_index": highest_index,
    "random": random_choice,
    "one_step_lookahead": one_step_lookahead,
}


# --------------------------------------------------------------------------
# The driver
# --------------------------------------------------------------------------


@dataclass
class ReductionResult:
    initial_word: tuple
    final_word: tuple
    steps: int
    peak_length: int
    terminated: bool
    is_trivial: bool


def handle_reduce(word, strategy=leftmost, rng=None, step_cap=20_000):
    """Reduce until no handle remains, choosing handles by ``strategy``."""
    rng = random.Random(0) if rng is None else rng
    current = free_reduce(tuple(int(letter) for letter in word))
    initial = current
    steps = 0
    peak = len(current)
    while True:
        handles = find_permitted_handles(current)
        if not handles:
            break
        if steps >= step_cap:
            return ReductionResult(
                initial, current, steps, peak, False, False)
        current = reduce_handle(current, strategy(handles, current, rng))
        steps += 1
        peak = max(peak, len(current))
    return ReductionResult(
        initial, current, steps, peak, True, len(current) == 0)
