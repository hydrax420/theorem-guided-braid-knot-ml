"""Exact finite-field Fox-coloring certificates for closed braids."""

from __future__ import annotations

from markov_equivalence.embed.markov_moves import max_gen


def _rank_mod_prime(matrix, prime):
    values = [[int(value) % prime for value in row] for row in matrix]
    rows = len(values)
    columns = len(values[0]) if rows else 0
    rank = 0
    for column in range(columns):
        pivot = next(
            (row for row in range(rank, rows) if values[row][column]),
            None,
        )
        if pivot is None:
            continue
        values[rank], values[pivot] = values[pivot], values[rank]
        inverse = pow(values[rank][column], -1, prime)
        values[rank] = [value * inverse % prime
                        for value in values[rank]]
        for row in range(rows):
            if row == rank or not values[row][column]:
                continue
            factor = values[row][column]
            values[row] = [
                (left - factor * right) % prime
                for left, right in zip(values[row], values[rank])
            ]
        rank += 1
    return rank


def fox_coloring_nullity(word, prime):
    """Dimension of Fox p-colorings of the braid closure over F_p.

    Colors at the top of an n-braid are propagated through each crossing.
    Closing the braid imposes ``M c = c``. Constant colorings always give one
    dimension for a knot; nullity greater than one is therefore an exact
    certificate that a one-component closure is not the unknot.
    """
    if prime < 2:
        raise ValueError("prime must be at least 2")
    if not word:
        return 1
    strand_count = max_gen(word) + 1
    action = [
        [int(row == column) for column in range(strand_count)]
        for row in range(strand_count)
    ]
    for generator in word:
        if generator == 0 or abs(generator) >= strand_count:
            raise ValueError(f"invalid generator {generator}")
        index = abs(generator) - 1
        upper = action[index][:]
        lower = action[index + 1][:]
        if generator > 0:
            action[index] = [
                (2 * left - right) % prime
                for left, right in zip(upper, lower)
            ]
            action[index + 1] = upper
        else:
            action[index] = lower
            action[index + 1] = [
                (-left + 2 * right) % prime
                for left, right in zip(upper, lower)
            ]

    closure_matrix = [
        [
            (action[row][column] - int(row == column)) % prime
            for column in range(strand_count)
        ]
        for row in range(strand_count)
    ]
    return strand_count - _rank_mod_prime(closure_matrix, prime)


def fox_nontriviality_certificate(word, primes=(3, 5, 7)):
    """Return the first p giving a nonconstant coloring, or ``None``."""
    for prime in primes:
        nullity = fox_coloring_nullity(word, prime)
        if nullity > 1:
            return {"prime": prime, "nullity": nullity}
    return None
