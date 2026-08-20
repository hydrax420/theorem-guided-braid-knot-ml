"""Exact one-sided certificates for the topology-informed unknot cascade."""

from __future__ import annotations

import hashlib
import itertools
import random
from dataclasses import dataclass
from functools import lru_cache

from core.permutation import num_components
from markov_equivalence.comparison.invariants import alexander_fingerprint
from markov_equivalence.embed.markov_moves import max_gen
from markov_equivalence.unknot.certificates import (
    fox_nontriviality_certificate,
)
from markov_equivalence.unknot.data import bennequin_certifies_nonunknot


Permutation = tuple[int, ...]


def _component_count(word, strands):
    return 1 if not word and strands == 1 else num_components(word, strands)


def compose(left: Permutation, right: Permutation) -> Permutation:
    """Return ``left ∘ right`` in function-composition order."""
    if len(left) != len(right):
        raise ValueError("permutations must have equal degree")
    return tuple(left[right[index]] for index in range(len(left)))


def inverse(permutation: Permutation) -> Permutation:
    result = [0] * len(permutation)
    for source, target in enumerate(permutation):
        result[target] = source
    return tuple(result)


def conjugate(conjugator: Permutation, value: Permutation) -> Permutation:
    return compose(compose(conjugator, value), inverse(conjugator))


def _parity(permutation: Permutation) -> int:
    inversions = sum(
        permutation[left] > permutation[right]
        for left in range(len(permutation))
        for right in range(left + 1, len(permutation)))
    return inversions % 2


@dataclass(frozen=True)
class FinitePermutationGroup:
    name: str
    degree: int
    elements: tuple[Permutation, ...]

    @property
    def identity(self) -> Permutation:
        return tuple(range(self.degree))

    @property
    def element_set(self):
        return frozenset(self.elements)


@lru_cache(maxsize=None)
def finite_permutation_group(name: str) -> FinitePermutationGroup:
    """Construct one supported small group by exhaustive permutations."""
    definitions = {
        "S3": (3, None),
        "A4": (4, 0),
        "S4": (4, None),
        "A5": (5, 0),
    }
    if name not in definitions:
        raise ValueError(
            f"unsupported finite group {name!r}; choose {sorted(definitions)}")
    degree, required_parity = definitions[name]
    elements = tuple(
        permutation
        for permutation in itertools.permutations(range(degree))
        if required_parity is None or _parity(permutation) == required_parity
    )
    return FinitePermutationGroup(name, degree, elements)


@lru_cache(maxsize=None)
def conjugacy_classes(name: str) -> tuple[tuple[Permutation, ...], ...]:
    group = finite_permutation_group(name)
    unseen = set(group.elements)
    classes = []
    while unseen:
        representative = min(unseen)
        orbit = {
            conjugate(element, representative)
            for element in group.elements
        }
        if not orbit <= group.element_set:
            raise AssertionError("conjugacy orbit left its finite group")
        classes.append(tuple(sorted(orbit)))
        unseen.difference_update(orbit)
    return tuple(sorted(classes, key=lambda values: (len(values), values)))


def _noncommuting_pair(assignment: tuple[Permutation, ...]):
    for left in range(len(assignment)):
        for right in range(left + 1, len(assignment)):
            if compose(assignment[left], assignment[right]) != compose(
                    assignment[right], assignment[left]):
                return left, right
    return None


def artin_group_action(
        word: tuple[int, ...] | list[int],
        assignment: tuple[Permutation, ...]) -> tuple[Permutation, ...]:
    """Propagate finite-group meridian images through an Artin braid."""
    current = list(assignment)
    if not current:
        raise ValueError("an assignment needs at least one strand image")
    degree = len(current[0])
    if any(len(value) != degree for value in current):
        raise ValueError("all group elements must have equal degree")
    for generator in word:
        generator = int(generator)
        index = abs(generator) - 1
        if generator == 0 or not 0 <= index < len(current) - 1:
            raise ValueError(f"invalid generator {generator}")
        upper, lower = current[index], current[index + 1]
        if generator > 0:
            current[index] = conjugate(upper, lower)
            current[index + 1] = upper
        else:
            current[index] = lower
            current[index + 1] = conjugate(inverse(lower), upper)
    return tuple(current)


def verify_finite_group_witness(word, witness) -> bool:
    """Verify a claimed noncommuting finite image of the closed-braid group."""
    try:
        word = tuple(int(generator) for generator in word)
        group = finite_permutation_group(str(witness["group"]))
        assignment = tuple(
            tuple(int(value) for value in permutation)
            for permutation in witness["meridian_images"])
        strands = max_gen(word) + 1 if word else 1
        if len(assignment) != strands:
            return False
        if any(value not in group.element_set for value in assignment):
            return False
        if _component_count(word, strands) != 1:
            return False
        pair = _noncommuting_pair(assignment)
        if pair is None:
            return False
        if tuple(witness.get("noncommuting_pair", ())) != pair:
            return False
        return artin_group_action(word, assignment) == assignment
    except (KeyError, TypeError, ValueError):
        return False


def _stable_seed(word, group_name):
    payload = repr((tuple(word), group_name)).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(),
                          "big")


def _candidate_assignments(values, strands, budget, rng):
    total = len(values) ** strands
    if total <= budget:
        yield from itertools.product(values, repeat=strands)
        return
    # Preserve deterministic, easy-to-audit coverage before seeded sampling.
    yielded = set()
    for offset in range(min(len(values), budget)):
        candidate = tuple(
            values[(offset + position) % len(values)]
            for position in range(strands))
        yielded.add(candidate)
        yield candidate
    while len(yielded) < budget:
        candidate = tuple(rng.choice(values) for _ in range(strands))
        if candidate in yielded:
            continue
        yielded.add(candidate)
        yield candidate


def search_finite_group_witness(
        word, group_name="S3", assignment_budget=100_000):
    """Search for, but never assume, a noncommuting finite-group witness."""
    if assignment_budget < 1:
        raise ValueError("assignment_budget must be positive")
    word = tuple(int(generator) for generator in word)
    strands = max_gen(word) + 1 if word else 1
    if _component_count(word, strands) != 1:
        raise ValueError("finite-group certificates require a knot closure")
    group = finite_permutation_group(group_name)
    rng = random.Random(_stable_seed(word, group_name))
    checked = 0
    searched_all = True
    for values in conjugacy_classes(group_name):
        if len(values) < 2:
            continue
        if not any(
                compose(left, right) != compose(right, left)
                for left in values for right in values):
            continue
        class_total = len(values) ** strands
        class_budget = min(assignment_budget - checked, class_total)
        if class_budget <= 0:
            searched_all = False
            break
        searched_all &= class_budget == class_total
        for assignment in _candidate_assignments(
                values, strands, class_budget, rng):
            checked += 1
            pair = _noncommuting_pair(assignment)
            if pair is None:
                continue
            if artin_group_action(word, assignment) != assignment:
                continue
            witness = {
                "type": "noncommuting_finite_group_image",
                "group": group.name,
                "permutation_degree": group.degree,
                "meridian_images": [list(value) for value in assignment],
                "noncommuting_pair": list(pair),
                "assignments_checked": checked,
                "search_complete_within_group": (
                    searched_all and checked >= sum(
                        len(candidate_class) ** strands
                        for candidate_class in conjugacy_classes(group_name)
                        if len(candidate_class) >= 2
                        and any(
                            compose(left, right) != compose(right, left)
                            for left in candidate_class
                            for right in candidate_class))),
            }
            if not verify_finite_group_witness(word, witness):
                raise AssertionError("finite-group search produced bad witness")
            return witness
        if checked >= assignment_budget:
            searched_all = False
            break
    return None


def finite_group_nontriviality_certificate(
        word, group_names=("S3", "A4"), assignment_budget=100_000):
    for group_name in group_names:
        witness = search_finite_group_witness(
            word, group_name, assignment_budget=assignment_budget)
        if witness is not None:
            return witness
    return None


def alexander_nontriviality_certificate(word):
    word = tuple(int(generator) for generator in word)
    if not word:
        return None
    fingerprint = alexander_fingerprint(word)
    if fingerprint == (1,):
        return None
    return {
        "type": "nontrivial_alexander_polynomial",
        "normalized_coefficients": list(fingerprint),
    }


def topology_certificate_cascade(
        word, finite_groups=("S3", "A4"), assignment_budget=100_000,
        collect_all=False):
    """Apply sound negative gates; an empty result is always an abstention."""
    word = tuple(int(generator) for generator in word)
    strands = max_gen(word) + 1 if word else 1
    components = _component_count(word, strands)
    if components != 1:
        raise ValueError(
            f"unknot detection requires one component, found {components}")
    certificates = []

    if bennequin_certifies_nonunknot(word):
        certificates.append({
            "type": "bennequin_inequality",
            "writhe": sum(1 if value > 0 else -1 for value in word),
            "braid_index": strands,
        })
        if not collect_all:
            return _cascade_result(word, strands, certificates)

    alexander = alexander_nontriviality_certificate(word)
    if alexander is not None:
        certificates.append(alexander)
        if not collect_all:
            return _cascade_result(word, strands, certificates)

    fox = fox_nontriviality_certificate(word)
    if fox is not None:
        certificates.append({
            "type": "nontrivial_fox_coloring", **fox})
        if not collect_all:
            return _cascade_result(word, strands, certificates)

    finite = finite_group_nontriviality_certificate(
        word, finite_groups, assignment_budget=assignment_budget)
    if finite is not None:
        certificates.append(finite)
    return _cascade_result(word, strands, certificates)


def _cascade_result(word, strands, certificates):
    return {
        "decision": (
            "certified_nonunknot" if certificates else "unresolved"),
        "certified": bool(certificates),
        "word": list(word),
        "braid_index": strands,
        "certificates": certificates,
        "warning": (
            None if certificates else
            "All implemented exact gates abstained; this does not certify "
            "the unknot."),
    }
