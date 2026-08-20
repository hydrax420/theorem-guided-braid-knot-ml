"""
Tests for core.seeding.set_seed.

Verifies that two runs of the same RNG-using code produce identical
output when seeded with the same seed, and different output otherwise.
"""

import random

import pytest

from core.seeding import set_seed


def _draw():
    return [random.random() for _ in range(8)]


def test_same_seed_gives_same_python_random():
    set_seed(123)
    a = _draw()
    set_seed(123)
    b = _draw()
    assert a == b


def test_different_seeds_diverge():
    set_seed(0)
    a = _draw()
    set_seed(1)
    b = _draw()
    assert a != b


def test_set_seed_affects_numpy():
    np = pytest.importorskip("numpy")
    set_seed(42)
    a = np.random.rand(8).tolist()
    set_seed(42)
    b = np.random.rand(8).tolist()
    assert a == b


def test_set_seed_affects_torch():
    torch = pytest.importorskip("torch")
    set_seed(42)
    a = torch.rand(8).tolist()
    set_seed(42)
    b = torch.rand(8).tolist()
    assert a == b
