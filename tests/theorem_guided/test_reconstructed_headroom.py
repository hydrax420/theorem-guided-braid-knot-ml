import json
from pathlib import Path
import random

import numpy as np
import sympy as sym

from markov_equivalence.topology_unknot_v3.hietarinta_basin_predictability import (
    RARE_THREE_LABELS,
    TWO_TWO_LABELS,
    class_label,
    initial_matrix,
    invariant_features,
    regenerate_initial_parameters,
)
from markov_equivalence.topology_unknot_v3.pivot_order_headroom import (
    eliminate_with_cost,
)


def test_symbolic_pivot_rules_preserve_the_exact_determinant():
    t = sym.Symbol("t")
    matrix = sym.Matrix([[1 + t, t, 0], [t**2, 1, t], [1, 0, 1 - t]])
    results = [
        eliminate_with_cost(matrix, rule, random.Random(7))[0]
        for rule in ("first", "min_size", "max_size", "min_row_then_col",
                     "random")
    ]
    assert all(sym.cancel(result - matrix.det()) == 0 for result in results)


def test_hietarinta_initialization_rebuild_has_declared_contract():
    root = Path(__file__).resolve().parents[2]
    source = json.loads((
        root / "results" / "theorem_guided" /
        "topology_v3_hietarinta_ybe_1024.json").read_text())
    parameters = regenerate_initial_parameters(source["config"])
    assert parameters.shape == (1024, 34)
    features = invariant_features(parameters[0])
    assert features.shape == (19,)
    matrix = initial_matrix(parameters[0])
    assert np.isfinite(matrix).all()
    labels = [class_label(record) for record in source["restarts"]]
    assert sum(label in TWO_TWO_LABELS for label in labels) == 64
    assert sum(label in RARE_THREE_LABELS for label in labels) == 35
