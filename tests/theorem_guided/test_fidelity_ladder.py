from __future__ import annotations

from pathlib import Path
import random

import numpy as np
import pytest
import torch

from markov_equivalence.topology_unknot_v3.fidelity_ladder import (
    build_registry,
    run_rung,
)
from markov_equivalence.topology_unknot_v3.fidelity_ladder.rungs import (
    BurauParameterizedModel,
    BurauReference,
    LKBParameterizedModel,
    LKBReference,
    PermutationParameterizedModel,
    PermutationReference,
    _lkb_audit,
)
from markov_equivalence.topology_unknot_v3.fidelity_ladder.lkb_scale import (
    LKBBranchObserver,
    _generic_distinct_pair,
    _permutation,
    _random_trivial_permutation_block,
    artin_action,
    lkb_faithfulness_spotcheck,
    previous_ladder_word_hashes,
)


def test_registry_order_and_component_contracts_are_config_driven():
    registry = build_registry()
    assert list(registry) == [
        "z_b2", "symmetric_group", "reduced_burau", "lkb"]
    assert [entry.config.order for entry in registry.values()] == [1, 2, 3, 4]
    assert registry["z_b2"].config.target.kind == "continuous"
    assert registry["symmetric_group"].config.target.kind == "discrete"
    assert registry["reduced_burau"].config.target.maximum_dimension == 129
    assert registry["lkb"].config.target.maximum_dimension == 1297
    assert registry["lkb"].config.indices == tuple(range(4, 10))
    assert sum(registry["lkb"].config.examples("full").values()) == 100_000


def test_integer_rung_validates_the_scalar_plumbing():
    definition = build_registry()["z_b2"]
    report = run_rung(
        definition, profile="smoke", examples_by_index={2: 100},
        minimum_length=5, maximum_length=14)
    assert report["global"]["variance_explained"] == 1.0
    assert report["global"]["maximum_absolute_error"] == 0.0
    assert report["verdict"] == "rung_validated"


def test_permutation_reference_and_matrix_model_match_non_scalar_output():
    words = np.asarray([
        [1, 2, -3, 1, 0],
        [-2, 3, 1, -1, 2],
    ], dtype=np.int64)
    reference = PermutationReference(4).evaluate(words)
    model = PermutationParameterizedModel(4)(
        torch.from_numpy(words)).numpy()
    assert reference.shape == (2, 4)
    assert np.array_equal(reference, model)
    assert all(sorted(row.tolist()) == [0, 1, 2, 3] for row in model)


def test_discrete_rung_report_is_exact_at_every_index():
    definition = build_registry()["symmetric_group"]
    examples = {index: 20 for index in definition.config.indices}
    report = run_rung(
        definition, profile="smoke", examples_by_index=examples,
        minimum_length=5, maximum_length=14)
    assert report["global"]["exact_match_accuracy"] == 1.0
    assert all(value["exact_match_accuracy"] == 1.0
               for value in report["by_index"].values())
    assert report["verdict"] == "rung_validated"


@pytest.mark.parametrize("index", range(2, 10))
def test_general_burau_direct_blocks_match_independent_quotient(index):
    theta = 0.7
    reference = BurauReference(index, theta)
    model = BurauParameterizedModel(index, theta)
    direct = model.generator_matrices().detach().numpy()
    assert direct.shape == (index - 1, index - 1, index - 1)
    assert np.allclose(
        direct, np.stack(reference.generators), rtol=2e-14, atol=2e-14)


def test_burau_b9_rung_validates_at_dimension_eight():
    definition = build_registry()["reduced_burau"]
    examples = {index: 10 for index in definition.config.indices}
    examples[9] = 40
    report = run_rung(
        definition, profile="smoke", examples_by_index=examples,
        minimum_length=5, maximum_length=14, batch_size=32)
    b9 = report["by_index"]["9"]
    contract = report["component_contract"]["by_index"]["9"]
    assert contract["model"]["matrix_dimension"] == 8
    assert b9["variance_explained"] > 0.999999999
    assert b9["maximum_absolute_error"] < 1e-10
    assert report["algebra_audit"]["passed"] is True


def test_lkb_dimension_formula_and_all_b9_relations_are_audited():
    definition = build_registry()["lkb"]
    audit = _lkb_audit(definition.config)
    row = next(
        value for value in audit["rows"] if value["braid_index"] == 9)
    assert row["braid_index"] == 9
    assert row["matrix_dimension"] == 36
    assert row["dimension_formula"] == "n(n-1)/2"
    assert audit["maximum_relation_residual"] < 1e-9
    assert audit["maximum_inverse_residual"] < 1e-9
    assert audit["passed"] is True


def test_lkb_reference_uses_independent_bigelow_basis_construction():
    reference = LKBReference(5, q=0.55, t=1.3)
    assert "Bigelow_Theorem_4_1" in reference.metadata()["implementation"]
    model = LKBParameterizedModel(5, q=0.55, t=1.3)
    assert np.allclose(
        np.stack(reference.generators),
        model.generator_matrices().detach().numpy(),
        rtol=5e-14, atol=5e-14)


def test_lkb_reference_and_parametrized_model_match_on_words():
    words = np.asarray([
        [1, 2, -1, 3, 0, 0],
        [-3, 2, 1, -2, 3, 1],
    ], dtype=np.int64)
    reference = LKBReference(4, q=0.55, t=1.3).evaluate(words)
    model = LKBParameterizedModel(4, q=0.55, t=1.3)(
        torch.from_numpy(words)).detach().numpy()
    assert reference.shape == model.shape == (2, 37)
    assert np.allclose(reference, model, rtol=1e-11, atol=1e-11)


def test_burau_and_lkb_parameters_receive_gradients():
    word = torch.tensor([[1, 2, -1, 3]], dtype=torch.long)
    burau = BurauParameterizedModel(4, theta=0.7)
    burau(word).sum().backward()
    assert burau.theta.grad is not None
    assert torch.isfinite(burau.theta.grad)

    lkb = LKBParameterizedModel(4, q=0.55, t=1.3)
    lkb(word).sum().backward()
    assert lkb.q.grad is not None and lkb.t.grad is not None
    assert torch.isfinite(lkb.q.grad)
    assert torch.isfinite(lkb.t.grad)


def test_artin_action_certifies_relations_and_nontrivial_balanced_suffix():
    identity = tuple((value,) for value in range(1, 6))
    assert artin_action(5, [2, -2]) == identity
    assert artin_action(5, [1, 2, 1]) == artin_action(5, [2, 1, 2])
    assert artin_action(5, [1, 1, -3, -3]) != identity


def test_lkb_branch_observer_exercises_all_seven_cases():
    observer = LKBBranchObserver()
    observer(9, [list(range(1, 9)), list(range(-8, 0))])
    report = observer.report()
    assert report["global"]["all_seven_cases_nonzero"] is True
    assert len(report["global"]["cases"]) == 7


def test_lkb_numeric_faithfulness_spotcheck_has_no_smoke_collisions():
    report = lkb_faithfulness_spotcheck(pairs=12)
    assert report["collisions"] == 0
    assert report["minimum_feature_linf_distance"] > 1e-10
    assert report["passed"] is True


def test_insertion_blocks_preserve_writhe_and_permutation():
    """Every shape is checked, because the obvious one is wrong.

    A plain commutator of two generators is permutation-nontrivial when they
    are adjacent and braid-trivial when they are not.
    """
    rng = random.Random(20260805)
    identity = {index: tuple(range(index)) for index in range(4, 10)}
    seen_lengths = set()
    for _ in range(400):
        index = rng.randint(4, 9)
        block = _random_trivial_permutation_block(rng, index)
        assert _permutation(index, block) == identity[index]
        assert sum(int(np.sign(token)) for token in block) == 0
        seen_lengths.add(len(block))
    # The pairs must not all come from one algebraic family.
    assert len(seen_lengths) >= 4


def test_generic_pairs_are_distinct_by_full_artin_comparison():
    rng = random.Random(4242)
    offsets = set()
    for index in range(4, 10):
        for _ in range(6):
            first, second = _generic_distinct_pair(rng, index)
            # Certified distinct by a complete solution to the word problem.
            assert artin_action(index, first) != artin_action(index, second)
            # Matched on the nuisance variables a cruder invariant would catch.
            assert (sum(int(np.sign(token)) for token in first)
                    == sum(int(np.sign(token)) for token in second))
            assert _permutation(index, first) == _permutation(index, second)
            offsets.add(len(second) - len(first))
    assert len(offsets) >= 3


def test_generic_pairs_insert_at_varying_positions_not_only_the_end():
    rng = random.Random(77)
    trials = 40
    tail_only = sum(
        1 for _ in range(trials)
        for first, second in [_generic_distinct_pair(rng, 6)]
        if second[:len(first)] == first)
    # The superseded construction was a pure suffix every single time.
    assert tail_only < trials


def test_previous_ladder_stream_replay_is_hash_verified():
    report_path = (
        Path(__file__).resolve().parents[2] / "results" / "theorem_guided" /
        "topology_v3_exact_representation_ladder.json")
    hashes, report = previous_ladder_word_hashes(report_path)
    assert len(hashes) == report["unique_excluded_index_word_hashes"]
    assert len(hashes) == 184_981
    assert report["replay_verified"] is True
