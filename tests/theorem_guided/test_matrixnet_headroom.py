import numpy as np
import torch

from markov_equivalence.matrixnet_headroom.audit import (
    _aggregate_by_element,
    _paired_bootstrap,
    adjacent_word_permutations,
    lexical_features,
    permutation_orders,
)
from markov_equivalence.matrixnet_headroom.replication import (
    PositionalWordMLP,
    ProductMatrixClassifier,
    stratified_element_split,
)


def test_adjacent_words_and_orders():
    words = np.asarray([
        [0, 0, 0],
        [1, 0, 0],
        [1, 2, 0],
        [1, 2, 1],
    ])
    permutations = adjacent_word_permutations(words, degree=3)
    assert permutation_orders(permutations).tolist() == [1, 2, 3, 2]


def test_lexical_features_include_positions_unigrams_and_bigrams():
    words = np.asarray([[0, 1, 0], [1, 0, 1]])
    features = lexical_features(words, num_generators=2)
    assert features.shape == (2, 6 + 2 + 4)
    assert features[0, 6:8].tolist() == [2, 1]
    assert features[0, 8:].tolist() == [0, 1, 1, 0]


def test_element_aggregation_averages_spelling_scores():
    permutations = np.asarray([[0, 1, 2], [0, 1, 2], [1, 0, 2]])
    labels = np.asarray([0, 0, 1])
    scores = {"m": np.asarray([[2.0, 0.0], [0.0, 2.0], [0.0, 3.0]])}
    element_labels, aggregated, counts = _aggregate_by_element(
        permutations, labels, scores
    )
    assert counts.tolist() == [2, 1]
    assert element_labels.tolist() == [0, 1]
    assert aggregated["m"].tolist() == [[1.0, 1.0], [0.0, 3.0]]


def test_paired_bootstrap_detects_uniform_advantage():
    candidate = np.ones(200, dtype=bool)
    baseline = np.zeros(200, dtype=bool)
    result = _paired_bootstrap(candidate, baseline, seed=7, resamples=200)
    assert result["observed_difference"] == 1.0
    assert result["ci95_low"] == 1.0


def test_group_split_has_no_element_overlap():
    words = np.asarray([
        [0, 0, 0], [1, 1, 0],
        [1, 0, 0], [0, 1, 0],
        [2, 0, 0], [0, 2, 0],
        [1, 2, 0], [2, 1, 0],
        [1, 2, 1], [2, 1, 2],
    ])
    permutations = adjacent_word_permutations(words, degree=3)
    labels = permutation_orders(permutations)
    split = stratified_element_split(
        permutations, labels, seed=11, validation_fraction=0.2, test_fraction=0.2
    )
    element_sets = {
        name: {tuple(row) for row in permutations[indices]}
        for name, indices in split.items()
    }
    assert not element_sets["train"] & element_sets["val"]
    assert not element_sets["train"] & element_sets["test"]
    assert not element_sets["val"] & element_sets["test"]


def test_replication_models_have_expected_shapes_and_gradients():
    words = torch.tensor([[0, 1, 2, 0], [2, 1, 0, 0]], dtype=torch.long)
    matrix_model = ProductMatrixClassifier()
    word_model = PositionalWordMLP(word_length=4)
    matrix_logits = matrix_model(words)
    word_logits = word_model(words)
    assert matrix_logits.shape == (2, 16)
    assert word_logits.shape == (2, 16)
    (matrix_logits.sum() + word_logits.sum()).backward()
    assert matrix_model.resout.weight.grad is not None
    assert word_model.head.input.weight.grad is not None
