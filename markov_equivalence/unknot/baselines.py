"""Transparent symbolic and lexical baselines for unknot detection."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from markov_equivalence.unknot.data import (
    MAX_GENERATOR, bennequin_certifies_nonunknot, max_gen, writhe,
)


def _token_index(generator):
    if generator < 0:
        return abs(generator) - 1
    return MAX_GENERATOR + generator - 1


def coarse_features(word):
    return np.asarray([len(word), writhe(word), max_gen(word)], dtype=float)


def spelling_features(word):
    """Coarse features plus signed unigrams, bigrams, and local patterns."""
    vocabulary = 2 * MAX_GENERATOR
    unigrams = np.zeros(vocabulary, dtype=float)
    bigrams = np.zeros((vocabulary, vocabulary), dtype=float)
    for generator in word:
        unigrams[_token_index(generator)] += 1
    for left, right in zip(word, word[1:]):
        bigrams[_token_index(left), _token_index(right)] += 1
    inverse_adjacencies = sum(
        left == -right for left, right in zip(word, word[1:]))
    sign_changes = sum(
        (left > 0) != (right > 0) for left, right in zip(word, word[1:]))
    extras = np.asarray([
        inverse_adjacencies, sign_changes, np.count_nonzero(unigrams),
    ], dtype=float)
    return np.concatenate([coarse_features(word), unigrams,
                           bigrams.reshape(-1), extras])


def _fit_and_score(train_rows, test_rows, feature_function):
    x_train = np.stack([feature_function(row["word"]) for row in train_rows])
    y_train = np.asarray([row["label"] for row in train_rows], dtype=int)
    x_test = np.stack([feature_function(row["word"]) for row in test_rows])
    y_test = np.asarray([row["label"] for row in test_rows], dtype=int)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced", max_iter=3000, random_state=0),
    )
    model.fit(x_train, y_train)
    probability = model.predict_proba(x_test)[:, 1]
    prediction = probability >= 0.5
    return {
        "accuracy": float(accuracy_score(y_test, prediction)),
        "f1": float(f1_score(y_test, prediction, zero_division=0)),
        "auc": float(roc_auc_score(y_test, probability)),
        "n_train": len(train_rows),
        "n_test": len(test_rows),
    }


def evaluate_baselines(train_rows, test_rows):
    positives = [row for row in test_rows if row["label"] == 1.0]
    negatives = [row for row in test_rows if row["label"] == 0.0]
    false_rejections = sum(
        bennequin_certifies_nonunknot(row["word"]) for row in positives)
    certified_negatives = sum(
        bennequin_certifies_nonunknot(row["word"]) for row in negatives)
    return {
        "bennequin_filter": {
            "negative_coverage": certified_negatives / len(negatives),
            "positive_false_rejection_rate": false_rejections / len(positives),
        },
        "coarse_logistic": _fit_and_score(
            train_rows, test_rows, coarse_features),
        "spelling_logistic": _fit_and_score(
            train_rows, test_rows, spelling_features),
    }
