import copy
import random

import pytest
import torch

from markov_equivalence.embed.markov_moves import random_markov_view
from markov_equivalence.topology_unknot.certificates import (
    alexander_nontriviality_certificate,
    finite_group_nontriviality_certificate,
    topology_certificate_cascade,
    verify_finite_group_witness,
)
from markov_equivalence.topology_unknot.predict import (
    load_policy,
    topology_informed_predict,
)
from markov_equivalence.topology_unknot.search_policy import (
    MOVE_KINDS,
    SimplificationPolicy,
    build_verified_policy_corpus,
    encode_states,
    guided_path_search,
)
from markov_equivalence.unknot.path_search import verify_certificate


def test_alexander_certificate_is_one_sided_and_markov_invariant():
    assert alexander_nontriviality_certificate([1]) is None
    certificate = alexander_nontriviality_certificate([-1, -1, -1])
    assert certificate == {
        "type": "nontrivial_alexander_polynomial",
        "normalized_coefficients": [1, -1, 1],
    }
    rng = random.Random(91)
    for _ in range(10):
        unknot = random_markov_view(
            [1], rng, n_moves=12, max_len=30, max_gen_allowed=8)
        assert alexander_nontriviality_certificate(unknot) is None


def test_finite_group_witness_is_exact_and_tamper_evident():
    witness = finite_group_nontriviality_certificate(
        [1, 1, 1], group_names=("S3",), assignment_budget=100)
    assert witness is not None
    assert verify_finite_group_witness([1, 1, 1], witness)
    tampered = copy.deepcopy(witness)
    tampered["meridian_images"][0] = [0, 1, 2]
    assert not verify_finite_group_witness([1, 1, 1], tampered)
    assert finite_group_nontriviality_certificate(
        [1], group_names=("S3", "A4"),
        assignment_budget=10_000) is None

    rng = random.Random(92)
    for _ in range(5):
        view = random_markov_view(
            [1, 1, 1], rng, n_moves=10,
            max_len=20, max_gen_allowed=5)
        view_witness = finite_group_nontriviality_certificate(
            view, group_names=("S3",), assignment_budget=10_000)
        assert view_witness is not None
        assert verify_finite_group_witness(view, view_witness)


def test_exact_cascade_abstains_on_unknots_and_rejects_links():
    result = topology_certificate_cascade([1])
    assert result["decision"] == "unresolved"
    assert not result["certified"]
    assert topology_certificate_cascade(
        [-1, -1, -1])["decision"] == "certified_nonunknot"
    with pytest.raises(ValueError, match="one component"):
        topology_certificate_cascade([1, 1])


def test_policy_corpus_and_guided_search_keep_exact_verification():
    corpus = build_verified_policy_corpus(
        train_cases=8, validation_cases=3, test_cases=3, seed=13,
        min_walk_steps=2, max_walk_steps=4, max_depth=6,
        max_word_length=6, max_strands=3, max_states=20_000)
    assert corpus["metadata"]["endpoint_overlap"] == 0
    endpoints = []
    for split in ("train", "validation", "test"):
        for case in corpus["splits"][split]["cases"]:
            endpoints.append(case["start"])
            assert verify_certificate(case["certificate"], case["start"])
    assert len(endpoints) == len(set(endpoints))

    model = SimplificationPolicy(
        max_generator=2, max_strands=3,
        embedding_dim=12, hidden_dim=16, layers=1)
    words, strands = encode_states(endpoints[:2], max_word_length=6)
    outputs = model(words, strands)
    assert outputs["policy_logits"].shape == (2, len(MOVE_KINDS))
    assert outputs["distance"].shape == (2,)
    start = corpus["splits"]["test"]["cases"][0]["start"]
    certificate = guided_path_search(
        model, start, max_depth=6, max_word_length=6,
        max_strands=3, max_states=20_000)
    assert certificate is not None
    assert verify_certificate(certificate, start)


def test_policy_loader_enforces_gate_and_inference_separates_certificates(
        tmp_path):
    model = SimplificationPolicy(
        max_generator=2, max_strands=3,
        embedding_dim=12, hidden_dim=16, layers=1)
    path = tmp_path / "policy.pt"
    torch.save({
        "protocol": "verified_markov_search_policy_v1",
        "state_dict": model.state_dict(),
        "model_configuration": {
            "max_generator": 2,
            "max_strands": 3,
            "embedding_dim": 12,
            "hidden_dim": 16,
            "layers": 1,
        },
        "validation_gate": {"passed": False},
    }, path)
    with pytest.raises(RuntimeError, match="validation gate"):
        load_policy(path, device="cpu")
    loaded, _, _, _ = load_policy(
        path, device="cpu", allow_ungated=True)
    assert isinstance(loaded, SimplificationPolicy)

    negative = topology_informed_predict(
        [1, 1, 1], use_release_residual=False)
    assert negative["decision"] == "certified_nonunknot"
    assert negative["residual_model"]["status"] == "not_run_certified"
    positive = topology_informed_predict(
        [1, 2], exact_search_without_policy=True,
        use_release_residual=False, search_max_depth=4,
        search_max_word_length=5, search_max_strands=3,
        search_max_states=20_000)
    assert positive["decision"] == "certified_unknot"
    assert positive["search"]["certificate"]["length"] == 2
