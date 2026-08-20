from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest
import torch

from markov_equivalence.topology_unknot_v3.auxiliary import (
    AlexanderAuxiliaryDataset,
    AlexanderAuxiliaryHead,
    build_alexander_corpus,
    masked_alexander_loss,
)
from markov_equivalence.topology_unknot_v3.model import (
    StableUnimodularTraceEncoder,
    StableUnimodularUnknotClassifier,
    TopologyFusedUnknotClassifier,
)
from markov_equivalence.topology_unknot_v3.features import (
    build_topology_feature_cache,
    feature_lookup,
    load_topology_feature_cache,
    save_topology_feature_cache,
)
from markov_equivalence.topology_unknot_v3.jones import (
    evaluate_laurent_polynomial,
    jones_nontriviality_certificate,
    jones_polynomial,
    multi_point_jones_features,
)
from markov_equivalence.topology_unknot_v3.r_matrix import (
    enhanced_markov_invariant,
    enhancement_residuals,
)
from markov_equivalence.unknot.algebra_model import signed_onehot_batch
from markov_equivalence.topology_unknot_v3.train_residual import (
    CurriculumPairedDataset,
    ExponentialMovingAverage,
    _strict_encode,
    ordered_ablation_configurations,
    residual_gate_audit,
)
from markov_equivalence.topology_unknot_v3.cascade import (
    topology_v3_certificate_cascade,
)
from markov_equivalence.topology_unknot_v3.predict import topology_v3_predict
from markov_equivalence.topology_unknot_v3.shortcut_data import (
    build_shortcut_matched_development,
    complete_pairs,
)
from markov_equivalence.topology_unknot_v3.prejones_data import (
    build_prejones_development,
    stratified_source_split,
)
from markov_equivalence.topology_unknot_v3.prejones_predict import (
    load_prejones_residual,
    parse_prejones_word,
    prejones_topology_predict,
)
from markov_equivalence.topology_unknot_v3.train_prejones import (
    TRAINING_PROTOCOL,
)
from markov_equivalence.topology_unknot_v3.aggregate_prejones import (
    aggregate_reports,
)
from markov_equivalence.topology_unknot_v3.jones_distill import (
    build_jones_distillation_corpus,
    load_jones_corpus,
    save_jones_corpus,
)
from markov_equivalence.topology_unknot_v3.prejones_family_data import (
    PROTOCOL as FAMILY_DATA_PROTOCOL,
    load_family_development,
)
from markov_equivalence.topology_unknot_v3.train_prejones_family import (
    SourceOrbitDataset,
    _source_orbits,
)
from markov_equivalence.topology_unknot_v3.evaluate_jones_fidelity import (
    FidelityAccumulator,
    PROTOCOL as FIDELITY_PROTOCOL,
    length_bucket,
    parse_args as parse_fidelity_args,
)
from markov_equivalence.topology_unknot_v3.audit_jones_provenance import (
    audit_provenance,
)


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "theorem_guided"


def _words():
    return torch.tensor([
        [1, -2, 3, 1, -2, 0, 0, 0],
        [2, 1, 2, -3, 4, 0, 0, 0],
        [1, -1, 2, -2, 0, 0, 0, 0],
    ], dtype=torch.long)


def test_unimodular_generators_have_traceless_logs_and_unit_determinant():
    torch.manual_seed(3)
    model = StableUnimodularUnknotClassifier(matrix_size=6)
    basis = torch.eye(8)
    logs = model.encoder.generator_logs(basis)
    traces = torch.diagonal(logs, dim1=-2, dim2=-1).sum(-1)
    assert torch.max(traces.abs()).item() < 1e-6
    assert model.determinant_residual().item() < 2e-6
    assert model.inverse_residual().item() < 2e-6


def test_running_scale_preserve_matches_direct_power_traces():
    torch.manual_seed(5)
    stable = StableUnimodularTraceEncoder(
        matrix_size=6, n_trace_powers=6,
        running_renormalization=True, scale_mode="preserve")
    direct = StableUnimodularTraceEncoder(
        matrix_size=6, n_trace_powers=6,
        running_renormalization=False, scale_mode="preserve")
    direct.load_state_dict(stable.state_dict())
    encoded = signed_onehot_batch(_words())
    stable_features = stable.trace_features(encoded)
    direct_features = direct.trace_features(encoded)
    assert torch.allclose(
        stable_features, direct_features, rtol=3e-5, atol=3e-6)


def test_scale_blind_mode_is_finite_and_deliberately_different():
    torch.manual_seed(7)
    preserve = StableUnimodularTraceEncoder(scale_mode="preserve")
    blind = StableUnimodularTraceEncoder(scale_mode="blind")
    blind.load_state_dict(preserve.state_dict())
    encoded = signed_onehot_batch(_words())
    preserved = preserve.trace_features(encoded)
    blinded = blind.trace_features(encoded)
    assert torch.isfinite(blinded).all()
    assert not torch.allclose(preserved, blinded)


@pytest.mark.parametrize("matrix_size", [6, 8, 12])
def test_configurable_matrix_dimensions_run(matrix_size):
    torch.manual_seed(matrix_size)
    model = StableUnimodularUnknotClassifier(matrix_size=matrix_size)
    model.eval()
    with torch.no_grad():
        logits = model(_words())
    assert logits.shape == (3, 1)
    assert torch.isfinite(logits).all()


def test_legacy_warm_start_drops_only_logdet_input():
    checkpoint = RESULTS / "unknot_algebra_grid_v3_seed42.pt"
    if not checkpoint.exists():
        pytest.skip("publication archive intentionally excludes checkpoints")
    model = StableUnimodularUnknotClassifier(matrix_size=6)
    transfer = model.load_legacy_checkpoint(checkpoint)
    assert transfer["dropped_feature"] == (
        "legacy_log_absolute_determinant")
    assert len(transfer["copied_tensors"]) == 17
    model.eval()
    with torch.no_grad():
        assert torch.isfinite(model(_words())).all()


def test_padding_and_free_inverse_pair_have_identical_features():
    torch.manual_seed(11)
    encoder = StableUnimodularTraceEncoder()
    empty = torch.zeros((1, 8), dtype=torch.long)
    free_pair = torch.tensor(
        [[1, -1, 0, 0, 0, 0, 0, 0]], dtype=torch.long)
    empty_features = encoder.trace_features(signed_onehot_batch(empty))
    pair_features = encoder.trace_features(signed_onehot_batch(free_pair))
    assert torch.allclose(
        empty_features, pair_features, rtol=2e-5, atol=2e-6)


def test_alexander_auxiliary_corpus_is_exact_and_split_disjoint():
    corpus = build_alexander_corpus(
        10, seed=19, minimum_length=3, maximum_length=9,
        maximum_strands=4, coefficient_width=9)
    train = corpus["splits"]["train"]
    validation = corpus["splits"]["validation"]
    assert {row["example_id"] for row in train}.isdisjoint(
        {row["example_id"] for row in validation})
    assert all(len(row["target"]) == 11 for row in train + validation)
    assert all(sum(row["coefficient_mask"]) == len(
        row["alexander_fingerprint"]) for row in train + validation)
    sample = AlexanderAuxiliaryDataset(train, maximum_length=9)[0]
    assert sample["word"].shape == (9,)
    assert sample["target"].shape == (11,)


def test_masked_alexander_head_and_loss_backpropagate():
    torch.manual_seed(23)
    head = AlexanderAuxiliaryHead(
        embedding_dimension=5, hidden_dimension=7, coefficient_width=3)
    embedding = torch.randn(4, 5, requires_grad=True)
    target = torch.randn(4, 5)
    mask = torch.tensor([
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0],
        [1.0, 0.0, 0.0],
    ])
    losses = masked_alexander_loss(head(embedding), target, mask)
    losses.total.backward()
    assert torch.isfinite(losses.total)
    assert embedding.grad is not None
    assert torch.isfinite(embedding.grad).all()


def test_exact_jones_polynomial_is_markov_and_braid_invariant():
    trefoil = [1, 1, 1]
    polynomial = jones_polynomial(trefoil, strands=2)
    assert polynomial != ((0, 1),)
    assert jones_polynomial([*trefoil, 2], strands=3) == polynomial
    assert jones_polynomial([*trefoil, -2], strands=3) == polynomial
    assert jones_polynomial([1, 2, 1, 2], strands=3) == (
        jones_polynomial([2, 1, 2, 2], strands=3))
    assert jones_polynomial([], strands=1) == ((0, 1),)
    assert jones_polynomial([1], strands=2) == ((0, 1),)


def test_jones_certificate_is_one_sided_and_multi_point_stable():
    assert jones_nontriviality_certificate([1], strands=2) is None
    certificate = jones_nontriviality_certificate(
        [1, 1, 1], strands=2)
    assert certificate["type"] == "nontrivial_jones_polynomial"
    original = multi_point_jones_features([1, 1, 1], strands=2)
    stabilized = multi_point_jones_features([1, 1, 1, -2], strands=3)
    assert original == pytest.approx(stabilized, abs=1e-12)


def test_analytic_r_matrix_satisfies_every_enhancement_identity():
    residuals = enhancement_residuals(0.81)
    assert set(residuals) == {
        "yang_baxter", "hecke", "inverse", "enhancement_commutator",
        "positive_partial_trace", "negative_partial_trace",
        "far_commutation",
    }
    assert max(residuals.values()) < 2e-12


@pytest.mark.parametrize(
    ("word", "strands"),
    [([], 1), ([1], 2), ([-1], 2), ([1, 1, 1], 2),
     ([1, 2], 3), ([1, 2, 1, 2], 3)],
)
def test_enhanced_r_trace_matches_independent_tl_evaluator(word, strands):
    a_value = 0.8
    polynomial_value = evaluate_laurent_polynomial(
        jones_polynomial(word, strands=strands), a_value)
    r_value = enhanced_markov_invariant(
        word, strands, q=a_value ** 2)
    assert r_value == pytest.approx(polynomial_value, rel=2e-12, abs=2e-12)


def test_topology_feature_cache_is_content_addressed_and_markov_invariant(
        tmp_path):
    rows = {
        "train": [
            {"word": [1, 1, 1], "label": 0.0},
            {"word": [1, 1, 1, -2], "label": 0.0},
        ],
        "validation": [{"word": [1], "label": 1.0}],
    }
    cache = build_topology_feature_cache(rows, mode="jones")
    assert cache["metadata"]["labels_used_to_compute_features"] is False
    assert feature_lookup(cache, [1, 1, 1]) == pytest.approx(
        feature_lookup(cache, [1, 1, 1, -2]), abs=1e-12)
    path = tmp_path / "features.json"
    save_topology_feature_cache(cache, path)
    loaded = load_topology_feature_cache(path)
    assert feature_lookup(loaded, [1]) == pytest.approx(
        [torch.log(torch.tensor(2.0)).item()] * 4, rel=1e-6)


def test_fused_classifier_supports_topology_and_topology_free_ablations():
    torch.manual_seed(29)
    fused = TopologyFusedUnknotClassifier(
        matrix_size=8, topology_feature_dimension=4)
    topology = torch.randn(len(_words()), 4)
    logits = fused(_words(), topology)
    logits.sum().backward()
    assert logits.shape == (3, 1)
    assert torch.isfinite(logits).all()
    assert fused.topology_projection[1].weight.grad is not None

    stable = TopologyFusedUnknotClassifier(
        matrix_size=8, topology_feature_dimension=0)
    assert stable(_words()).shape == (3, 1)
    with pytest.raises(ValueError, match="nonempty"):
        stable(_words(), topology)


def test_curriculum_filters_pairs_without_truncating_presentations():
    rows = [
        {"pair_id": "p", "label": 1.0, "word": [1]},
        {"pair_id": "p", "label": 0.0, "word": [1, 1, 1]},
    ]
    assert len(CurriculumPairedDataset(
        rows, length_limit=2, padding_length=3)) == 0
    dataset = CurriculumPairedDataset(
        rows, length_limit=3, padding_length=3)
    assert len(dataset) == 1
    assert dataset[0]["negative_mask"].sum().item() == 3
    with pytest.raises(ValueError, match="refusing to truncate"):
        _strict_encode([1, 1, 1], 2)


def test_ema_and_ordered_ablation_protocol_are_explicit():
    torch.manual_seed(31)
    model = TopologyFusedUnknotClassifier(matrix_size=6)
    ema = ExponentialMovingAverage(model, decay=0.5)
    before = deepcopy(ema.shadow)
    with torch.no_grad():
        next(model.parameters()).add_(2.0)
    ema.update(model)
    first_key = next(iter(dict(model.named_parameters())))
    assert torch.allclose(
        ema.shadow[first_key], before[first_key] + 1.0)
    copy = TopologyFusedUnknotClassifier(matrix_size=6)
    ema.copy_to(copy)
    assert torch.allclose(copy.state_dict()[first_key], ema.shadow[first_key])
    names = [item["name"] for item in ordered_ablation_configurations()]
    assert names == [
        "stable_d6_preserve", "stable_d8_preserve",
        "stable_d12_preserve", "stable_d8_blind",
        "stable_d8_preserve_jones",
    ]


def test_residual_gate_rejects_a_single_class_after_exact_certificates():
    train = [
        {"pair_id": "train", "label": 1.0, "word": [1]},
        {"pair_id": "train", "label": 0.0, "word": [1, 1, 1],
         "certificate": {"type": "nontrivial_fox_coloring"}},
    ]
    validation = [
        {"pair_id": "val", "label": 1.0, "word": [1]},
        {"pair_id": "val", "label": 0.0, "word": [1, 1, 1],
         "certificate": {"type": "nontrivial_jones_polynomial"}},
    ]
    audit = residual_gate_audit(train, validation)
    assert audit["both_classes_present"] is False
    assert audit["validation_label_counts"] == {1: 1}
    assert audit["spelling_baseline"] is None


def test_v3_cascade_adds_jones_and_unit_value_remains_an_abstention():
    hard = json.loads((
        RESULTS / "unknot_alexander_trivial_frozen.json"
    ).read_text())
    negative = next(
        row for row in hard["presentation_predictions"]
        if int(row["label"]) == 0)
    result = topology_v3_certificate_cascade(
        negative["word"], finite_groups=(), assignment_budget=1)
    assert result["certified"] is True
    assert result["source"] == "exact_jones_polynomial"

    unknot = topology_v3_certificate_cascade(
        [1], finite_groups=(), assignment_budget=1)
    assert unknot["certified"] is False
    assert unknot["jones"]["status"] == "unit_polynomial_abstention"


def test_v3_inference_can_stop_unresolved_without_any_neural_residual():
    result = topology_v3_predict(
        [1], finite_groups=(), assignment_budget=1,
        use_release_residual=False)
    assert result["decision"] == "unresolved"
    assert result["certified"] is False
    assert result["residual_model"]["status"] == "disabled"


def test_shortcut_matching_never_copies_test_or_manufactures_residual_class():
    def rows(split, count):
        result = []
        for index in range(count):
            pair_id = f"{split}:{index}"
            result.extend([
                {
                    "pair_id": pair_id, "label": 1.0,
                    "word": [1, -1, 1],
                    "certificate": "known_unknot_path",
                },
                {
                    "pair_id": pair_id, "label": 0.0,
                    "word": [1, 1, 1],
                    "certificate": {
                        "type": "nontrivial_fox_coloring", "prime": 3},
                },
            ])
        return result

    source = {
        "metadata": {"protocol": "synthetic"},
        "splits": {
            "train": rows("train", 8),
            "validation": rows("validation", 4),
            "test": [{"sentinel": "must not be copied"}],
        },
    }
    matched = build_shortcut_matched_development(
        source, retain_fraction=1.0, maximum_spelling_auc=1.0,
        minimum_validation_pairs=4)
    assert set(matched["splits"]) == {"train", "validation"}
    assert len(complete_pairs(matched["splits"]["validation"])) == 4
    assert matched["metadata"]["baselines"][
        "spelling_logistic"]["auc"] == pytest.approx(1.0)
    assert matched["metadata"]["gate"][
        "pre_cascade_shortcut_passed"] is True
    assert matched["metadata"]["gate"][
        "learned_residual_ready"] is False
    assert matched["metadata"]["test_status"] == (
        "not_loaded_not_copied_not_evaluated")


def test_shortcut_matching_requires_complete_pairs():
    with pytest.raises(ValueError, match="both labels"):
        complete_pairs([{"pair_id": "p", "label": 1.0, "word": [1]}])


def test_prejones_source_split_precedes_views_and_stays_disjoint():
    pairs = {
        f"p:{index}": {
            1: {"target_name": "a" if index < 8 else "b"},
            0: {"target_name": "a" if index < 8 else "b"},
        }
        for index in range(16)
    }
    train, validation = stratified_source_split(
        pairs, seed=101, validation_fraction=0.25)
    assert len(train) == 12
    assert len(validation) == 4
    assert set(train).isdisjoint(validation)
    assert {
        pairs[pair_id][0]["target_name"] for pair_id in validation
    } == {"a", "b"}


def test_prejones_builder_has_both_classes_and_no_generated_overlap():
    report = json.loads((
        RESULTS / "unknot_same_grid_pipeline_frozen.json"
    ).read_text())
    certificates = json.loads((
        RESULTS / "unknot_same_grid_pipeline_certificates.json"
    ).read_text())
    artifact = build_prejones_development(
        report, certificates, candidate_pool_size=4,
        markov_moves=2, views_per_source=1,
        maximum_shortcut_strength_auc=1.0,
        run_exact_source_audit=False)
    assert set(artifact["splits"]) == {"train", "validation"}
    assert artifact["metadata"]["source_pair_counts"] == {
        "train": 62, "validation": 21}
    assert artifact["metadata"]["selected_pair_counts"] == {
        "train": 62, "validation": 21}
    assert artifact["metadata"]["overlap_audit"][
        "source_pair_overlap"] == 0
    assert artifact["metadata"]["overlap_audit"][
        "generated_word_overlap"] == 0
    assert artifact["metadata"]["test_status"] == (
        "not_created_not_loaded_not_evaluated")


def test_prejones_inference_evaluates_neural_before_jones_safety(tmp_path):
    hard = json.loads((
        RESULTS / "unknot_alexander_trivial_frozen.json"
    ).read_text())
    negative = next(
        row for row in hard["presentation_predictions"]
        if int(row["label"]) == 0)
    model = TopologyFusedUnknotClassifier(
        matrix_size=8, topology_feature_dimension=0)
    checkpoint = tmp_path / "prejones.pt"
    torch.save({
        "protocol": TRAINING_PROTOCOL,
        "model_configuration": {
            "matrix_size": 8,
            "topology_feature_dimension": 0,
        },
        "state_dict": model.state_dict(),
        "feature_mode": "none",
        "jones_used_by_deployment_model": False,
        "threshold_selection": {"threshold": 0.5},
        "validation_gate": {"passed": True},
    }, checkpoint)
    result = prejones_topology_predict(
        negative["word"], residual_checkpoint=checkpoint,
        finite_groups=(), assignment_budget=1)
    assert result["stage_order"][-2:] == [
        "neural_prejones_estimate", "exact_jones_safety"]
    assert result["neural_prejones_estimate"]["status"] == (
        "evaluated_before_jones")
    assert result["jones_safety"]["status"] == "certified_nontrivial"
    assert result["decision"] == "certified_nonunknot"
    assert result["certified"] is True

    payload = torch.load(checkpoint, weights_only=False)
    payload["validation_gate"] = {"passed": False}
    torch.save(payload, checkpoint)
    with pytest.raises(RuntimeError, match="validation gate"):
        load_prejones_residual(checkpoint)


def test_prejones_length_60_parser_does_not_expand_frozen_parser():
    word = [1, 2] + [1, -1] * 29
    assert parse_prejones_word(word) == word
    with pytest.raises(ValueError, match="maximum length 60"):
        parse_prejones_word([1] * 61)


def test_prejones_replication_aggregation_requires_no_test_and_one_data():
    reports = []
    for seed, auc in ((42, 0.70), (43, 0.75), (44, 0.80)):
        metrics = {
            "accuracy": auc, "f1": auc, "auc": auc,
            "paired_ranking_accuracy": auc, "threshold": 0.5, "n": 2,
        }
        reports.append({
            "protocol": TRAINING_PROTOCOL,
            "configuration": {"seed": seed, "data_sha256": "fixed"},
            "validation_gate": {"passed": True},
            "deployment_prejones_model": {
                "uses_jones_features": False,
                "best_epoch": 1,
                "evaluation": {
                    "row_level": metrics,
                    "source_aggregated": metrics,
                    "source_aggregated_by_target": {"K": metrics},
                },
            },
            "checkpoint": f"seed{seed}.pt",
            "test_status": "not_created_not_loaded_not_evaluated",
        })
    aggregate = aggregate_reports(reports)
    assert aggregate["replication_gate"]["passed"] is True
    assert aggregate["aggregate"]["source_aggregated"]["auc"][
        "mean"] == pytest.approx(0.75)
    reports[0]["test_status"] = "evaluated"
    with pytest.raises(ValueError, match="exposed test"):
        aggregate_reports(reports)


def test_jones_distillation_corpus_verifies_views_and_has_no_test(tmp_path):
    corpus = build_jones_distillation_corpus(
        examples=100, seed=211, minimum_length=3, maximum_length=13,
        maximum_strands=4, view_moves=2)
    assert set(corpus["splits"]) == {"train", "validation"}
    assert corpus["metadata"]["exact_word_or_view_overlap"] == 0
    assert corpus["metadata"]["all_views_exactly_verified"] is True
    for rows in corpus["splits"].values():
        for row in rows:
            assert jones_polynomial(row["word"]) == jones_polynomial(
                row["view_word"])
    path = tmp_path / "jones.json"
    save_jones_corpus(corpus, path)
    assert load_jones_corpus(path)["protocol"] == corpus["protocol"]
    exposed = deepcopy(corpus)
    exposed["splits"]["test"] = []
    path.write_text(json.dumps(exposed))
    with pytest.raises(ValueError, match="development splits only"):
        load_jones_corpus(path)


def test_jones_distillation_fixed_b3_keeps_every_base_and_view_in_b3():
    corpus = build_jones_distillation_corpus(
        examples=100, seed=313, minimum_length=5, maximum_length=15,
        maximum_strands=3, view_moves=3, fixed_braid_index=3)
    assert corpus["configuration"]["fixed_braid_index"] == 3
    for rows in corpus["splits"].values():
        for row in rows:
            assert max(map(abs, row["word"])) + 1 == 3
            assert max(map(abs, row["view_word"])) + 1 == 3
            assert jones_polynomial(row["word"]) == jones_polynomial(
                row["view_word"])


def test_jones_distilled_transfer_requires_safe_gated_contract(tmp_path):
    source = StableUnimodularUnknotClassifier(
        matrix_size=8, scale_mode="preserve")
    path = tmp_path / "distilled.pt"
    payload = {
        "protocol": "topology_unknot_v3_jones_distillation_v1",
        "encoder_state_dict": source.encoder.state_dict(),
        "validation_gate_passed": True,
        "unknot_test_evaluated": False,
        "jones_used_at_deployment_inference": False,
    }
    torch.save(payload, path)
    target = TopologyFusedUnknotClassifier(
        matrix_size=8, topology_feature_dimension=0)
    transfer = target.load_jones_distilled_encoder(path)
    assert transfer["jones_used_at_deployment_inference"] is False
    assert all(torch.equal(target.encoder.state_dict()[key], value)
               for key, value in source.encoder.state_dict().items())
    payload["unknot_test_evaluated"] = True
    torch.save(payload, path)
    with pytest.raises(RuntimeError, match="test split"):
        target.load_jones_distilled_encoder(path)


def test_source_orbit_dataset_groups_views_before_training():
    rows = []
    for view in range(3):
        pair_id = f"s:view:{view}"
        rows.extend([
            {"pair_id": pair_id, "source_pair_id": "s", "family": "K",
             "label": 1.0, "word": [1] * (view + 1)},
            {"pair_id": pair_id, "source_pair_id": "s", "family": "K",
             "label": 0.0, "word": [1, 1, 1]},
        ])
    assert len(_source_orbits(rows)["s"]["pairs"]) == 3
    dataset = SourceOrbitDataset(
        rows, length_limit=3, padding_length=3, orbit_size=2, seed=5)
    sample = dataset[0]
    assert sample["positive_words"].shape == (2, 3)
    assert sample["negative_words"].shape == (2, 3)


def test_family_loader_refuses_materialized_confirmation(tmp_path):
    artifact = {
        "protocol": FAMILY_DATA_PROTOCOL,
        "metadata": {
            "confirmation_status": "not_materialized_not_loaded_not_evaluated",
            "data_gate": {"passed": True},
        },
        "splits": {"train": [], "validation": []},
    }
    path = tmp_path / "family.json"
    path.write_text(json.dumps(artifact))
    assert load_family_development(path)["protocol"] == FAMILY_DATA_PROTOCOL
    artifact["splits"]["confirmation"] = []
    path.write_text(json.dumps(artifact))
    with pytest.raises(ValueError, match="exposed another split"):
        load_family_development(path)


def test_jones_fidelity_buckets_and_accumulator_are_exact():
    assert length_bucket(5) == "05-14"
    assert length_bucket(44) == "35-44"
    assert length_bucket(60) == "53-60"
    with pytest.raises(ValueError, match="outside"):
        length_bucket(61)
    target = torch.tensor([
        [-1.0, 0.5, 1.0, 2.0],
        [1.0, -0.5, 2.0, 4.0],
    ]).numpy()
    accumulator = FidelityAccumulator(4)
    accumulator.update(target, target, target, target)
    summary = accumulator.summary()
    assert summary["examples"] == 2
    assert summary["standardized_mse"] == pytest.approx(0.0)
    assert summary["variance_explained_vs_saved_training_mean"] == (
        pytest.approx(1.0))
    assert summary["mean_channel_pearson_correlation"] == pytest.approx(1.0)
    assert summary["mean_channel_local_r_squared"] == pytest.approx(1.0)
    assert summary["sign_agreement"] == pytest.approx(1.0)


def test_jones_fidelity_cli_defaults_cover_family_index_regime():
    args = parse_fidelity_args([])
    assert FIDELITY_PROTOCOL.endswith("_v2")
    assert args.examples == 100_000
    assert args.maximum_strands == 9
    assert args.teacher_workers == 4


def test_jones_provenance_distinguishes_pretraining_and_downstream(tmp_path):
    pretraining_model = StableUnimodularUnknotClassifier(
        matrix_size=8, scale_mode="preserve")
    head = torch.nn.Linear(32, 4)
    pretraining_path = tmp_path / "pretraining.pt"
    torch.save({
        "protocol": "topology_unknot_v3_jones_distillation_v1",
        "encoder_state_dict": pretraining_model.encoder.state_dict(),
        "auxiliary_head_state_dict": head.state_dict(),
        "selected_training_examples": 8,
        "validation_gate_passed": True,
    }, pretraining_path)
    fidelity_path = tmp_path / "fidelity.json"
    fidelity_path.write_text(json.dumps({
        "configuration": {
            "checkpoint_sha256": hashlib.sha256(
                pretraining_path.read_bytes()).hexdigest(),
            "examples": 100,
        },
    }))
    downstream_model = TopologyFusedUnknotClassifier(
        matrix_size=8, topology_feature_dimension=0)
    downstream_model.encoder.load_state_dict(
        pretraining_model.encoder.state_dict(), strict=True)
    first = next(downstream_model.encoder.parameters())
    with torch.no_grad():
        first.add_(1e-3)
    downstream_path = tmp_path / "downstream.pt"
    torch.save({
        "protocol": "topology_unknot_v3_prejones_family_orbit_v1",
        "state_dict": downstream_model.state_dict(),
        "confirmation_evaluated": False,
        "test_evaluated": False,
    }, downstream_path)
    report = audit_provenance(
        pretraining_path, fidelity_path, [downstream_path])
    assert report["passed"] is True
    assert report["checks"][
        "all_downstream_checkpoints_have_different_encoder_state"] is True
