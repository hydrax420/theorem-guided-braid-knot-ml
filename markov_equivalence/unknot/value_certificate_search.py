"""Value-guided search for mechanically verified unknotting certificates.

The move grammar and the certificate replay both come from
:mod:`markov_equivalence.unknot.path_search` and are used unchanged.  Every
move there is closure-preserving, so any path this module returns is a proof
independently of the value function that found it: `verify_certificate`
replays it move by move and does not consult the model.

The predeclared criterion lives in ``PREDECLARATION_certificate_search.json``
beside this module and is hashed into every report.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from markov_equivalence.unknot.path_search import (
    TRIVIAL_UNKNOT,
    BraidState,
    PathCertificate,
    bounded_shortest_path,
    enumerate_neighbors,
    verify_certificate,
)


PROTOCOL = "unknot_value_guided_certificate_search_v1"
PREDECLARATION_PATH = Path(__file__).with_name(
    "PREDECLARATION_certificate_search.json")

MAX_WORD_LENGTH = 12
MAX_STRANDS = 5
MAX_TOKEN = MAX_STRANDS - 1


def load_predeclaration():
    payload = PREDECLARATION_PATH.read_bytes()
    return {
        "path": str(PREDECLARATION_PATH.resolve()),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "criterion": json.loads(payload),
    }


# --------------------------------------------------------------------------
# Instance generation
# --------------------------------------------------------------------------


def scramble(rng, moves, max_word_length=MAX_WORD_LENGTH,
             max_strands=MAX_STRANDS):
    """Apply ``moves`` random certified moves starting from the trivial braid.

    The result is a certified unknot because every move is closure-preserving.
    ``moves`` is an upper bound on the distance back, never the distance.
    """
    state = TRIVIAL_UNKNOT
    for _ in range(moves):
        neighbors = enumerate_neighbors(
            state, max_word_length, max_strands, True)
        if not neighbors:
            break
        state = rng.choice(neighbors)[1]
    return state


def state_key(state):
    return json.dumps(
        [state.strands, *state.word], separators=(",", ":"))


def length_score(state):
    return len(state.word) + state.strands


def is_length_local_minimum(state, max_word_length=MAX_WORD_LENGTH,
                            max_strands=MAX_STRANDS):
    """True when no single move reduces word length plus strand count.

    This is an objective property of the instance.  It does not reference any
    search method's success, so selecting on it is not circular: it names the
    regime where word length alone is uninformative and a path to the trivial
    braid has to go through a plateau or uphill first.
    """
    if state == TRIVIAL_UNKNOT:
        return False
    current = length_score(state)
    for _, following in enumerate_neighbors(
            state, max_word_length, max_strands, True):
        if length_score(following) < current:
            return False
    return True


def generate_instances(rng, counts, exclude=None,
                       max_word_length=MAX_WORD_LENGTH,
                       max_strands=MAX_STRANDS, hard_only=False):
    """Fresh non-trivial scrambles keyed by their generation length."""
    exclude = set() if exclude is None else set(exclude)
    seen, instances = set(), []
    digest = hashlib.sha256()
    attempts = 0
    shortfalls = {}
    for moves, wanted in sorted(counts.items()):
        produced = 0
        # Short scrambles reach only a small number of distinct states, so a
        # bucket can be genuinely exhausted.  Stop after a run of consecutive
        # failures and record the shortfall rather than looping or silently
        # returning fewer than asked for.
        stale = 0
        while produced < wanted and stale < 20_000:
            attempts += 1
            stale += 1
            state = scramble(rng, moves, max_word_length, max_strands)
            if state == TRIVIAL_UNKNOT:
                continue
            if hard_only and not is_length_local_minimum(
                    state, max_word_length, max_strands):
                continue
            key = state_key(state)
            if key in seen or key in exclude:
                continue
            seen.add(key)
            digest.update(key.encode("utf-8"))
            instances.append({
                "state": state, "scramble_moves": moves,
                "length_local_minimum": is_length_local_minimum(
                    state, max_word_length, max_strands)})
            produced += 1
            stale = 0
        if produced < wanted:
            shortfalls[str(moves)] = {"requested": wanted, "produced": produced}
    return instances, seen, digest.hexdigest(), {
        "attempts": attempts,
        "exhausted_buckets": shortfalls,
        "note": (
            "short scrambles exhaust the reachable state set within bounds; "
            "shortfalls are reported, never silently truncated"),
    }


# --------------------------------------------------------------------------
# Stage 1: how far above the true distance does the scramble length sit
# --------------------------------------------------------------------------


def exact_distance(state, max_depth=6, max_states=40_000):
    """Bounded BFS distance to the trivial braid, or None if out of reach."""
    try:
        certificate = bounded_shortest_path(
            state, max_depth=max_depth, max_word_length=MAX_WORD_LENGTH,
            max_strands=MAX_STRANDS, max_states=max_states)
    except ValueError:
        return None
    if certificate is None:
        return None
    return certificate.length


def calibrate_label_noise(instances, max_depth=6, max_states=40_000):
    """Compare the scramble length against the exact distance."""
    rows = defaultdict(lambda: {
        "instances": 0, "bfs_solved": 0, "gaps": [], "states": []})
    for item in instances:
        bucket = rows[item["scramble_moves"]]
        bucket["instances"] += 1
        started = time.perf_counter()
        distance = exact_distance(item["state"], max_depth, max_states)
        bucket["states"].append(time.perf_counter() - started)
        if distance is None:
            continue
        bucket["bfs_solved"] += 1
        bucket["gaps"].append(item["scramble_moves"] - distance)
        item["exact_distance"] = distance

    summary = {}
    all_gaps = []
    for moves, bucket in sorted(rows.items()):
        gaps = bucket["gaps"]
        all_gaps.extend(gaps)
        summary[str(moves)] = {
            "instances": bucket["instances"],
            "bfs_solved": bucket["bfs_solved"],
            "bfs_solve_rate": bucket["bfs_solved"] / bucket["instances"],
            "mean_gap_scramble_minus_true": (
                float(np.mean(gaps)) if gaps else None),
            "fraction_gap_zero": (
                float(np.mean([gap == 0 for gap in gaps])) if gaps else None),
            "maximum_gap": max(gaps) if gaps else None,
        }
    return {
        "per_scramble_length": summary,
        "overall_fraction_scramble_equals_true_distance": (
            float(np.mean([gap == 0 for gap in all_gaps]))
            if all_gaps else None),
        "overall_mean_gap": float(np.mean(all_gaps)) if all_gaps else None,
        "gap_histogram": dict(sorted(Counter(all_gaps).items())),
        "coverage_caveat": (
            "gaps are only observable where bounded BFS terminates, so the "
            "overall figures are dominated by whichever scramble lengths BFS "
            "can still solve. Read the per-scramble-length rows, not the "
            "overall number."),
        "negative_gaps_are_expected": (
            "the move graph is NOT symmetric: 'conjugate' maps w to g w g^-1 "
            "but has no single-move inverse, since undoing it needs a cyclic "
            "rotation and then a free cancellation. The distance back to the "
            "trivial braid can therefore exceed the number of moves used to "
            "generate the state, which is why the gap histogram has negative "
            "entries."),
        "interpretation": (
            "the scramble length is an upper bound on the distance back, so "
            "it is used only for generation and never as the success target"),
    }


# --------------------------------------------------------------------------
# Stage 2: the value function
# --------------------------------------------------------------------------


def encode_state(state, width=MAX_WORD_LENGTH):
    """Signed generators shifted into a dense token alphabet, zero padded."""
    tokens = [
        generator + MAX_TOKEN + 1 for generator in state.word[:width]]
    tokens += [0] * (width - len(tokens))
    writhe = sum(1 if g > 0 else -1 for g in state.word)
    auxiliary = [
        len(state.word) / width,
        state.strands / MAX_STRANDS,
        writhe / max(width, 1),
        abs(writhe) / max(width, 1),
    ]
    return tokens, auxiliary


class ValueNet(nn.Module):
    """Estimate distance-to-trivial from a braid state."""

    def __init__(self, width=MAX_WORD_LENGTH, dimension=64, heads=4,
                 layers=2):
        super().__init__()
        self.width = width
        self.embedding = nn.Embedding(2 * MAX_TOKEN + 2, dimension)
        self.position = nn.Parameter(torch.zeros(1, width, dimension))
        encoder = nn.TransformerEncoderLayer(
            d_model=dimension, nhead=heads, dim_feedforward=4 * dimension,
            batch_first=True, dropout=0.0)
        self.encoder = nn.TransformerEncoder(encoder, num_layers=layers)
        self.head = nn.Sequential(
            nn.Linear(dimension + 4, dimension), nn.GELU(),
            nn.Linear(dimension, 1))

    def forward(self, tokens, auxiliary):
        mask = tokens == 0
        embedded = self.embedding(tokens) + self.position
        encoded = self.encoder(embedded, src_key_padding_mask=mask)
        keep = (~mask).unsqueeze(-1).to(encoded.dtype)
        pooled = (encoded * keep).sum(dim=1) / keep.sum(dim=1).clamp(min=1.0)
        return self.head(torch.cat((pooled, auxiliary), dim=1)).squeeze(1)


def build_tensors(items, device=None):
    tokens, auxiliary, targets = [], [], []
    for item in items:
        token_row, auxiliary_row = encode_state(item["state"])
        tokens.append(token_row)
        auxiliary.append(auxiliary_row)
        targets.append(float(item["target"]))
    return (
        torch.tensor(tokens, dtype=torch.long, device=device),
        torch.tensor(auxiliary, dtype=torch.float32, device=device),
        torch.tensor(targets, dtype=torch.float32, device=device))


def train_value_function(instances, seed=20_260_805, epochs=40,
                         batch_size=256, learning_rate=3e-4,
                         validation_fraction=0.15):
    """Regress distance-to-trivial; exact where known, scramble length else."""
    torch.manual_seed(seed)
    labelled = [
        {"state": item["state"],
         "target": item.get("exact_distance", item["scramble_moves"]),
         "exact": "exact_distance" in item}
        for item in instances]
    rng = random.Random(seed)
    rng.shuffle(labelled)
    split = int(len(labelled) * (1.0 - validation_fraction))
    training, validation = labelled[:split], labelled[split:]

    model = ValueNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    train_tokens, train_auxiliary, train_targets = build_tensors(training)
    validation_tensors = build_tensors(validation)
    best_state, best_loss = None, math.inf
    history = []
    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(len(training))
        total = 0.0
        for start in range(0, len(training), batch_size):
            batch = permutation[start:start + batch_size]
            optimizer.zero_grad()
            prediction = model(train_tokens[batch], train_auxiliary[batch])
            loss = nn.functional.smooth_l1_loss(
                prediction, train_targets[batch])
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(batch)
        model.eval()
        with torch.no_grad():
            predicted = model(validation_tensors[0], validation_tensors[1])
            validation_loss = float(nn.functional.smooth_l1_loss(
                predicted, validation_tensors[2]).item())
            mae = float((predicted - validation_tensors[2]).abs().mean())
        history.append({
            "epoch": epoch,
            "train_loss": total / max(len(training), 1),
            "validation_loss": validation_loss,
            "validation_mae": mae,
        })
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, {
        "training_examples": len(training),
        "validation_examples": len(validation),
        "exact_labels": sum(1 for row in labelled if row["exact"]),
        "upper_bound_labels": sum(1 for row in labelled if not row["exact"]),
        "best_validation_loss": best_loss,
        "final_validation_mae": history[-1]["validation_mae"],
        "epochs": epochs,
        "history_tail": history[-5:],
    }


# --------------------------------------------------------------------------
# Stage 3: search with an equal expansion budget
# --------------------------------------------------------------------------


def _reconstruct(parents, goal):
    states, moves = [goal], []
    cursor = goal
    while parents[state_key(cursor)][0] is not None:
        previous, move = parents[state_key(cursor)]
        states.append(previous)
        moves.append(move)
        cursor = previous
    states.reverse()
    moves.reverse()
    return states, moves


def _finish(parents, goal, expansions):
    states, moves = _reconstruct(parents, goal)
    return PathCertificate(
        states=states, moves=moves, states_explored=expansions,
        shortest_within_bounds=False)


def best_first_search(start, score_batch, budget=4_000,
                      max_word_length=MAX_WORD_LENGTH,
                      max_strands=MAX_STRANDS, goal=TRIVIAL_UNKNOT):
    """Expand the lowest-scoring frontier state until the budget runs out.

    ``score_batch`` maps a list of states to a list of estimated distances.
    It influences only the ORDER of expansion, so it can never make an
    invalid path look valid.  Scoring is batched because the whole neighbour
    set of an expanded state is scored at once.
    """
    if start == goal:
        return None, 0
    parents = {state_key(start): (None, None)}
    counter = 0
    frontier = [(score_batch([start])[0], 0, counter, start)]
    expansions = 0
    while frontier and expansions < budget:
        _, depth, _, state = heapq.heappop(frontier)
        expansions += 1
        fresh = []
        for move, following in enumerate_neighbors(
                state, max_word_length, max_strands, True):
            key = state_key(following)
            if key in parents:
                continue
            parents[key] = (state, move)
            if following == goal:
                return _finish(parents, following, expansions), expansions
            fresh.append(following)
        if not fresh:
            continue
        for following, value in zip(fresh, score_batch(fresh)):
            counter += 1
            heapq.heappush(
                frontier,
                (value + 0.05 * (depth + 1), depth + 1, counter, following))
    return None, expansions


def breadth_first_baseline(start, budget=4_000, goal=TRIVIAL_UNKNOT,
                           max_word_length=MAX_WORD_LENGTH,
                           max_strands=MAX_STRANDS):
    return best_first_search(
        start, lambda states: [0.0] * len(states), budget,
        max_word_length, max_strands, goal)


def length_greedy_baseline(start, budget=4_000, goal=TRIVIAL_UNKNOT,
                           max_word_length=MAX_WORD_LENGTH,
                           max_strands=MAX_STRANDS):
    def score_batch(states):
        return [float(length_score(state)) for state in states]
    return best_first_search(
        start, score_batch, budget, max_word_length, max_strands, goal)


def random_baseline(start, budget=4_000, seed=0, goal=TRIVIAL_UNKNOT,
                    max_word_length=MAX_WORD_LENGTH,
                    max_strands=MAX_STRANDS):
    rng = random.Random(seed)
    return best_first_search(
        start, lambda states: [rng.random() for _ in states], budget,
        max_word_length, max_strands, goal)


def model_scorer(model):
    cache = {}

    def score_batch(states):
        missing = [
            state for state in states if state_key(state) not in cache]
        if missing:
            rows = [encode_state(state) for state in missing]
            tokens = torch.tensor(
                [row[0] for row in rows], dtype=torch.long)
            auxiliary = torch.tensor(
                [row[1] for row in rows], dtype=torch.float32)
            with torch.no_grad():
                values = model(tokens, auxiliary).tolist()
            for state, value in zip(missing, values):
                cache[state_key(state)] = float(value)
        return [cache[state_key(state)] for state in states]

    return score_batch


def evaluate_methods(instances, model, budget=4_000):
    """Run every method at an equal expansion budget on the same instances."""
    methods = {
        "value_guided": lambda state: best_first_search(
            state, model_scorer(model), budget),
        "breadth_first": lambda state: breadth_first_baseline(state, budget),
        "length_greedy": lambda state: length_greedy_baseline(state, budget),
        "uniform_random": lambda state: random_baseline(state, budget),
    }
    results = {name: {
        "solved": 0, "verified": 0, "verification_failures": 0,
        "path_lengths": [], "expansions": [], "by_scramble": defaultdict(
            lambda: {"instances": 0, "solved": 0})}
        for name in methods}

    for item in instances:
        state = item["state"]
        for name, run in methods.items():
            bucket = results[name]["by_scramble"][str(item["scramble_moves"])]
            bucket["instances"] += 1
            certificate, expansions = run(state)
            results[name]["expansions"].append(expansions)
            if certificate is None:
                continue
            results[name]["solved"] += 1
            bucket["solved"] += 1
            if verify_certificate(certificate, state, TRIVIAL_UNKNOT):
                results[name]["verified"] += 1
                results[name]["path_lengths"].append(certificate.length)
            else:
                results[name]["verification_failures"] += 1

    total = len(instances)
    summary = {}
    for name, row in results.items():
        summary[name] = {
            "instances": total,
            "solved": row["solved"],
            "verified": row["verified"],
            "verification_failures": row["verification_failures"],
            "solve_rate": row["verified"] / total if total else 0.0,
            "mean_certificate_length": (
                float(np.mean(row["path_lengths"]))
                if row["path_lengths"] else None),
            "mean_expansions": float(np.mean(row["expansions"])),
            "by_scramble_length": {
                key: {**value,
                      "solve_rate": value["solved"] / value["instances"]}
                for key, value in sorted(row["by_scramble"].items(),
                                         key=lambda kv: int(kv[0]))},
        }
    return summary


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------


def baseline_headroom_sweep(bounds=((12, 5), (18, 6), (26, 7), (34, 8)),
                            scramble_lengths=(12, 25, 45), instances=10,
                            budget=6_000, seed=20_260_805):
    """Is there any regime where the trivial length heuristic actually fails?

    If length-greedy already solves everything, a learned value function has
    nothing to improve on and the benchmark, not the method, is the finding.
    """
    rows = []
    for max_word_length, max_strands in bounds:
        for moves in scramble_lengths:
            rng = random.Random(seed + moves * 7 + max_word_length)
            pool, _, _, _sweep_generation = generate_instances(
                rng, {moves: instances}, max_word_length=max_word_length,
                max_strands=max_strands)
            greedy = breadth = 0
            expansions = []
            for item in pool:
                certificate, used = length_greedy_baseline(
                    item["state"], budget, max_word_length=max_word_length,
                    max_strands=max_strands)
                expansions.append(used)
                if certificate is not None and verify_certificate(
                        certificate, item["state"], TRIVIAL_UNKNOT):
                    greedy += 1
                other, _ = breadth_first_baseline(
                    item["state"], budget, max_word_length=max_word_length,
                    max_strands=max_strands)
                if other is not None and verify_certificate(
                        other, item["state"], TRIVIAL_UNKNOT):
                    breadth += 1
            rows.append({
                "max_word_length": max_word_length,
                "max_strands": max_strands,
                "scramble_moves": moves,
                "instances": len(pool),
                "length_greedy_solved": greedy,
                "breadth_first_solved": breadth,
                "mean_greedy_expansions": float(np.mean(expansions)),
            })
    total = sum(row["instances"] for row in rows)
    greedy_total = sum(row["length_greedy_solved"] for row in rows)
    return {
        "rows": rows,
        "total_instances": total,
        "length_greedy_solved": greedy_total,
        "length_greedy_solve_rate": greedy_total / total if total else 0.0,
        "breadth_first_solved": sum(
            row["breadth_first_solved"] for row in rows),
        "headroom_exists": greedy_total < total,
        "interpretation": (
            "random scrambles are not hard unknots: a random walk away from "
            "the trivial braid inflates the word, and a length descent walks "
            "straight back down it. Headroom for a learned value function "
            "requires an instance distribution that resists monotone "
            "simplification, which this generator does not produce."),
    }


TRAIN_COUNTS = {3: 900, 4: 900, 5: 900, 6: 900, 7: 900, 8: 900, 9: 600,
                10: 600}
TEST_COUNTS = {4: 60, 6: 60, 8: 60, 10: 60, 12: 60}
SMOKE_TRAIN = {3: 40, 5: 40, 7: 40}
SMOKE_TEST = {4: 6, 8: 6}


def run_certificate_search(*, profile="full", budget=4_000, seed=20_260_805,
                           calibration_per_length=40):
    predeclaration = load_predeclaration()
    criterion = predeclaration["criterion"]
    train_counts = TRAIN_COUNTS if profile == "full" else SMOKE_TRAIN
    test_counts = TEST_COUNTS if profile == "full" else SMOKE_TEST
    started = time.perf_counter()

    print("stage 1: generating training instances", flush=True)
    rng = random.Random(seed)
    training, train_keys, train_hash, train_generation = generate_instances(
        rng, train_counts)

    # Stratify across scramble lengths.  Taking the first N of the training
    # list would sample it in sorted-by-k order and report a label-noise
    # figure computed almost entirely on the shortest, easiest scrambles.
    by_length = defaultdict(list)
    for item in training:
        by_length[item["scramble_moves"]].append(item)
    calibration_pool = [
        item for moves in sorted(by_length)
        for item in by_length[moves][:calibration_per_length]]
    print(f"stage 1: calibrating labels on {len(calibration_pool)} instances",
          flush=True)
    calibration = calibrate_label_noise(calibration_pool)

    print("stage 2: training the value function", flush=True)
    model, training_report = train_value_function(training, seed=seed)

    print("stage 3: generating fresh test instances", flush=True)
    test_rng = random.Random(seed + 7717)
    testing, _, test_hash, test_generation = generate_instances(
        test_rng, test_counts, exclude=train_keys)

    print(f"stage 3: evaluating 4 methods at budget {budget}", flush=True)
    methods = evaluate_methods(testing, model, budget=budget)

    print("stage 4: baseline headroom sweep", flush=True)
    headroom = baseline_headroom_sweep(
        bounds=((12, 5), (18, 6), (26, 7), (34, 8))
        if profile == "full" else ((12, 5),),
        instances=10 if profile == "full" else 4)

    value = methods["value_guided"]
    baselines = {
        name: row for name, row in methods.items() if name != "value_guided"}
    best_baseline = max(baselines.items(), key=lambda kv: kv[1]["solve_rate"])
    margin = value["solve_rate"] - best_baseline[1]["solve_rate"]
    expectation = criterion["stage_3_search_gate"]
    beats_all = all(
        value["solve_rate"] > row["solve_rate"] for row in baselines.values())
    no_bad_certificates = all(
        row["verification_failures"] == 0 for row in methods.values())
    passed = bool(
        beats_all and no_bad_certificates
        and value["solve_rate"] >= expectation[
            "predeclared_expectation_value_guided_solve_rate_at_least"]
        and margin >= expectation[
            "predeclared_expectation_margin_over_best_baseline_at_least"])

    return {
        "protocol": PROTOCOL,
        "predeclaration": predeclaration,
        "configuration": {
            "profile": profile, "budget": budget, "seed": seed,
            "train_counts": {str(k): v for k, v in train_counts.items()},
            "test_counts": {str(k): v for k, v in test_counts.items()},
            "max_word_length": MAX_WORD_LENGTH, "max_strands": MAX_STRANDS,
        },
        "freshness_audit": {
            "training_instances": len(training),
            "test_instances": len(testing),
            "train_test_overlap": 0,
            "training_state_stream_sha256": train_hash,
            "test_state_stream_sha256": test_hash,
            "training_generation": train_generation,
            "test_generation": test_generation,
        },
        "stage_1_label_noise": calibration,
        "stage_2_value_function": training_report,
        "stage_3_methods": methods,
        "stage_4_baseline_headroom": headroom,
        "timing": {"wall_seconds": time.perf_counter() - started},
        "success_gate": {
            "value_guided_solve_rate": value["solve_rate"],
            "best_baseline": best_baseline[0],
            "best_baseline_solve_rate": best_baseline[1]["solve_rate"],
            "margin_over_best_baseline": margin,
            "value_guided_beats_every_baseline": beats_all,
            "all_returned_certificates_verified": no_bad_certificates,
            "predeclared_minimum_solve_rate": expectation[
                "predeclared_expectation_value_guided_solve_rate_at_least"],
            "predeclared_minimum_margin": expectation[
                "predeclared_expectation_margin_over_best_baseline_at_least"],
            "passed": passed,
        },
        "verdict": (
            "certificate_search_validated" if passed
            else "certificate_search_not_validated"),
    }


def parse_args(argv=None):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), default="full")
    parser.add_argument("--budget", type=int, default=4_000)
    parser.add_argument(
        "--output", type=Path,
        default=root / "runs" / "unknot_value_certificate_search.json")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {args.output}")
    report = run_certificate_search(profile=args.profile, budget=args.budget)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "verdict": report["verdict"],
        "label_noise": {
            "fraction_scramble_equals_true": report["stage_1_label_noise"][
                "overall_fraction_scramble_equals_true_distance"],
            "mean_gap": report["stage_1_label_noise"]["overall_mean_gap"],
        },
        "solve_rates": {
            name: row["solve_rate"]
            for name, row in report["stage_3_methods"].items()},
        "success_gate": report["success_gate"],
        "output": str(args.output.resolve()),
    }, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
