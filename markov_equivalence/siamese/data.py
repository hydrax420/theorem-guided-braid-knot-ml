import ast
import random
import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import Dataset
from collections import defaultdict
from markov_equivalence.embed.markov_moves import (
    max_gen, random_markov_view,
)
from markov_equivalence.siamese.tokens import MAX_GENERATOR, encode_target


def signed_histogram(word, max_generator=MAX_GENERATOR):
    """Counts indexed by -max_generator,...,0,...,+max_generator."""
    counts = [0] * (2 * max_generator + 1)
    for generator in word:
        if generator == 0 or abs(generator) > max_generator:
            raise ValueError(f"invalid braid generator {generator}")
        counts[generator + max_generator] += 1
    return tuple(counts)


def paired_markov_views(word_a, word_b, rng, n_moves=6, max_len=30,
                        max_gen_allowed=MAX_GENERATOR):
    """Augment two equal-histogram words without breaking that equality.

    Each synchronized operation is a valid conjugation, free insertion,
    cyclic conjugation, or Markov stabilization on each word. Applying the
    same added letters/sign to both preserves their signed histograms.
    """
    a, b = list(word_a), list(word_b)
    if signed_histogram(a, max_gen_allowed) != signed_histogram(
            b, max_gen_allowed):
        raise ValueError("paired augmentation requires equal histograms")

    for _ in range(n_moves):
        move = rng.choice(("cyclic", "conjugate", "insert", "stabilize"))
        if move == "cyclic":
            if len(a) < 2:
                continue
            shift = rng.randrange(1, len(a))
            a = a[shift:] + a[:shift]
            b = b[shift:] + b[:shift]
        elif move in ("conjugate", "insert"):
            if len(a) + 2 > max_len:
                continue
            upper = min(max(max_gen(a), 1), max_gen_allowed)
            generator = rng.randint(1, upper)
            if rng.random() < 0.5:
                generator = -generator
            if move == "conjugate":
                a = [generator] + a + [-generator]
                b = [generator] + b + [-generator]
            else:
                position_a = rng.randrange(len(a) + 1)
                position_b = rng.randrange(len(b) + 1)
                a = (a[:position_a] + [generator, -generator]
                     + a[position_a:])
                b = (b[:position_b] + [generator, -generator]
                     + b[position_b:])
        else:
            next_generator = max_gen(a) + 1
            if (next_generator > max_gen_allowed
                    or len(a) + 1 > max_len):
                continue
            if rng.random() < 0.5:
                next_generator = -next_generator
            a.append(next_generator)
            b.append(next_generator)

    assert signed_histogram(a, max_gen_allowed) == signed_histogram(
        b, max_gen_allowed)
    return a, b


def cyclic_canonical(word):
    """Deterministic cyclic spelling of a nonempty braid word."""
    word = tuple(word)
    return min(word[i:] + word[:i] for i in range(len(word)))


def observed_reference(representatives):
    """Choose a deterministic shortest observed spelling.

    This is a reproducible reference target, not a mathematical normal form
    for Markov equivalence.
    """
    candidates = []
    for representative in representatives:
        if representative:
            candidates.append(cyclic_canonical(representative))
    if not candidates:
        raise ValueError("a knot class has no nonempty valid representatives")
    return list(min(candidates, key=lambda word: (len(word), word)))

def load_knot_representatives(csv_path):
    """Load knot classes and deterministic observed reference spellings."""
    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Group by Knot name
    knot_reps = defaultdict(list)
    for knot, w_str in zip(df['Knot'].values, df['braid_word'].values):
        if str(knot) != 'unknot':
            w = [int(g) for g in ast.literal_eval(w_str)]
            if (w and len(w) <= 30
                    and all(1 <= abs(g) <= 8 for g in w)):
                knot_reps[knot].append(w)
                
    print(f"Loaded {len(knot_reps)} unique knots.")
    
    # Deterministic shortest observed target; not a complete normal form.
    reference_knots = {}
    for knot, reps in knot_reps.items():
        reference_knots[knot] = observed_reference(reps)
        
    return reference_knots, knot_reps


# Compatibility alias for older experiment scripts.
load_canonical_knots = load_knot_representatives

def build_datasets(csv_path, num_samples=-1, seed=42):
    rng = random.Random(seed)
    reference_knots, knot_reps = load_knot_representatives(csv_path)
    
    knot_names = list(reference_knots.keys())
    rng.shuffle(knot_names)
    
    if num_samples > 0:
        knot_names = knot_names[:num_samples]
        
    # Split knots by name to ensure no leakage
    n = len(knot_names)
    train_names = knot_names[:int(n*0.8)]
    val_names = knot_names[int(n*0.8):int(n*0.9)]
    test_names = knot_names[int(n*0.9):]

    if min(len(train_names), len(val_names), len(test_names)) < 2:
        raise ValueError(
            "each split needs at least two knot classes; use at least "
            "20 classes (or increase num_samples)")

    def generate_split(names, require_independent=False,
                       require_hard_negatives=False):
        seq2seq_data = []
        siamese_data = []

        # Index actual words by the full cheap-feature profile, so a negative
        # can match the corresponding positive's shortcut vector exactly.
        reps_by_profile = defaultdict(list)
        for candidate_name in names:
            for candidate_rep in knot_reps[candidate_name]:
                reps_by_profile[signed_histogram(candidate_rep)].append(
                    (candidate_name, candidate_rep))

        for name in names:
            reference = reference_knots[name]
            reps = knot_reps[name]
            
            # Use up to 5 reps per knot to keep dataset balanced
            sampled_reps = rng.sample(reps, min(5, len(reps)))
            
            for rep in sampled_reps:
                alternatives = [candidate for candidate in reps
                                if candidate != rep]
                if require_independent and not alternatives:
                    continue

                # Seq2seq uses all eligible independent sources; its target
                # construction is unrelated to negative-pair availability.
                seq_source = random_markov_view(
                    rep, rng, n_moves=rng.randint(1, 10),
                    max_len=30, max_gen_allowed=8)
                seq2seq_data.append({
                    "src": seq_source,
                    "tgt": reference,
                })

                positive_source = rng.choice(alternatives) if alternatives else rep
                hard_candidates = [
                    (candidate_name, candidate_rep)
                    for candidate_name, candidate_rep
                    in reps_by_profile[signed_histogram(positive_source)]
                    if candidate_name != name
                ]
                # Keep evaluated pairs balanced and shortcut-matched.
                if require_hard_negatives and not hard_candidates:
                    continue

                anchor_view = random_markov_view(
                    rep, rng, n_moves=rng.randint(1, 10),
                    max_len=30, max_gen_allowed=8)

                if hard_candidates:
                    _, hard_neg_rep = rng.choice(hard_candidates)
                    positive_b, negative_b = paired_markov_views(
                        positive_source, hard_neg_rep, rng,
                        n_moves=rng.randint(1, 10), max_len=30,
                        max_gen_allowed=8)
                    siamese_data.append({
                        "braid_a": anchor_view,
                        "braid_b": positive_b,
                        "label": 1.0,
                        "hardness": "independent_positive",
                        "independent_sources": True,
                        "shortcut_matched": True,
                    })
                    siamese_data.append({
                        "braid_a": anchor_view,
                        "braid_b": negative_b,
                        "label": 0.0,
                        "hardness": "hard_negative",
                        "independent_sources": True,
                        "shortcut_matched": True,
                    })
                elif not require_hard_negatives:
                    positive_b = random_markov_view(
                        positive_source, rng, n_moves=rng.randint(1, 10),
                        max_len=30, max_gen_allowed=8)
                    siamese_data.append({
                        "braid_a": anchor_view,
                        "braid_b": positive_b,
                        "label": 1.0,
                        "hardness": "independent_positive" if alternatives
                                    else "same_source_positive",
                        "independent_sources": bool(alternatives),
                        "shortcut_matched": False,
                    })
                    easy_neg_name = rng.choice([n for n in names if n != name])
                    easy_neg_rep = rng.choice(knot_reps[easy_neg_name])
                    siamese_data.append({
                        "braid_a": anchor_view,
                        "braid_b": random_markov_view(
                            easy_neg_rep, rng, n_moves=rng.randint(1, 10),
                            max_len=30, max_gen_allowed=8),
                        "label": 0.0,
                        "hardness": "easy_negative",
                        "independent_sources": True,
                        "shortcut_matched": False,
                    })
                    
        return seq2seq_data, siamese_data
        
    print("Generating train splits...")
    train_seq, train_siam = generate_split(
        train_names, require_independent=True, require_hard_negatives=True)
    print("Generating val splits...")
    val_seq, val_siam = generate_split(
        val_names, require_independent=True, require_hard_negatives=True)
    print("Generating test splits...")
    test_seq, test_siam = generate_split(
        test_names, require_independent=True, require_hard_negatives=True)

    if not val_seq or not test_seq or not val_siam or not test_siam:
        raise ValueError(
            "the leakage-resistant validation/test construction produced an "
            "empty split; use more knot classes or representatives")
    
    return {
        "seq2seq": (train_seq, val_seq, test_seq),
        "siamese": (train_siam, val_siam, test_siam)
    }

class Seq2SeqDataset(Dataset):
    def __init__(self, data, max_seq_len=30):
        self.data = data
        self.max_seq_len = max_seq_len
        
    def __len__(self):
        return len(self.data)
        
    def pad(self, word):
        padded = list(word)
        if len(padded) > self.max_seq_len:
            padded = padded[:self.max_seq_len]
        mask = [1] * len(padded) + [0] * (self.max_seq_len - len(padded))
        padded = padded + [0] * (self.max_seq_len - len(padded))
        return padded, mask

    def __getitem__(self, idx):
        src, src_mask = self.pad(self.data[idx]["src"])
        tgt_tokens = encode_target(self.data[idx]["tgt"], self.max_seq_len)
        tgt_mask = [int(token != 0) for token in tgt_tokens]
        return {
            "src": torch.tensor(src, dtype=torch.long),
            "src_mask": torch.tensor(src_mask, dtype=torch.float),
            "tgt_tokens": torch.tensor(tgt_tokens, dtype=torch.long),
            "tgt_mask": torch.tensor(tgt_mask, dtype=torch.float)
        }

class SiameseDataset(Dataset):
    def __init__(self, data, max_seq_len=30):
        self.data = data
        self.max_seq_len = max_seq_len
        
    def __len__(self):
        return len(self.data)
        
    def pad(self, word):
        padded = list(word)
        if len(padded) > self.max_seq_len:
            padded = padded[:self.max_seq_len]
        mask = [1] * len(padded) + [0] * (self.max_seq_len - len(padded))
        padded = padded + [0] * (self.max_seq_len - len(padded))
        return padded, mask

    def __getitem__(self, idx):
        item = self.data[idx]
        a, a_mask = self.pad(item["braid_a"])
        b, b_mask = self.pad(item["braid_b"])
        
        return {
            "braid_a": torch.tensor(a, dtype=torch.long),
            "mask_a": torch.tensor(a_mask, dtype=torch.float),
            "braid_b": torch.tensor(b, dtype=torch.long),
            "mask_b": torch.tensor(b_mask, dtype=torch.float),
            "label": torch.tensor([item["label"]], dtype=torch.float),
            "hardness": item["hardness"],
            "independent_sources": item.get("independent_sources", False),
        }

if __name__ == "__main__":
    data_path = (Path(__file__).resolve().parents[2]
                 / "Data" / "master_grid_psi_2026_05_06.csv")
    datasets = build_datasets(data_path, num_samples=5000)
    print(f"Train Siamese pairs: {len(datasets['siamese'][0])}")
    print(f"Train Seq2Seq pairs: {len(datasets['seq2seq'][0])}")
