"""Token conventions for braid-sequence generation.

Padding, beginning-of-sequence, and end-of-sequence are distinct tokens.
Raw braid generators are never represented by zero, so conversions reject
zero and out-of-range values instead of silently aliasing them.
"""

MAX_GENERATOR = 8
PAD_TOKEN = 0
BOS_TOKEN = 1
EOS_TOKEN = 2
TARGET_VOCAB_SIZE = 2 * MAX_GENERATOR + 3


def generator_to_token(generator, max_generator=MAX_GENERATOR):
    generator = int(generator)
    if generator == 0 or abs(generator) > max_generator:
        raise ValueError(
            f"generator must be in [-{max_generator}, -1] or "
            f"[1, {max_generator}], got {generator}")
    if generator < 0:
        return 2 + abs(generator)               # -1..-8 -> 3..10
    return 2 + max_generator + generator        # +1..+8 -> 11..18


def token_to_generator(token, max_generator=MAX_GENERATOR):
    token = int(token)
    if 3 <= token <= 2 + max_generator:
        return -(token - 2)
    if 3 + max_generator <= token <= 2 + 2 * max_generator:
        return token - 2 - max_generator
    raise ValueError(f"token {token} does not encode a braid generator")


def encode_target(word, max_seq_len, max_generator=MAX_GENERATOR):
    """Encode a raw braid word as BOS + generators + EOS + PAD."""
    generators = list(word)[:max_seq_len]
    tokens = [BOS_TOKEN]
    tokens.extend(generator_to_token(g, max_generator) for g in generators)
    tokens.append(EOS_TOKEN)
    target_len = max_seq_len + 2
    tokens.extend([PAD_TOKEN] * (target_len - len(tokens)))
    return tokens


def decode_target(tokens, max_generator=MAX_GENERATOR):
    """Decode generated target tokens, stopping at EOS or padding."""
    word = []
    for token in tokens:
        token = int(token)
        if token in (PAD_TOKEN, EOS_TOKEN):
            break
        if token == BOS_TOKEN:
            continue
        word.append(token_to_generator(token, max_generator))
    return word
