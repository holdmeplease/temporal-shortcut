"""Deterministic sentence-text -> split hashing (aligned with MEG-XL).

"""

from __future__ import annotations

import hashlib
from typing import Sequence


def hash_sentence_to_split(
    words: Sequence[str],
    split_ratios: Sequence[float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> str:
    """Deterministically assign a sentence to train/val/test by its text hash.

    The hash input is the sentence text (words joined by spaces) salted with a
    seed, so the same sentence always lands in the same split regardless of
    subject/session, while subjects are shared across all splits.
    """
    sentence = " ".join(words)
    salted_sentence = f"{seed}:{sentence}"
    hash_obj = hashlib.sha256(salted_sentence.encode("utf-8"))
    hash_int = int(hash_obj.hexdigest(), 16)
    hash_float = (hash_int % 1_000_000) / 1_000_000.0
    cumsum = 0.0
    for split_name, ratio in zip(["train", "val", "test"], split_ratios):
        cumsum += ratio
        if hash_float < cumsum:
            return split_name
    return "test"
