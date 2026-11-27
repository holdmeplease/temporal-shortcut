"""WER, BLEU-1, ROUGE-1-F1"""

from __future__ import annotations

from collections import Counter
from math import exp
from typing import Sequence

import numpy as np


def levenshtein(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    """Exact edit distance; row DP vectorized over the hypothesis axis.

    Same recurrence as the classic scalar version; the insertion term
    row[j] = min_k<=j (cand[k] + j - k) is resolved with a prefix-minimum
    accumulate, so each reference token costs a few vector ops.
    """
    if not reference:
        return len(hypothesis)
    if not hypothesis:
        return len(reference)
    hyp = np.asarray(hypothesis)
    previous = np.arange(len(hyp) + 1, dtype=np.int64)
    idx = np.arange(1, len(hyp) + 1, dtype=np.int64)
    for token in reference:
        cand = np.minimum(previous[1:] + 1, previous[:-1] + (hyp != token))
        current = np.empty_like(previous)
        current[0] = previous[0] + 1
        np.minimum.accumulate(cand - idx, out=current[1:])
        current[1:] += idx
        previous = current
    return int(previous[-1])


def corpus_error_rate(
    references: list[Sequence[str]], hypotheses: list[Sequence[str]]
) -> float:
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must be paired")
    edits = 0
    total = 0
    for reference, hypothesis in zip(references, hypotheses):
        edits += levenshtein(reference, hypothesis)
        total += len(reference)
    if total == 0:
        return 0.0
    return edits / total


def corpus_bleu1(references: list[Sequence[str]], hypotheses: list[Sequence[str]]) -> float:
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must be paired")
    matches = 0
    hyp_len = 0
    ref_len = 0
    for reference, hypothesis in zip(references, hypotheses):
        ref_len += len(reference)
        hyp_len += len(hypothesis)
        ref_counts = Counter(reference)
        for token, count in Counter(hypothesis).items():
            matches += min(count, ref_counts.get(token, 0))
    if hyp_len == 0:
        return 0.0
    precision = matches / hyp_len
    if hyp_len > ref_len:
        brevity = 1.0
    else:
        brevity = exp(1.0 - ref_len / hyp_len)
    return brevity * precision


def mean_rouge1_f1(references: list[Sequence[str]], hypotheses: list[Sequence[str]]) -> float:
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must be paired")
    if not references:
        return 0.0
    scores = [_rouge1_f1(reference, hypothesis) for reference, hypothesis in zip(references, hypotheses)]
    return sum(scores) / len(scores)


def _rouge1_f1(reference: Sequence[str], hypothesis: Sequence[str]) -> float:
    if not reference and not hypothesis:
        return 1.0
    if not reference or not hypothesis:
        return 0.0
    ref_counts = Counter(reference)
    overlap = 0
    for token, count in Counter(hypothesis).items():
        overlap += min(count, ref_counts.get(token, 0))
    precision = overlap / len(hypothesis)
    recall = overlap / len(reference)
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def self_test() -> None:
    references = [["the", "cat"], ["sat"]]
    hypotheses = [["the", "cat"], ["sit"]]
    if levenshtein(["T", "EH"], ["T", "AH"]) != 1:
        raise AssertionError("levenshtein")
    if abs(corpus_error_rate(references, hypotheses) - 1.0 / 3.0) > 1e-9:
        raise AssertionError("corpus_error_rate")
    if abs(_rouge1_f1(["the", "cat"], ["the", "cat"]) - 1.0) > 1e-9:
        raise AssertionError("rouge perfect")
    if abs(_rouge1_f1(["the", "cat"], ["the", "dog"]) - 0.5) > 1e-9:
        raise AssertionError("rouge half")
    bleu = corpus_bleu1([["a", "b"]], [["a", "b"]])
    if abs(bleu - 1.0) > 1e-9:
        raise AssertionError("bleu perfect")
