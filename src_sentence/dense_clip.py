"""Hard dense CLIP on multitoken Q-Former queries.

"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhonemeTokenEncoder(nn.Module):
    """Phoneme embedding used by dense CLIP.

    """

    def __init__(self, n_phonemes: int, d_model: int = 512) -> None:
        super().__init__()
        if n_phonemes < 2:
            raise ValueError("n_phonemes must include at least pad and one phoneme")
        self.embedding = nn.Embedding(n_phonemes, d_model, padding_idx=0)
        self.token_norm = nn.LayerNorm(d_model)
        nn.init.normal_(self.embedding.weight, std=0.02)

    def forward(self, phoneme_ids: torch.Tensor) -> torch.Tensor:
        if phoneme_ids.ndim != 2:
            raise ValueError(f"Expected phoneme ids [batch, time], got {tuple(phoneme_ids.shape)}")
        return self.token_norm(self.embedding(phoneme_ids))


class DenseCLIP(nn.Module):
    def __init__(
        self,
        n_phonemes: int,
        d_model: int = 512,
        chunk_size: int = 8,
        temperature_init: float = 0.07,
    ) -> None:
        super().__init__()
        if temperature_init <= 0:
            raise ValueError("temperature_init must be positive")
        self.chunk_size = int(chunk_size)
        self.text_encoder = PhonemeTokenEncoder(n_phonemes, d_model=d_model)
        self.text_projection = nn.Linear(d_model, d_model)
        self.logit_scale = nn.Parameter(torch.ones(()) * torch.log(torch.tensor(1.0 / temperature_init)))

    def forward(
        self,
        brain_projected: torch.Tensor,
        brain_lengths: torch.Tensor,
        phoneme_ids: torch.Tensor,
        target_ids: torch.Tensor,
    ) -> torch.Tensor:
        text_tokens = F.normalize(self.text_projection(self.text_encoder(phoneme_ids)), dim=-1)
        text_mask = phoneme_ids.ne(0)
        brain_tokens = F.normalize(brain_projected, dim=-1)
        brain_mask = _length_mask(brain_lengths, brain_tokens.shape[1])
        logits = late_interaction_logits(
            brain_tokens,
            text_tokens,
            text_mask,
            logit_scale=self.logit_scale.exp().clamp(max=100.0),
            chunk_size=self.chunk_size,
            brain_mask=brain_mask,
        )
        return clip_symmetric_loss(logits, target_ids)


def text_phoneme_id(phoneme_ids: Iterable[int]) -> int:
    """Stable id for one phoneme sequence. Matching sequences are CLIP positives."""
    digest = hashlib.blake2b(digest_size=8)
    digest.update(b"text_phoneme")
    for value in phoneme_ids:
        digest.update(b"\0")
        digest.update(str(int(value)).encode("utf-8"))
    return int.from_bytes(digest.digest(), byteorder="big") & ((1 << 63) - 1)


def late_interaction_logits(
    brain_tokens: torch.Tensor,
    text_tokens: torch.Tensor,
    text_mask: torch.Tensor,
    *,
    logit_scale: torch.Tensor,
    chunk_size: int = 8,
    brain_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if brain_tokens.ndim != 3 or text_tokens.ndim != 3:
        raise ValueError("Expected dense token tensors [batch, tokens, dim]")
    if text_mask.shape != text_tokens.shape[:2]:
        raise ValueError(f"Text mask {tuple(text_mask.shape)} does not match text tokens {tuple(text_tokens.shape)}")
    if brain_mask is not None and brain_mask.shape != brain_tokens.shape[:2]:
        raise ValueError(f"Brain mask {tuple(brain_mask.shape)} does not match brain tokens {tuple(brain_tokens.shape)}")
    batch_size = brain_tokens.shape[0]
    chunk_size = batch_size if chunk_size <= 0 else max(1, int(chunk_size))
    if brain_mask is not None:
        brain_mask = brain_mask.to(device=brain_tokens.device, dtype=torch.bool)
    text_counts = text_mask.sum(dim=1).clamp_min(1).to(dtype=text_tokens.dtype)
    rows = []
    for start in range(0, batch_size, chunk_size):
        brain_chunk = brain_tokens[start : start + chunk_size]
        pair_scores = torch.einsum("bkd,nld->bnkl", brain_chunk, text_tokens)
        if brain_mask is not None:
            pair_scores = pair_scores.masked_fill(
                ~brain_mask[start : start + chunk_size, None, :, None],
                torch.finfo(pair_scores.dtype).min,
            )
        pair_scores = pair_scores.masked_fill(
            ~text_mask[None, :, None, :],
            torch.finfo(pair_scores.dtype).min,
        )
        token_scores = pair_scores.max(dim=2).values
        token_scores = token_scores.masked_fill(~text_mask[None, :, :], 0.0)
        rows.append(token_scores.sum(dim=-1) / text_counts[None, :])
    return logit_scale * torch.cat(rows, dim=0)


def clip_symmetric_loss(logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 2 or logits.shape[0] != logits.shape[1]:
        raise ValueError(f"Expected square logits [batch, batch], got {tuple(logits.shape)}")
    if target_ids.ndim != 1 or target_ids.shape[0] != logits.shape[0]:
        raise ValueError(f"Expected target ids [batch], got {tuple(target_ids.shape)}")
    positive_mask = target_ids[:, None].eq(target_ids[None, :])
    brain_to_text = _multi_positive_cross_entropy(logits, positive_mask)
    text_to_brain = _multi_positive_cross_entropy(logits.t(), positive_mask.t())
    return 0.5 * (brain_to_text + text_to_brain)


def _multi_positive_cross_entropy(logits: torch.Tensor, positive_mask: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=1)
    positive_mask = positive_mask.to(dtype=log_probs.dtype)
    positive_count = positive_mask.sum(dim=1).clamp_min(1.0)
    return -(log_probs * positive_mask).sum(dim=1).div(positive_count).mean()


def _length_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    positions = torch.arange(max_len, device=lengths.device)
    return positions.unsqueeze(0) < lengths.to(device=lengths.device, dtype=torch.long).unsqueeze(1)


def self_test() -> None:
    left = text_phoneme_id([3, 4, 5])
    right = text_phoneme_id([3, 4, 5])
    other = text_phoneme_id([3, 4, 6])
    if left != right or left == other:
        raise AssertionError((left, right, other))

    torch.manual_seed(0)
    brain = F.normalize(torch.randn(4, 3, 8), dim=-1)
    text = F.normalize(torch.randn(4, 5, 8), dim=-1)
    text_mask = torch.tensor(
        [
            [1, 1, 1, 0, 0],
            [1, 1, 1, 0, 0],
            [1, 1, 0, 0, 0],
            [1, 1, 0, 0, 0],
        ],
        dtype=torch.bool,
    )
    brain_mask = torch.tensor(
        [
            [1, 1, 0],
            [1, 1, 0],
            [1, 1, 1],
            [1, 1, 1],
        ],
        dtype=torch.bool,
    )
    scale = torch.tensor(10.0)
    full = late_interaction_logits(brain, text, text_mask, logit_scale=scale, chunk_size=0, brain_mask=brain_mask)
    chunked = late_interaction_logits(brain, text, text_mask, logit_scale=scale, chunk_size=1, brain_mask=brain_mask)
    if full.shape != (4, 4) or not torch.allclose(full, chunked):
        raise AssertionError((tuple(full.shape), (full - chunked).abs().max().item()))

    module = DenseCLIP(n_phonemes=6, d_model=8, chunk_size=2)
    phoneme_ids = torch.tensor(
        [
            [1, 2, 3, 0],
            [1, 2, 3, 0],
            [4, 5, 0, 0],
            [4, 5, 0, 0],
        ]
    )
    target_ids = torch.tensor([left, left, other, other])
    loss = module(torch.randn(4, 3, 8), torch.tensor([2, 2, 3, 3]), phoneme_ids, target_ids)
    if not torch.isfinite(loss):
        raise AssertionError(float(loss))
    loss.backward()
    if module.logit_scale.grad is None or module.text_encoder.embedding.weight.grad is None:
        raise AssertionError("dense CLIP did not return gradients")
