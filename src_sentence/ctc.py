"""CTC head and greedy decode. Blank id 0 matches the ``<pad>`` slot."""

from __future__ import annotations

import torch
import torch.nn.functional as F


class CTCHead(torch.nn.Module):
    def __init__(self, in_features: int, n_classes: int) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(in_features, n_classes)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.ndim != 3:
            raise ValueError(f"frames must be [B, T, D], got {tuple(frames.shape)}")
        return F.log_softmax(self.proj(frames).float(), dim=-1).transpose(0, 1)


class CTCMLPHead(torch.nn.Module):
    """Nonlinear CTC readout for frozen features that are not linearly decodable.

    LayerNorm -> Linear(D, hidden) -> GELU -> Linear(hidden, n_classes), then
    the same log_softmax/transpose contract as CTCHead. ``proj`` names the
    final linear so blank-bias init (`head.proj.bias[blank]`) keeps working.
    """

    def __init__(self, in_features: int, n_classes: int, hidden: int = 1024) -> None:
        super().__init__()
        self.norm = torch.nn.LayerNorm(in_features)
        self.fc1 = torch.nn.Linear(in_features, hidden)
        self.act = torch.nn.GELU()
        self.proj = torch.nn.Linear(hidden, n_classes)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.ndim != 3:
            raise ValueError(f"frames must be [B, T, D], got {tuple(frames.shape)}")
        logits = self.proj(self.act(self.fc1(self.norm(frames))))
        return F.log_softmax(logits.float(), dim=-1).transpose(0, 1)


def greedy_ids(log_probs: torch.Tensor, blank_id: int) -> list[int]:
    tokens = log_probs.detach().argmax(dim=-1).view(-1).tolist()
    decoded: list[int] = []
    previous = blank_id
    for token in tokens:
        token = int(token)
        if token != blank_id and token != previous:
            decoded.append(token)
        previous = token
    return decoded
