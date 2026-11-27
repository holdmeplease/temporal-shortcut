"""A simple Conv stem and Transformer for sentence CTC.

"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvTransformerEncoder(nn.Module):
    def __init__(
        self,
        n_channels: int = 208,
        d_model: int = 512,
        n_layers: int = 8,
        n_heads: int = 8,
        temporal_kernel: int = 25,
        dropout: float = 0.15,
        output_dropout: float = 0.1,
        max_time_steps: int = 2048,
        position_mode: str = "learned_absolute",
        relative_position_clip: int = 50,
        stem: str = "conv",
        time_pool: int = 1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if stem not in {"conv", "linear"}:
            raise ValueError("stem must be 'conv' or 'linear'")
        if stem == "conv" and (temporal_kernel <= 0 or temporal_kernel % 2 == 0):
            raise ValueError("temporal_kernel must be a positive odd size")
        if time_pool < 1:
            raise ValueError("time_pool must be a positive integer")
        if position_mode not in {"learned_absolute", "clipped_relative_bias", "none"}:
            raise ValueError(
                "position_mode must be 'learned_absolute', 'clipped_relative_bias', or 'none'"
            )
        if relative_position_clip <= 0:
            raise ValueError("relative_position_clip must be positive")
        self.d_model = int(d_model)
        self.max_time_steps = int(max_time_steps)
        self.position_mode = str(position_mode)
        self.relative_position_clip = int(relative_position_clip)
        self.stem = str(stem)
        self.time_pool = int(time_pool)
        padding = temporal_kernel // 2
        self.temporal_stem = (
            nn.Sequential(
                nn.Conv1d(n_channels, d_model, kernel_size=temporal_kernel, padding=padding),
                nn.GELU(),
                nn.BatchNorm1d(d_model),
                nn.Conv1d(d_model, d_model, kernel_size=1),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            if stem == "conv"
            else nn.Sequential(
                nn.Linear(n_channels, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        )
        self.time_pooling = nn.MaxPool1d(time_pool) if time_pool > 1 else nn.Identity()
        self.positional_embedding = nn.Parameter(torch.zeros(1, self.max_time_steps, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.output_dropout = nn.Dropout(output_dropout)
        self.positional_embedding = nn.Parameter(torch.zeros(1, self.max_time_steps, d_model))
        if self.position_mode == "clipped_relative_bias":
            self.relative_position_bias = nn.Parameter(
                torch.zeros(n_heads, 2 * self.relative_position_clip + 1)
            )
            nn.init.trunc_normal_(self.relative_position_bias, std=0.02)
        else:
            self.register_parameter("relative_position_bias", None)
        nn.init.trunc_normal_(self.positional_embedding, std=0.02)

    def _relative_position_attn_mask(
        self, seq_len: int, batch_size: int, *, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor | None:
        if self.position_mode != "clipped_relative_bias":
            return None
        positions = torch.arange(seq_len, device=device)
        relative = positions.view(seq_len, 1) - positions.view(1, seq_len)
        relative = relative.clamp(min=-self.relative_position_clip, max=self.relative_position_clip)
        relative = relative + self.relative_position_clip
        bias = self.relative_position_bias[:, relative].to(dtype=dtype)
        return bias.unsqueeze(0).expand(batch_size, -1, -1, -1).reshape(
            batch_size * bias.shape[0], seq_len, seq_len
        )

    def encode(self, meg: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if meg.ndim != 3:
            raise ValueError(f"Expected MEG tensor [batch, channels, time], got {tuple(meg.shape)}")
        if self.stem == "conv":
            features = self.temporal_stem(meg)
            pool_len = features.shape[-1]
            features = self.time_pooling(features)
            features = features.transpose(1, 2)
        else:
            features = self.temporal_stem(meg.transpose(1, 2))
            pool_len = features.shape[1]
        seq_len = features.shape[1]
        if seq_len > self.positional_embedding.shape[1]:
            raise ValueError(
                f"Input has {seq_len} time steps, but max_time_steps is {self.positional_embedding.shape[1]}"
            )
        if self.position_mode == "learned_absolute":
            features = features + self.positional_embedding[:, :seq_len]
        if seq_len != pool_len:  # time pooling shrank the sequence: rescale lengths to match
            lengths = ((lengths.to(torch.long) + self.time_pool - 1) // self.time_pool).clamp(min=1, max=seq_len)
        else:
            lengths = lengths.to(device=features.device, dtype=torch.long).clamp(min=1, max=seq_len)
        positions = torch.arange(seq_len, device=features.device)
        padding_mask = positions.unsqueeze(0) >= lengths.unsqueeze(1)
        attn_mask = self._relative_position_attn_mask(
            seq_len, features.shape[0], device=features.device, dtype=features.dtype
        )
        if attn_mask is not None:
            src_key_padding_mask = torch.zeros(padding_mask.shape, device=features.device, dtype=features.dtype)
            src_key_padding_mask = src_key_padding_mask.masked_fill(
                padding_mask, torch.finfo(features.dtype).min
            )
            encoded = self.transformer(
                features, mask=attn_mask, src_key_padding_mask=src_key_padding_mask
            )
        else:
            encoded = self.transformer(features, src_key_padding_mask=padding_mask)
        return self.norm(encoded)

    def forward(self, meg: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.output_dropout(self.encode(meg, lengths))


def self_test() -> None:
    torch.manual_seed(0)
    for mode in ("learned_absolute", "clipped_relative_bias", "none"):
        for stem in ("conv", "linear"):
            model = ConvTransformerEncoder(
                n_channels=4,
                d_model=32,
                n_layers=1,
                n_heads=4,
                temporal_kernel=5,
                max_time_steps=16,
                position_mode=mode,
                stem=stem,
            )
            model.eval()
            meg = torch.randn(2, 4, 10)
            lengths = torch.tensor([6, 10])
            output = model(meg, lengths)
            if output.shape != (2, 10, 32):
                raise AssertionError((mode, stem, tuple(output.shape)))
            if not torch.isfinite(output).all():
                raise AssertionError(f"non-finite encoder output in {mode}/{stem}")
    relative = ConvTransformerEncoder(
        n_channels=4,
        d_model=32,
        n_layers=1,
        n_heads=4,
        temporal_kernel=5,
        max_time_steps=16,
        position_mode="clipped_relative_bias",
    )
    if tuple(relative.relative_position_bias.shape) != (4, 101):
        raise AssertionError(tuple(relative.relative_position_bias.shape))
    relative.eval()
    meg = torch.randn(1, 4, 10)
    shifted = relative(meg, torch.tensor([10])).detach().clone()
    for _ in range(2):
        again = relative(meg, torch.tensor([10])).detach()
        if not torch.allclose(shifted, again):
            raise AssertionError("relative bias forward is not deterministic")
    if not relative.positional_embedding.abs().sum() > 0:
        raise AssertionError("absolute table should still be initialised")

