"""Multitoken Q-Former on top of the conv-Transformer.

"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from src_sentence.conv_transformer import ConvTransformerEncoder


class TemporalResamplerLayer(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )
        self.dropout = nn.Dropout(dropout)


class TemporalResampler(nn.Module):
    def __init__(
        self,
        dim: int,
        num_queries: int = 6,
        n_layers: int = 2,
        n_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if num_queries <= 0 or n_layers <= 0:
            raise ValueError("num_queries and n_layers must be positive")
        if dim % n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        self.queries = nn.Parameter(torch.empty(1, num_queries, dim))
        self.layers = nn.ModuleList(
            TemporalResamplerLayer(dim, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)
        )
        self.norm = nn.LayerNorm(dim)
        nn.init.trunc_normal_(self.queries, std=0.02)

    @staticmethod
    def _length_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
        positions = torch.arange(max_len, device=lengths.device)
        return positions.unsqueeze(0) < lengths.unsqueeze(1)

    def forward_ordered_local_windows(
        self,
        memory: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if memory.ndim != 3:
            raise ValueError(f"Expected memory [batch, time, dim], got {tuple(memory.shape)}")
        batch_size, time_steps, _ = memory.shape
        num_queries = self.queries.shape[1]
        device = memory.device
        if lengths is None:
            lengths = torch.full((batch_size,), time_steps, device=device, dtype=torch.long)
        else:
            lengths = lengths.to(device=device, dtype=torch.long).clamp(min=1, max=time_steps)

        local_window_size = max(1, min(int(math.ceil((2.0 * time_steps) / max(1, num_queries))), time_steps))
        if num_queries == 1:
            starts = torch.zeros(1, device=device, dtype=torch.long)
        else:
            starts = torch.linspace(
                0,
                max(0, time_steps - local_window_size),
                steps=num_queries,
                device=device,
            ).round().to(dtype=torch.long)

        offsets = torch.arange(local_window_size, device=device)
        last_valid_index = (lengths - 1).clamp(min=0, max=time_steps - 1)
        windows = []
        window_lengths = []
        for start in starts.tolist():
            raw_indices = (start + offsets)[None, :].expand(batch_size, -1)
            indices = torch.minimum(raw_indices, last_valid_index[:, None])
            windows.append(memory.gather(1, indices[..., None].expand(batch_size, local_window_size, memory.shape[-1])))
            window_lengths.append((lengths - start).clamp(min=1, max=local_window_size))
        windows_tensor = torch.stack(windows, dim=1)
        window_lengths_tensor = torch.stack(window_lengths, dim=1)
        query_mask = starts[None, :].lt(lengths[:, None])

        queries = self.queries.expand(batch_size, -1, -1)
        query_key_padding_mask = ~query_mask
        for layer in self.layers:
            q = layer.query_norm(queries)
            self_attn_out = layer.self_attn(
                q,
                q,
                q,
                key_padding_mask=query_key_padding_mask,
                need_weights=False,
            )[0]
            x = queries + layer.dropout(self_attn_out)
            q = layer.query_norm(x)
            cross_outputs = []
            for query_index in range(num_queries):
                window_memory = layer.memory_norm(windows_tensor[:, query_index])
                window_mask = ~self._length_mask(window_lengths_tensor[:, query_index], local_window_size)
                cross_outputs.append(
                    layer.cross_attn(
                        q[:, query_index : query_index + 1],
                        window_memory,
                        window_memory,
                        key_padding_mask=window_mask,
                        need_weights=False,
                    )[0]
                )
            x = x + layer.dropout(torch.cat(cross_outputs, dim=1))
            x = x + layer.dropout(layer.ffn(layer.ffn_norm(x)))
            queries = x.masked_fill(~query_mask[:, :, None], 0.0)
        return self.norm(queries).masked_fill(~query_mask[:, :, None], 0.0), query_mask


class ConvTransformerQFormer(nn.Module):
    def __init__(
        self,
        n_channels: int = 208,
        d_model: int = 512,
        sample_rate: int = 100,
        window_sec: float = 0.5,
        hop_sec: float = 0.25,
        num_queries: int = 6,
        resampler_layers: int = 2,
        resampler_heads: int = 8,
        resampler_dropout: float = 0.1,
        output_dropout: float = 0.1,
        window_block_size: int = 8,
        max_time_steps: int = 2048,
        position_mode: str = "learned_absolute",
    ) -> None:
        super().__init__()
        if sample_rate <= 0 or window_sec <= 0 or hop_sec <= 0:
            raise ValueError("sample_rate, window_sec, and hop_sec must be positive")
        self.encoder = ConvTransformerEncoder(
            n_channels=n_channels,
            d_model=d_model,
            max_time_steps=max_time_steps,
            position_mode=position_mode,
        )
        self.resampler = TemporalResampler(
            d_model,
            num_queries=num_queries,
            n_layers=resampler_layers,
            n_heads=resampler_heads,
            dropout=resampler_dropout,
        )
        self.projection = nn.Linear(d_model, d_model)
        self.output_dropout = nn.Dropout(output_dropout)
        self.d_model = int(d_model)
        self.window_size = max(1, int(round(window_sec * sample_rate)))
        self.window_hop = max(1, int(round(hop_sec * sample_rate)))
        self.window_block_size = int(window_block_size)

    def forward(self, meg: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        projected, token_lengths = self.project_tokens(meg, lengths)
        return self.output_dropout(projected), token_lengths

    def project_tokens(self, meg: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Projected query tokens before classifier dropout.

        CTC applies ``output_dropout`` to this tensor. Dense CLIP normalizes it
        without that dropout, so both losses share one Q-Former pass.
        """
        features = self.encoder.encode(meg, lengths)
        tokens, token_lengths = self._multitoken(features, lengths)
        return self.projection(tokens), token_lengths

    def _multitoken(self, features: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, time_steps, dim = features.shape
        device = features.device
        lengths = lengths.to(device=device, dtype=torch.long).clamp(min=1, max=time_steps)
        window_size = min(self.window_size, time_steps)
        max_length = int(lengths.max().item())
        anchor_starts = torch.arange(0, max_length, self.window_hop, device=device)
        if anchor_starts.numel() == 0:
            anchor_starts = torch.zeros(1, device=device, dtype=torch.long)
        offsets = torch.arange(window_size, device=device)
        last_valid_index = (lengths - 1).clamp(min=0, max=time_steps - 1)
        token_blocks = []
        mask_blocks = []
        block_size = max(1, min(int(anchor_starts.numel()), self.window_block_size))
        for block_start in range(0, int(anchor_starts.numel()), block_size):
            block_anchor_starts = anchor_starts[block_start : block_start + block_size]
            block_anchors = int(block_anchor_starts.numel())
            raw_indices = block_anchor_starts[None, :, None] + offsets[None, None, :]
            raw_indices = raw_indices.expand(batch_size, block_anchors, window_size)
            indices = torch.minimum(raw_indices, last_valid_index[:, None, None])
            flat_indices = indices.reshape(batch_size, block_anchors * window_size)
            windows = features.gather(
                1,
                flat_indices[..., None].expand(batch_size, block_anchors * window_size, dim),
            ).reshape(batch_size, block_anchors, window_size, dim)
            window_lengths = (lengths[:, None] - block_anchor_starts[None, :]).clamp(min=1, max=window_size)
            query_tokens, query_mask = self.resampler.forward_ordered_local_windows(
                windows.reshape(batch_size * block_anchors, window_size, dim),
                lengths=window_lengths.reshape(batch_size * block_anchors),
            )
            num_queries = query_tokens.shape[1]
            query_tokens = query_tokens.reshape(batch_size, block_anchors, num_queries, dim)
            query_mask = query_mask.reshape(batch_size, block_anchors, num_queries)
            anchor_mask = block_anchor_starts[None, :].lt(lengths[:, None])
            query_mask = query_mask & anchor_mask[:, :, None]
            query_tokens = query_tokens.masked_fill(~query_mask[:, :, :, None], 0.0)
            token_blocks.append(query_tokens)
            mask_blocks.append(query_mask)
        token_grid = torch.cat(token_blocks, dim=1)
        token_mask = torch.cat(mask_blocks, dim=1)
        tokens = token_grid.reshape(batch_size, token_grid.shape[1] * token_grid.shape[2], dim)
        flat_mask = token_mask.reshape(batch_size, token_mask.shape[1] * token_mask.shape[2])
        tokens = tokens.masked_fill(~flat_mask[:, :, None], 0.0)
        token_lengths = flat_mask.sum(dim=1).to(dtype=torch.long).clamp(min=1)
        return tokens, token_lengths


def self_test() -> None:
    torch.manual_seed(0)
    model = ConvTransformerQFormer(
        n_channels=4,
        d_model=32,
        sample_rate=10,
        window_sec=0.4,
        hop_sec=0.2,
        num_queries=2,
        resampler_layers=1,
        resampler_heads=4,
        window_block_size=2,
    )
    model.eval()
    meg = torch.randn(2, 4, 10)
    lengths = torch.tensor([4, 10])
    tokens, token_lengths = model(meg, lengths)
    projected, projected_lengths = model.project_tokens(meg, lengths)
    if tokens.ndim != 3 or tokens.shape[0] != 2 or tokens.shape[2] != 32:
        raise AssertionError(tuple(tokens.shape))
    if not torch.equal(tokens, projected) or not torch.equal(token_lengths, projected_lengths):
        raise AssertionError("eval forward must match the pre-dropout projection")
    if int(token_lengths[1]) <= int(token_lengths[0]):
        raise AssertionError(token_lengths.tolist())
    if int(token_lengths.max()) > tokens.shape[1]:
        raise AssertionError(token_lengths.tolist())
    if not torch.isfinite(tokens).all():
        raise AssertionError("non-finite qformer output")
