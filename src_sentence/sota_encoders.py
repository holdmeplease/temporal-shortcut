"""SOTA baseline encoders for the fixed-chunk CTC benchmark.

Three families:

* ``megxl``     frozen MEG-XL criss-cross backbone (src_sentence.megxl loader),
                token features channel-averaged to [B, T', 512]; T' = ceil(T/12).
* ``ctnet``     Braindecode CTNet tapped at its coarse temporal map (T/8) via a
                shape-rule forward hook (same convention as the chunk runner).
* ``eegnet``    Braindecode EEGNet (v4 architecture) tapped at T/4 the same way.

All encoders return frame maps [B, T', D] from a chunk batch dict with keys
"meg" [B, 208, T], plus MEG-XL-only geometry keys. Frame budgets for the 10 s /
100 Hz / max-140-phoneme chunk protocol:

    megxl   84 native frames  -> frame_repeat 2 -> 168
    ctnet   125 tap frames    -> frame_repeat 2 -> 250
    eegnet  250 tap frames    -> frame_repeat 1 -> 250

Blank chunks exist, so every encoder must also handle CTC targets of length 0.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TAP_DIVISOR = {"ctnet": 8, "eegnet": 4}
FRAME_REPEAT = {"megxl": 2, "ctnet": 2, "eegnet": 1}


class MEGXLChunkEncoder(nn.Module):
    """MEG-XL backbone; geometry comes from the per-recording sensor cache.

    finetune=False (linear probing): backbone frozen, kept in eval, and the
    backbone forward runs under no_grad. finetune=True: backbone parameters
    stay trainable (trained with a smaller lr by the runner's optimizer).
    """

    def __init__(self, model: nn.Module, finetune: bool = False) -> None:
        super().__init__()
        self.model = model
        self.finetune = bool(finetune)
        if not self.finetune:
            for param in self.model.parameters():
                param.requires_grad_(False)
            self.model.eval()
        self.frame_repeat = FRAME_REPEAT["megxl"]
        self.out_dim = int(model.latent_dim)

    def train(self, mode: bool = True) -> "MEGXLChunkEncoder":
        super().train(mode)
        if not self.finetune:
            self.model.eval()  # backbone stays in eval when frozen
        return self

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        from src_sentence.megxl import CODEC_STRIDE, _pad_to_stride

        meg = _megxl_input_contract(batch["meg"])
        if self.finetune:
            output = self.model(
                meg,
                batch["sensor_xyzdir"][..., :3],
                batch["sensor_xyzdir"][..., 3:],
                batch["sensor_types"],
                batch["sensor_mask"],
                apply_mask=False,
            )
        else:
            with torch.no_grad():
                output = self.model(
                    meg,
                    batch["sensor_xyzdir"][..., :3],
                    batch["sensor_xyzdir"][..., 3:],
                    batch["sensor_types"],
                    batch["sensor_mask"],
                    apply_mask=False,
                )
        features = output["features"]  # [B, C, T', D]
        frames = features.mean(dim=1)  # channel mean -> [B, T', D]
        expected = meg.shape[-1] // CODEC_STRIDE
        if int(frames.shape[1]) != expected:
            raise RuntimeError(
                f"MEG-XL produced T'={int(frames.shape[1])}, expected {expected}"
            )
        if self.frame_repeat > 1:
            frames = frames.repeat_interleave(self.frame_repeat, dim=1)
        return frames


def _megxl_input_contract(meg: torch.Tensor, baseline_frames: int = 50) -> torch.Tensor:
    """Official MEG-XL window preprocessing (_process_single_chunk): baseline
    correction, per-channel robust scaling (median / IQR, zero-IQR -> 1.0 as in
    sklearn RobustScaler), clip to (-5, 5), then pad to the BioCodec stride.

    Same recipe as scripts_sentence/gen_sentence_noise_from_recording.py::
    process_window, which replicates brain2text _process_single_chunk exactly.
    Chunk-local stats stand in for the word-window stats of the official
    loader (10 s chunks >> 0.5 s baseline, IQR scaling dominates).
    """
    from src_sentence.megxl import _pad_to_stride

    x = meg.float()
    baseline = x[:, :, : min(baseline_frames, x.shape[-1])].mean(dim=-1, keepdim=True)
    x = x - baseline
    center = torch.quantile(x, 0.5, dim=-1, keepdim=True)  # interpolated median, sklearn parity (torch.median is lower-median)
    q25 = torch.quantile(x, 0.25, dim=-1, keepdim=True)
    q75 = torch.quantile(x, 0.75, dim=-1, keepdim=True)
    scale = torch.where(q75 > q25, q75 - q25, torch.ones_like(q75))  # sklearn zero-scale fallback
    x = (x - center) / scale
    x = x.clamp(-5.0, 5.0)
    return _pad_to_stride(x)


class TappedBaselineEncoder(nn.Module):
    """CTNet/EEGNet tapped before their final temporal collapse via a persistent hook."""

    def __init__(self, net: nn.Module, family: str, sample: torch.Tensor) -> None:
        super().__init__()
        if family not in TAP_DIVISOR:
            raise ValueError(family)
        self.net = net
        self.family = family
        self.frame_repeat = FRAME_REPEAT[family]
        divisor = TAP_DIVISOR[family]
        target_t = sample.shape[-1] // divisor
        captures: list[tuple[nn.Module, torch.Size]] = []
        order = [0]

        def probe(module, args, output):
            if torch.is_tensor(output) and output.ndim == 4 and output.shape[-1] == target_t:
                captures.append((module, tuple(output.shape)))
            order[0] += 1

        handles = [m.register_forward_hook(probe) for m in net.modules()]
        with torch.no_grad():
            net(sample)
        for handle in handles:
            handle.remove()
        if not captures:
            raise RuntimeError(f"No 4D map with T={target_t} found in {family}")
        self.tap_shape = captures[-1][1]
        self._holder: list[torch.Tensor] = []
        captures[-1][0].register_forward_hook(self._stash)

    def _stash(self, module, args, output):
        self._holder.append(output)
        return None

    def forward(self, x: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
        if isinstance(x, dict):
            x = x["meg"]
        self._holder.clear()
        self.net(x)
        tapped = self._holder[-1]
        if tapped.ndim == 4:
            tapped = tapped.squeeze(2)  # [B, C, 1, T'] -> [B, C, T']
        if self.frame_repeat > 1:
            tapped = tapped.repeat_interleave(self.frame_repeat, dim=-1)
        return tapped.transpose(1, 2)  # [B, T', C]

    def out_dim(self) -> int:
        return int(self.tap_shape[1])


def build_baseline_net(family: str, n_channels: int, chunk_frames: int, n_classes: int) -> nn.Module:
    """Build CTNet/EEGNet from the installed Braindecode 2.0.0 package.

    CTNet taps 125 frames (temporal pool /8), EEGNet taps 250 frames (pool
    /4) at n_times=1000 — the temporal-map tap convention used by the chunk
    trainer.
    """
    from braindecode.models import CTNet, EEGNet  # type: ignore

    kwargs = dict(n_chans=n_channels, sfreq=100.0, n_times=chunk_frames, n_outputs=n_classes)
    if family == "ctnet":
        return CTNet(**kwargs)
    if family == "eegnet":
        return EEGNet(**kwargs)
    raise ValueError(family)


def self_test() -> None:
    # Frame-budget logic only (no model downloads / no heavy imports).
    chunk_phonemes_max = 140
    native = {"megxl": 84, "ctnet": 1000 // 8, "eegnet": 1000 // 4}
    for family, repeat in FRAME_REPEAT.items():
        if native[family] * repeat < chunk_phonemes_max:
            raise AssertionError((family, native[family], repeat))
    if FRAME_REPEAT != {"megxl": 2, "ctnet": 2, "eegnet": 1}:
        raise AssertionError(FRAME_REPEAT)
    print("sota chunk encoders self_test passed")
