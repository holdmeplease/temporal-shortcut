"""Load the official MEG-XL criss-cross encoder and read one sentence.

Temporal RoPE stays on. It is applied inside ``SpatialTemporalEncoder`` to the
BioCodec frame index, so a left-aligned variable-length crop makes the last
frame index equal the sentence length in frames. There is no off switch here.
"""

from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


# BioCodec ratios [3, 2, 2] on the med checkpoint. 7500 samples -> 625 frames.
CODEC_STRIDE = 12

DEFAULT_MEGXL_ROOT = Path(os.environ.get("MEGXL_ROOT", "external/MEG-XL"))
DEFAULT_CHECKPOINT = Path(os.environ.get("MEGXL_CHECKPOINT", "external/meg-xl-med-v2.ckpt"))


def load_megxl(
    source_root: str | Path = DEFAULT_MEGXL_ROOT,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    tokenizer_path: str | Path | None = None,
) -> torch.nn.Module:
    source_root = Path(source_root)
    checkpoint_path = Path(checkpoint_path)
    if tokenizer_path is None:
        tokenizer_path = source_root / "brainstorm/neuro_tokenizers/biocodec_ckpt.pt"
    tokenizer_path = Path(tokenizer_path)
    for path in (source_root, checkpoint_path, tokenizer_path):
        if not path.exists():
            raise FileNotFoundError(path)
    root_text = str(source_root.resolve())
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    from brainstorm.models.criss_cross_transformer import (  # type: ignore
        CrissCrossTransformerModule,
    )
    from brainstorm.neuro_tokenizers.biocodec.model import BioCodecModel  # type: ignore

    tokenizer = BioCodecModel._get_optimized_model()
    tokenizer_checkpoint = torch.load(tokenizer_path, map_location="cpu", weights_only=True)
    tokenizer_state = {
        key.replace("_orig_mod.", ""): value
        for key, value in tokenizer_checkpoint["model_state_dict"].items()
    }
    tokenizer.load_state_dict(tokenizer_state, strict=True)
    tokenizer.eval()

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    accepted = {
        name
        for name in inspect.signature(CrissCrossTransformerModule.__init__).parameters
        if name not in {"self", "tokenizer"}
    }
    hyper = checkpoint["hyper_parameters"]
    dropped = sorted(set(hyper) - accepted)
    if dropped:
        print(f"Ignoring checkpoint hyperparameters absent from this MEG-XL build: {dropped}", flush=True)
    model = CrissCrossTransformerModule(
        tokenizer=tokenizer,
        **{key: value for key, value in hyper.items() if key in accepted},
    )
    state_dict = {
        key: value
        for key, value in checkpoint["state_dict"].items()
        if "rope_embedding_layer.rotate" not in key
    }
    load_result = model.load_state_dict(state_dict, strict=False)
    missing = [key for key in load_result.missing_keys if "rope_embedding_layer.rotate" not in key]
    if missing or load_result.unexpected_keys:
        raise RuntimeError(
            f"MEG-XL checkpoint mismatch: missing={missing}, unexpected={load_result.unexpected_keys}"
        )
    model.enable_gradient_checkpointing()
    return model


def _pad_to_stride(meg: torch.Tensor) -> torch.Tensor:
    if meg.ndim not in (2, 3):
        raise ValueError(f"meg must be [C, T] or [B, C, T], got {tuple(meg.shape)}")
    remainder = int(meg.shape[-1]) % CODEC_STRIDE
    if remainder == 0:
        return meg
    return F.pad(meg, (0, CODEC_STRIDE - remainder))
