"""Sensor geometry for the pretrained MEG-XL encoder.

Coordinates are centered and scaled the same way as the official word-window loader,
so the Fourier sensor embeddings see the same frame they were trained in.
``sensor_xyzdir`` is ``[C, 6]``: xyz then orientation abc.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch


def load_sensors(h5_path: str | Path) -> dict[str, torch.Tensor]:
    path = Path(h5_path)
    with h5py.File(path, "r") as handle:
        geometry = np.asarray(handle["sensor_xyzdir"][:], dtype=np.float32)
        sensor_types = np.asarray(handle["sensor_types"][:], dtype=np.int64)
    if geometry.ndim != 2 or geometry.shape[1] != 6:
        raise ValueError(f"Expected sensor_xyzdir [C, 6] in {path}, got {geometry.shape}")
    if sensor_types.shape[0] != geometry.shape[0]:
        raise ValueError(f"sensor_types length does not match channels in {path}")
    geometry = _normalise_xyz(geometry)
    channels = geometry.shape[0]
    return {
        "sensor_xyzdir": torch.from_numpy(geometry),
        "sensor_types": torch.from_numpy(sensor_types),
        "sensor_mask": torch.ones(channels, dtype=torch.bool),
    }


def _normalise_xyz(geometry: np.ndarray) -> np.ndarray:
    geometry = np.array(geometry, dtype=np.float32, copy=True)
    geometry = np.nan_to_num(geometry, nan=0.0, posinf=0.0, neginf=0.0)
    mean = np.mean(geometry[:, :3], axis=0, keepdims=True)
    geometry[:, :3] -= mean
    scale = np.sqrt(3 * np.mean(np.sum(geometry[:, :3] ** 2, axis=1)))
    if not np.isfinite(scale) or scale <= 0:
        # All-zero geometry (e.g. missing sensor coords): keep zeros; only used
        # by models that consume sensor embeddings, which fall back gracefully.
        return geometry
    geometry[:, :3] /= scale
    return geometry
