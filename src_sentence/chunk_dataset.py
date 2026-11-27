"""Fixed-length chunk dataset for continuous decoding (Gwilliams / LibriBrain / Broderick).

Rows come from the v2 chunk manifest exporters (export_gwilliams_chunk_manifest_v2.py /
export_libribrain_chunk_manifest_v2.py / export_broderick_chunk_manifest_v2.py):
every row is a full chunk (frame_start..frame_end == chunk_frames) of a
continuous recording plus the phonemes overlapping it. MEG is read partially
from the per-recording h5 cache at __getitem__ time, so no new data cache
exists — only the manifest.

meg_mode="gaussian_noise" reads chunks from a paired random-noise h5 cache
(built by gen_random_cache.py, one h5 per recording, same layout) instead of
the real cache; ``noise_cache`` is required in that mode. All samples share
one fixed length: no padding, no lengths tensor.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

LIBRIBRAIN_SENSORS_JSON = Path(
    Path(__file__).resolve().parents[1]
    / "configs" / "dataset" / "libribrain_meg_sensors_information.json"
)


def _libribrain_sensors(h5_path: str, channel_names: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Rebuild sensor_xyzdir [C, 6] + sensor_types [C] for NaN-geometry caches.

    Follows brainstorm load_libribrain_sensors (pos = loc[:3]; grad 3012 dir =
    loc[3:6], mag 3022 dir = loc[9:12]; types 3024->1 else 0, so LibriBrain
    mags map to 0) + norm_sensor_positions (center + RMS scale), matching the
    official dataset __getitem__ exactly.
    """
    sensors = json.loads(LIBRIBRAIN_SENSORS_JSON.read_text(encoding="utf-8"))
    by_name: dict[str, tuple[np.ndarray, int]] = {}
    for sensor in sensors:
        loc = np.asarray(sensor["loc"], dtype=np.float64)
        coil = int(sensor["coil_type"])
        dir_idx = 1 if coil == 3012 else 3  # grad: first dir vec; mag: second
        xyz = np.concatenate([loc[:3], loc[3 * dir_idx : 3 * (dir_idx + 1)]])
        by_name[sensor["ch_name"]] = (xyz, 1 if coil == 3024 else 0)
    missing = [name for name in channel_names if name not in by_name]
    if missing:
        raise ValueError(f"{h5_path}: channels missing from sensors json: {missing[:5]}")
    xyzdir = np.stack([by_name[name][0] for name in channel_names])
    types = np.array([by_name[name][1] for name in channel_names], dtype=np.int64)
    # norm_sensor_positions (brainstorm/data/utils.py): center + RMS scale.
    xyzdir[:, :3] -= xyzdir[:, :3].mean(axis=0, keepdims=True)
    xyzdir[:, :3] /= np.sqrt(3.0 * np.mean(np.sum(xyzdir[:, :3] ** 2, axis=1)))
    return torch.from_numpy(xyzdir).float(), torch.from_numpy(types).long()


def _biosemi_sensor_xyzdir(h5_path: str, channel_names: list[str]) -> torch.Tensor:
    """sensor_xyzdir [C, 6] for Biosemi 128ch EEG from the mne standard montage.

    Same convention as the NC25 Broderick2019 loader (biosemi128); electrode
    positions are the only geometry EEG has, so dir = pos (no coil orientation).
    """
    import mne

    montage = mne.channels.make_standard_montage("biosemi128")
    positions = montage.get_positions()["ch_pos"]
    missing = [name for name in channel_names if name not in positions]
    if missing:
        raise ValueError(f"{h5_path}: channels missing from biosemi128 montage: {missing[:5]}")
    xyzdir = np.stack(
        [np.concatenate([positions[name], positions[name]]) for name in channel_names]
    )
    return torch.from_numpy(xyzdir).float()


class GwilliamsChunkDataset(Dataset):
    def __init__(self, manifest_path: str | Path, split: str, meg_mode: str, noise_cache: str | None = None) -> None:
        manifest_path = Path(manifest_path)
        if meg_mode not in {"real", "gaussian_noise"}:
            raise ValueError("meg_mode must be 'real' or 'gaussian_noise'")
        if meg_mode == "gaussian_noise" and not noise_cache:
            raise ValueError("meg_mode 'gaussian_noise' requires noise_cache (paired random-noise h5 root)")
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        split_info = payload["splits"][split]
        self.phoneme_to_id: dict[str, int] = dict(payload["phoneme_to_id"])
        self.id_to_phoneme: list[str] = list(payload["id_to_phoneme"])
        self.blank_id = int(payload["blank_id"])
        self.chunk_frames = int(payload["chunk_frames"])
        self.chunk_sec = float(payload["chunk_sec"])
        self.n_channels = int(payload.get("n_channels", 208))
        self.meg_mode = str(meg_mode)
        self.noise_cache = str(noise_cache) if noise_cache else None
        self.rows = [
            json.loads(line)
            for line in (manifest_path.parent / split_info["rows"]).read_text(encoding="utf-8").splitlines()
            if line
        ]
        cache_dir = self.noise_cache if (self.meg_mode == "gaussian_noise" and self.noise_cache) else None
        self._h5_path_by_rec = {
            row["rec"]: (str(Path(cache_dir) / f"{row['rec']}.h5") if cache_dir else row["h5"])
            for row in self.rows
        }
        self._handles: dict[str, object] = {}
        self._handle_pid: int = -1
        self._sensors = {
            rec: self._read_sensors(path) for rec, path in self._h5_path_by_rec.items()
        }

    def _handle_for(self, rec: str):
        import h5py

        if os_pid() != self._handle_pid:
            for handle in self._handles.values():
                try:
                    handle.close()
                except Exception:
                    pass
            self._handles = {}
            self._handle_pid = os_pid()
        handle = self._handles.get(rec)
        if handle is None:
            handle = h5py.File(self._h5_path_by_rec[rec], "r")
            self._handles[rec] = handle
        return handle

    def _read_sensors(self, h5_path: str) -> dict:
        import h5py

        with h5py.File(h5_path, "r") as handle:
            xyzdir = torch.from_numpy(handle["sensor_xyzdir"][()]).float()
            types = torch.from_numpy(handle["sensor_types"][()]).long()
            names = [
                c.decode("utf-8") if isinstance(c, bytes) else str(c)
                for c in handle["channel_names"][()]
            ]
        if not torch.isfinite(xyzdir).all():
            # Some caches were written with all-NaN sensor_xyzdir (LibriBrain
            # recording-level cache; Broderick BrainVision BIDS has no embedded coords).
            # Rebuild from the authoritative source, dispatched by channel
            # naming. MEG* -> official sensors JSON (load_libribrain_sensors
            # + norm_sensor_positions, types 3024->1 else 0 so LB mags are 0);
            # biosemi A*/B*/C*/D* -> mne standard biosemi128 montage (same as
            # the NC25 Broderick2019 loader), EEG types all 0.
            if all(name.startswith("MEG") for name in names):
                xyzdir, types = _libribrain_sensors(h5_path, names)
            else:
                xyzdir = _biosemi_sensor_xyzdir(h5_path, names)
        return {
            "sensor_xyzdir": xyzdir,
            "sensor_types": types,
        }

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        import h5py

        row = self.rows[index]
        start, end = int(row["frame_start"]), int(row["frame_end"])
        if end - start != self.chunk_frames:
            raise ValueError(f"chunk {index} has {end - start} frames, expected {self.chunk_frames}")
        handle = self._handle_for(row["rec"])
        meg = torch.from_numpy(np.ascontiguousarray(handle["data"][:, start:end])).float()
        if meg.shape != (self.n_channels, self.chunk_frames):
            raise ValueError(f"chunk {index} meg shape {tuple(meg.shape)} unexpected")
        phoneme_ids = [int(token) for token in row["phoneme_ids"]]
        if any(token == self.blank_id for token in phoneme_ids):
            raise ValueError(f"blank id leaked into chunk {index} targets")
        sensors = self._sensors[row["rec"]]
        return {
            "meg": meg,
            "phoneme_ids": torch.tensor(phoneme_ids, dtype=torch.long),
            "phonemes": list(row["phonemes"]),
            "words": list(row.get("words", [])),
            "subject": row["subject"],
            "session": row["session"],
            "task": row["task"],
            "sensor_xyzdir": sensors["sensor_xyzdir"],
            "sensor_types": sensors["sensor_types"],
        }

    def close(self) -> None:
        for handle in self._handles.values():
            try:
                handle.close()
            except Exception:
                pass
        self._handles = {}


def os_pid() -> int:
    import os

    return os.getpid()


def self_test() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        h5_path = tmp_path / "rec.h5"
        import h5py

        with h5py.File(h5_path, "w") as handle:
            handle.create_dataset("data", data=np.random.randn(208, 2500).astype(np.float32))
            handle.create_dataset("sensor_types", data=np.zeros(208, dtype=np.int64))
            handle.create_dataset(
                "sensor_xyzdir", data=np.zeros((208, 6), dtype=np.float64)
            )
            handle.create_dataset(
                "channel_names", data=[f"MEG{i:04d}" for i in range(208)]
            )
        rows = [
            {
                "rec": "rec",
                "h5": str(h5_path),
                "frame_start": i * 1000,
                "frame_end": (i + 1) * 1000,
                "subject": "sub-01",
                "session": "0",
                "task": "0",
                "phonemes": ["T", "AH"] if i == 0 else [],
                "phoneme_ids": [10, 11] if i == 0 else [],
            }
            for i in range(2)
        ]
        with (tmp_path / "rows.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        payload = {
            "splits": {"train": {"rows": "rows.jsonl"}},
            "phoneme_to_id": {"<pad>": 0, "T": 10, "AH": 11, "<unk>": 12},
            "id_to_phoneme": ["<pad>", "", "", "", "", "", "", "", "", "", "T", "AH", "<unk>"],
            "blank_id": 0,
            "chunk_frames": 1000,
            "chunk_sec": 10.0,
        }
        (tmp_path / "manifest.json").write_text(json.dumps(payload))
        noise_dir = tmp_path / "noise"
        noise_dir.mkdir()
        with h5py.File(noise_dir / "rec.h5", "w") as handle:
            handle.create_dataset("data", data=np.random.randn(208, 2500).astype(np.float32))
            handle.create_dataset("sensor_types", data=np.zeros(208, dtype=np.int64))
            handle.create_dataset(
                "sensor_xyzdir", data=np.zeros((208, 6), dtype=np.float64)
            )
            handle.create_dataset(
                "channel_names", data=[f"MEG{i:04d}" for i in range(208)]
            )
        dataset = GwilliamsChunkDataset(tmp_path / "manifest.json", "train", "real")
        sample = dataset[0]
        if tuple(sample["meg"].shape) != (208, 1000):
            raise AssertionError(("real", tuple(sample["meg"].shape)))
        if sample["phoneme_ids"].tolist() != [10, 11]:
            raise AssertionError(("real", sample["phoneme_ids"]))
        if not torch.isfinite(sample["meg"]).all():
            raise AssertionError("non-finite real chunk")
        dataset.close()
        dataset = GwilliamsChunkDataset(
            tmp_path / "manifest.json", "train", "gaussian_noise", noise_cache=str(noise_dir)
        )
        sample = dataset[0]
        if tuple(sample["meg"].shape) != (208, 1000):
            raise AssertionError(("noise", tuple(sample["meg"].shape)))
        if not torch.isfinite(sample["meg"]).all():
            raise AssertionError("non-finite noise chunk")
        dataset.close()
        try:
            GwilliamsChunkDataset(tmp_path / "manifest.json", "train", "gaussian_noise")
        except ValueError:
            pass
        else:
            raise AssertionError("gaussian_noise without noise_cache should raise")
    print("chunk dataset self_test passed")


if __name__ == "__main__":
    self_test()
