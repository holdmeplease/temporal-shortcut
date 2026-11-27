"""Sentence-level MEG/EEG dataset on precomputed caches (Gwilliams MEG, LibriBrain MEG).

GwilliamsSentenceDataset reads the manifest/cache layout shared by the Gwilliams
and LibriBrain sentence benchmarks: a JSON manifest (splits, phoneme table,
channel_select) plus per-split .npy row caches (meg.npy/lengths.npy) written by
the export scripts in scripts_sentence/.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src_sentence.geometry import load_sensors
from src_sentence.npy_io import NpyRowReader


def _lead_trim_frames() -> int:
    """Drop this many leading frames after reading each cache row (env knob).

    Used to test whether the pre-speech 0.5 s CONTEXT matters for training, or
    only the per-window preprocessing statistics (baseline/robust scaling) that
    were computed WITH the context included. 0 = keep the full window (default).
    """
    try:
        return max(0, int(os.environ.get("TRIM_LEAD_FRAMES", "0")))
    except ValueError:
        return 0


class GwilliamsSentenceDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        meg_mode: str,
        channel_subset: str | None = None,
    ) -> None:
        manifest_path = Path(manifest_path)
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if meg_mode not in {
            "real",
            "gaussian_noise_recording",
            "gaussian_noise_iid_repro",
            "gaussian_noise_lowrank",
            "gaussian_noise_lowrank_pink",
        }:
            raise ValueError(
                "meg_mode must be one of real, gaussian_noise_recording, "
                "gaussian_noise_iid_repro, gaussian_noise_lowrank, gaussian_noise_lowrank_pink"
            )
        split_info = payload["splits"][split]
        caches = split_info.get("caches") or {}
        if meg_mode not in caches:
            raise KeyError(f"{split} caches have no '{meg_mode}' entry; keys: {list(caches)}")
        cache_entry = caches[meg_mode]

        def _cache_dir(entry) -> Path:
            # cross-subject manifests: {mode: "/path"}; cross-sentence manifests: {mode: {cache_split: "/path"}}
            if isinstance(entry, dict):
                return {cache_split: Path(path) for cache_split, path in entry.items()}
            return {"train": Path(entry)}
        self.phoneme_to_id: dict[str, int] = dict(payload["phoneme_to_id"])
        self.id_to_phoneme: list[str] = list(payload["id_to_phoneme"])
        self.blank_id = int(payload["blank_id"])
        self.n_channels = int(payload.get("channels", 208))
        channel_select = payload.get("channel_select")
        if channel_subset is not None:
            if channel_select is None:
                raise KeyError("manifest has no channel_select but channel_subset was requested")
            if channel_subset not in channel_select:
                raise KeyError(
                    f"manifest channel_select has no '{channel_subset}' entry; "
                    f"keys: {list(channel_select)}"
                )
            self._channel_index = np.asarray(channel_select[channel_subset], dtype=np.int64)
            if self._channel_index.ndim != 1 or self._channel_index.size == 0:
                raise ValueError("channel_select entry must be a non-empty list")
            if int(self._channel_index.max()) >= self.n_channels:
                raise ValueError("channel_select index exceeds stored channels")
            self.n_channels = int(self._channel_index.size)
        if self.blank_id != 0 or self.id_to_phoneme[0] != "<pad>":
            raise ValueError("CTC blank must stay at index 0, matching the <pad> id")
        if not hasattr(self, "_channel_index"):
            self._channel_index = None
        rows_path = Path(split_info["rows"])
        if not rows_path.is_absolute():
            rows_path = manifest_path.parent / rows_path
        self.rows = [
            json.loads(line)
            for line in rows_path.read_text(encoding="utf-8").splitlines()
            if line
        ]
        cache_dirs = _cache_dir(cache_entry)
        lengths_by_split: dict[str, np.ndarray] = {}
        self._meg_by_split: dict[str, NpyRowReader] = {}
        for cache_split, cache_dir in cache_dirs.items():
            split_rows = [row for row in self.rows if row.get("cache_split", "train") == cache_split]
            if not split_rows:
                continue
            lengths = np.load(cache_dir / "lengths.npy")
            reader = NpyRowReader(cache_dir / "meg.npy")
            for row in split_rows:
                index = int(row["index"])
                if index >= len(lengths):
                    raise ValueError(
                        f"{split} row index {index} exceeds {cache_split} {meg_mode} cache rows {len(lengths)}"
                    )
                if int(row["length"]) != int(lengths[index]):
                    raise ValueError(
                        f"Length mismatch at {split} {cache_split} row {row['index']}"
                    )
                if len(reader) <= index:
                    raise ValueError(f"meg.npy({cache_split}) has {len(reader)} rows, label wants {index}")
            lengths_by_split[cache_split] = lengths
            self._meg_by_split[cache_split] = reader
        if not self._meg_by_split:
            raise ValueError(f"{split} {meg_mode}: no rows matched any cache dir")
        for index, row in enumerate(self.rows):
            if row.get("cache_split", "train") not in self._meg_by_split:
                raise ValueError(f"Row {index} has cache_split {row.get('cache_split')!r} with no cache loaded")
        self.lengths = np.asarray([int(row["length"]) for row in self.rows])
        self._sensors = {
            row["h5"]: load_sensors(row["h5"])
            for row in {item["h5"]: item for item in self.rows}.values()
        }

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        length = int(row["length"])
        meg = self._meg_by_split[row.get("cache_split", "train")].read_row(int(row["index"]))
        if self._channel_index is not None:
            meg = meg[self._channel_index]
        if meg.shape[0] != self.n_channels:
            raise ValueError(
                f"Expected {self.n_channels} channels, got {meg.shape} at row {index}"
            )
        if length > meg.shape[1]:
            raise ValueError(f"length {length} exceeds stored time {meg.shape[1]} at row {index}")
        lead = _lead_trim_frames()
        if lead:
            if lead >= length:
                raise ValueError(f"TRIM_LEAD_FRAMES {lead} >= length {length} at row {index}")
            meg = meg[:, lead:]
            length -= lead
        meg = torch.from_numpy(np.ascontiguousarray(meg[:, :length]))
        phonemes = list(row["phonemes"])
        unk = self.phoneme_to_id["<unk>"]
        phoneme_ids = [self.phoneme_to_id.get(phoneme, unk) for phoneme in phonemes]
        if any(token_id == self.blank_id for token_id in phoneme_ids):
            raise ValueError(f"Blank id leaked into the target at row {index}")
        sensors = self._sensors[row["h5"]]
        return {
            "meg": meg,
            "phoneme_ids": torch.tensor(phoneme_ids, dtype=torch.long),
            "phonemes": phonemes,
            "words": list(row["words"]),
            "subject": row["subject"],
            "session": row["session"],
            "task": row["task"],
            "sensor_xyzdir": sensors["sensor_xyzdir"],
            "sensor_types": sensors["sensor_types"],
            "sensor_mask": sensors["sensor_mask"],
        }

    def close(self) -> None:
        for reader in self._meg_by_split.values():
            reader.close()
