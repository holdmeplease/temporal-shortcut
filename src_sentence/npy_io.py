"""Read single rows from a C-order ``.npy`` array with plain file seeks.

The sentence caches store every sentence of a split as one row of a flat
``meg.npy`` (tens of GB total). ``NpyRowReader`` parses the ``.npy`` header by
hand and serves one row at a time via seek/read, so each DataLoader worker
only ever holds the rows of the current batch in memory. Memory mapping is
deliberately avoided: ``numpy.load(..., mmap_mode="r")`` fails with
``OSError: [Errno 19] No such device`` on some network filesystems.
"""

from __future__ import annotations

import ast
import os
import threading
from pathlib import Path

import numpy as np


class NpyRowReader:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        meta, offset = _parse_header(self.path)
        shape = tuple(int(dim) for dim in meta["shape"])
        if len(shape) < 2:
            raise ValueError(f"Expected a row-major array with rank >= 2, got {shape} in {self.path}")
        self.shape = shape
        self.dtype = np.dtype(meta["descr"])
        self.row_shape = shape[1:]
        self.row_bytes = int(np.prod(self.row_shape)) * self.dtype.itemsize
        self._data_offset = offset
        self._fh = None
        self._owner_pid = None
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return int(self.shape[0])

    def read_row(self, index: int) -> np.ndarray:
        if index < 0 or index >= len(self):
            raise IndexError(index)
        self._open_for_current_process()
        with self._lock:
            self._fh.seek(self._data_offset + index * self.row_bytes)
            raw = self._fh.read(self.row_bytes)
        if len(raw) != self.row_bytes:
            raise OSError(f"Short read for row {index} of {self.path}")
        row = np.frombuffer(raw, dtype=self.dtype).reshape(self.row_shape)
        return np.array(row, copy=True)

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
            self._owner_pid = None

    def _open_for_current_process(self) -> None:
        pid = os.getpid()
        if self._fh is not None and self._owner_pid == pid:
            return
        with self._lock:
            if self._fh is not None and self._owner_pid == pid:
                return
            inherited = self._fh
            self._fh = self.path.open("rb")
            self._owner_pid = pid
            if inherited is not None:
                inherited.close()

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state["_fh"] = None
        state["_owner_pid"] = None
        state["_lock"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()


def _parse_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as handle:
        magic = handle.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"Not an npy file: {path}")
        major = handle.read(1)[0]
        handle.read(1)
        if major == 1:
            header_len = int.from_bytes(handle.read(2), "little")
        elif major in {2, 3}:
            header_len = int.from_bytes(handle.read(4), "little")
        else:
            raise ValueError(f"Unsupported npy version {major} in {path}")
        header = handle.read(header_len)
        offset = handle.tell()
    meta = ast.literal_eval(header.decode("latin1").strip())
    if meta.get("fortran_order"):
        raise ValueError(f"Fortran-order npy is not supported: {path}")
    return meta, offset
