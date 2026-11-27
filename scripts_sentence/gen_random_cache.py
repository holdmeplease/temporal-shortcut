"""
Generate synthetic MEG cache .h5 files that mirror real **preprocessed** caches from
``brainstorm.data.preprocessing.cache_preprocessed``.

Any project that uses ``cache_preprocessed`` (e.g. Armeni, Gwilliams, LibriBrain) shares the same
on-disk layout: ``data``, ``sensor_xyzdir``, ``sensor_types``, ``channel_names``, and preprocessing
attrs. Put each real cache tree in its own ``source_cache_dir`` and run this script once per dataset.

For each ``*.h5`` under ``source_cache_dir``:

1. Open the file and read ``data`` shape ``(n_channels, n_samples)`` and ``sample_freq``.
2. Draw i.i.d. Gaussian noise at **2×** the original length and **2×** ``sample_freq`` so that
   ``h_freq`` (e.g. 40 Hz) stays below the Nyquist rate of the high-rate signal.
3. Band-pass filter with the same ``preproc_l_freq`` / ``preproc_h_freq`` as in the file, then
   **resample** back to the original ``sample_freq`` and trim/pad to the original ``n_samples``.
4. Write a new .h5 with the same layout, under ``output_dir`` with the **same basename**.

Example (run separately for each dataset's cache directory)::

    python -m brainstorm.gen_random_data \\
        --source_cache_dir ./data/armeni_cache \\
        --output_dir ./data/armeni_cache_random \\
        --subject sub-002 \\
        --seed 0 \\
        --scale_like_original

``--subject`` limits by filename prefix (e.g. ``sub-002`` for Armeni, ``sub-0`` for LibriBrain).
Use ``--recursive`` if caches live in subfolders under ``source_cache_dir``.

Point ``cache_dir`` in your eval config to ``output_dir`` while keeping filenames unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, List

import h5py
import mne
import numpy as np

logger = logging.getLogger(__name__)


def _decode_channel_names(f: h5py.File) -> List[str]:
    raw = f["channel_names"][:]
    out: List[str] = []
    for x in raw:
        if isinstance(x, bytes):
            out.append(x.decode("utf-8"))
        else:
            out.append(str(x))
    return out


def _sensor_types_to_mne_ch_types(sensor_types: np.ndarray) -> List[str]:
    # Matches typical MNE usage for MEG: 1 -> magnetometer, 0 -> gradiometer
    return ["mag" if int(st) == 1 else "grad" for st in sensor_types]


def _copy_attrs_to_file(dst: h5py.File, src_attrs: h5py.AttributeManager) -> None:
    for key in src_attrs.keys():
        val = src_attrs[key]
        try:
            dst.attrs[key] = val
        except Exception as e:
            logger.warning("Skipping attr %r (could not copy): %s", key, e)


def write_preprocessed_h5(
    out_path: Path,
    data: np.ndarray,
    sensor_xyzdir: np.ndarray,
    sensor_types: np.ndarray,
    channel_names: List[str],
    sample_freq: float,
    src_attrs: h5py.AttributeManager,
    extra_attrs: Dict[str, Any] | None = None,
) -> None:
    """Write the same structure as ``brainstorm.data.preprocessing.cache_preprocessed``."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    chunks = (data.shape[0], max(1, int(round(sample_freq))))

    with h5py.File(out_path, "w") as f:
        f.create_dataset("data", data=data, chunks=chunks, compression=None)
        f.create_dataset("sensor_xyzdir", data=sensor_xyzdir, compression=None)
        f.create_dataset("sensor_types", data=sensor_types, compression=None)
        ch_bytes = [name.encode("utf-8") for name in channel_names]
        f.create_dataset("channel_names", data=ch_bytes, compression=None)

        _copy_attrs_to_file(f, src_attrs)

        f.attrs["sample_freq"] = sample_freq
        f.attrs["n_channels"] = len(channel_names)
        f.attrs["n_samples"] = data.shape[1]

        if extra_attrs:
            for k, v in extra_attrs.items():
                f.attrs[k] = v

        f.flush()


def _trim_or_pad_time(data: np.ndarray, n_samples: int) -> np.ndarray:
    """Force ``(n_ch, n_time)`` to ``n_time == n_samples``."""
    t = data.shape[1]
    if t == n_samples:
        return data
    if t > n_samples:
        return data[:, :n_samples]
    pad = n_samples - t
    return np.pad(data, ((0, 0), (0, pad)), mode="constant")


def make_lowrank_basis(n_channels: int, k: int, base_seed: int) -> np.ndarray:
    """Fixed orthonormal [n_channels, k] mixing matrix shared by ALL recordings
    (mirrors MEG's stable channel-covariance principal directions; data-independent)."""
    rng = np.random.default_rng(base_seed ^ 0xBA515)
    q, _ = np.linalg.qr(rng.standard_normal((n_channels, k)))
    return q


def process_one_h5(
    src_path: Path,
    out_dir: Path,
    seed: int,
    scale_like_original: bool,
    dry_run: bool,
    upsample_factor: int,
    no_filter: bool = False,
    lowrank_k: int = 0,
) -> None:
    with h5py.File(src_path, "r") as f:
        d = f["data"]
        n_channels, n_samples = int(d.shape[0]), int(d.shape[1])
        sample_freq = float(f.attrs["sample_freq"])
        l_freq = float(f.attrs.get("preproc_l_freq", 0.1))
        h_freq = float(f.attrs.get("preproc_h_freq", 40.0))

        sensor_xyzdir = f["sensor_xyzdir"][:]
        sensor_types = f["sensor_types"][:]
        channel_names = _decode_channel_names(f)

        sfreq_hi = sample_freq * upsample_factor
        n_hi = n_samples * upsample_factor
        logger.info(
            "%s: out shape=(%d, %d) sfreq=%.4f Hz | synth filter stage: (%d, %d) @ %.4f Hz "
            "then resample -> (%d, %d) | bandpass [%.3f, %.3f] Hz",
            src_path.name,
            n_channels,
            n_samples,
            sample_freq,
            n_channels,
            n_hi,
            sfreq_hi,
            n_channels,
            n_samples,
            l_freq,
            h_freq,
        )

        if dry_run:
            return

        orig: np.ndarray | None = None
        if scale_like_original:
            orig = f["data"][:]

    # Reproducible but distinct per file
    mix = int(hashlib.sha256(src_path.name.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng((seed + mix) % (2**32))

    if lowrank_k > 0:
        # draw k latent white sources and mix through a FIXED orthonormal basis
        # shared by every recording (same rule as gen_meg_shaped_noise.py, so
        # lowrank survives the per-channel band-pass: filter(L @ z) = L @ filter(z))
        L = make_lowrank_basis(n_channels, lowrank_k, seed)
        noise = L @ rng.standard_normal((lowrank_k, n_hi))
        noise = noise.astype(np.float64)
    else:
        noise = rng.standard_normal((n_channels, n_hi)).astype(np.float64)
    if scale_like_original and orig is not None:
        scales = np.std(orig, axis=1, keepdims=True)
        scales[scales < 1e-12] = 1.0
        noise = noise * scales

    ch_types = _sensor_types_to_mne_ch_types(sensor_types)
    info = mne.create_info(ch_names=channel_names, sfreq=sfreq_hi, ch_types=ch_types)
    raw = mne.io.RawArray(noise, info, verbose=False)
    if not no_filter:
        raw.filter(l_freq=l_freq, h_freq=h_freq, verbose=False, n_jobs=-1)
    if upsample_factor > 1:
        raw.resample(sfreq=sample_freq, verbose=False, n_jobs=-1)
    after_resample = raw.get_data()
    filtered = _trim_or_pad_time(after_resample, n_samples)
    if after_resample.shape[1] != n_samples:
        logger.warning(
            "  resample length %d != target n_samples %d; trimmed/padded to %d",
            after_resample.shape[1],
            n_samples,
            filtered.shape[1],
        )

    out_path = out_dir / src_path.name
    with h5py.File(src_path, "r") as f:
        write_preprocessed_h5(
            out_path,
            data=filtered,
            sensor_xyzdir=sensor_xyzdir,
            sensor_types=sensor_types,
            channel_names=channel_names,
            sample_freq=sample_freq,
            src_attrs=f.attrs,
            extra_attrs={
                "synthetic_random": True,
                "synthetic_source_file": str(src_path),
                "synthetic_filter_upsample_factor": int(upsample_factor),
            },
        )

    logger.info("  wrote %s", out_path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source_cache_dir",
        type=Path,
        required=True,
        help="Directory containing preprocessed *.h5 caches (e.g. data/cache).",
    )
    p.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Directory to write synthetic *.h5 with the same basenames.",
    )
    p.add_argument("--seed", type=int, default=0, help="Base RNG seed (per-file seed also depends on filename).")
    p.add_argument(
        "--scale_like_original",
        action="store_true",
        help="Scale random noise by per-channel std of the original cached data.",
    )
    p.add_argument(
        "--dry_run",
        action="store_true",
        help="Only print shapes and attributes; do not write files.",
    )
    p.add_argument(
        "--upsample_factor",
        type=int,
        default=2,
        help="Generate/filter at this multiple of sample_freq and length, then resample down (default: 2). "
        "Use 1 to skip upsampling entirely when sample_freq/2 already exceeds h_freq.",
    )
    p.add_argument(
        "--no_filter",
        action="store_true",
        help="Skip the band-pass entirely: write raw white noise (D1 control; keeps recording "
        "continuity/layout, removes temporal smoothness).",
    )
    p.add_argument(
        "--lowrank_k",
        type=int,
        default=0,
        help="If >0, draw k latent white sources and mix through a FIXED orthonormal "
        "[n_channels, k] basis shared by all recordings (MEG-shaped channel covariance, "
        "effective rank k). 0 = classic per-channel iid noise.",
    )
    p.add_argument(
        "--subject",
        type=str,
        default=None,
        help="Only process caches whose basename starts with '{subject}_' (e.g. sub-002, sub-0). Default: all.",
    )
    p.add_argument(
        "--recursive",
        action="store_true",
        help="Use rglob('**/*.h5') under source_cache_dir instead of a single-level glob.",
    )
    args = p.parse_args()
    if args.upsample_factor < 1:
        raise SystemExit("--upsample_factor must be >= 1. Use 1 only when the source Nyquist "
                         "(sample_freq/2) already exceeds h_freq; otherwise >= 2 is required.")

    if not args.source_cache_dir.is_dir():
        raise SystemExit(f"Not a directory: {args.source_cache_dir}")

    if args.recursive:
        h5_files = sorted(args.source_cache_dir.rglob("*.h5"))
    else:
        h5_files = sorted(args.source_cache_dir.glob("*.h5"))

    if args.subject:
        subj = args.subject.strip()
        prefix = f"{subj}_"
        h5_files = [p for p in h5_files if p.name.startswith(prefix)]
        if not h5_files:
            raise SystemExit(
                f"No .h5 files with basename starting with {prefix!r} under {args.source_cache_dir}"
            )
        logger.info("Subject filter %r: %d file(s)", subj, len(h5_files))
    elif not h5_files:
        raise SystemExit(f"No .h5 files under {args.source_cache_dir}")

    logger.info("Processing %d .h5 file(s)", len(h5_files))
    for src in h5_files:
        rel = src.relative_to(args.source_cache_dir) if args.recursive else Path(src.name)
        out_subdir = args.output_dir / rel.parent
        process_one_h5(
            src,
            out_subdir,
            seed=args.seed,
            scale_like_original=args.scale_like_original,
            dry_run=args.dry_run,
            upsample_factor=args.upsample_factor,
            no_filter=args.no_filter,
            lowrank_k=args.lowrank_k,
        )


if __name__ == "__main__":
    main()
