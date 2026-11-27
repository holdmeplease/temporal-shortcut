"""Build a sentence-level recording-noise cache with per-window processing
EXACTLY matching the real sentence cache.

The real cache pipeline is
sample_cache_real_sample_mode="fixed_length_from_start" + brain2text
preprocessing:

    start_sample = int(window_start * sfreq)            # START-anchored
    end_sample   = start_sample + canonical_length      # overlength crops the TAIL
    chunk        = h5["data"][:, start_sample:end_sample]
    processed    = _process_single_chunk(chunk, sensor_types, sfreq,
                                         baseline_duration=0.5, clip_range=(-5, 5)):
                       1. per-channel mean of the first 0.5 s subtracted
                       2. per-channel robust scaling: (x - median) / IQR over the
                          window's time axis, grouped by sensor type,
                          zero-IQR channels fall back to scale 1.0
                       3. clip to [-5, 5]
    -> zero-pad right to canonical_length, channels to 208, store float32

This script replays that exact chain on the synthetic noise h5 recordings
(gwilliams_100hz_random) so brain and noise inputs differ ONLY in content,
never in pipeline. Windows come from the self-contained
parser src_sentence/gwilliams_windows.py, aligned to manifest rows by words.

Public from-zero flow (rows come from export_gwilliams_manifest.py):
  1. --source real    build the real cache, writing/accumulating onto
                      data/sentence_gwilliams/manifest_recording_noise.json
  2. (default)        build the recording-noise cache onto the same manifest
  Each run reads --base-manifest (default: manifest_recording_noise.json if it
  exists, else the exporter's manifest.json) and only adds its own cache key,
  so the two steps accumulate and can run in either order.
  --smoke-rows N      process only the first N rows per split; writes a
                      self-consistent {split}_smoke.jsonl + small cache +
                      manifest_smoke.json for a quick end-to-end check.

Output layout matches the existing sentence caches (meg.npy float32
[N, 208, max_T], lengths.npy copied from the manifest, meta.json,
complete.flag) under <out-root>/{split}_recording_noise/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src_sentence.gwilliams_windows import build_sentence_windows  # noqa: E402

NOISE_H5_ROOT = Path(
    os.environ.get("GW_RANDOM_CACHE", "data/cache/gwilliams_100hz_random")
)
REAL_H5_ROOT = Path(os.environ.get("GW_H5_CACHE", "data/cache/gwilliams_100hz"))
BASELINE_DURATION = 0.5
CLIP_RANGE = (-5.0, 5.0)


def process_window(chunk: np.ndarray, sensor_types: np.ndarray, sfreq: float) -> np.ndarray:
    """Replicate brain2text _process_single_chunk exactly (baseline, robust, clip).

    Uses sklearn RobustScaler like the original: its near-constant guard maps
    dead channels (raw std ~1e-15) to ~0 output, while a naive percentile
    replica would amplify them to the clip range."""
    from sklearn.preprocessing import RobustScaler

    chunk = chunk.astype(np.float64, copy=True)
    # 1) baseline correction on the first baseline_duration seconds
    baseline_samples = min(int(BASELINE_DURATION * sfreq), chunk.shape[1])
    if baseline_samples > 0:
        chunk -= np.mean(chunk[:, :baseline_samples], axis=1, keepdims=True)
    # 2) per-channel robust scaling grouped by sensor type (1=mag, 0=grad)
    for group in (1, 0):
        mask = sensor_types == group
        if not mask.any():
            continue
        scaler = RobustScaler()
        chunk[mask, :] = scaler.fit_transform(chunk[mask, :].T).T
    # 3) clip
    return np.clip(chunk, CLIP_RANGE[0], CLIP_RANGE[1])


def _rows_by_subject_stem(rows: list[dict]) -> "OrderedDict[str, OrderedDict[str, list[dict]]]":
    grouped: OrderedDict[str, OrderedDict[str, list[dict]]] = OrderedDict()
    for row in rows:
        stem = Path(row["h5"]).name
        grouped.setdefault(row["subject"], OrderedDict()).setdefault(stem, []).append(row)
    return grouped


def _sentence_by_stem(subject: str, parser_cache: dict) -> dict[str, list[dict]]:
    if subject not in parser_cache:
        parser_cache[subject] = {
            rec["stem"]: rec["sentences"] for rec in build_sentence_windows(subject)
        }
    return parser_cache[subject]


def _load_h5(handles: dict, root: Path, stem: str) -> h5py.File:
    if stem not in handles:
        handles[stem] = h5py.File(root / stem, "r")
    return handles[stem]


def _read_window(handle: h5py.File, window_start: float, length: int) -> np.ndarray:
    sfreq = float(handle.attrs["sample_freq"])
    stored = int(handle.attrs.get("n_samples", handle["data"].shape[1]))
    start = int(float(window_start) * sfreq)  # start-anchored truncation
    end = start + int(length)
    start = max(0, min(start, stored))
    end = max(start, min(end, stored))
    return np.asarray(handle["data"][:, start:end])


ONSET_TRIM_FRAMES = 50  # frames trimmed from canonical length when --onset-anchored


def _window_bounds(sentence: dict, row: dict, onset_anchored: bool) -> tuple[float, int]:
    """Return (window_start, length) in seconds / frames for one row."""
    if onset_anchored:
        # slice directly from the true onset; drop the 0.5 s prefix from the
        # canonical length as well, so adjacent windows cannot physically overlap.
        # NOTE: rows were already rewritten (length = orig - 50) upstream in
        # main(), so recover the intended length from orig_length here instead
        # of subtracting ONSET_TRIM_FRAMES a second time.
        intended = int(row.get("orig_length", int(row["length"]) + ONSET_TRIM_FRAMES))
        return float(sentence["first_onset"]), max(1, intended - ONSET_TRIM_FRAMES)
    return float(sentence["window_start"]), int(row["length"])


def _resolve_base_manifest(args) -> Path:
    """--base-manifest, else out-manifest when it exists, else the exporter's."""
    if args.base_manifest is not None:
        return args.base_manifest
    if args.out_manifest.exists():
        return args.out_manifest
    fresh = base_manifest_path_default()
    if not fresh.exists():
        raise SystemExit(
            f"no base manifest: pass --base-manifest, or run "
            f"export_gwilliams_manifest.py first (expected {fresh})"
        )
    return fresh


def base_manifest_path_default() -> Path:
    return REPO / "data/sentence_gwilliams/manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("noise", "real"), default="noise")
    parser.add_argument(
        "--onset-anchored",
        action="store_true",
        help="Slice each window directly from the sentence onset (no -0.5 s prefix) "
        "and trim the canonical length by the same 0.5 s, eliminating inter-sentence "
        "physical overlap in the continuous recording cache. Baseline correction "
        "still uses the first 0.5 s of the extracted window.",
    )
    parser.add_argument(
        "--noise-root",
        type=Path,
        default=NOISE_H5_ROOT,
        help="Recording-level noise h5 root. Defaults to the band-passed cache; point it at a "
        "white-noise cache for the D1 smoothness control.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path(
            os.environ.get(
                "GW_NOISE_OUT_ROOT",
                str(REPO / "data/cache/gwilliams_sentence_noise_recording_v2"),
            )
        ),
    )
    parser.add_argument(
        "--out-manifest",
        type=Path,
        default=None,
        help="Output manifest (base plus this run's cache path). Default: "
        "data/sentence_gwilliams/manifest_recording_noise.json, or "
        "manifest_smoke.json when --smoke-rows is set.",
    )
    parser.add_argument(
        "--base-manifest",
        type=Path,
        default=None,
        help="Manifest to read rows (and existing caches) from. Default: "
        "--out-manifest if it exists (accumulating), else "
        "data/sentence_gwilliams/manifest.json (fresh from the exporter).",
    )
    parser.add_argument(
        "--smoke-rows",
        type=int,
        default=0,
        metavar="N",
        help="Process only the first N rows per split (quick end-to-end check). "
        "Writes {split}_smoke.jsonl rows, {split}_*_smoke caches, and "
        "manifest_smoke.json (paths adjusted to match).",
    )
    parser.add_argument("--stats-only", action="store_true")
    args = parser.parse_args()
    if args.out_manifest is None:
        name = "manifest_smoke.json" if args.smoke_rows > 0 else "manifest_recording_noise.json"
        args.out_manifest = REPO / "data/sentence_gwilliams" / name

    base_manifest_path = _resolve_base_manifest(args)
    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    root = REAL_H5_ROOT if args.source == "real" else args.noise_root

    new_manifest = json.loads(json.dumps(base_manifest))
    for split, meta in base_manifest["splits"].items():
        rows = [
            json.loads(line)
            for line in (base_manifest_path.parent / meta["rows"])
            .read_text(encoding="utf-8")
            .splitlines()
            if line
        ]
        if args.smoke_rows > 0:
            rows = rows[: args.smoke_rows]
            rows = [dict(r, index=i) for i, r in enumerate(rows)]
        lengths = np.asarray([int(r["length"]) for r in rows])
        if args.onset_anchored:
            # lengths/rows must be rewritten: every window is 50 frames shorter.
            # orig_length keeps the base value so the geometry is reversible per row.
            rows = [
                dict(r, length=int(r["length"]) - ONSET_TRIM_FRAMES, orig_length=int(r["length"]))
                for r in rows
            ]
            lengths = np.asarray([int(r["length"]) for r in rows])
        n = len(rows)
        max_t = int(lengths.max())
        grouped = _rows_by_subject_stem(rows)
        parser_cache: dict[str, dict[str, list[dict]]] = {}
        handles: dict[str, h5py.File] = {}
        out_dir = args.out_root / (
            (f"{split}_real_replay" if args.source == "real" else f"{split}_recording_noise")
            + ("_onset_anchored" if args.onset_anchored else "")
            + ("_smoke" if args.smoke_rows > 0 else "")
        )
        suffix = "_onset_anchored" if args.onset_anchored else ""
        rows_name = f"{split}{suffix}.jsonl"
        if args.smoke_rows > 0:
            rows_name = f"{split}{suffix}_smoke.jsonl"
        rows_path = base_manifest_path.parent / rows_name
        if args.onset_anchored or args.smoke_rows > 0:
            with rows_path.open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")
            new_manifest["splits"][split]["rows"] = rows_name
            print(f"{split}: rewrote rows with trimmed lengths -> {rows_path}", flush=True)
        rows_meta = []
        cursor = 0
        for subject, stems in grouped.items():
            sentence_by_stem = _sentence_by_stem(subject, parser_cache)
            for stem, stem_rows in stems.items():
                sentences = sentence_by_stem[stem]
                if len(sentences) < len(stem_rows):
                    raise SystemExit(
                        f"{split} {stem}: {len(sentences)} parsed vs {len(stem_rows)} rows"
                    )
                handle = _load_h5(handles, root, stem)
                sensor_types = np.asarray(handle["sensor_types"][:])
                sfreq = float(handle.attrs["sample_freq"])
                for row, sentence in zip(stem_rows, sentences[: len(stem_rows)]):
                    if list(sentence["all_words"]) != list(row["words"]):
                        raise SystemExit(f"{split} row {row['index']}: word alignment failed")
                    window_start, length = _window_bounds(sentence, row, args.onset_anchored)
                    chunk = _read_window(handle, window_start, length)
                    processed = process_window(chunk, sensor_types, sfreq)
                    if processed.shape[1] < length:
                        processed = np.pad(
                            processed, ((0, 0), (0, length - processed.shape[1]))
                        )
                    rows_meta.append((processed.astype(np.float32), length))
                    cursor += 1
                    if cursor == 1:
                        print(
                            f"{split} row0: window {window_start:.2f}s len {length} "
                            f"std {processed.std():.3f} max|.| {np.abs(processed).max():.2f}",
                            flush=True,
                        )
                    elif cursor % 4000 == 0:
                        print(f"{split}: {cursor}/{n}", flush=True)
        for handle in handles.values():
            handle.close()

        if args.stats_only:
            stds = [float(p.std()) for p, _ in rows_meta[:200]]
            print(f"{split}: {n} rows, first-200 std mean {np.mean(stds):.3f}")
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        meg_path = out_dir / "meg.npy"
        try:
            out_meg = np.lib.format.open_memmap(
                meg_path, mode="w+", dtype=np.float32, shape=(n, 208, max_t)
            )
        except OSError:
            # network filesystems can refuse mmap (Errno 19); rows are fully
            # materialized in memory anyway, so write through plain IO instead
            out_meg = np.zeros((n, 208, max_t), dtype=np.float32)
        for i, (processed, length) in enumerate(rows_meta):
            out_meg[i, :, :length] = processed
            out_meg[i, :, length:] = 0.0
        if isinstance(out_meg, np.memmap):
            out_meg.flush()
        else:
            np.save(meg_path, out_meg)
        np.save(out_dir / "lengths.npy", lengths)
        meta_out = {
            "source": (
                "real h5 recordings replayed through the real-cache pipeline "
                "(start-anchored crop + baseline + robust scaling + clip)"
                if args.source == "real"
                else (
                    "recording-level synthetic noise h5, per-window pipeline identical "
                    "to the real cache (onset-anchored slice, no -0.5 s prefix, length "
                    "trimmed by 0.5 s; baseline + robust scaling + clip unchanged)"
                )
                if args.onset_anchored
                else (
                    "recording-level synthetic noise h5, per-window pipeline identical "
                    "to the real cache (start-anchored crop + baseline + robust scaling + clip)"
                )
            ),
            "noise_cache": str(root),
        }
        (out_dir / "meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
        (out_dir / "complete.flag").write_text("done\n", encoding="utf-8")
        print(f"{split}: wrote {n} rows to {out_dir}", flush=True)
        cache_key = "real" if args.source == "real" else "gaussian_noise_recording"
        caches = new_manifest["splits"][split].setdefault("caches", {})
        caches[cache_key] = str(out_dir)
        if args.smoke_rows > 0:
            new_manifest["splits"][split]["n"] = len(rows)

    if not args.stats_only:
        args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.out_manifest.write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")
        print(f"wrote {args.out_manifest}", flush=True)


if __name__ == "__main__":
    main()
