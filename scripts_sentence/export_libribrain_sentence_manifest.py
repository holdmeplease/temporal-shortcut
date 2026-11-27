"""Export a LibriBrain sentence-level cache in our repo manifest format.

Geometry = the canonical_stimulus replay protocol (mirroring
Gwilliams manifest_real_replay):

  1. canonical length table from the REFERENCE subject (sub-1): for every
     (session, sentenceidx), length = samples(last_word_end) - samples(first_onset - 0.5 s)
     (start-anchored, tail cropped at the recording end — fixed_length_from_start).
  2. every subject's window for the same sentence starts at its OWN
     first_onset - 0.5 s and takes the sub-1 canonical length (tail zero-padded
     if the recording ends early).
  3. per-window brain2text processing identical to the Gwilliams chain
     (0.5 s baseline correction, sensor-type robust scaling, clip +-5).

Labels: phoneme events (kind == "phoneme") with onset inside the window
[t_start, t_end) -> 39 ARPABET (position suffix _[BIES] stripped, OOV/silence
dropped).  Words + word_slices recorded like Gwilliams rows.

Splits: cross-subject, train sub-1..20 / val sub-21..24 / test sub-25..32.

NOTE: the events tree and the MEG h5 cache may live in different roots; set
``LB_EVENTS_ROOT`` and ``LB_H5_CACHE`` to your local copies before running.

Usage:
  python scripts_sentence/export_libribrain_sentence_manifest.py \
    [--subjects N [N ...]] [--limit-sentences N] [--out-root ...] [--smoke]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import OrderedDict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

EVENTS_ROOT = Path(
    os.environ.get("LB_EVENTS_ROOT", "data/datasets/LibriBrain2/Sherlock1/derivatives/events")
)
MEG_H5_ROOT = Path(
    os.environ.get("LB_H5_CACHE", "data/cache/libribrain100-cross_100hz_h5")
)
OUT_ROOT = Path(
    os.environ.get(
        "LB_SENTENCE_OUT_ROOT",
        str(REPO / "data/cache/libribrain_sentence_real_replay"),
    )
)
OUT_MANIFEST = REPO / "data/sentence_libribrain/manifest_real_replay.json"

REFERENCE_SUBJECT = "sub-1"
SESSIONS = ("ses-11", "ses-12")
SPLITS = ("train", "val", "test")
SUBJECT_SPLITS = {"train": [f"sub-{i}" for i in range(1, 21)],
                  "val": [f"sub-{i}" for i in range(21, 25)],
                  "test": [f"sub-{i}" for i in range(25, 33)]}
SFREQ = 100.0
WINDOW_ONSET_OFFSET = -0.5          # seconds before first word onset
BASELINE_DURATION = 0.5
CLIP_RANGE = (-5.0, 5.0)
SENTENCE_MAX_DURATION_SEC = 12.0    # protocol cap

POS_RE = re.compile(r"_[BIES]$", re.IGNORECASE)
ARPABET_39 = [
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY",
    "F", "G", "HH", "IH", "IY", "JH", "K", "L", "M", "N", "NG", "OW", "OY",
    "P", "R", "S", "SH", "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
]
PHONEME_SET = set(ARPABET_39)


def h5_stem(subject: str, session: str) -> str:
    return f"{subject}_{session}_task-Sherlock1_run-1_preproc-92f2eab8.h5"


def events_path(subject: str, session: str) -> Path:
    return EVENTS_ROOT / f"{subject}_{session}_task-Sherlock1_run-1_events.tsv"


def normalize_phoneme(raw: str) -> str | None:
    token = POS_RE.sub("", str(raw).strip()).upper()
    if token in PHONEME_SET:
        return token
    return None  # silence / OOV dropped


def parse_sentence_table(df: pd.DataFrame) -> list[dict]:
    """Group word rows by sentenceidx -> one dict per sentence (time-ordered)."""
    words = df[(df["kind"] == "word") & df["sentenceidx"].notna()].copy()
    words["sentenceidx"] = words["sentenceidx"].astype(float).astype(int)
    words = words.sort_values("timemeg")
    sentences: list[dict] = []
    for sidx, grp in words.groupby("sentenceidx", sort=True):
        grp = grp.sort_values("timemeg")
        onsets = grp["timemeg"].to_numpy(float)
        durations = grp["duration"].fillna(0.0).to_numpy(float)
        texts = [str(w).strip().lower() for w in grp["segment"]]
        t_first = float(onsets[0])
        t_last_end = float(onsets[-1] + durations[-1])
        if t_last_end - t_first > SENTENCE_MAX_DURATION_SEC:
            continue
        sentences.append({
            "sentenceidx": int(sidx),
            "first_onset": t_first,
            "last_end": t_last_end,
            "words": texts,
            "word_onsets": onsets.tolist(),
            "word_ends": (onsets + durations).tolist(),
        })
    sentences.sort(key=lambda s: s["first_onset"])
    return sentences


def parse_phoneme_rows(df: pd.DataFrame) -> list[tuple[float, str]]:
    ph = df[(df["kind"] == "phoneme") & df["segment"].notna()]
    rows = []
    for seg, onset in zip(ph["segment"].astype(str), ph["timemeg"].astype(float)):
        token = normalize_phoneme(seg)
        if token is not None:
            rows.append((float(onset), token))
    rows.sort(key=lambda r: r[0])
    return rows


def build_canonical_table() -> dict[tuple[str, int], int]:
    """(session, sentenceidx) -> canonical length in frames, from sub-1."""
    table: dict[tuple[str, int], int] = {}
    for session in SESSIONS:
        events = events_path(REFERENCE_SUBJECT, session)
        h5_file = MEG_H5_ROOT / h5_stem(REFERENCE_SUBJECT, session)
        if not events.exists() or not h5_file.exists():
            raise SystemExit(
                f"reference subject {REFERENCE_SUBJECT} {session} needs events + cache "
                f"(got {events} / {h5_file}); build its h5 first"
            )
        df = pd.read_csv(events, sep="\t")
        n_samples = None
        with h5py.File(h5_file, "r") as h:
            n_samples = int(h.attrs.get("n_samples", h["data"].shape[1]))
        for s in parse_sentence_table(df):
            start = max(0, int(round((s["first_onset"] + WINDOW_ONSET_OFFSET) * SFREQ)))
            end = min(n_samples, int(round(s["last_end"] * SFREQ)))
            length = max(1, end - start)
            table[(session, s["sentenceidx"])] = length
    return table


def process_window(chunk: np.ndarray, sensor_types: np.ndarray, sfreq: float) -> np.ndarray:
    """brain2text _process_single_chunk replica (same as the Gwilliams chain).

    Uses sklearn RobustScaler like the original: its near-constant guard maps
    dead channels (raw std ~1e-15) to ~0 output, while a naive percentile
    replica would amplify them to the clip range."""
    from sklearn.preprocessing import RobustScaler

    chunk = chunk.astype(np.float64, copy=True)
    baseline_samples = min(int(BASELINE_DURATION * sfreq), chunk.shape[1])
    if baseline_samples > 0:
        chunk -= np.mean(chunk[:, :baseline_samples], axis=1, keepdims=True)
    for group in (1, 0):
        mask = sensor_types == group
        if not mask.any():
            continue
        scaler = RobustScaler()
        chunk[mask, :] = scaler.fit_transform(chunk[mask, :].T).T
    return np.clip(chunk, CLIP_RANGE[0], CLIP_RANGE[1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", nargs="*", default=None,
                        help="Override subject list (smoke). Default: sub-1..32.")
    parser.add_argument("--limit-sentences", type=int, default=0,
                        help="Only keep the first N sentences per subject/session (smoke).")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--out-manifest", type=Path, default=OUT_MANIFEST)
    parser.add_argument("--smoke", action="store_true",
                        help="No writes: build tables, process 3 windows, print stats.")
    args = parser.parse_args()

    subjects = args.subjects or [f"sub-{i}" for i in range(1, 33)]
    print(f"reference={REFERENCE_SUBJECT}  subjects={len(subjects)}  "
          f"limit_sentences={args.limit_sentences or 'off'}", flush=True)

    canonical = build_canonical_table()
    print(f"canonical table: {len(canonical)} sentences from {REFERENCE_SUBJECT}", flush=True)

    # rows organised per split (subject-based)
    rows_by_split: dict[str, list[dict]] = {s: [] for s in SPLITS}
    meg_by_split: dict[str, list[tuple[np.ndarray, int]]] = {s: [] for s in SPLITS}
    max_len_seen = 0

    for subject in subjects:
        split = next((sp for sp, subs in SUBJECT_SPLITS.items() if subject in subs), "train")
        for session in SESSIONS:
            events = events_path(subject, session)
            h5_file = MEG_H5_ROOT / h5_stem(subject, session)
            if not events.exists() or not h5_file.exists():
                # skip sessions without raw events or cache
                print(f"{subject} {session}: events/cache missing, skipping", flush=True)
                continue
            df = pd.read_csv(events, sep="\t")
            sentences = parse_sentence_table(df)
            if args.limit_sentences:
                sentences = sentences[: args.limit_sentences]
            phonemes = parse_phoneme_rows(df)
            onsets = np.array([t for t, _ in phonemes])
            tokens = [p for _, p in phonemes]

            with h5py.File(h5_file, "r") as h:
                n_samples = int(h.attrs.get("n_samples", h["data"].shape[1]))
                sensor_types = np.asarray(h["sensor_types"][:])
                sfreq = float(h.attrs["sample_freq"])
                n_channels = int(h["data"].shape[0])

                for s in sentences:
                    key = (session, s["sentenceidx"])
                    if key not in canonical:
                        continue  # reference subject filtered this sentence out
                    length = canonical[key]
                    # clamp start (fixed_length_from_start): the window is
                    # always at least 1 frame inside the recording (short recordings
                    # get tail-cropped then zero-padded to the canonical length)
                    start = max(0, int(round((s["first_onset"] + WINDOW_ONSET_OFFSET) * sfreq)))
                    start = min(start, max(0, n_samples - 1))
                    end = min(start + length, n_samples)
                    chunk = np.asarray(h["data"][:, start:end])
                    processed = process_window(chunk, sensor_types, sfreq)
                    if processed.shape[1] < length:
                        processed = np.pad(processed, ((0, 0), (0, length - processed.shape[1])))

                    # labels: phonemes with onset in [t_start, t_end)
                    t_start = start / sfreq
                    t_end = (start + length) / sfreq
                    lo, hi = np.searchsorted(onsets, [t_start, t_end], side="left")
                    ph_seq = tokens[lo:hi]
                    if not ph_seq:
                        continue  # keep only sentences with at least one label
                    # word slices over the phoneme sequence (word boundary by onset)
                    word_slices: list[list[int]] = []
                    cursor = 0
                    for w_onset, w_end in zip(s["word_onsets"], s["word_ends"]):
                        w_lo = int(np.searchsorted(onsets, max(w_onset, t_start), side="left"))
                        w_hi = int(np.searchsorted(onsets, min(w_end, t_end), side="left"))
                        w_lo, w_hi = max(w_lo, cursor), max(w_hi, cursor)
                        word_slices.append([w_lo, max(w_hi, w_lo)])
                        cursor = max(cursor, w_hi)
                    words_kept = [w for w, sl in zip(s["words"], word_slices) if sl[1] > sl[0]]
                    word_slices = [sl for sl in word_slices if sl[1] > sl[0]]

                    meg_by_split[split].append((processed.astype(np.float32), length))
                    rows_by_split[split].append({
                        "h5": str(MEG_H5_ROOT / h5_stem(subject, session)),
                        "index": len(rows_by_split[split]),
                        "length": length,
                        "phonemes": ph_seq,
                        "words": words_kept,
                        "word_slices": word_slices,
                        "subject": subject,
                        "session": session,
                        "task": "Sherlock1",
                    })
                    max_len_seen = max(max_len_seen, length)
        print(f"{subject}: done ({sum(len(v) for v in rows_by_split.values())} rows total)", flush=True)

    phoneme_to_id = {"<pad>": 0, "<unk>": 1}
    for p in ARPABET_39:
        phoneme_to_id[p] = len(phoneme_to_id)
    id_to_phoneme = [None] * len(phoneme_to_id)
    for p, i in phoneme_to_id.items():
        id_to_phoneme[i] = p

    for split in SPLITS:
        n = len(rows_by_split[split])
        if n == 0:
            print(f"{split}: 0 rows, skipping cache write", flush=True)
            continue
        print(f"{split}: {n} rows", flush=True)
        if args.smoke:
            sample, length = meg_by_split[split][0]
            print(f"  row0: len {length}  std {sample.std():.3f}  max|.| {np.abs(sample).max():.2f}  "
                  f"phonemes {rows_by_split[split][0]['phonemes'][:8]}", flush=True)
            continue
        out_dir = args.out_root / f"{split}_real_replay"
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            out_meg = np.lib.format.open_memmap(
                out_dir / "meg.npy", mode="w+", dtype=np.float32,
                shape=(n, n_channels, max_len_seen),
            )
        except OSError:
            # network filesystems can refuse mmap (Errno 19); rows are fully
            # materialized in memory anyway, write through plain IO instead
            out_meg = np.zeros((n, n_channels, max_len_seen), dtype=np.float32)
        lengths = np.zeros(n, dtype=np.int64)
        for i, (proc, length) in enumerate(meg_by_split[split]):
            out_meg[i, :, :length] = proc
            out_meg[i, :, length:] = 0.0
            lengths[i] = length
        if isinstance(out_meg, np.memmap):
            out_meg.flush()
        else:
            np.save(out_dir / "meg.npy", out_meg)
        np.save(out_dir / "lengths.npy", lengths)
        rows_name = f"{split}.jsonl"
        with (out_dir / rows_name).open("w", encoding="utf-8") as fh:
            for row in rows_by_split[split]:
                fh.write(json.dumps(row) + "\n")
        meta = {
            "source": "LibriBrain2 Sherlock1 events + libribrain100-cross_100hz_h5, "
                      "canonical_stimulus (sub-1 reference) fixed_length_from_start, "
                      "brain2text per-window processing",
            "reference_subject": REFERENCE_SUBJECT,
            "channels": n_channels,
            "max_len": int(max_len_seen),
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        (out_dir / "complete.flag").write_text("done\n")

    if not args.smoke:
        manifest = {
            "blank_id": 0,
            "phoneme_to_id": phoneme_to_id,
            "id_to_phoneme": id_to_phoneme,
            "sample_rate_hz": int(SFREQ),
            "channels": n_channels,
            "splits": {
                split: {
                    # absolute path: out_root and the manifest can live in
                    # different trees; the dataset resolves rows relative to
                    # the manifest only when the entry is relative
                    "rows": str((args.out_root / f"{split}_real_replay" / f"{split}.jsonl")),
                    "n": len(rows_by_split[split]),
                    # empty splits (subject subset without val subjects) carry
                    # no cache entry; the dataset skips splits it doesn't load
                    **(
                        {"caches": {"real": str(args.out_root / f"{split}_real_replay")}}
                        if rows_by_split[split]
                        else {}
                    ),
                }
                for split in SPLITS
            },
        }
        args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.out_manifest.write_text(json.dumps(manifest, indent=2))
        print(f"wrote {args.out_manifest}", flush=True)
    else:
        print("smoke done (no writes)", flush=True)


if __name__ == "__main__":
    main()
