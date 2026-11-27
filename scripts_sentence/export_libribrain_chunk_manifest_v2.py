"""Export cross-sentence fixed-length chunk manifest for LibriBrain decoding.

The duration-shortcut-free benchmark on LibriBrain: same protocol as the
Gwilliams v2 chunk export (export_gwilliams_chunk_manifest_v2.py), applied to
the sub-0 continuous 100 Hz recording-level cache (70 recordings, 306ch MEG):

  - 10 s / 1000-frame fixed chunks over each recording;
  - cross-sentence split by sentence-text hash (src_sentence/hash_split.py,
    seed 42, 80/10/10) -- same text always lands in the same split;
  - PURE chunks only: a chunk overlapping sentences from more than one hash
    split is dropped; chunks overlapping no sentence stay in train (teach
    "no speech -> all blank");
  - labels clipped to events overlapping the chunk (v1 semantics); each
    phoneme joins its word through (sentenceidx, wordidx) exact keys carried
    by libribrain_windows (no time-window inference);
  - phoneme table = the Gwilliams sentence manifest table (41 classes:
    <pad>/<unk> + 39 ARPAbet; OOV/SIL dropped upstream).

Row schema identical to the Gwilliams v2 chunk manifest:
    {"rec", "h5", "frame_start", "frame_end", "subject", "session", "task",
     "phonemes", "phoneme_ids", "words", "word_slices", "n_phonemes",
     "sentence_ids"}

Usage (requires local copies of both the events tree and the h5 cache):
    python scripts_sentence/export_libribrain_chunk_manifest_v2.py \
        [--chunk-sec 10] [--out-dir data/chunk_libribrain_10s_cs] [--stats-only]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src_sentence.hash_split import hash_sentence_to_split
from src_sentence.libribrain_windows import (
    H5_CACHE,
    build_sub0_chunk_windows as build_sentence_windows,
)

SENTENCE_MANIFEST = ROOT / "data/sentence_gwilliams/manifest.json"
OUT_DIR = ROOT / "data/chunk_libribrain_10s_cs"
SFREQ = 100.0
SPLITS = ("train", "val", "test")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-sec", type=float, default=10.0)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.8, 0.1, 0.1))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stems", nargs="*", default=None,
                        help="Subset of recording stems (e.g. sub-0_ses-1_task-Sherlock1_run-1). "
                        "Default: all discovered in the sub-0 cache.")
    parser.add_argument("--stats-only", action="store_true", help="Print statistics, write nothing.")
    args = parser.parse_args()

    chunk_frames = int(round(args.chunk_sec * SFREQ))
    sentence_manifest = json.loads(SENTENCE_MANIFEST.read_text(encoding="utf-8"))
    phoneme_to_id = dict(sentence_manifest["phoneme_to_id"])
    unk_id = phoneme_to_id["<unk>"]

    all_rows: dict[str, list[dict]] = {split: [] for split in SPLITS}
    mixed = 0
    total_chunks = 0
    n_channels = None
    for window_rec in build_sentence_windows(args.stems):
        stem = window_rec["stem"]
        n_frames = int(window_rec["n_frames"])
        spans = []
        for sent in window_rec["sentences"]:
            split = hash_sentence_to_split(sent["all_words"], args.ratios, args.seed)
            spans.append((float(sent["window_start"]), float(sent["window_end"]), split, sent))
        for frame_start in range(0, n_frames, chunk_frames):
            frame_end = min(frame_start + chunk_frames, n_frames)
            if frame_end - frame_start < chunk_frames:
                break  # drop the tail shorter than a full chunk
            start_s = frame_start / SFREQ
            end_s = frame_end / SFREQ
            overlapped = [span for span in spans if span[0] < end_s and span[1] > start_s]
            if not overlapped:
                split_of_chunk = "train"  # no-speech chunk: teaches blank, no leakage either way
                words: list[str] = []
                phonemes: list[str] = []
                sentence_ids: list[int] = []
                word_slices: list[list[int]] = []
            else:
                splits_hit = {span[2] for span in overlapped}
                if len(splits_hit) > 1:
                    mixed += 1
                    continue  # impure chunk: sentence content from two hash splits
                split_of_chunk = next(iter(splits_hit))
                # Clip labels to events overlapping the chunk (v1 semantics).
                # Phoneme -> word via wordidx exact keys (sentence-scoped unique).
                phonemes = []
                words = []
                word_slices = []
                for span in overlapped:
                    sent = span[3]
                    inc_words = {
                        item[3]: (item[0], item[1], item[2])
                        for item in sent["word_events"]
                        if item[1] < end_s and item[1] + item[2] > start_s
                    }
                    inc_phones = [
                        (p, on, du, widx)
                        for p, on, du, widx in sent["phoneme_events"]
                        if on < end_s and on + du > start_s
                    ]
                    for _word, w_on, w_dur, w_idx in sorted(
                        sent["word_events"], key=lambda item: item[1]
                    ):
                        if w_idx not in inc_words:
                            continue
                        first = len(phonemes)
                        for phone, _p_on, _p_dur, p_widx in inc_phones:
                            if p_widx == w_idx:
                                phonemes.append(phone)
                        words.append(_word)
                        word_slices.append([first, len(phonemes)])
                sentence_ids = [int(span[3]["sentence_id"]) for span in overlapped]
            total_chunks += 1
            all_rows[split_of_chunk].append(
                {
                    "rec": stem,
                    "h5": str(H5_CACHE / f"{stem}.h5"),
                    "frame_start": frame_start,
                    "frame_end": frame_end,
                    "subject": window_rec["subject"],
                    "session": window_rec["session"],
                    "task": window_rec["task"],
                    "phonemes": phonemes,
                    "phoneme_ids": [phoneme_to_id.get(p, unk_id) for p in phonemes],
                    "words": words,
                    "word_slices": word_slices,
                    "n_phonemes": len(phonemes),
                    "sentence_ids": sentence_ids,
                }
            )
        print(f"{stem}: done ({n_frames} frames)", flush=True)

    _report(all_rows, mixed, total_chunks)
    if args.stats_only:
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    split_meta: dict[str, dict] = {}
    for split in SPLITS:
        rows_path = args.out_dir / f"{split}.jsonl"
        with rows_path.open("w", encoding="utf-8") as handle:
            for row in all_rows[split]:
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")
        split_meta[split] = {
            "rows": rows_path.name,
            "n": len(all_rows[split]),
        }
        print(f"{split}: wrote {len(all_rows[split])} rows to {rows_path}", flush=True)
    # Read n_channels from one cache h5 so training infers 306 without flags.
    import h5py

    with h5py.File(all_rows["train"][0]["h5"], "r") as handle:
        n_channels = int(handle["data"].shape[0])
    manifest = {
        "splits": split_meta,
        "split_mode": "cross_sentence_text_hash",
        "hash_ratios": list(args.ratios),
        "hash_seed": args.seed,
        "phoneme_to_id": phoneme_to_id,
        "id_to_phoneme": sentence_manifest["id_to_phoneme"],
        "blank_id": sentence_manifest["blank_id"],
        "chunk_frames": chunk_frames,
        "chunk_sec": args.chunk_sec,
        "n_channels": n_channels,
        "dataset": "libribrain_sub0_100hz",
        "n_mixed_dropped": mixed,
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {manifest_path}", flush=True)


def _report(all_rows: dict[str, list[dict]], mixed: int, total: int) -> None:
    for split in SPLITS:
        rows = all_rows[split]
        counts = [row["n_phonemes"] for row in rows]
        empty = sum(1 for c in counts if c == 0)
        over = {k: sum(1 for c in counts if c > k) for k in (84, 140, 168)}
        print(
            f"{split}: {len(rows)} chunks, empty {empty} ({100.0 * empty / max(1, len(rows)):.1f}%), "
            f"n_phonemes max {max(counts) if counts else 0} "
            f"p50 {sorted(counts)[len(counts) // 2] if counts else 0}, "
            f">84 {over[84]}, >140 {over[140]}, >168 {over[168]}",
            flush=True,
        )
    print(f"mixed-split chunks dropped: {mixed} / {total} total", flush=True)


if __name__ == "__main__":
    main()
