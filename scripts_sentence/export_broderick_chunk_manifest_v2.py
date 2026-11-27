"""Export cross-sentence fixed-length chunk manifest for Broderick decoding.

Like export_libribrain_chunk_manifest_v2.py (10 s / 1000-frame fixed chunks,
labels clipped per chunk, wordidx-exact phoneme joins, Gwilliams 41-class
phoneme table, no-speech chunks stay in train) but with an AUDIO-LEVEL split:
each of the 20 audios goes wholly to one split (train = audio 01-16, val = 17,
test = 18-20). The audiobook is read sequentially so sentences never repeat
across audios: test sentences are unseen in training (cross-sentence
semantics) and every chunk is pure (text-hash splitting would drop ~58% of
chunks here because pause-split "sentences" are only ~6 words and 10 s chunks
span 8-15 of them). All 19 subjects hear the same 20 audios, so every subject
contributes to every split (subject-shared, sentence-disjoint).

Usage (after build_broderick_100hz_cache.py):
    python scripts_sentence/export_broderick_chunk_manifest_v2.py \
        [--chunk-sec 10] [--out-dir data/chunk_broderick_10s_cs] [--stats-only]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src_sentence.broderick_windows import H5_CACHE, build_sentence_windows

SENTENCE_MANIFEST = ROOT / "data/sentence_gwilliams/manifest.json"
OUT_DIR = ROOT / "data/chunk_broderick_10s_cs"
SFREQ = 100.0
SPLITS = ("train", "val", "test")


def audio_split(task: str, val_tasks: frozenset[str], test_tasks: frozenset[str]) -> str:
    """Audio-level cross-sentence split: each audio goes wholly to one split.

    The audiobook is read sequentially, so sentences never repeat across
    audios: a test audio's sentences are by construction unseen in training
    (cross-sentence semantics preserved) while every chunk is pure (no
    mixed-split drops). Deterministic contiguous assignment (train = first 16,
    val = 17, test = 18-20) keeps test at the narrative end.
    """
    if task in val_tasks:
        return "val"
    if task in test_tasks:
        return "test"
    return "train"


VAL_TASKS = frozenset({"17"})
TEST_TASKS = frozenset({"18", "19", "20"})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-sec", type=float, default=10.0)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--stems", nargs="*", default=None,
                        help="Subset of recording stems (e.g. sub-001_ses-0_task-01). "
                        "Default: all discovered in the Broderick cache.")
    parser.add_argument("--stats-only", action="store_true", help="Print statistics, write nothing.")
    args = parser.parse_args()

    chunk_frames = int(round(args.chunk_sec * SFREQ))
    sentence_manifest = json.loads(SENTENCE_MANIFEST.read_text(encoding="utf-8"))
    phoneme_to_id = dict(sentence_manifest["phoneme_to_id"])
    unk_id = phoneme_to_id["<unk>"]

    all_rows: dict[str, list[dict]] = {split: [] for split in SPLITS}
    mixed = 0
    total_chunks = 0
    for window_rec in build_sentence_windows(args.stems):
        stem = window_rec["stem"]
        n_frames = int(window_rec["n_frames"])
        # Audio-level split: whole recording (task = audio id) goes to one split.
        split_of_recording = audio_split(window_rec["task"], VAL_TASKS, TEST_TASKS)
        spans = []
        for sent in window_rec["sentences"]:
            spans.append((float(sent["window_start"]), float(sent["window_end"]), split_of_recording, sent))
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
                split_of_chunk = split_of_recording  # whole-recording split: always pure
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
    import h5py

    with h5py.File(all_rows["train"][0]["h5"], "r") as handle:
        n_channels = int(handle["data"].shape[0])
    manifest = {
        "splits": split_meta,
        "split_mode": "audio_level_cross_sentence",
        "audio_val_tasks": sorted(VAL_TASKS),
        "audio_test_tasks": sorted(TEST_TASKS),
        "phoneme_to_id": phoneme_to_id,
        "id_to_phoneme": sentence_manifest["id_to_phoneme"],
        "blank_id": sentence_manifest["blank_id"],
        "chunk_frames": chunk_frames,
        "chunk_sec": args.chunk_sec,
        "n_channels": n_channels,
        "dataset": "broderick_19sub_100hz",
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
    print(f"mixed-split chunks dropped: {mixed} / kept {total} total", flush=True)


if __name__ == "__main__":
    main()
