"""Export cross-sentence fixed-length chunk manifest for Gwilliams decoding.

The duration-shortcut-free benchmark needs a cross-sentence split, but
the v1 chunk manifest (export_gwilliams_chunk_manifest.py) splits by subject,
and every Gwilliams subject hears the SAME sentences — so v1 test sentences
were all seen in v1 train. This v2 export re-groups by sentence text hash
(src_sentence/hash_split.py, MEG-XL recipe, same as the _cs sentence
manifests) and keeps only PURE chunks: a 10 s chunk whose time span overlaps
sentences from more than one hash split is dropped, so no split's chunks ever
contain another split's sentence content. Chunks that overlap no sentence at
all are kept (they teach "no speech -> all blank").

Each row carries the words of the overlapped sentences (word-level metrics)
plus per-model frame-budget diagnostics (n_phonemes distribution), because
the MEG-XL 84-frame budget question is still open.

Row schema (superset of v1):
    {"rec", "h5", "frame_start", "frame_end", "subject", "session", "task",
     "phonemes", "phoneme_ids", "words", "n_phonemes", "sentence_ids"}

Usage:
    python scripts_sentence/export_gwilliams_chunk_manifest_v2.py \
        [--chunk-sec 10] [--out-dir data/chunk_gwilliams_10s_cs] [--stats-only]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src_sentence.gwilliams_windows import build_sentence_windows
from src_sentence.hash_split import hash_sentence_to_split

SENTENCE_MANIFEST = Path(ROOT / "data/sentence_gwilliams/manifest.json")
OUT_DIR = Path(ROOT / "data/chunk_gwilliams_10s_cs")
SFREQ = 100.0
SPLITS = ("train", "val", "test")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-sec", type=float, default=10.0)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.8, 0.1, 0.1))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stats-only", action="store_true", help="Print statistics, write nothing.")
    args = parser.parse_args()

    chunk_frames = int(round(args.chunk_sec * SFREQ))
    sentence_manifest = json.loads(SENTENCE_MANIFEST.read_text(encoding="utf-8"))
    phoneme_to_id = dict(sentence_manifest["phoneme_to_id"])
    unk_id = phoneme_to_id["<unk>"]

    subjects = sorted({row["subject"] for row in _sentence_manifest_subjects(sentence_manifest)})
    print(f"sentence manifest subjects: {len(subjects)}", flush=True)

    all_rows: dict[str, list[dict]] = {split: [] for split in SPLITS}
    mixed = 0
    orphan = 0
    total_chunks = 0
    for subject in subjects:
        for window_rec in build_sentence_windows(subject, max_duration=None):
            stem = window_rec["stem"].removesuffix(".h5")
            with h5py.File(_h5_path(stem), "r") as handle:
                n_frames = int(handle["data"].shape[1])
            # Assign each sentence window a hash split once (same text -> same split).
            # Phoneme/word events carry their own onsets+durations so chunk labels
            # can be clipped to the chunk span (v1 semantics) instead of inheriting
            # the full sentence sequence.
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
                    # Clip labels to events that actually overlap the chunk (v1 semantics).
                    # Each phoneme joins the word whose [onset, onset+duration) contains
                    # its onset; word_slices are spans into this chunk's phoneme list.
                    phonemes: list[str] = []
                    words: list[str] = []
                    word_slices: list[list[int]] = []
                    for span in overlapped:
                        sent = span[3]
                        inc_words = [
                            (w, on, du)
                            for w, on, du in sent["word_events"]
                            if on < end_s and on + du > start_s
                        ]
                        inc_phones = [
                            (p, on, du)
                            for p, on, du in sent["phoneme_events"]
                            if on < end_s and on + du > start_s
                        ]
                        for word, w_on, w_dur in inc_words:
                            first = len(phonemes)
                            for phone, p_on, _dur in inc_phones:
                                if w_on <= p_on < w_on + w_dur:
                                    phonemes.append(phone)
                            words.append(word)
                            word_slices.append([first, len(phonemes)])
                    sentence_ids = [int(span[3]["sentence_id"]) for span in overlapped]
                total_chunks += 1
                all_rows[split_of_chunk].append(
                    {
                        "rec": stem,
                        "h5": _h5_path(stem),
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

    _report(all_rows, mixed, orphan, total_chunks)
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
        "n_mixed_dropped": mixed,
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {manifest_path}", flush=True)


def _sentence_manifest_subjects(manifest: dict) -> list[dict]:
    rows = []
    for split in SPLITS:
        info = manifest["splits"][split]
        path = SENTENCE_MANIFEST.parent / info["rows"]
        rows.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
    return rows


def _h5_path(stem: str) -> str:
    from src_sentence.gwilliams_windows import H5_CACHE

    return str(H5_CACHE / f"{stem}.h5")


def _report(all_rows: dict[str, list[dict]], mixed: int, orphan: int, total: int) -> None:
    for split in SPLITS:
        rows = all_rows[split]
        counts = [row["n_phonemes"] for row in rows]
        empty = sum(1 for c in counts if c == 0)
        over = {k: sum(1 for c in counts if c > k) for k in (84, 125, 166)}
        print(
            f"{split}: n={len(rows)} empty={empty} max_phones={max(counts) if counts else 0} "
            f"mean={sum(counts)/max(len(counts),1):.1f} >84={over[84]} >125={over[125]} >166={over[166]}",
            flush=True,
        )
    print(f"mixed chunks dropped: {mixed}  kept: {total}  (candidates = {mixed + total})", flush=True)


if __name__ == "__main__":
    main()
