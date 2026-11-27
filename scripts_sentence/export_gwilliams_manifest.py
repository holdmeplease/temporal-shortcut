"""Export Gwilliams sentence labels.

Rebuilds the ``data/sentence_gwilliams`` row order and manifest.
The windowing semantics live in ``src_sentence/gwilliams_windows.py``
(self-contained; spans table in ``configs/dataset/gwilliams_sentence_spans.tsv``):

  - row order: for each subject (sorted), for each recording (session, task),
    sentences in span-table order;
  - sentence windows: first_onset - 0.5 s .. last_end (capped at 12 s, dropped
    when empty or phoneme-less), start-anchored;
  - ``length`` = canonical stimulus length: the sub-01 (ses-0) window length
    for that sentence — every subject hears the same stimulus, so the same
    sentence has the same length across subjects (tail zero-padded when a
    recording ends early — the dataset handles padding downstream);
  - phonemes: kind=phoneme events with onset in [first_onset, last_end);
  - words + word_slices: aligned word rows.

Cross-validation against an existing rows export (recommended):
``--verify-rows PATH`` loads a previous rows jsonl and asserts per-row equality
of (subject, session, task, words, phonemes, word_slices, length, order)
before writing anything.

Vocabulary: the 39+2 phoneme table is embedded (``<pad>``/``<unk>``
first, then the 39 ARPAbet phonemes) — frozen to the verified corpus
vocabulary;

Usage:
    python scripts_sentence/export_gwilliams_manifest.py \
        [--out-dir data/sentence_gwilliams] \
        [--verify-rows /path/to/reference/train.jsonl] [--smoke]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src_sentence.gwilliams_windows import build_sentence_windows  # noqa: E402

OUT_DIR = Path(
    os.environ.get(
        "GW_SENTENCE_OUT_ROOT",
        str(REPO / "data/sentence_gwilliams"),
    )
)

ALL_SUBJECTS = [
    "sub-01", "sub-02", "sub-04", "sub-05", "sub-06", "sub-07", "sub-08", "sub-09",
    "sub-10", "sub-11", "sub-13", "sub-14", "sub-15", "sub-17", "sub-18", "sub-19",
    "sub-22", "sub-23", "sub-24", "sub-25", "sub-26", "sub-27",
]
TRAIN_SUBJECTS = [
    "sub-01", "sub-02", "sub-04", "sub-05", "sub-06", "sub-07", "sub-09", "sub-10",
    "sub-11", "sub-13", "sub-14", "sub-15", "sub-17", "sub-18", "sub-22", "sub-25",
    "sub-26", "sub-27",
]
VAL_SUBJECTS = ["sub-08", "sub-23"]
TEST_SUBJECTS = ["sub-19", "sub-24"]
SPLITS = {"train": TRAIN_SUBJECTS, "val": VAL_SUBJECTS, "test": TEST_SUBJECTS}

# Frozen vocabulary (39 ARPAbet + <pad>/<unk>), insertion-ordered.
PHONEME_TABLE = [
    "<pad>", "<unk>", "AH", "T", "N", "IH", "D", "S", "R", "L", "IY", "K", "DH",
    "M", "AE", "ER", "Z", "EH", "HH", "AY", "W", "F", "P", "EY", "B", "AO", "AA",
    "UW", "OW", "V", "NG", "G", "TH", "SH", "AW", "Y", "UH", "CH", "JH", "OY", "ZH",
]

# Canonical-length reference (the sub-01/ses-0 session defines the stimulus
# length table; every subject hears the same stimuli).
CANONICAL_SUBJECT = "sub-01"
CANONICAL_SESSION = "ses-0"


def _canonical_lengths(subject_windows: dict[str, list[dict]]) -> dict[tuple[str, str, str, int], int]:
    """length per (task, sentence_id) from the canonical subject's own windows."""
    canon: dict[tuple[str, str, str, int], int] = {}
    for rec in subject_windows[CANONICAL_SUBJECT]:
        if rec["session"] != CANONICAL_SESSION:
            continue
        for s in rec["sentences"]:
            length = int(round(s["window_end"] * rec["sfreq"]) - round(s["window_start"] * rec["sfreq"]))
            canon[(rec["task"], s["sentence_id"])] = length
    return canon


def _word_slices(sentence: dict) -> list[list[int]]:
    """Word -> phoneme-index slices from phoneme onsets vs word boundaries."""
    slices: list[list[int]] = []
    cursor = 0
    n_ph = len(sentence["phoneme_events"])
    for i, w in enumerate(sentence["word_events"]):
        start = cursor
        if i + 1 < len(sentence["word_events"]):
            boundary = float(sentence["word_events"][i + 1][1])
            while cursor < n_ph and float(sentence["phoneme_events"][cursor][1]) < boundary:
                cursor += 1
        else:
            cursor = n_ph
        slices.append([start, cursor])
    if cursor != n_ph or not slices or slices[0][0] != 0:
        raise SystemExit(f"phoneme spans do not cover sentence {sentence['sentence_id']}")
    return slices


def export_rows(
    subjects: list[str],
    windows: dict[str, list[dict]],
    canon: dict[tuple[str, str, str, int], int],
) -> list[dict]:
    rows: list[dict] = []
    index = 0
    for subject in subjects:
        for rec in windows[subject]:
            for s in rec["sentences"]:
                key = (rec["task"], s["sentence_id"])
                if key not in canon:
                    continue  # sentence dropped for the canonical subject
                row = {
                    "index": index,
                    "subject": subject,
                    "session": rec["session"],
                    "task": rec["task"],
                    "h5": str(_h5_path(rec)),
                    "length": canon[key],
                    "words": [w for w in s["all_words"]],
                    "phonemes": [p for p in s["all_phonemes"]],
                    "word_slices": _word_slices(s),
                }
                rows.append(row)
                index += 1
    return rows


def _h5_path(rec: dict) -> Path:
    return Path(os.environ.get("GW_H5_CACHE", "data/cache/gwilliams_100hz")) / rec["stem"]


def _verify(rows: list[dict], reference_path: Path) -> None:
    reference = [
        json.loads(line)
        for line in reference_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(reference) != len(rows):
        raise SystemExit(f"row count mismatch: ours {len(rows)} vs reference {len(reference)}")
    fields = ("subject", "session", "task", "words", "phonemes", "word_slices", "length")
    bad = 0
    for i, (ours, ref) in enumerate(zip(rows, reference)):
        for field in fields:
            if ours[field] != ref[field]:
                bad += 1
                if bad <= 5:
                    print(f"row {i} field {field}: ours {ours[field]!r} != reference {ref[field]!r}")
    if bad:
        raise SystemExit(f"verification failed: {bad} field mismatches")
    print(f"verify ok: {len(rows)} rows match reference ({reference_path})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--verify-rows", type=Path, default=None,
        help="Path to a reference rows jsonl (e.g. train.jsonl) for per-row equality check.",
    )
    parser.add_argument("--smoke", action="store_true", help="Only parse sub-01 and print stats.")
    parser.add_argument(
        "--subjects", nargs="*", default=None,
        help="Subset of subjects to export (e.g. sub-01 sub-08). Default: all 22. "
        "Subjects whose h5 cache is missing are skipped with a warning instead of "
        "aborting, so a partially built cache yields a smaller-but-valid manifest.",
    )
    args = parser.parse_args()

    subjects = [CANONICAL_SUBJECT] if args.smoke else (args.subjects or ALL_SUBJECTS)

    print(f"parsing windows for {len(subjects)} subjects ...", flush=True)
    windows: dict[str, list[dict]] = {}
    for subject in subjects:
        try:
            windows[subject] = build_sentence_windows(subject)
        except ValueError as exc:
            print(f"skipping {subject}: {exc}", flush=True)
    canon = _canonical_lengths(windows)
    print(f"canonical lengths: {len(canon)} sentences from {CANONICAL_SUBJECT}/{CANONICAL_SESSION}", flush=True)
    if args.smoke:
        rows = export_rows([CANONICAL_SUBJECT], windows, canon)
        print(f"smoke: sub-01 rows {len(rows)}, first length {rows[0]['length']}", flush=True)
        return

    split_rows: dict[str, list[dict]] = {}
    split_meta: dict[str, dict] = {}
    for split, split_subjects in SPLITS.items():
        present = [s for s in split_subjects if s in windows]
        rows = export_rows(present, windows, canon)
        split_rows[split] = rows
        split_meta[split] = {
            "n": len(rows),
            "subjects": present,
        }
        print(f"exported split={split} n={len(rows)}", flush=True)

    if args.verify_rows:
        _verify(split_rows["train"], args.verify_rows)

    phoneme_to_id = {p: i for i, p in enumerate(PHONEME_TABLE)}
    id_to_phoneme = list(PHONEME_TABLE)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in split_rows.items():
        path = args.out_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")
        split_meta[split]["rows"] = path.name

    manifest = {
        "blank_id": 0,
        "phoneme_to_id": phoneme_to_id,
        "id_to_phoneme": id_to_phoneme,
        "sample_rate_hz": 100,
        "channels": 208,
        "splits": split_meta,
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {manifest_path}", flush=True)
    print(
        "NOTE: this manifest lists rows + vocabulary only. The sentence caches "
        "(meg.npy per split) are built by gen_sentence_noise_from_recording.py "
        "(--source real) from an existing base manifest, per the cache layout ",
        flush=True,
    )


if __name__ == "__main__":
    main()
