"""Self-contained Gwilliams events -> sentence-window parser.

Windowing semantics:

  - events.tsv rows: ast.literal_eval(trial_type) dict, kind=word|phoneme,
    condition == "sentence", pronounced truthy;
  - word/phoneme normalization (lowercased words, ARPAbet-39 phonemes);
    10|  - spans from gwilliams_sentence_spans.tsv (shipped in this repo);
  - per span: first_onset = word[start].onset, last_end = word[end-1].onset
    + duration; segment = [max(0, first_onset - 0.5),
    min(recording_duration, last_end)]; skip if empty, > 12 s, or without
    phonemes inside [first_onset, last_end);
  - recording_duration from the preproc h5 attrs (n_samples / sample_freq).

Only metadata is read (events tsv + h5 attrs); MEG arrays are never touched.
"""

from __future__ import annotations

import ast
import csv
import os
import warnings
from pathlib import Path
from typing import Any

import h5py

EVENTS_ROOT = Path(os.environ.get("GW_EVENTS_ROOT", "data/datasets/MEG-MASC"))
H5_CACHE = Path(os.environ.get("GW_H5_CACHE", "data/cache/gwilliams_100hz"))
SPANS_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "dataset" / "gwilliams_sentence_spans.tsv"
)

WINDOW_ONSET_OFFSET = -0.5
SENTENCE_MAX_DURATION_SEC = 12.0


def _normalize_task(value: str | int) -> str:
    return str(value).strip().removeprefix("task-")


def _normalize_word(value: str) -> str:
    return str(value).strip().lower()


def _normalize_phoneme(value: str) -> str:
    phoneme = value.strip('"').strip().upper()
    if not phoneme or phoneme.lower() == "sp":
        return ""
    while phoneme and phoneme[-1].isdigit():
        phoneme = phoneme[:-1]
    return phoneme


def _normalize_gwilliams_phoneme(value: str) -> str:
    token = str(value).strip()
    if "_" in token:
        token = token.split("_", 1)[0]
    return _normalize_phoneme(token)


def _is_sentence_event(info: dict[str, Any]) -> bool:
    if str(info.get("condition", "")).strip() != "sentence":
        return False
    pronounced = info.get("pronounced", 1)
    try:
        return float(pronounced) == 1.0
    except (TypeError, ValueError):
        return str(pronounced).strip().lower() in {"true", "y", "yes"}


def _parse_trial_type(value: Any) -> dict[str, Any] | None:
    try:
        parsed = ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _load_sentence_spans(spans_path: Path = SPANS_PATH) -> dict[str, list[dict[str, int]]]:
    if not spans_path.exists():
        raise FileNotFoundError(f"sentence spans not found: {spans_path}")
    spans: dict[str, list[dict[str, int]]] = {}
    with open(spans_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"task", "sentence_id", "start_word_index", "end_word_index"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{spans_path} is missing required columns: {sorted(missing)}")
        for row in reader:
            task = _normalize_task(row["task"])
            start = int(row["start_word_index"])
            end = int(row["end_word_index"])
            if start < 1 or end < start:
                raise ValueError(f"Invalid sentence span {row}: expected 1-based range")
            spans.setdefault(task, []).append(
                {"sentence_id": int(row["sentence_id"]), "start": start - 1, "end": end}
            )
    if not spans:
        raise ValueError(f"No sentence spans found in {spans_path}")
    for items in spans.values():
        items.sort(key=lambda item: (int(item["start"]), int(item["end"])))
    return spans


def discover_recordings(
    subject: str,
    sessions: list[str] | None = None,
    tasks: list[str] | None = None,
    events_root: Path = EVENTS_ROOT,
    cache_dir: Path = H5_CACHE,
) -> list[dict[str, Any]]:
    sessions = sessions or ["ses-0", "ses-1"]
    tasks = [_normalize_task(t) for t in tasks] if tasks is not None else None
    recordings: list[dict[str, Any]] = []
    subject_dir = Path(events_root) / subject
    for session_dir in sorted(subject_dir.glob("ses-*")):
        session = session_dir.name
        if sessions and session not in sessions:
            continue
        meg_dir = session_dir / "meg"
        for events_path in sorted(meg_dir.glob(f"{subject}_{session}_task-*_events.tsv")):
            task = ""
            for part in events_path.name.split("_"):
                if part.startswith("task-"):
                    task = _normalize_task(part)
                    break
            if not task:
                continue
            if tasks is not None and task not in tasks:
                continue
            matches = sorted(cache_dir.glob(f"{subject}_{session}_task-{task}_preproc-*.h5"))
            if not matches:
                warnings.warn(f"cache not found for {subject} {session} task-{task}; skipping")
                continue
            if len(matches) > 1:
                warnings.warn(f"multiple caches for {subject} {session} task-{task}; using last")
            recordings.append(
                {
                    "subject": subject,
                    "session": session,
                    "task": task,
                    "events_path": events_path,
                    "cache_path": matches[-1],
                }
            )
    return recordings


def _iter_events(events_path: Path, kind: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(events_path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for raw in reader:
            info = _parse_trial_type(raw.get("trial_type"))
            if not info or info.get("kind") != kind or not _is_sentence_event(info):
                continue
            onset = float(raw["onset"])
            duration_raw = raw.get("duration", 0.0)
            duration = float(duration_raw) if duration_raw not in (None, "", "n/a") else 0.0
            if kind == "word":
                token = _normalize_word(str(info.get("word", "")))
                if not token:
                    continue
                rows.append({"onset": onset, "duration": duration, "word": token})
            else:
                phoneme = _normalize_gwilliams_phoneme(str(info.get("phoneme", "")))
                if not phoneme:
                    continue
                rows.append({"onset": onset, "duration": duration, "phoneme": phoneme})
    rows.sort(key=lambda item: float(item["onset"]))
    return rows


def _recording_duration_and_sfreq(cache_path: Path) -> tuple[float, float]:
    with h5py.File(cache_path, "r") as handle:
        sfreq = float(handle.attrs.get("sample_freq", handle.attrs.get("sample_frequency", 0.0)))
        if sfreq <= 0:
            raise ValueError(f"{cache_path} has invalid sample frequency {sfreq}")
        n_samples = int(handle.attrs.get("n_samples", handle["data"].shape[1]))
    return n_samples / sfreq, sfreq


def build_sentence_windows(
    subject: str,
    sessions: list[str] | None = None,
    tasks: list[str] | None = None,
    events_root: Path = EVENTS_ROOT,
    cache_dir: Path = H5_CACHE,
    spans_path: Path = SPANS_PATH,
    max_duration: float | None = SENTENCE_MAX_DURATION_SEC,
) -> list[dict[str, Any]]:
    """Return per-recording sentence windows in span-table order.

    ``max_duration=None`` keeps sentences of any length (chunk-level consumers
    clip labels per chunk themselves and do not need the 12 s cache-window cap).

    Output: [{"subject", "session", "task", "stem", "sfreq",
              "sentences": [{"sentence_id", "window_start", "window_end",
                             "first_onset", "last_end", "all_words",
                             "all_phonemes", "phoneme_events", "word_events"}, ...]}, ...]
    """
    spans_by_task = _load_sentence_spans(spans_path)
    recordings = discover_recordings(subject, sessions, tasks, events_root, cache_dir)
    if not recordings:
        raise ValueError(f"No recordings found for {subject}")
    result: list[dict[str, Any]] = []
    for rec_idx, rec in enumerate(recordings):
        task = _normalize_task(rec["task"])
        spans = spans_by_task.get(task, [])
        word_rows = _iter_events(rec["events_path"], kind="word")
        phoneme_rows = _iter_events(rec["events_path"], kind="phoneme")
        duration, sfreq = _recording_duration_and_sfreq(rec["cache_path"])
        sentences: list[dict[str, Any]] = []
        skipped_missing = skipped_invalid = skipped_long = 0
        for span in spans:
            start, end = int(span["start"]), int(span["end"])
            if start < 0 or end > len(word_rows) or start >= end:
                skipped_missing += 1
                continue
            first_onset = float(word_rows[start]["onset"])
            last_end = float(word_rows[end - 1]["onset"]) + float(word_rows[end - 1]["duration"])
            sentence_duration = max(0.0, last_end - first_onset)
            if max_duration is not None and sentence_duration > max_duration:
                skipped_long += 1
                continue
            segment_start = max(0.0, first_onset + WINDOW_ONSET_OFFSET)
            segment_end = min(duration, last_end)
            if segment_end <= segment_start:
                skipped_invalid += 1
                continue
            all_words = [str(word_rows[idx]["word"]) for idx in range(start, end)]
            phoneme_in = [
                row for row in phoneme_rows if first_onset <= float(row["onset"]) < last_end
            ]
            all_phonemes = [str(row["phoneme"]) for row in phoneme_in]
            if not all_phonemes:
                skipped_invalid += 1
                continue
            phoneme_events = [
                (str(row["phoneme"]), float(row["onset"]), float(row["duration"]))
                for row in phoneme_in
            ]
            word_events = [
                (str(word_rows[idx]["word"]), float(word_rows[idx]["onset"]), float(word_rows[idx]["duration"]))
                for idx in range(start, end)
            ]
            sentences.append(
                {
                    "sentence_id": int(span["sentence_id"]),
                    "window_start": segment_start,
                    "window_end": segment_end,
                    "first_onset": first_onset,
                    "last_end": last_end,
                    "all_words": all_words,
                    "all_phonemes": all_phonemes,
                    "phoneme_events": phoneme_events,
                    "word_events": word_events,
                }
            )
        print(
            f"Recording {rec_idx} ({rec['subject']} {rec['session']} task-{task}): "
            f"Found {len(sentences)} sentence segments "
            f"(skipped_missing={skipped_missing}, skipped_invalid_time={skipped_invalid}, "
            f"skipped_long={skipped_long}, path={spans_path})",
            flush=True,
        )
        result.append(
            {
                "subject": rec["subject"],
                "session": rec["session"],
                "task": task,
                "stem": Path(rec["cache_path"]).name,
                "sfreq": sfreq,
                "sentences": sentences,
            }
        )
    return result
