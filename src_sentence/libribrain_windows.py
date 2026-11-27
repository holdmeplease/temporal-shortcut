"""LibriBrain sentence-window helpers for the replay-protocol simulation and frozen eval.

Mirrors the geometry of export_libribrain_sentence_manifest.py (the
canonical_stimulus replay protocol):

  - sentences = word rows grouped by sentenceidx, <=12 s, from
    {subject}_{session}_task-Sherlock1_run-1_events.tsv
  - window start = first_onset - 0.5 s (padded geometry, like Gwilliams
    manifest_real_replay), clamped into the recording
  - length = sub-1 canonical length (tail zero-padded when a recording ends
    early); the acoustic onset frame = window_start + 50
  - per-window processing = the LibriBrain chain (sklearn RobustScaler with
    its near-constant guard for dead channels — NOT the Gwilliams
    hand-written percentile version)

Events and h5 caches live under LB_EVENTS_ROOT / LB_H5_CACHE (env-configurable).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

EVENTS_ROOT = Path(os.environ.get("LB_EVENTS_ROOT", "data/datasets/LibriBrain2/Sherlock1/derivatives/events"))
MEG_H5_ROOT = Path(os.environ.get("LB_H5_CACHE", "data/cache/libribrain100-cross_100hz_h5"))
# sub-0 continuous cache + its events root. The events
# layout matches the sentence-side tree: <root>/<task>/derivatives/events/.
SUB0_EVENTS_ROOT = Path(os.environ.get("LB_SUB0_EVENTS_ROOT", "data/datasets/LibriBrain2/Sherlock1/derivatives/events"))
H5_CACHE = Path(os.environ.get("LB_SUB0_H5_CACHE", "data/cache/libribrain_100hz"))
SFREQ = 100.0
WINDOW_ONSET_OFFSET = -0.5          # seconds before first word onset
ONSET_PAD_FRAMES = 50               # pre-roll baked into every window start
SENTENCE_MAX_DURATION_SEC = 12.0    # protocol cap
BASELINE_DURATION = 0.5
CLIP_RANGE = (-5.0, 5.0)
SESSIONS = ("ses-11", "ses-12")
TEST_SUBJECTS = [f"sub-{i}" for i in range(25, 33)]


def events_path(subject: str, session: str) -> Path:
    return EVENTS_ROOT / f"{subject}_{session}_task-Sherlock1_run-1_events.tsv"


def h5_path(subject: str, session: str) -> Path:
    matches = sorted(MEG_H5_ROOT.glob(f"{subject}_{session}_*_preproc-*.h5"))
    if not matches:
        raise FileNotFoundError(f"no h5 for {subject} {session}")
    return matches[-1]


def normalize_phoneme(raw: str) -> str | None:
    token = str(raw).strip().upper().split("_")[0]
    return token or None


def parse_sentence_table(df: pd.DataFrame) -> list[dict]:
    """Same grouping/filter as the exporter (sentenceidx, <=12 s, time-sorted)."""
    words = df[(df["kind"] == "word") & df["sentenceidx"].notna()].copy()
    words["sentenceidx"] = words["sentenceidx"].astype(float).astype(int)
    words = words.sort_values("timemeg")
    sentences: list[dict] = []
    for sidx, grp in words.groupby("sentenceidx", sort=True):
        grp = grp.sort_values("timemeg")
        onsets = grp["timemeg"].to_numpy(float)
        durations = grp["duration"].fillna(0.0).to_numpy(float)
        t_first = float(onsets[0])
        t_last_end = float(onsets[-1] + durations[-1])
        if t_last_end - t_first > SENTENCE_MAX_DURATION_SEC:
            continue
        sentences.append({
            "sentenceidx": int(sidx),
            "first_onset": t_first,
            "last_end": t_last_end,
        })
    sentences.sort(key=lambda s: s["first_onset"])
    return sentences


def parse_phoneme_rows(df: pd.DataFrame) -> list[tuple[float, str]]:
    """(onset_sec, phoneme) sorted by time; mirrors the exporter's labeling."""
    ph = df[(df["kind"] == "phoneme") & df["segment"].notna()]
    rows = []
    for seg, onset in zip(ph["segment"].astype(str), ph["timemeg"].astype(float)):
        token = normalize_phoneme(seg)
        if token is not None:
            rows.append((float(onset), token))
    rows.sort(key=lambda r: r[0])
    return rows


def recording_reference_phonemes(events: Path, n_samples: int | None = None) -> list[str]:
    """Recording-level reference: all phoneme tokens, chronological.

    LibriBrain test subjects store only the first ~25% of the episode while
    events.tsv spans the full movie; phonemes past the stored MEG span have
    no audio and can never be detected, so they are excluded from the
    reference when the recording length is given (otherwise deletions are
    fabricated and the TER floor is inflated ~4x).
    """
    df = pd.read_csv(events, sep="\t")
    rows = parse_phoneme_rows(df)
    if n_samples is not None:
        limit = n_samples / SFREQ
        rows = [(t, tok) for t, tok in rows if t < limit]
    return [tok for _, tok in rows]


def recording_reference_words(events: Path, n_samples: int | None = None) -> list[str]:
    """Recording-level word reference: all word tokens, chronological, lowercased.

    Same span rule as recording_reference_phonemes (excluded past the stored
    MEG span when n_samples is given).
    """
    df = pd.read_csv(events, sep="\t")
    w = df[(df["kind"] == "word") & df["segment"].notna()]
    rows = sorted(
        ((float(t), str(s).strip().lower()) for t, s in zip(w["timemeg"], w["segment"])),
        key=lambda r: r[0],
    )
    if n_samples is not None:
        limit = n_samples / SFREQ
        rows = [(t, s) for t, s in rows if t < limit]
    return [s for _, s in rows]


def build_sentence_windows(subject: str) -> list[dict]:
    """Per recording: padded window bounds (seconds) for every sentence."""
    out = []
    for session in SESSIONS:
        df = pd.read_csv(events_path(subject, session), sep="\t")
        sentences = parse_sentence_table(df)
        out.append({
            "subject": subject,
            "session": session,
            "sentences": sentences,
        })
    return out


def process_window(chunk: np.ndarray, sensor_types: np.ndarray, sfreq: float) -> np.ndarray:
    """LibriBrain per-window chain (sklearn RobustScaler replica)."""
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


# ---------------------------------------------------------------------------
# sub-0 continuous-cache parser. Mirrors the
# gwilliams_windows output contract so export_libribrain_chunk_manifest_v2.py
# can reuse the Gwilliams v2 chunking semantics: sentences = word rows grouped
# by sentenceidx; phonemes join their word through (sentenceidx, wordidx) exact
# keys; sentence spans are [first_onset, last_end) WITHOUT a lead-in (continuous
# reading). Only metadata is read (events tsv + h5 attrs).
# ---------------------------------------------------------------------------

import re  # noqa: E402

_STEM_RE = re.compile(r"^(sub-\d+)_(ses-\d+)_(task-\w+)_run-(\d+)$")


def _sub0_split_stem(stem: str) -> tuple[str, str, str]:
    """sub-0_ses-1_task-Sherlock1_run-1 -> (sub-0, ses-1, Sherlock1)."""
    match = _STEM_RE.match(stem)
    if not match:
        raise ValueError(f"unexpected libribrain stem: {stem!r}")
    return match.group(1), match.group(2), match.group(3).removeprefix("task-")


def sub0_events_path(stem: str, events_root: Path = SUB0_EVENTS_ROOT) -> Path:
    subject, session, task = _sub0_split_stem(stem)
    name = f"{subject}_{session}_task-{task}_run-1_events.tsv"
    return Path(events_root) / task / "derivatives" / "events" / name


def discover_stems(cache_dir: Path = H5_CACHE) -> list[str]:
    """Cache basenames sub-0_ses-N_task-K_run-1_preproc-*.h5 -> stems."""
    stems = []
    for path in sorted(Path(cache_dir).glob("sub-*_ses-*_task-*_run-*_preproc-*.h5")):
        stem = path.name.split("_preproc-")[0]
        _sub0_split_stem(stem)  # validate
        stems.append(stem)
    return stems


def parse_sub0_events(events_path: Path) -> tuple[list[dict], int]:
    """Parse one events.tsv -> (sentences, n_phonemes_dropped).

    sentences: [{"sentenceidx", "words", "word_events", "phoneme_events",
                 "first_onset", "last_end"}] sorted by first_onset, where
    word_events = [(word, onset, duration, wordidx)] and
    phoneme_events = [(phoneme, onset, duration, wordidx)] (time-ordered).
    """
    import csv

    words_by_sentence: dict[int, list[tuple[str, float, float, int]]] = {}
    phonemes_by_sentence: dict[int, list[tuple[str, float, float, int]]] = {}
    dropped_phonemes = 0
    with open(events_path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for raw in reader:
            kind = str(raw.get("kind", "")).strip()
            onset = _parse_float(raw.get("timemeg"))
            if onset is None:
                continue
            duration = _parse_float(raw.get("duration")) or 0.0
            if kind == "word":
                token = _normalize_word(str(raw.get("segment", "")))
                sidx = _parse_index(raw.get("sentenceidx"))
                widx = _parse_index(raw.get("wordidx"))
                if not token or sidx is None or widx is None:
                    continue
                words_by_sentence.setdefault(sidx, []).append((token, onset, duration, widx))
            elif kind == "phoneme":
                token = normalize_phoneme(str(raw.get("segment", "")))
                sidx = _parse_index(raw.get("sentenceidx"))
                widx = _parse_index(raw.get("wordidx"))
                if token is None or sidx is None or widx is None:
                    dropped_phonemes += 1
                    continue
                phonemes_by_sentence.setdefault(sidx, []).append((token, onset, duration, widx))
    sentences: list[dict] = []
    for sidx in sorted(words_by_sentence):
        word_events = sorted(words_by_sentence[sidx], key=lambda item: item[1])
        phoneme_events = sorted(phonemes_by_sentence.get(sidx, []), key=lambda item: item[1])
        first_onset = float(word_events[0][1])
        last_end = float(word_events[-1][1] + word_events[-1][2])
        sentences.append(
            {
                "sentenceidx": sidx,
                "words": [item[0] for item in word_events],
                "word_events": word_events,
                "phoneme_events": phoneme_events,
                "first_onset": first_onset,
                "last_end": last_end,
            }
        )
    sentences.sort(key=lambda sent: sent["first_onset"])
    return sentences, dropped_phonemes


def build_sub0_chunk_windows(
    stems: list[str] | None = None,
    events_root: Path = SUB0_EVENTS_ROOT,
    cache_dir: Path = H5_CACHE,
) -> list[dict]:
    """Per-recording sentence windows over the sub-0 continuous cache.

    Output: [{"subject", "session", "task", "stem" (h5 basename sans .h5),
              "sfreq", "n_frames", "sentences": [...]}] — gwilliams-shaped,
              consumed by export_libribrain_chunk_manifest_v2.py.
    """
    import h5py

    stems = stems if stems is not None else discover_stems(cache_dir)
    if not stems:
        raise ValueError(f"no libribrain caches found under {cache_dir}")
    result: list[dict] = []
    for rec_idx, stem in enumerate(stems):
        subject, session, task = _sub0_split_stem(stem)
        events_path = sub0_events_path(stem, events_root)
        sentences, dropped = parse_sub0_events(events_path)
        n_with_phonemes = sum(1 for sent in sentences if sent["phoneme_events"])
        cache_path = Path(cache_dir) / f"{stem}_preproc-92f2eab8.h5"
        with h5py.File(cache_path, "r") as handle:
            sfreq = float(handle.attrs["sample_freq"])
            n_frames = int(handle.attrs.get("n_samples", handle["data"].shape[1]))
        if abs(sfreq - SFREQ) > 1e-6:
            raise ValueError(f"{cache_path}: expected {SFREQ} Hz cache, got {sfreq}")
        out_sentences = []
        for sent in sentences:
            if not sent["phoneme_events"]:
                continue  # no usable labels (e.g. all-OOV sentence)
            out_sentences.append(
                {
                    "sentence_id": int(sent["sentenceidx"]),
                    "window_start": float(sent["first_onset"]),
                    "window_end": float(sent["last_end"]),
                    "first_onset": float(sent["first_onset"]),
                    "last_end": float(sent["last_end"]),
                    "all_words": list(sent["words"]),
                    "all_phonemes": [item[0] for item in sent["phoneme_events"]],
                    "phoneme_events": [
                        (str(p), float(on), float(du), int(widx))
                        for p, on, du, widx in sent["phoneme_events"]
                    ],
                    "word_events": [
                        (str(w), float(on), float(du), int(widx))
                        for w, on, du, widx in sent["word_events"]
                    ],
                }
            )
        print(
            f"Recording {rec_idx} ({subject} {session} task-{task}): "
            f"{len(out_sentences)} sentences "
            f"({n_with_phonemes} with phonemes, dropped_phonemes={dropped}, "
            f"n_frames={n_frames}, events={events_path})",
            flush=True,
        )
        result.append(
            {
                "subject": subject,
                "session": session,
                "task": task,
                "stem": cache_path.name.removesuffix(".h5"),
                "sfreq": sfreq,
                "n_frames": n_frames,
                "sentences": out_sentences,
            }
        )
    return result


def _parse_index(value) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "n/a":
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def _parse_float(value) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "n/a":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _normalize_word(value: str) -> str:
    return str(value).strip().lower()
