"""Simulate imperfect sentence-onset/end detection, blind pairing (v2).


  For each recording of ONE subject (default sub-01), parse sentence windows
  from events annotations (src_sentence/gwilliams_windows.py), then:

  1. two INDEPENDENT frame-level Bernoulli channels at 100 Hz over the FULL
     recording (n_samples frames):
       start channel: hit zone = +/- win frames (default 150 ms) around each
                      true first word onset (NO -0.5 s pad; the pad is a
                      windowing convention, not an acoustic boundary);
       end channel:   hit zone around each true window end (last word offset);
     hit frames fire with probability R, background frames with probability
     1-S, i.i.d. per frame; the two channels share the (R, S) values but
     sample independently;
  2. each channel is majority-vote smoothed independently (k odd, default 5);
  3. run centers of each channel = detected starts / detected ends;
  4. blind greedy pairing with tail priority (deletion errors hurt less than
     insertions): events in time order (end wins ties at equal frames); a
     start center opens a window and closes any open window AT the new start
     (its end was missed); an end center closes the open window; leading ends
     are dropped; a trailing start extends to the recording end;
     the physical window then extends the start 0.5 s (50 frames) backwards
     into the pad, clamped at 0 — restoring the training-window geometry
     where consecutive windows may overlap;
  5. mechanical clamp, no truth phonemes: window length in
     [min_len (16), max_len (1238)] frames; too long -> crop from the front
     (keep the tail); too short -> start fixed, end moved forward; windows
     that still cannot reach min_len are dropped;
  6. truth is used ONLY for diagnostics: per-window status (matched /
     merged / spurious by true starts inside), missed true starts (in
     inter-window gaps), matched-window start/end offsets, and the (R=1,
     S=1) bit-exactness check against the true windows.

No MEG is read (h5 files opened for attrs only). Output rows are detected
windows; training labels are NOT constructed here (frozen-model evaluation).

Usage:
    python scripts_sentence/simulate_onset_windows_v2.py --recall 1.0 --spec 1.0
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src_sentence.gwilliams_windows import (  # noqa: E402
    _recording_duration_and_sfreq,
    build_sentence_windows,
    discover_recordings,
)


def _smooth(binary: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return binary.copy()
    kernel = np.ones(k, dtype=np.int64)
    counts = np.convolve(binary.astype(np.int64), kernel, mode="same")
    return (counts >= (k // 2 + 1)).astype(np.int8)


def _run_centers(binary: np.ndarray) -> list[int]:
    centers, start = [], None
    for i, value in enumerate(binary):
        if value and start is None:
            start = i
        elif not value and start is not None:
            centers.append((start + i - 1) // 2)
            start = None
    if start is not None:
        centers.append((start + len(binary) - 1) // 2)
    return centers


def _channel(rng, stored, truth, win, recall, spec, smooth_frames):
    in_window = np.zeros(stored, dtype=bool)
    for o in truth:
        in_window[max(0, o - win): min(stored, o + win + 1)] = True
    u = rng.random(stored)
    seq = np.where(in_window, u < recall, u < (1.0 - spec)).astype(np.int8)
    hit_ones, hit_total = int(seq[in_window].sum()), int(in_window.sum())
    fa_ones, fa_total = int(seq[~in_window].sum()), int((~in_window).sum())
    centers = _run_centers(_smooth(seq, smooth_frames))
    return centers, hit_ones, hit_total, fa_ones, fa_total


def _pair(start_centers, end_centers, stored, pad, counters):
    """Blind greedy pairing, tail priority. Returns raw (start, end) windows.

    Events are ordered by (frame, kind) with end (kind 1) winning ties, so a
    zero-gap sentence pair (end_A == start_B) closes A before B opens. The
    returned start is already padded 0.5 s backwards (clamped at 0).
    """
    events = sorted([(s, 0) for s in start_centers] + [(e, 1) for e in end_centers])
    windows = []
    open_start = None
    for t, kind in events:
        if kind == 0:  # start center
            if open_start is not None:  # previous window's end was missed
                windows.append((max(0, open_start - pad), max(t, open_start + 1)))
                counters["closed_at_next_start"] += 1
            open_start = t
        elif open_start is not None:
            if t > open_start:
                windows.append((max(0, open_start - pad), t))
                open_start = None
            else:
                counters["zero_len_ends_dropped"] += 1
        else:
            counters["leading_ends_dropped"] += 1
    if open_start is not None:
        windows.append((max(0, open_start - pad), stored))
        counters["extended_to_end"] += 1
    return windows


def _clamp(windows, stored, min_len, max_len, counters):
    kept = []
    for s, e in windows:
        if e - s > max_len:
            s = e - max_len
            counters["cropped_front"] += 1
        if e - s < min_len:
            e = min(s + min_len, stored)
            if e - s < min_len:
                counters["degenerate_dropped"] += 1
                continue
            counters["stretched_to_min"] += 1
        kept.append((s, e))
    return kept


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recall", type=float, required=True)
    parser.add_argument("--spec", type=float, required=True)
    parser.add_argument("--subject", default="sub-01")
    parser.add_argument("--window-ms", type=int, default=300)
    parser.add_argument("--smooth-frames", type=int, default=5)
    parser.add_argument("--max-frames", type=int, default=1238)
    parser.add_argument("--min-len-frames", type=int, default=16)
    parser.add_argument("--pad-frames", type=int, default=50,
                        help="pre-roll restored at extraction; 50 = padded windows "
                             "(manifest_recording_noise geometry), 0 = onset-anchored "
                             "(manifest_real_onset geometry)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data/sentence_gwilliams_sim2")
    args = parser.parse_args()

    tag = f"r{args.recall:g}_s{args.spec:g}"
    win = args.window_ms // 10 // 2  # half window in frames (100 Hz)
    # dataset_pad: fixed pre-roll baked into window_start by the spans tsv
    # (acoustic onset = window_start + 50 frames, always).
    # args.pad_frames: pre-roll restored at extraction, chosen by model
    # geometry (50 = padded windows, 0 = onset-anchored windows).
    dataset_pad = 50
    rng = np.random.default_rng(args.seed)

    recordings = build_sentence_windows(args.subject)
    caches = discover_recordings(args.subject)
    counters: Counter = Counter()
    start_offsets: list[int] = []
    end_offsets: list[int] = []
    matched_lens, all_lens = [], []
    out_rows = []

    for rec, cache in zip(recordings, caches):
        duration, sfreq = _recording_duration_and_sfreq(cache["cache_path"])
        stored = int(round(duration * sfreq))
        true_starts = [int(round(s["window_start"] * sfreq)) + dataset_pad for s in rec["sentences"]]
        true_ends = [int(round(s["window_end"] * sfreq)) for s in rec["sentences"]]
        counters["n_true_windows"] += len(true_starts)

        start_centers, h1, h2, f1, f2 = _channel(
            rng, stored, true_starts, win, args.recall, args.spec, args.smooth_frames)
        counters["start_hit_ones"] += h1; counters["start_hit_total"] += h2
        counters["start_fa_ones"] += f1; counters["start_fa_total"] += f2
        end_centers, h1, h2, f1, f2 = _channel(
            rng, stored, true_ends, win, args.recall, args.spec, args.smooth_frames)
        counters["end_hit_ones"] += h1; counters["end_hit_total"] += h2
        counters["end_fa_ones"] += f1; counters["end_fa_total"] += f2

        raw = _pair(start_centers, end_centers, stored, args.pad_frames, counters)
        windows = _clamp(raw, stored, args.min_len_frames, args.max_frames, counters)
        counters["n_detected_windows"] += len(windows)
        true_win_pairs = set(zip([max(0, t - args.pad_frames) for t in true_starts], true_ends))
        counters["bitexact_windows"] += sum(
            1 for s, e in windows if (s, e) in true_win_pairs)

        starts_sorted = sorted(true_starts)
        ends_of = dict(zip(true_starts, true_ends))
        for s, e in windows:
            # physical window span only: the 0.5 s pad is pre-roll context,
            # a previous onset falling inside it is NOT a merge
            inside = [t for t in starts_sorted if s <= t < e]
            status = "matched" if len(inside) == 1 else ("merged" if inside else "spurious")
            counters[status] += 1
            if status == "matched":
                t = inside[0]
                start_offsets.append(s - max(0, t - args.pad_frames))
                end_offsets.append(e - ends_of[t])
                matched_lens.append(e - s)
            all_lens.append(e - s)
            out_rows.append({
                "subject": args.subject,
                "rec": rec["stem"],
                "sim_start": int(s),
                "sim_end": int(e),
                "status": status,
            })
        # true starts falling in inter-window gaps = missed sentences
        in_gap = [t for t in starts_sorted
                  if not any(s - args.pad_frames <= t < e for s, e in windows)]
        counters["true_starts_in_gaps"] += len(in_gap)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = args.out_dir / f"windows_{tag}_{args.subject}.jsonl"
    with rows_path.open("w", encoding="utf-8") as handle:
        for row in out_rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")

    def _abs_stats(values):
        arr = np.abs(np.asarray(values, dtype=np.float64)) if values else np.array([])
        if not len(arr):
            return {"absmean": None, "p50": None, "p90": None, "max": None}
        return {"absmean": float(arr.mean()), "p50": float(np.percentile(arr, 50)),
                "p90": float(np.percentile(arr, 90)), "max": float(arr.max())}

    lens = np.asarray(all_lens, dtype=np.float64)
    summary = {
        "subject": args.subject,
        "recall": args.recall,
        "spec": args.spec,
        "window_ms": args.window_ms,
        "pad_frames": args.pad_frames,
        "smooth_frames": args.smooth_frames,
        "min_len_frames": args.min_len_frames,
        "max_frames": args.max_frames,
        "seed": args.seed,
        "n_recordings": len(recordings),
        "design": "two independent frame channels (acoustic onsets, no pad) + "
                  "blind tail-priority pairing + "
                  f"{args.pad_frames / 100:.2f}s pad at extraction",
        "counts": dict(counters),
        "realized": {
            "start": {"hit_rate": counters["start_hit_ones"] / max(counters["start_hit_total"], 1),
                      "fa_rate": counters["start_fa_ones"] / max(counters["start_fa_total"], 1)},
            "end": {"hit_rate": counters["end_hit_ones"] / max(counters["end_hit_total"], 1),
                    "fa_rate": counters["end_fa_ones"] / max(counters["end_fa_total"], 1)},
        },
        "matched_start_offset_frames": _abs_stats(start_offsets),
        "matched_end_offset_frames": _abs_stats(end_offsets),
        "window_len_frames": {
            "n": int(len(lens)),
            "median": float(np.median(lens)) if len(lens) else None,
            "p90": float(np.percentile(lens, 90)) if len(lens) else None,
            "max": float(lens.max()) if len(lens) else None,
            "min": float(lens.min()) if len(lens) else None,
        },
    }
    stats_path = args.out_dir / f"stats_{tag}_{args.subject}.json"
    stats_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {rows_path}", flush=True)


if __name__ == "__main__":
    main()
