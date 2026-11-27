"""Simulate blind sentence onset/offset detection on LibriBrain.

Same v2 design as simulate_onset_windows_v2.py (two independent 100 Hz
Bernoulli channels for acoustic onset/offset, +-150 ms hit zone,
majority-5 smoothing, blind tail-priority pairing), adapted to LibriBrain:

  - test subjects sub-25..sub-32, sessions ses-11/ses-12 (Sherlock1)
  - true windows use the sub-1 canonical length table (same as the training
    cache): start = first_onset - 0.5 s, length = canonical (tail-clamped);
    acoustic onset frame = window_start + 50
  - extraction restores the 0.5 s pre-roll (padded geometry, matching
    manifest_real_replay_fixed_mag)
  - output windows_{tag}_{subject}.jsonl rows carry the h5 stem in "rec"

Events live on a worker-only mount — run on an rjob worker.

Usage:
    python scripts_sentence/simulate_onset_windows_libribrain.py \
        --recall 1.0 --spec 1.0 [--subject sub-25 ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src_sentence.libribrain_windows import (  # noqa: E402
    EVENTS_ROOT,
    MEG_H5_ROOT,
    ONSET_PAD_FRAMES,
    SFREQ,
    TEST_SUBJECTS,
    build_sentence_windows,
    h5_path,
)

REFERENCE_SUBJECT = "sub-1"


def _smooth(binary: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return binary.copy()
    kernel = np.ones(k, dtype=np.int64)
    counts = np.convolve(binary.astype(np.int64), kernel, mode="same")
    return (counts >= (k // 2 + 1)).astype(np.int8)


def _run_centers(seq: np.ndarray) -> list[int]:
    centers = []
    i = 0
    n = len(seq)
    while i < n:
        if seq[i]:
            j = i
            while j + 1 < n and seq[j + 1]:
                j += 1
            centers.append((i + j) // 2)
            i = j + 1
        else:
            i += 1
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
    """Blind greedy pairing, tail priority (same as Gwilliams v2)."""
    events = sorted([(s, 0) for s in start_centers] + [(e, 1) for e in end_centers])
    windows = []
    open_start = None
    for t, kind in events:
        if kind == 0:
            if open_start is not None:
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
    out = []
    for s, e in windows:
        if e - s > max_len:
            s = e - max_len
            counters["clamped_head"] += 1
        if e - s < min_len:
            e = min(s + min_len, stored)
            counters["clamped_tail"] += 1
        if e - s >= 1:
            out.append((s, e))
    return out


def _canonical_table() -> dict[tuple[str, int], int]:
    """(session, sentenceidx) -> canonical frames, from reference subject sub-1."""
    table: dict[tuple[str, int], int] = {}
    for session in ("ses-11", "ses-12"):
        df = pd.read_csv(EVENTS_ROOT / f"{REFERENCE_SUBJECT}_{session}_task-Sherlock1_run-1_events.tsv", sep="\t")
        from src_sentence.libribrain_windows import parse_sentence_table
        with h5py.File(h5_path(REFERENCE_SUBJECT, session), "r") as h:
            n_samples = int(h.attrs.get("n_samples", h["data"].shape[1]))
        for s in parse_sentence_table(df):
            start = max(0, int(round((s["first_onset"] - 0.5) * SFREQ)))
            # exactly the exporter's formula: canonical length from sub-1,
            # tail-capped at the reference recording end, pre-roll in start only
            end = min(n_samples, int(round(s["last_end"] * SFREQ)))
            length = max(1, end - start)
            table[(session, s["sentenceidx"])] = length
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recall", type=float, default=None)
    parser.add_argument("--spec", type=float, default=None)
    parser.add_argument("--subject", default="sub-25")
    parser.add_argument("--window-ms", type=int, default=300)
    parser.add_argument("--smooth-frames", type=int, default=5)
    parser.add_argument("--max-frames", type=int, default=1250)
    parser.add_argument("--min-len-frames", type=int, default=16)
    parser.add_argument("--pad-frames", type=int, default=50,
                        help="pre-roll restored at extraction (padded geometry)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--truth", action="store_true",
                        help="emit the true padded training windows (no sim); "
                             "for the online anchor evaluation")
    parser.add_argument("--out-dir", type=Path,
                        default=ROOT / "data/sentence_libribrain_sim")
    args = parser.parse_args()
    if not args.truth and (args.recall is None or args.spec is None):
        parser.error("--recall and --spec are required unless --truth is set")

    tag = f"r{args.recall:g}_s{args.spec:g}" if not args.truth else "truth"
    win = args.window_ms // 10 // 2
    pad = args.pad_frames
    rng = np.random.default_rng(args.seed)
    canonical = _canonical_table()

    counters: Counter = Counter()
    start_offsets: list[int] = []
    end_offsets: list[int] = []
    matched_lens, all_lens = [], []
    out_rows = []

    for rec in build_sentence_windows(args.subject):
        session = rec["session"]
        stem = h5_path(args.subject, session).name
        with h5py.File(h5_path(args.subject, session), "r") as h:
            n_samples = int(h.attrs.get("n_samples", h["data"].shape[1]))
        sentences = [
            s for s in rec["sentences"] if (session, s["sentenceidx"]) in canonical
        ]
        # LibriBrain: test subjects store only the first ~25% of the episode;
        # drop sentences whose audio is not in the recording at all.
        sentences = [s for s in sentences
                     if int(round((s["first_onset"] - 0.5) * SFREQ)) < n_samples - 1]
        starts, ends = [], []
        for s in sentences:
            length = canonical[(session, s["sentenceidx"])]
            st = max(0, int(round((s["first_onset"] - 0.5) * SFREQ)))
            st = min(st, max(0, n_samples - 1))
            en = min(st + length, n_samples)
            starts.append(st)
            ends.append(en)

        if args.truth:
            # exact training windows (padded geometry, canonical length, tail clamp)
            for st, en in zip(starts, ends):
                out_rows.append({
                    "rec": stem, "sim_start": int(st), "sim_end": int(en),
                    "status": "matched",
                })
            counters["n_true_windows"] += len(starts)
            continue
        true_starts = [st + ONSET_PAD_FRAMES for st in starts]  # acoustic onsets

        sc, h1, h2, f1, f2 = _channel(rng, n_samples, true_starts, win, args.recall, args.spec, args.smooth_frames)
        counters["start_hit_ones"] += h1; counters["start_hit_total"] += h2
        counters["start_fa_ones"] += f1; counters["start_fa_total"] += f2
        ec, h1, h2, f1, f2 = _channel(rng, n_samples, ends, win, args.recall, args.spec, args.smooth_frames)
        counters["end_hit_ones"] += h1; counters["end_hit_total"] += h2
        counters["end_fa_ones"] += f1; counters["end_fa_total"] += f2

        raw = _pair(sc, ec, n_samples, pad, counters)
        windows = _clamp(raw, n_samples, args.min_len_frames, args.max_frames, counters)
        counters["n_detected_windows"] += len(windows)

        true_pairs = set(zip([max(0, t - pad) for t in true_starts], ends))
        counters["bitexact_windows"] += sum(1 for s, e in windows if (s, e) in true_pairs)

        starts_sorted = sorted(true_starts)
        ends_of = dict(zip(true_starts, ends))
        for s, e in windows:
            inside = [t for t in starts_sorted if s <= t < e]
            status = "matched" if len(inside) == 1 else ("merged" if inside else "spurious")
            counters[status] += 1
            if status == "matched":
                t = inside[0]
                start_offsets.append(s - max(0, t - pad))
                end_offsets.append(e - ends_of[t])
                matched_lens.append(e - s)
            all_lens.append(e - s)
            out_rows.append({
                "rec": stem,
                "sim_start": int(s),
                "sim_end": int(e),
                "status": status,
            })
        in_gap = [t for t in starts_sorted
                  if not any(s - pad <= t < e for s, e in windows)]
        counters["true_starts_in_gaps"] += len(in_gap)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = args.out_dir / f"windows_{tag}_{args.subject}.jsonl"
    with rows_path.open("w", encoding="utf-8") as fh:
        for row in out_rows:
            fh.write(json.dumps(row) + "\n")

    def pctl(vals, q):
        return float(np.percentile(vals, q)) if vals else 0.0

    stats = {
        "subject": args.subject,
        "recall": args.recall,
        "spec": args.spec,
        "pad_frames": args.pad_frames,
        "n_recordings": len(build_sentence_windows(args.subject)),
        "counts": dict(counters),
        "matched_start_offset_frames": {
            "absmean": float(np.mean(np.abs(start_offsets))) if start_offsets else 0.0,
            "p50": pctl(start_offsets, 50), "p90": pctl(start_offsets, 90),
        },
        "matched_end_offset_frames": {
            "absmean": float(np.mean(np.abs(end_offsets))) if end_offsets else 0.0,
            "p50": pctl(end_offsets, 50), "p90": pctl(end_offsets, 90),
        },
        "window_len_frames": {
            "n": len(all_lens), "median": pctl(all_lens, 50),
            "p90": pctl(all_lens, 90), "max": max(all_lens) if all_lens else 0,
        },
    }
    stats_path = args.out_dir / f"stats_{tag}_{args.subject}.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"wrote {rows_path} ({len(out_rows)} windows)")
    print(json.dumps(stats["counts"], indent=1))


if __name__ == "__main__":
    main()
