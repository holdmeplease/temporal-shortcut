"""Recording-level frozen-model sentence decoding evaluation.

Evaluates a Q-Former + dense CLIP checkpoint on sentence windows
(true cache for the (1,1) anchor, or a simulated-window cache built from
simulate_onset_windows_v2 output) with a blind pipeline that mirrors
deployment:

  1. every window is decoded independently (greedy CTC);
  2. per recording, hypotheses are concatenated in window order (cache rows
     are written in recording time order by the export/builder scripts);
  3. the reference is the FULL recording phoneme sequence from events.tsv
     (sentence condition, pronounced words only) -- not a per-window label.
     Parser-skipped (>12 s) sentences stay in the reference -> deletions;
     spurious FA windows decode to phonemes -> insertions;
  4. TER = global edit distance / total reference phonemes (corpus_error_rate).

Usage (anchor, true windows, test split):
    python scripts_sentence/eval_sentence_frozen_recording.py \
        --checkpoint results/sentence_qformer_dense_abs/real/best.pt \
        --cache-manifest data/sentence_gwilliams/manifest_recording_noise.json \
        --meg-mode real --splits test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src_sentence.ctc import CTCHead, greedy_ids  # noqa: E402
from src_sentence.dataset import GwilliamsSentenceDataset  # noqa: E402
from src_sentence.gwilliams_windows import (  # noqa: E402
    _iter_events,
    discover_recordings,
)
from src_sentence.metrics import (  # noqa: E402
    corpus_bleu1,
    corpus_error_rate,
    levenshtein,
    mean_rouge1_f1,
)
from src_sentence.qformer import ConvTransformerQFormer  # noqa: E402


def _collate(batch: list[dict]) -> dict:
    max_time = max(int(s["meg"].shape[-1]) for s in batch)
    meg, lengths = [], []
    for sample in batch:
        signal = sample["meg"]
        lengths.append(int(signal.shape[-1]))
        if signal.shape[-1] < max_time:
            signal = torch.nn.functional.pad(signal, (0, max_time - signal.shape[-1]))
        meg.append(signal)
    return {
        "meg": torch.stack(meg),
        "meg_lengths": torch.tensor(lengths, dtype=torch.long),
    }


class SimWindowDataset(torch.utils.data.Dataset):
    """Windows cut online at simulated onsets from real MEG; no labels.

    Reads windows_{tag}_{subject}.jsonl from the simulator and slices the
    preprocessed h5 directly through the dataset-specific per-window chain
    (Gwilliams: gen_sentence_noise_from_recording.process_window; LibriBrain:
    libribrain_windows.process_window with sklearn RobustScaler). Nothing is
    cached to disk.
    """

    def __init__(self, sim_dir: Path, tag: str, subjects: list[str],
                 dataset: str = "gwilliams"):
        import h5py

        if dataset == "libribrain":
            from src_sentence.libribrain_windows import MEG_H5_ROOT as h5_root
            from src_sentence.libribrain_windows import process_window
        else:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from gen_sentence_noise_from_recording import (  # noqa: E402
                REAL_H5_ROOT as h5_root,
                process_window,
            )
        self.rows: list[dict] = []
        handles: dict = {}
        chunks: list[np.ndarray] = []
        for subject in subjects:
            sim_path = Path(sim_dir) / f"windows_{tag}_{subject}.jsonl"
            if not sim_path.exists():
                raise SystemExit(f"missing sim windows: {sim_path}")
            sim_rows = [json.loads(line) for line in sim_path.read_text().splitlines() if line]
            by_rec: dict[str, list[dict]] = {}
            for r in sim_rows:
                by_rec.setdefault(r["rec"], []).append(r)
            for stem, windows in tqdm(by_rec.items(), desc=f"cut {subject}",
                                      unit="rec", leave=True):
                handle = _open_h5(handles, h5_root, stem)
                sensor_types = np.asarray(handle["sensor_types"][:])
                sfreq = float(handle.attrs["sample_freq"])
                stored = int(handle.attrs.get("n_samples", handle["data"].shape[1]))
                for win in windows:  # already chronological within the recording
                    start = max(0, min(int(win["sim_start"]), stored))
                    end = max(start, min(int(win["sim_end"]), stored))
                    chunk = np.asarray(handle["data"][:, start:end])
                    processed = process_window(chunk, sensor_types, sfreq)
                    chunks.append(processed.astype(np.float32))
                    self.rows.append({
                        "subject": subject,
                        "h5": stem,
                        "sim_start": start,
                        "sim_end": end,
                        "status": win.get("status"),
                    })
        for handle in handles.values():
            handle.close()
        self._chunks = chunks

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return {"meg": torch.from_numpy(self._chunks[index])}

    def close(self) -> None:
        self._chunks = []


def _open_h5(handles: dict, root: Path, stem: str):
    """Open (or reuse) an h5 handle for stem under root."""
    import h5py
    if stem not in handles:
        path = Path(root) / stem
        handles[stem] = h5py.File(path, "r")
    return handles[stem]


def _events_map(subjects: list[str], dataset: str = "gwilliams") -> dict[str, Path]:
    """Cache stem -> events.tsv path for every recording of the subjects."""
    stem_to_events: dict[str, Path] = {}
    if dataset == "libribrain":
        from src_sentence.libribrain_windows import SESSIONS, events_path, h5_path
        for subject in subjects:
            for session in SESSIONS:
                stem_to_events[h5_path(subject, session).name] = events_path(subject, session)
        return stem_to_events
    for subject in subjects:
        for rec in discover_recordings(subject):
            stem_to_events[Path(rec["cache_path"]).name] = rec["events_path"]
    return stem_to_events


def _build_lexicon(dataset: str, manifest: dict, manifest_path: Path, stem_to_events: dict):
    """Train-split pronunciation lexicon for word-level decoding.

    Gwilliams: rows carry window-local word_slices (verified correct).
    LibriBrain: the exporter's rows carry RECORDING-absolute word_slices
    (out-of-range for ~99% of rows), so pronunciations are rebuilt from
    events.tsv directly: word text + phoneme rows whose onset falls in
    [word_onset, word_end). Any subject's events work (stimulus-locked);
    uses the first mapped events.tsv.
    """
    from src_sentence.lexicon import LexiconDecoder

    lex_rows = []
    if dataset == "libribrain":
        import bisect

        import pandas as pd

        from src_sentence.libribrain_windows import normalize_phoneme

        events = sorted(stem_to_events.values())[0]
        df = pd.read_csv(events, sep="\t")
        words = df[(df["kind"] == "word") & df["sentenceidx"].notna()]
        ph = df[(df["kind"] == "phoneme") & df["segment"].notna()]
        ph_rows = sorted(
            ((float(t), normalize_phoneme(s)) for t, s in zip(ph["timemeg"], ph["segment"])),
            key=lambda r: r[0],
        )
        ph_times = [t for t, _ in ph_rows]
        for _, w in words.iterrows():
            w_on = float(w["timemeg"])
            dur = w["duration"]
            w_end = w_on + float(dur if pd.notna(dur) else 0.0)
            lo = bisect.bisect_left(ph_times, w_on)
            hi = bisect.bisect_left(ph_times, w_end)
            pron = [p for _, p in ph_rows[lo:hi] if p is not None]
            if pron:
                lex_rows.append({
                    "words": [str(w["segment"]).strip().lower()],
                    "phonemes": pron,
                    "word_slices": [[0, len(pron)]],
                })
    else:
        rows_path = Path(manifest["splits"]["train"]["rows"])
        if not rows_path.is_absolute():
            rows_path = manifest_path.parent / rows_path
        with rows_path.open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("words"):
                    lex_rows.append({
                        "words": r["words"],
                        "phonemes": r["phonemes"],
                        "word_slices": r["word_slices"],
                    })
    return LexiconDecoder(lex_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache-manifest", type=Path, default=None,
                        help="manifest whose split caches + rows define the windows "
                             "(true-cache mode)")
    parser.add_argument("--sim-dir", type=Path, default=None,
                        help="directory with windows_{tag}_{subject}.jsonl "
                             "(online sim mode; overrides --cache-manifest)")
    parser.add_argument("--sim-tag", default=None,
                        help="sim tag, e.g. r1_s1")
    parser.add_argument("--sim-subjects", nargs="+", default=None,
                        help="subjects to evaluate in online sim mode")
    parser.add_argument("--meg-mode", default="real",
                        choices=("real", "gaussian_noise", "gaussian_noise_recording"))
    parser.add_argument("--dataset", default="gwilliams",
                        choices=("gwilliams", "libribrain"),
                        help="dataset backend: events parsing, online cut chain, "
                             "channel count source")
    parser.add_argument("--splits", nargs="+", default=["test"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--zero-tail-frames", type=int, default=0,
                        help="zero the last N frames of each window before the model; "
                             "N=50 replicates the double-trimmed real_onset training "
                             "cache geometry (workaround B, remove after cache rebuild)")
    parser.add_argument("--short-window-channel-zero", action="store_true",
                        help="replicate real_replay cache quirk: windows shorter than "
                             "n_channels get channels index>=L zeroed (they were "
                             "baseline-only ~0 in the training cache)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ckpt_args = payload["args"]
    if ckpt_args.get("arch") != "conv_qformer":
        raise SystemExit(f"expected conv_qformer checkpoint, got {ckpt_args.get('arch')!r}")

    manifest_path = Path(args.cache_manifest) if args.cache_manifest else Path(ckpt_args["manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    id_to_phoneme = list(manifest["id_to_phoneme"])
    blank_id = int(manifest["blank_id"])

    encoder = ConvTransformerQFormer(
        n_channels=int(manifest.get("channels", 208)),
        max_time_steps=int(ckpt_args.get("max_time_steps", 1238)),
        position_mode=ckpt_args.get("position_mode", "learned_absolute"),
    ).to(device)
    head = CTCHead(encoder.d_model, len(id_to_phoneme)).to(device)
    encoder.load_state_dict(payload["encoder"])
    head.load_state_dict(payload["head"])
    encoder.eval()
    head.eval()

    for split in args.splits:
        if args.sim_dir is not None:
            subjects = list(args.sim_subjects)
            if not subjects:
                raise SystemExit("--sim-dir requires --sim-subjects")
            dataset = SimWindowDataset(Path(args.sim_dir), args.sim_tag, subjects,
                                       dataset=args.dataset)
        elif args.dataset == "libribrain":
            raise SystemExit("libribrain anchor mode not wired: use --sim-dir "
                             "with truth-tag windows, or extend the dataset class")
        else:
            dataset = GwilliamsSentenceDataset(args.cache_manifest, split, args.meg_mode)
        subjects = sorted({row["subject"] for row in dataset.rows})
        stem_to_events = _events_map(subjects, dataset=args.dataset)
        missing = sorted({Path(row["h5"]).name for row in dataset.rows} - set(stem_to_events))
        if missing:
            raise SystemExit(f"no events.tsv mapping for cache stems: {missing[:3]}")

        loader = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, collate_fn=_collate,
            pin_memory=(device.type == "cuda"),
        )
        hyp_by_h5: dict[str, list[str]] = {}
        n_windows = 0
        cursor = 0  # shuffle=False: batch order == dataset.rows order
        started = time.perf_counter()
        with torch.no_grad():
            for batch in tqdm(loader, desc=f"decode {split}", unit="win",
                              unit_scale=True, leave=True):
                meg = batch["meg"].to(device, non_blocking=True)
                if args.zero_tail_frames > 0:
                    for i in range(meg.shape[0]):
                        n = int(batch["meg_lengths"][i])
                        if n > args.zero_tail_frames:
                            meg[i, :, n - args.zero_tail_frames:n] = 0.0
                if args.short_window_channel_zero:
                    # replicate real_replay cache quirk: for windows shorter
                    # than n_channels (208), channels with index >= L were
                    # never robust-scaled (baseline-only ~1e-13) = zeroed
                    for i in range(meg.shape[0]):
                        n = int(batch["meg_lengths"][i])
                        if n < meg.shape[1]:
                            meg[i, n:, :] = 0.0
                lengths = batch["meg_lengths"].to(device, non_blocking=True)
                if args.precision == "bf16":
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        projected, input_lengths = encoder.project_tokens(meg, lengths)
                        log_probs = head(projected)
                else:
                    projected, input_lengths = encoder.project_tokens(meg, lengths)
                    log_probs = head(projected)
                for i in range(meg.shape[0]):
                    n = int(input_lengths[i])
                    ids = greedy_ids(log_probs[:n, i], blank_id)
                    stem = Path(dataset.rows[cursor + i]["h5"]).name
                    hyp_by_h5.setdefault(stem, []).extend(
                        id_to_phoneme[t] for t in ids)
                cursor += meg.shape[0]
                n_windows = cursor
        dataset.close()

        refs, hyps, per_rec = [], [], []
        windows_by_h5: Counter = Counter(Path(row["h5"]).name for row in dataset.rows)
        if args.dataset == "libribrain":
            import h5py
            from src_sentence.libribrain_windows import (  # noqa: E402
                MEG_H5_ROOT,
                recording_reference_phonemes,
                recording_reference_words,
            )

            def stored_of(h5):
                with h5py.File(MEG_H5_ROOT / h5, "r") as f:
                    return int(f.attrs.get("n_samples", f["data"].shape[1]))

            def ref_of(h5):
                n = stored_of(h5)
                return recording_reference_phonemes(stem_to_events[h5], n_samples=n)

            def word_ref_of(h5):
                n = stored_of(h5)
                return recording_reference_words(stem_to_events[h5], n_samples=n)
        else:
            ref_of = lambda h5: [r["phoneme"] for r in _iter_events(stem_to_events[h5], kind="phoneme")]  # noqa: E731
            word_ref_of = lambda h5: [str(r["word"]).lower() for r in _iter_events(stem_to_events[h5], kind="word")]  # noqa: E731
        for h5, hyp in hyp_by_h5.items():
            ref = ref_of(h5)
            refs.append(ref)
            hyps.append(hyp)
            per_rec.append({
                "h5": h5,
                "n_ref": len(ref),
                "n_hyp": len(hyp),
                "n_windows": int(windows_by_h5[h5]),
                "edits": levenshtein(ref, hyp),
            })
        for rec in per_rec:
            rec["ter"] = rec["edits"] / max(rec["n_ref"], 1)
        edits_total = sum(rec["edits"] for rec in per_rec)
        total_ref = sum(rec["n_ref"] for rec in per_rec)
        ter = edits_total / max(total_ref, 1)
        total_hyp = sum(len(h) for h in hyps)

        # word-level metrics: lexicon fuzzy decode, no LM
        lexicon = _build_lexicon(args.dataset, manifest, manifest_path, stem_to_events)
        word_refs, word_hyps = [], []
        for h5, hyp in hyp_by_h5.items():
            words, _ = lexicon.decode_fuzzy(hyp)
            word_refs.append(word_ref_of(h5))
            word_hyps.append(words)
        wer = corpus_error_rate(word_refs, word_hyps)
        bleu1 = corpus_bleu1(word_refs, word_hyps)
        rouge1 = mean_rouge1_f1(word_refs, word_hyps)

        elapsed = time.perf_counter() - started
        summary = {
            "checkpoint": str(args.checkpoint),
            "cache_manifest": str(args.cache_manifest) if args.cache_manifest else None,
            "phoneme_table_source": str(manifest_path),
            "sim_dir": str(args.sim_dir) if args.sim_dir else None,
            "sim_tag": args.sim_tag,
            "sim_subjects": list(args.sim_subjects) if args.sim_subjects else None,
            "meg_mode": args.meg_mode if not args.sim_dir else f"sim_online({args.meg_mode})",
            "split": split,
            "n_windows": n_windows,
            "n_recordings": len(refs),
            "recording_ter": ter,
            "recording_wer": wer,
            "recording_bleu1": bleu1,
            "recording_rouge1_f1": rouge1,
            "total_ref_phonemes": total_ref,
            "total_hyp_phonemes": total_hyp,
            "hyp_over_ref": total_hyp / max(total_ref, 1),
            "seconds": round(elapsed, 1),
            "per_recording": per_rec,
        }
        line = (f"{split} {args.meg_mode}: recording TER {ter:.4f}  "
                f"WER {wer:.4f}  BLEU1 {bleu1:.4f}  ROUGE1 {rouge1:.4f}  "
                f"windows {n_windows}  recordings {len(refs)}  "
                f"ref {total_ref} / hyp {total_hyp} phonemes ({total_hyp / max(total_ref, 1):.2f}x)  "
                f"{elapsed:.1f}s")
        print(line, flush=True)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
