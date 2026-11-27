"""Build a 100 Hz preprocessed h5 cache for Broderick (BIDS BrainVision EEG).

Input: the Broderick BIDS tree (19 subjects x 20 runs of
sub-XXX_task-listening_run-YY BrainVision, 512 Hz unfiltered 128ch Biosemi
EEG, EEG start-aligned with the audio). Set ``BRODERICK_RAW_ROOT`` to your
local copy.

Processing per recording (same chain as the Gwilliams/LibriBrain caches):
band-pass [0.1, 40] Hz -> resample 100 Hz -> write the standard
brainstorm cache layout via brainstorm cache_preprocessed (data +
sensor_xyzdir + sensor_types + channel_names + attrs, incl. preproc hash).

Output naming: {sub}_ses-0_task-{run}_preproc-{hash}.h5 where the hash is the
official compute_preproc_hash(0.1, 40, 100, 'EEG_all') — kept identical to the
MEG caches' convention so downstream stem parsing works unchanged.

The ``brainstorm.data.preprocessing`` module resolves from the vendored copy
under ``vendor/`` by default; set ``MEGXL_ROOT`` to a full MEG-XL checkout to
use upstream instead.

Usage:
    python scripts_sentence/build_broderick_100hz_cache.py \
        [--out-dir <cache dir>] [--subjects sub-001 ...] [--limit N]
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

RAW_ROOT = Path(os.environ.get("BRODERICK_RAW_ROOT", "data/datasets/Broderick"))
OUT_DIR = Path(os.environ.get("BRODERICK_CACHE", "data/cache/broderick_100hz"))
MEGXL_ROOT = Path(os.environ.get("MEGXL_ROOT", ""))

L_FREQ = 0.1
H_FREQ = 40.0
TARGET_SFREQ = 100.0
CHANNEL_FILTER = "EEG_all"


def _import_brainstorm_preprocessing():
    """Resolve brainstorm.data.preprocessing: vendored copy first, MEG-XL second."""
    try:
        from brainstorm.data.preprocessing import cache_preprocessed, compute_preproc_hash  # noqa: F401
        return cache_preprocessed, compute_preproc_hash
    except ImportError:
        pass
    vendor = REPO / "vendor"
    if (vendor / "brainstorm" / "data" / "preprocessing.py").exists():
        sys.path.insert(0, str(vendor))
        from brainstorm.data.preprocessing import cache_preprocessed, compute_preproc_hash
        return cache_preprocessed, compute_preproc_hash
    if MEGXL_ROOT and (MEGXL_ROOT / "brainstorm" / "data" / "preprocessing.py").exists():
        sys.path.insert(0, str(MEGXL_ROOT))
        from brainstorm.data.preprocessing import cache_preprocessed, compute_preproc_hash
        return cache_preprocessed, compute_preproc_hash
    raise SystemExit(
        "brainstorm.data.preprocessing not found: expected the vendored copy under "
        f"{REPO / 'vendor/brainstorm'} or a MEG-XL checkout at MEGXL_ROOT={MEGXL_ROOT}"
    )


def discover_vhdr(subjects: list[str] | None = None, tasks: list[str] | None = None) -> list[Path]:
    pattern = "sub-*_task-listening_run-*_eeg.vhdr"
    files = sorted(RAW_ROOT.glob(f"sub-*/eeg/{pattern}")) if not subjects else [
        p
        for sub in subjects
        for p in sorted((RAW_ROOT / sub / "eeg").glob(pattern))
    ]
    if tasks:
        files = [p for p in files if re.search(r"run-(\d+)_", p.name) and re.search(r"run-(\d+)_", p.name).group(1) in tasks]
    if not files:
        raise SystemExit(f"no BrainVision files found under {RAW_ROOT}")
    return files


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--subjects", nargs="*", default=None,
                        help="Subset of subjects (e.g. sub-001 sub-002). Default: all 19.")
    parser.add_argument("--tasks", nargs="*", default=None,
                        help="Subset of run/task ids (e.g. 01 17 18). Default: all 20.")
    parser.add_argument("--limit", type=int, default=0, help="Only process the first N recordings (smoke).")
    args = parser.parse_args()

    cache_preprocessed, compute_preproc_hash = _import_brainstorm_preprocessing()

    preproc_hash = compute_preproc_hash(L_FREQ, H_FREQ, TARGET_SFREQ, CHANNEL_FILTER)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    vhdrs = discover_vhdr(args.subjects, args.tasks)
    if args.limit:
        vhdrs = vhdrs[: args.limit]
    print(f"{len(vhdrs)} recordings -> {args.out_dir} (preproc-{preproc_hash})", flush=True)

    import mne

    for idx, vhdr in enumerate(vhdrs):
        parts = re.match(r"(sub-\d+)_task-listening_run-(\d+)_eeg\.vhdr", vhdr.name)
        if not parts:
            raise ValueError(f"unexpected filename: {vhdr.name}")
        subject, run = parts.group(1), parts.group(2)
        out_path = args.out_dir / f"{subject}_ses-0_task-{run}_preproc-{preproc_hash}.h5"
        if out_path.exists():
            print(f"[{idx + 1}/{len(vhdrs)}] {out_path.name}: exists, skip", flush=True)
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose="ERROR")
            raw.filter(l_freq=L_FREQ, h_freq=H_FREQ, verbose="ERROR", n_jobs=1)
            raw.resample(sfreq=TARGET_SFREQ, verbose="ERROR", n_jobs=1)
        cache_preprocessed(
            raw,
            out_path,
            metadata={"dataset": "broderick", "subject": subject, "session": "ses-0", "task": run, "run": f"run-{run}"},
            l_freq=L_FREQ,
            h_freq=H_FREQ,
            target_sfreq=TARGET_SFREQ,
            channel_filter_name=CHANNEL_FILTER,
        )
        print(
            f"[{idx + 1}/{len(vhdrs)}] {out_path.name}: {raw.n_times} samples @ {raw.info['sfreq']:.0f} Hz",
            flush=True,
        )
    print("done", flush=True)


if __name__ == "__main__":
    main()
