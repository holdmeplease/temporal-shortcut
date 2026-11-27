"""Build a 100 Hz preprocessed h5 cache for Gwilliams (MEG-MASC BIDS, KIT .con).

Input: the MEG-MASC BIDS tree (sub-XX/ses-X/meg/sub-XX_ses-X_task-N_meg.con,
KIT/Ricoh recordings). Set ``GW_RAW_ROOT`` (a.k.a. ``GW_EVENTS_ROOT`` used by
the window parser — both default to ``data/datasets/MEG-MASC``) to your local
copy of the dataset.

Processing per recording (matches the MEG-XL gwilliams_100hz cache):
mne.io.read_raw_kit -> pick true MEG channels (not ref_meg) -> band-pass
[0.1, 40] Hz -> resample 100 Hz -> write the standard brainstorm cache layout
via brainstorm cache_preprocessed (data + sensor_xyzdir + sensor_types +
channel_names + attrs, incl. preproc hash).

Output naming: {sub}_ses-{ses}_task-{task}_preproc-92f2eab8.h5 (the official
compute_preproc_hash(0.1, 40, 100, 'MEG_only')), identical to the LibriBrain
cache convention so downstream stem parsing works unchanged.

The ``brainstorm.data.preprocessing`` module resolves from the vendored copy
under ``vendor/`` by default; set ``MEGXL_ROOT`` to a full MEG-XL checkout to
use upstream instead.

Usage:
    python scripts_sentence/build_gwilliams_100hz_cache.py \
        [--out-dir <cache dir>] [--subjects sub-01 ...] [--limit N]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

RAW_ROOT = Path(
    os.environ.get("GW_RAW_ROOT", os.environ.get("GW_EVENTS_ROOT", "data/datasets/MEG-MASC"))
)
OUT_DIR = Path(os.environ.get("GW_H5_CACHE", "data/cache/gwilliams_100hz"))
MEGXL_ROOT = Path(os.environ.get("MEGXL_ROOT", ""))

L_FREQ = 0.1
H_FREQ = 40.0
TARGET_SFREQ = 100.0
CHANNEL_FILTER = "MEG_only"

# Adapted from MEG-XL brainstorm/data/gwilliams_dataset.py
# (preprocess_gwilliams_recording, MIT License, Copyright (c) 2026 Dulhan
# Jayalath — see vendor/brainstorm/LICENSE).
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


def preprocess_gwilliams_recording(raw_path):
    """KIT/Ricoh .con -> MEG-only band-passed 100 Hz mne Raw (MEG-XL recipe)."""
    import mne

    raw = mne.io.read_raw_kit(raw_path, preload=True, verbose=False)
    meg_picks = mne.pick_types(raw.info, meg=True, ref_meg=False, exclude=[])
    raw.pick(meg_picks)
    raw.filter(l_freq=L_FREQ, h_freq=H_FREQ, verbose=False, n_jobs=1)
    raw.resample(sfreq=TARGET_SFREQ, verbose=False, n_jobs=1)
    return raw


def discover_con(subjects: list[str] | None = None) -> list[Path]:
    pattern = "sub-*_ses-*_task-*_meg.con"
    files = sorted(RAW_ROOT.glob(f"sub-*/ses-*/meg/{pattern}")) if not subjects else [
        p
        for sub in subjects
        for p in sorted((RAW_ROOT / sub).glob(f"ses-*/meg/{pattern}"))
    ]
    if not files:
        raise SystemExit(f"no KIT .con files found under {RAW_ROOT}")
    return files


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--subjects", nargs="*", default=None,
                        help="Subset of subjects (e.g. sub-01 sub-02). Default: all 22.")
    parser.add_argument("--limit", type=int, default=0,
                        help="Only process the first N recordings of each subject (smoke).")
    args = parser.parse_args()

    cache_preprocessed, compute_preproc_hash = _import_brainstorm_preprocessing()

    preproc_hash = compute_preproc_hash(L_FREQ, H_FREQ, TARGET_SFREQ, CHANNEL_FILTER)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cons = discover_con(args.subjects)
    if args.limit:
        # keep at most N recordings per subject
        kept: list[Path] = []
        seen: dict[str, int] = {}
        for con in cons:
            subject = con.name.split("_")[0]
            seen[subject] = seen.get(subject, 0)
            if seen[subject] < args.limit:
                kept.append(con)
            seen[subject] += 1
        cons = kept
    print(f"{len(cons)} recordings -> {args.out_dir} (preproc-{preproc_hash})", flush=True)

    for idx, con in enumerate(cons):
        parts = con.name.split("_")  # sub-XX_ses-X_task-N_meg.con
        subject, session = parts[0], parts[1]
        task = next(p.removeprefix("task-") for p in parts if p.startswith("task-"))
        out_path = args.out_dir / f"{subject}_{session}_task-{task}_preproc-{preproc_hash}.h5"
        if out_path.exists():
            print(f"[{idx + 1}/{len(cons)}] {out_path.name}: exists, skip", flush=True)
            continue
        raw = preprocess_gwilliams_recording(str(con))
        cache_preprocessed(
            raw,
            out_path,
            metadata={"dataset": "gwilliams", "subject": subject, "session": session, "task": task},
            l_freq=L_FREQ,
            h_freq=H_FREQ,
            target_sfreq=TARGET_SFREQ,
            channel_filter_name=CHANNEL_FILTER,
        )
        print(
            f"[{idx + 1}/{len(cons)}] {out_path.name}: {raw.n_times} samples @ {raw.info['sfreq']:.0f} Hz",
            flush=True,
        )
    print("done", flush=True)


if __name__ == "__main__":
    main()
