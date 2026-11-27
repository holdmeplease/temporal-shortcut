"""Build a 100 Hz preprocessed h5 cache for LibriBrain (Sherlock1, serialized h5).

Input: an official LibriBrain checkout containing h5 recordings under
``<root>/serialized/<task>/derivatives/serialised/`` or
``<root>/<task>/derivatives/serialised/`` (250 Hz, [0.1, 125] Hz
pre-processed) plus ``meg_sensors_information.json`` at the dataset root.
Set ``LB_RAW_ROOT`` to your local copy; the sensors json shipped at
``configs/dataset/libribrain_meg_sensors_information.json`` is used if the
root does not carry one.

Processing per recording (matches the libribrain100-cross_100hz_h5 cache):
preprocess_libribrain_h5 (vendored MEG-XL function: h5 -> mne RawArray ->
band-pass [0.1, 40] Hz -> resample 100 Hz -> MEG-only channels) ->
cache_preprocessed (standard layout: data + sensor_xyzdir + sensor_types +
channel_names + attrs, incl. preproc hash).

Output naming: {sub}_{ses}_task-{task}_run-{run}_preproc-92f2eab8.h5 —
identical to the Gwilliams/Broderick cache convention.

The ``brainstorm.data.preprocessing`` module resolves from the vendored copy
under ``vendor/`` by default; set ``MEGXL_ROOT`` to a full MEG-XL checkout to
use upstream instead.

Usage:
    python scripts_sentence/build_libribrain_100hz_cache.py \
        [--out-dir <cache dir>] [--subjects sub-1 ...] [--sessions ses-11 ses-12] \
        [--task Sherlock1] [--limit N]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

RAW_ROOT = Path(
    os.environ.get(
        "LB_RAW_ROOT",
        "data/datasets/LibriBrain2",
    )
)
OUT_DIR = Path(os.environ.get("LB_H5_CACHE", "data/cache/libribrain100-cross_100hz_h5"))
MEGXL_ROOT = Path(os.environ.get("MEGXL_ROOT", ""))
SENSORS_JSON = REPO / "configs" / "dataset" / "libribrain_meg_sensors_information.json"

L_FREQ = 0.1
H_FREQ = 40.0
TARGET_SFREQ = 100.0
CHANNEL_FILTER = "MEG_only"
TASK_DEFAULT = "Sherlock1"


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


def meg_only(ch_name: str) -> bool:
    return ch_name.startswith("MEG")


def _parse_filename(filename: str) -> dict[str, str]:
    # Example: sub-0_ses-9_task-Sherlock1_run-1_proc-bads+...+ds_meg.h5
    parts = filename.replace(".h5", "").split("_")
    meta: dict[str, str] = {}
    for part in parts:
        if part.startswith("sub-"):
            meta["subject"] = part
        elif part.startswith("ses-"):
            meta["session"] = part
        elif part.startswith("run-"):
            meta["run"] = part
    return meta


def _serialised_dirs(task: str) -> list[Path]:
    """Candidate serialised dirs, both LibriBrain checkout layouts."""
    return [
        RAW_ROOT / "serialized" / task / "derivatives" / "serialised",
        RAW_ROOT / task / "derivatives" / "serialised",
    ]


def discover_h5(task: str, subjects: list[str] | None, sessions: list[str] | None) -> list[Path]:
    task_dir = next((d for d in _serialised_dirs(task) if d.exists()), None)
    if task_dir is None:
        raise SystemExit(
            f"task directory not found; expected one of "
            f"{[str(d) for d in _serialised_dirs(task)]} (set LB_RAW_ROOT)"
        )
    h5_files = sorted(task_dir.glob(f"*_task-{task}_*.h5"))
    if subjects:
        h5_files = [p for p in h5_files if _parse_filename(p.name).get("subject") in subjects]
    if sessions:
        h5_files = [p for p in h5_files if _parse_filename(p.name).get("session") in sessions]
    if not h5_files:
        raise SystemExit(f"no LibriBrain h5 files found under {task_dir} (filters applied)")
    return h5_files


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--task", default=TASK_DEFAULT, help="LibriBrain task (default: Sherlock1).")
    parser.add_argument("--subjects", nargs="*", default=None,
                        help="Subset of subjects (e.g. sub-1 sub-2). Default: all in the serialized dir.")
    parser.add_argument("--sessions", nargs="*", default=None,
                        help="Subset of sessions (e.g. ses-11 ses-12). Default: all.")
    parser.add_argument("--sensors-json", type=Path, default=None,
                        help="meg_sensors_information.json (default: dataset-root copy, "
                             "falling back to configs/dataset/).")
    parser.add_argument("--limit", type=int, default=0, help="Only process the first N recordings (smoke).")
    args = parser.parse_args()

    cache_preprocessed, compute_preproc_hash = _import_brainstorm_preprocessing()
    from brainstorm.data.preprocessing import load_libribrain_sensors, preprocess_libribrain_h5

    sensors_json = args.sensors_json
    if sensors_json is None:
        root_json = RAW_ROOT / "meg_sensors_information.json"
        sensors_json = root_json if root_json.exists() else SENSORS_JSON
    if not sensors_json.exists():
        raise SystemExit(f"sensors json not found: {sensors_json}")
    sensor_xyzdir, sensor_types = load_libribrain_sensors(str(sensors_json))

    preproc_hash = compute_preproc_hash(L_FREQ, H_FREQ, TARGET_SFREQ, CHANNEL_FILTER)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    h5_files = discover_h5(args.task, args.subjects, args.sessions)
    if args.limit:
        h5_files = h5_files[: args.limit]
    print(f"{len(h5_files)} recordings -> {args.out_dir} (preproc-{preproc_hash})", flush=True)

    for idx, h5_file in enumerate(h5_files):
        meta = _parse_filename(h5_file.name)
        subject = meta.get("subject", "sub-unknown")
        session = meta.get("session", "ses-unknown")
        run = meta.get("run", "run-unknown")
        out_path = args.out_dir / (
            f"{subject}_{session}_task-{args.task}_{run}_preproc-{preproc_hash}.h5"
        )
        if out_path.exists():
            print(f"[{idx + 1}/{len(h5_files)}] {out_path.name}: exists, skip", flush=True)
            continue
        raw = preprocess_libribrain_h5(
            str(h5_file),
            sensor_xyzdir,
            sensor_types,
            l_freq=L_FREQ,
            h_freq=H_FREQ,
            target_sfreq=TARGET_SFREQ,
            channel_filter=meg_only,
        )
        cache_preprocessed(
            raw,
            out_path,
            metadata={"dataset": "libribrain", "subject": subject, "session": session,
                      "task": args.task, "run": run},
            l_freq=L_FREQ,
            h_freq=H_FREQ,
            target_sfreq=TARGET_SFREQ,
            channel_filter_name=CHANNEL_FILTER,
        )
        print(
            f"[{idx + 1}/{len(h5_files)}] {out_path.name}: {raw.n_times} samples @ {raw.info['sfreq']:.0f} Hz",
            flush=True,
        )
    print("done", flush=True)


if __name__ == "__main__":
    main()
