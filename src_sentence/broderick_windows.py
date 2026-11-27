"""Broderick TextGrid events -> sentence parser (100 Hz cache, 19 subjects).

Mirrors the libribrain_windows output contract (build_sentence_windows) so the
same chunk exporter runs unchanged:

  - stimuli/audio{NN}.TextGrid: IntervalTier "phones" (ARPAbet with stress
    digits, e.g. IY1 -> IY; sil/sp dropped by the ARPABET_39 whitelist) and
    "words" (UPPERCASE words; sp/sil = pauses). EEG and audio are
    start-aligned (BIDS README), so tier times are continuous seconds from
    recording start.
  - sentences = word runs split at sp/sil pauses (>= 2 real words);
  - a phoneme joins its word when [pmin, pmax) overlaps the word span
    (TextGrid tiers are aligned, spans nest exactly in practice);
  - recording length / sfreq from the preproc h5 attrs.

Only metadata is read (TextGrid + h5 attrs); EEG arrays are never touched.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import h5py

RAW_ROOT = Path(os.environ.get("BRODERICK_RAW_ROOT", "data/datasets/Broderick"))
H5_CACHE = Path(
    os.environ.get(
        "BRODERICK_CACHE",
        "data/cache/broderick_100hz",
    )
)
SFREQ = 100.0
MIN_SENTENCE_WORDS = 2

POS_RE = re.compile(r"_[BIES]$", re.IGNORECASE)
STRESS_RE = re.compile(r"\d+$")
ARPABET_39 = frozenset(
    [
        "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY",
        "F", "G", "HH", "IH", "IY", "JH", "K", "L", "M", "N", "NG", "OW", "OY",
        "P", "R", "S", "SH", "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
    ]
)
_TIER_RE = re.compile(
    r'item \[\d+\]:\s*\n\s*class = "IntervalTier"\s*\n\s*name = "(\w+)"(.*?)(?=item \[|$)',
    re.S,
)
_INTERVAL_RE = re.compile(r'xmin = ([\d.eE+-]+)\s*\n\s*xmax = ([\d.eE+-]+)\s*\n\s*text = "(.*?)"')


def _normalize_word(value: str) -> str:
    return value.strip().lower()


def normalize_phoneme(raw: str) -> str | None:
    token = STRESS_RE.sub("", POS_RE.sub("", str(raw).strip()).upper())
    return token if token in ARPABET_39 else None


def parse_textgrid(path: Path) -> dict[str, list[tuple[float, float, str]]]:
    """Return {tier_name: [(xmin, xmax, text), ...]} in file order."""
    text = path.read_text(encoding="utf-8")
    tiers: dict[str, list[tuple[float, float, str]]] = {}
    for name, body in _TIER_RE.findall(text):
        tiers[name] = [
            (float(a), float(b), t.strip())
            for a, b, t in _INTERVAL_RE.findall(body)
        ]
    if "phones" not in tiers or "words" not in tiers:
        raise ValueError(f"{path}: expected phones+words tiers, got {sorted(tiers)}")
    return tiers


def build_sentences(tiers: dict[str, list[tuple[float, float, str]]]) -> list[dict[str, Any]]:
    """Pause-split sentences with phoneme spans clipped per word (time-overlap join)."""
    words = tiers["words"]
    phones = tiers["phones"]
    sentences: list[dict[str, Any]] = []
    sentence_id = 0
    run: list[tuple[float, float, str]] = []

    def flush() -> None:
        nonlocal run, sentence_id
        if len(run) < MIN_SENTENCE_WORDS:
            run = []
            return
        first_onset = run[0][0]
        last_end = run[-1][1]
        phoneme_events: list[tuple[str, float, float, int]] = []
        word_events: list[tuple[str, float, float, int]] = []
        for widx, (wmin, wmax, wtext) in enumerate(run):
            word_events.append((_normalize_word(wtext), wmin, wmax - wmin, widx))
            for pmin, pmax, ptext in phones:
                if pmax <= wmin:
                    continue
                if pmin >= wmax:
                    break  # phones are time-ordered
                token = normalize_phoneme(ptext)
                if token is None:
                    continue
                phoneme_events.append((token, pmin, pmax - pmin, widx))
        if not phoneme_events:
            run = []
            return
        phoneme_events.sort(key=lambda item: item[1])
        sentences.append(
            {
                "sentence_id": sentence_id,
                "first_onset": first_onset,
                "last_end": last_end,
                "words": [item[0] for item in word_events],
                "word_events": word_events,
                "phoneme_events": phoneme_events,
            }
        )
        sentence_id += 1
        run = []

    for wmin, wmax, wtext in words:
        if wtext.lower() in {"sp", "sil", ""}:
            flush()
            continue
        run.append((wmin, wmax, wtext))
    flush()
    return sentences


def build_sentence_windows(
    stems: list[str] | None = None,
    raw_root: Path = RAW_ROOT,
    cache_dir: Path = H5_CACHE,
) -> list[dict[str, Any]]:
    """Per-recording sentence windows, libribrain_windows-shaped.

    Output: [{"subject", "session", "task", "stem", "sfreq", "n_frames",
              "sentences": [...]}]. ``task`` is the run number ("01".."20"),
    unique per subject; every subject listens to the same 20 audios, so the
    same task id across subjects shares the same sentence texts (and hence
    the same hash split).
    """
    stems = stems if stems is not None else discover_stems(cache_dir)
    if not stems:
        raise ValueError(f"no broderick caches found under {cache_dir}")
    textgrids = {
        p.stem: parse_textgrid(p) for p in sorted((Path(raw_root) / "stimuli").glob("audio*.TextGrid"))
    }
    result: list[dict[str, Any]] = []
    for rec_idx, stem in enumerate(stems):
        subject, session, task = split_stem(stem)
        audio_key = f"audio{task}"
        if audio_key not in textgrids:
            raise ValueError(f"{stem}: no TextGrid for {audio_key}")
        sentences = build_sentences(textgrids[audio_key])
        cache_path = Path(cache_dir) / f"{stem}.h5"
        with h5py.File(cache_path, "r") as handle:
            sfreq = float(handle.attrs["sample_freq"])
            n_frames = int(handle.attrs.get("n_samples", handle["data"].shape[1]))
        if abs(sfreq - SFREQ) > 1e-6:
            raise ValueError(f"{cache_path}: expected {SFREQ} Hz cache, got {sfreq}")
        out_sentences = [
            {
                "sentence_id": sent["sentence_id"],
                "window_start": float(sent["first_onset"]),
                "window_end": float(sent["last_end"]),
                "first_onset": float(sent["first_onset"]),
                "last_end": float(sent["last_end"]),
                "all_words": list(sent["words"]),
                "all_phonemes": [item[0] for item in sent["phoneme_events"]],
                "phoneme_events": list(sent["phoneme_events"]),
                "word_events": list(sent["word_events"]),
            }
            for sent in sentences
        ]
        print(
            f"Recording {rec_idx} ({subject} {session} task-{task}): "
            f"{len(out_sentences)} sentences ({audio_key}, n_frames={n_frames})",
            flush=True,
        )
        result.append(
            {
                "subject": subject,
                "session": session,
                "task": task,
                "stem": stem,
                "sfreq": sfreq,
                "n_frames": n_frames,
                "sentences": out_sentences,
            }
        )
    return result


def split_stem(stem: str) -> tuple[str, str, str]:
    """sub-001_ses-0_task-01_preproc-xxxxxxxx -> (sub-001, ses-0, 01)."""
    match = re.match(r"^(sub-\d+)_(ses-\d+)_task-(\w+)_preproc-[0-9a-f]+$", stem)
    if not match:
        raise ValueError(f"unexpected broderick stem: {stem!r}")
    return match.group(1), match.group(2), match.group(3)


def discover_stems(cache_dir: Path = H5_CACHE) -> list[str]:
    stems = []
    for path in sorted(Path(cache_dir).glob("sub-*_ses-*_task-*_preproc-*.h5")):
        stem = path.name.removesuffix(".h5")
        split_stem(stem)  # validate
        stems.append(stem)
    return stems


def self_test() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        stim_dir = tmp_path / "stimuli"
        stim_dir.mkdir()
        tg = stim_dir / "audio01.TextGrid"
        body = """File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0.0
xmax = 5.0
tiers? <exists>
size = 2
item []:
"""
        phones = [
            (0.0, 0.5, "sil"), (0.5, 0.6, "HH"), (0.6, 0.7, "IY1"),
            (0.7, 0.8, "W"), (0.8, 0.95, "AH0"), (0.95, 1.05, "Z"),
            (1.05, 1.2, "sp"), (1.2, 1.3, "AE"), (1.3, 1.5, "N"),
        ]
        words = [
            (0.0, 0.5, "sil"), (0.5, 0.7, "HE"), (0.7, 1.05, "WAS"),
            (1.05, 1.2, "sp"), (1.2, 1.5, "AN"),
        ]

        def tier(name: str, ivs: list[tuple[float, float, str]]) -> str:
            lines = [f'\t\tclass = "IntervalTier"', f'\t\tname = "{name}"',
                     "\t\txmin = 0.0", "\t\txmax = 5.0",
                     f"\t\tintervals: size = {len(ivs)}"]
            for i, (a, b, t) in enumerate(ivs, 1):
                lines += [f"\t\t\tintervals [{i}]:", f"\t\t\t\txmin = {a}",
                          f"\t\t\t\txmax = {b}", f'\t\t\t\ttext = "{t}"']
            return "\n".join(lines)

        tg.write_text(body + f"\titem [1]:\n{tier('phones', phones)}\n\titem [2]:\n{tier('words', words)}\n", encoding="utf-8")

        import numpy as np

        stem = "sub-001_ses-0_task-01_preproc-deadbeef"
        with h5py.File(tmp_path / f"{stem}.h5", "w") as handle:
            handle.create_dataset("data", data=np.zeros((128, 30000), dtype=np.float64))
            handle.attrs["sample_freq"] = 100.0
            handle.attrs["n_samples"] = 30000

        windows = build_sentence_windows([stem], raw_root=tmp_path, cache_dir=tmp_path)
        assert len(windows) == 1
        rec = windows[0]
        assert rec["subject"] == "sub-001" and rec["session"] == "ses-0" and rec["task"] == "01"
        sentences = rec["sentences"]
        # "HE WAS" then pause then single word "AN" (dropped: <2 words)
        assert len(sentences) == 1, sentences
        sent = sentences[0]
        assert sent["all_words"] == ["he", "was"]
        assert abs(sent["first_onset"] - 0.5) < 1e-9
        assert abs(sent["last_end"] - 1.05) < 1e-9
        # sil/sp dropped, stress stripped, per-word widx exact
        assert sent["all_phonemes"] == ["HH", "IY", "W", "AH", "Z"]
        assert [item[3] for item in sent["phoneme_events"]] == [0, 0, 1, 1, 1]
        assert [item[3] for item in sent["word_events"]] == [0, 1]


if __name__ == "__main__":
    self_test()
    print("broderick_windows self_test passed")
