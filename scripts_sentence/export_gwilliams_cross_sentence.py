"""Build a cross-sentence (text-hash) split of the Gwilliams sentence rows.

The existing manifests split rows by subject (cross-subject). This script
re-groups ALL rows (train+val+test of the source manifest) by hashing each
sentence's text with the MEG-XL recipe (sha256, seed 42, ratios 0.8/0.1/0.1),
so every subject appears in every split but no sentence text crosses splits.

Rows keep their ``index`` into the ORIGINAL per-subject-split sample caches;
each new rows file therefore stores ``cache_split`` per row, and the manifest
lists all three source cache dirs per new split. No MEG data is rewritten.

Usage:
    python scripts_sentence/export_gwilliams_cross_sentence.py \
        [--in-manifest data/sentence_gwilliams/manifest.json] \
        [--out-dir data/sentence_gwilliams_cs]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src_sentence.hash_split import hash_sentence_to_split

SPLITS = ("train", "val", "test")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--in-manifest",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data/sentence_gwilliams/manifest.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data/sentence_gwilliams_cs",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.8, 0.1, 0.1))
    args = parser.parse_args()

    src = json.loads(args.in_manifest.read_text(encoding="utf-8"))
    out_rows: dict[str, list[dict]] = {split: [] for split in SPLITS}
    sentence_to_split: dict[str, str] = {}

    for cache_split in SPLITS:
        info = src["splits"][cache_split]
        rows_path = args.in_manifest.parent / info["rows"]
        for line in rows_path.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            row = json.loads(line)
            sentence = " ".join(row["words"])
            split = sentence_to_split.get(sentence)
            if split is None:
                split = hash_sentence_to_split(row["words"], args.ratios, args.seed)
                sentence_to_split[sentence] = split
            out_rows[split].append({**row, "cache_split": cache_split})

    # sanity: identical sentence text must never appear in two splits
    for a_idx in range(len(SPLITS)):
        for b_idx in range(a_idx + 1, len(SPLITS)):
            a = {(" ".join(r["words"])) for r in out_rows[SPLITS[a_idx]]}
            b = {(" ".join(r["words"])) for r in out_rows[SPLITS[b_idx]]}
            overlap = a & b
            if overlap:
                raise SystemExit(f"sentence text leaked between {SPLITS[a_idx]} and {SPLITS[b_idx]}: {sorted(overlap)[:3]}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    split_meta = {}
    for split in SPLITS:
        rows = out_rows[split]
        rows_name = f"{split}.jsonl"
        with (args.out_dir / rows_name).open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")
        subjects = sorted({row["subject"] for row in rows})
        n_sentences = len({(" ".join(r["words"])) for r in rows})
        print(
            f"{split}: {len(rows)} rows  {n_sentences} unique sentences  "
            f"{len(subjects)} subjects  cache_mix {dict(Counter(r['cache_split'] for r in rows))}",
            flush=True,
        )
        split_meta[split] = {
            "rows": rows_name,
            "n": len(rows),
            "subjects": subjects,
            "caches": src["splits"][split]["caches"],  # placeholder, fixed below
        }

    # every new split may read from any of the three source cache dirs
    all_caches: dict[str, dict[str, str]] = {}
    for split in SPLITS:
        for mode, path in src["splits"][split]["caches"].items():
            all_caches.setdefault(mode, {})[split] = path
    for split in SPLITS:
        split_meta[split]["caches"] = {
            mode: {cache_split: path for cache_split, path in by_split.items()}
            for mode, by_split in all_caches.items()
        }

    manifest = {
        "blank_id": src["blank_id"],
        "phoneme_to_id": src["phoneme_to_id"],
        "id_to_phoneme": src["id_to_phoneme"],
        "sample_rate_hz": src["sample_rate_hz"],
        "channels": src["channels"],
        "split_mode": "cross_sentence_text_hash",
        "split_seed": args.seed,
        "split_ratios": list(args.ratios),
        "source_manifest": str(args.in_manifest),
        "splits": split_meta,
    }
    out_manifest = args.out_dir / "manifest.json"
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {out_manifest}", flush=True)


if __name__ == "__main__":
    main()
