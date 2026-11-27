"""SOTA baselines on the cross-sentence fixed-chunk CTC protocol.

Three families over the v2 chunk manifest (data/chunk_gwilliams_10s_cs,
cross-sentence text-hash split, 10 s fixed chunks):

    --arch megxl   frozen MEG-XL backbone + trainable CTC head (frames x2)
    --arch ctnet   Braindecode CTNet, temporal-map tap (frames x2)
    --arch eegnet  Braindecode EEGNet, temporal-map tap (frames x1)

Word-level metrics (WER/BLEU-1/ROUGE-1-F1) use the fuzzy lexicon built from
TRAIN chunk rows; TER is reported alongside.
MEG-XL runs batch=8 with no grad inside the backbone; baselines train fully.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src_sentence.chunk_dataset import GwilliamsChunkDataset
from src_sentence.ctc import CTCHead, greedy_ids
from src_sentence.lexicon import LexiconDecoder, self_test as lexicon_self_test
from src_sentence.metrics import corpus_bleu1, corpus_error_rate, mean_rouge1_f1, self_test as metrics_self_test

LOG_EVERY = 100
CHUNK_FRAMES = 1000


def _n_channels(manifest_path: str | Path) -> int:
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return int(payload.get("n_channels", 208))


def main() -> None:
    args = _parse_args()
    metrics_self_test()
    lexicon_self_test()
    _seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    id_to_phoneme = list(manifest["id_to_phoneme"])
    blank_id = int(manifest["blank_id"])
    if args.meg_mode == "gaussian_noise" and args.noise_cache is None:
        raise SystemExit("--noise-cache is required for --meg-mode gaussian_noise "
                         "(paired random-noise h5 root; see gen_random_cache.py)")
    datasets = {
        split: GwilliamsChunkDataset(args.manifest, split, args.meg_mode, noise_cache=args.noise_cache)
        for split in ("train", "val", "test")
    }
    lexicon = LexiconDecoder(_lexicon_rows(datasets["train"].rows))
    if args.max_train_samples:
        datasets["train"].rows = datasets["train"].rows[: args.max_train_samples]

    encoder, head = _build_models(args, device)
    if args.ctc_blank_bias != 0.0:
        manifest_blank = int(manifest["blank_id"])
        with torch.no_grad():
            head.proj.bias[manifest_blank].fill_(float(args.ctc_blank_bias))
    _verify_ctc_budget(args, encoder, datasets["train"][0], blank_id, id_to_phoneme, device)

    head_params = list(head.parameters())
    encoder_params = [p for p in encoder.parameters() if p.requires_grad]
    groups = [{"params": head_params, "lr": args.lr}]
    if args.arch == "megxl" and args.megxl_mode == "finetune":
        groups.append({
            "params": encoder_params,
            "lr": args.megxl_backbone_lr,
            "name": "backbone",
        })
    else:
        groups[0]["params"] = head_params + encoder_params
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = torch.nn.CTCLoss(blank=blank_id, zero_infinity=True)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.save_dir / "history.jsonl"
    log_path = args.save_dir / "train.log"
    _log(
        log_path,
        f"arch {args.arch}  meg_mode {args.meg_mode}  megxl_mode {args.megxl_mode}  train chunks {len(datasets['train'])}  "
        f"batch {args.batch_size}  lr {args.lr}  backbone_lr {getattr(args, 'megxl_backbone_lr', None) if args.arch == 'megxl' else '-'}  "
        f"seed {args.seed}  noise_cache {args.noise_cache}",
    )
    best_ter = float("inf")
    stale = 0

    if not args.eval_only:
        for epoch in range(1, args.epochs + 1):
            train_loss = _train_epoch(
                datasets["train"], encoder, head, optimizer, loss_fn, device,
                args.grad_clip, args.seed + epoch, epoch, log_path, args.batch_size,
                args.train_workers, args.prefetch_factor, args.pin_memory,
            )
            val = _evaluate(
                datasets["val"], encoder, head, loss_fn, lexicon,
                id_to_phoneme, device, blank_id, "val", epoch, log_path, args.batch_size,
                args.eval_workers, args.prefetch_factor, args.pin_memory, decode_words=False,
            )
            row = {"epoch": epoch, "train_loss": train_loss, "split": "val", **val}
            _append(history_path, row)
            _log(log_path, _summary_line(row))
            if val["phoneme_ter"] + 1e-6 < best_ter:
                best_ter = val["phoneme_ter"]
                stale = 0
                _save(args.save_dir / "best.pt", epoch, encoder, head, args)
            else:
                stale += 1
                if stale >= args.patience:
                    _log(log_path, f"early stop at epoch {epoch}  best phoneme_ter {best_ter:.4f}")
                    break
        _load_checkpoint(args.save_dir / "best.pt", encoder, head, device)

    test = _evaluate(
        datasets["test"], encoder, head, loss_fn, lexicon,
        id_to_phoneme, device, blank_id, "test", None, log_path, args.batch_size,
        args.eval_workers, args.prefetch_factor, args.pin_memory,
    )
    test_row = {"split": "test", "meg_mode": args.meg_mode, "arch": args.arch, "megxl_mode": args.megxl_mode, **test}
    _append(history_path, test_row)
    _log(log_path, _summary_line(test_row))
    for dataset in datasets.values():
        dataset.close()


def _build_models(args: argparse.Namespace, device: torch.device):
    n_classes = len(json.loads(Path(args.manifest).read_text(encoding="utf-8"))["id_to_phoneme"])
    if args.arch == "megxl":
        from src_sentence.megxl import load_megxl
        from src_sentence.sota_encoders import MEGXLChunkEncoder

        model = load_megxl(args.megxl_root, args.checkpoint, args.tokenizer)
        encoder = MEGXLChunkEncoder(model, finetune=args.megxl_mode == "finetune").to(device)
        # Nonlinear head: frozen MEG-XL features are not linearly decodable,
        # so the readout is an MLP instead of a single linear layer.
        from src_sentence.ctc import CTCMLPHead

        head = CTCMLPHead(encoder.out_dim, n_classes).to(device)
        return encoder, head
    from src_sentence.sota_encoders import TappedBaselineEncoder, build_baseline_net

    n_channels = _n_channels(args.manifest)
    net = build_baseline_net(args.arch, n_channels, CHUNK_FRAMES, n_classes)
    net = net.to(device)
    sample = torch.zeros(1, n_channels, CHUNK_FRAMES, device=device)
    encoder = TappedBaselineEncoder(net, args.arch, sample)
    head = CTCHead(encoder.out_dim(), n_classes).to(device)
    return encoder, head


def _verify_ctc_budget(args, encoder, sample_row, blank_id, id_to_phoneme, device) -> None:
    """One forward on a real chunk: frame count must cover the longest train target."""
    batch = {
        "meg": sample_row["meg"][None].to(device),
        "sensor_xyzdir": sample_row["sensor_xyzdir"][None].to(device),
        "sensor_types": sample_row["sensor_types"][None].to(device),
        "sensor_mask": torch.ones(1, sample_row["meg"].shape[0], dtype=torch.bool, device=device),
    }
    encoder.eval()
    with torch.no_grad():
        frames = encoder(batch)
    n_frames = int(frames.shape[1])
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    max_target = max(
        len(json.loads(line)["phoneme_ids"])
        for split in ("train", "val", "test")
        for line in (Path(args.manifest).parent / manifest["splits"][split]["rows"]).read_text().splitlines()
        if line
    )
    _log(Path(args.save_dir) / "train.log", f"frame budget check: {n_frames} frames vs max target {max_target}")
    if n_frames < max_target:
        raise SystemExit(f"CTC illegal: {n_frames} frames < {max_target} target tokens")


def _lexicon_rows(rows: list[dict]) -> list[dict]:
    """LexiconDecoder rows from v2 chunk rows (word_slices exported per chunk)."""
    out = []
    for row in rows:
        if not row["words"]:
            continue
        out.append(
            {
                "words": list(row["words"]),
                "phonemes": list(row["phonemes"]),
                "word_slices": list(row["word_slices"]),
            }
        )
    return out


def _loader(dataset, *, batch_size, shuffle, generator, num_workers, prefetch_factor, pin_memory):
    kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "collate_fn": _collate,
        "pin_memory": pin_memory,
    }
    if generator is not None:
        kwargs["generator"] = generator
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(dataset, **kwargs)


def _train_epoch(dataset, encoder, head, optimizer, loss_fn, device, grad_clip, seed, epoch, log_path, batch_size, num_workers, prefetch_factor, pin_memory) -> float:
    encoder.train()
    head.train()
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = _loader(dataset, batch_size=batch_size, shuffle=True, generator=generator,
                     num_workers=num_workers, prefetch_factor=prefetch_factor, pin_memory=pin_memory)
    trainable = [p for p in encoder.parameters() if p.requires_grad] + list(head.parameters())
    total = 0.0
    window = 0.0
    window_n = 0
    seen = 0
    n = len(dataset)
    started = time.perf_counter()
    for batch in loader:
        batch = _to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        frames = encoder(batch)
        log_probs = head(frames)
        input_lengths = torch.full((batch["meg"].shape[0],), log_probs.shape[0], dtype=torch.long, device=device)
        loss = loss_fn(log_probs, batch["phoneme_ids"], input_lengths, batch["phoneme_lengths"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
        optimizer.step()
        count = int(batch["meg"].shape[0])
        value = float(loss.item()) * count
        total += value
        window += value
        previous = seen
        seen += count
        window_n += count
        if _crossed(previous, seen, n):
            elapsed = time.perf_counter() - started
            _log(log_path, _step_line("train", epoch, seen, n, window / window_n, total / seen, seen / elapsed if elapsed else 0.0))
            window = 0.0
            window_n = 0
    return total / max(seen, 1)


def _evaluate(dataset, encoder, head, loss_fn, lexicon, id_to_phoneme, device, blank_id, split, epoch, log_path, batch_size, num_workers, prefetch_factor, pin_memory, decode_words=True) -> dict[str, float]:
    encoder.eval()
    head.eval()
    phone_refs: list[list[str]] = []
    phone_hyps: list[list[str]] = []
    word_refs: list[list[str]] | None = None
    word_hyps: list[list[str]] | None = None
    if decode_words:
        word_refs = []
        word_hyps = []
    covered = 0
    total_loss = 0.0
    window = 0.0
    window_n = 0
    seen = 0
    n = len(dataset)
    started = time.perf_counter()
    loader = _loader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                     prefetch_factor=prefetch_factor, pin_memory=pin_memory, generator=None)
    with torch.no_grad():
        for batch in loader:
            batch = _to_device(batch, device)
            frames = encoder(batch)
            log_probs = head(frames)
            input_lengths = torch.full((batch["meg"].shape[0],), log_probs.shape[0], dtype=torch.long, device=device)
            loss = loss_fn(log_probs, batch["phoneme_ids"], input_lengths, batch["phoneme_lengths"])
            count = int(batch["meg"].shape[0])
            value = float(loss.item()) * count
            total_loss += value
            window += value
            window_n += count
            previous = seen
            seen += count
            for index in range(count):
                pred_ids = greedy_ids(log_probs[:, index], blank_id)
                pred_phones = [id_to_phoneme[t] for t in pred_ids]
                phone_hyps.append(pred_phones)
                if word_hyps is not None:
                    words, ok = lexicon.decode_fuzzy(pred_phones)
                    covered += int(ok)
                    word_hyps.append(words)
            phone_refs.extend(batch["phonemes"])
            if word_refs is not None:
                word_refs.extend(batch["words"])
            if _crossed(previous, seen, n):
                elapsed = time.perf_counter() - started
                _log(log_path, _step_line(split, epoch, seen, n, window / window_n, total_loss / seen, seen / elapsed if elapsed else 0.0))
                window = 0.0
                window_n = 0
    n = max(n, 1)
    metrics = {
        "loss": total_loss / n,
        "phoneme_ter": corpus_error_rate(phone_refs, phone_hyps),
    }
    if word_hyps is not None:
        metrics.update(
            {
                "wer": corpus_error_rate(word_refs, word_hyps),
                "bleu1": corpus_bleu1(word_refs, word_hyps),
                "rouge1_f1": mean_rouge1_f1(word_refs, word_hyps),
                "lexicon_coverage": covered / n,
            }
        )
    return metrics


def _collate(batch: list[dict]) -> dict:
    max_phones = max(int(s["phoneme_ids"].shape[-1]) for s in batch)
    phoneme_ids = []
    phoneme_lengths = []
    for sample in batch:
        phones = sample["phoneme_ids"]
        phoneme_lengths.append(int(phones.shape[-1]))
        if phones.shape[-1] < max_phones:
            phones = F.pad(phones, (0, max_phones - phones.shape[-1]))
        phoneme_ids.append(phones)
    out = {
        "meg": torch.stack([s["meg"] for s in batch]),
        "phoneme_ids": torch.stack(phoneme_ids),
        "phoneme_lengths": torch.tensor(phoneme_lengths, dtype=torch.long),
        "phonemes": [s["phonemes"] for s in batch],
        "words": [s["words"] for s in batch],
        "sensor_xyzdir": torch.stack([s["sensor_xyzdir"] for s in batch]),
        "sensor_types": torch.stack([s["sensor_types"] for s in batch]),
        "sensor_mask": torch.ones(len(batch), batch[0]["meg"].shape[0], dtype=torch.bool),
    }
    return out


def _to_device(batch: dict, device: torch.device) -> dict:
    moved = dict(batch)
    for key in ("meg", "phoneme_ids", "phoneme_lengths", "sensor_xyzdir", "sensor_types", "sensor_mask"):
        if key in batch:
            moved[key] = batch[key].to(device)
    return moved


def _save(path: Path, epoch: int, encoder, head, args) -> None:
    payload = {
        "epoch": epoch,
        "head": head.state_dict(),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    trainable = {n: p for n, p in encoder.named_parameters() if p.requires_grad}
    if trainable:
        payload["encoder"] = encoder.state_dict()
    torch.save(payload, path)


def _load_checkpoint(path: Path, encoder, head, device) -> None:
    payload = torch.load(path, map_location=device, weights_only=False)
    head.load_state_dict(payload["head"])
    if "encoder" in payload and any(p.requires_grad for p in encoder.parameters()):
        encoder.load_state_dict(payload["encoder"])


def _crossed(previous: int, current: int, total: int) -> bool:
    if current >= total:
        return True
    if previous < 1 <= current:
        return True
    return previous // LOG_EVERY != current // LOG_EVERY


def _step_line(split, epoch, step, n, loss, loss_avg, steps_per_sec) -> str:
    head = split if epoch is None else f"{split} epoch {epoch}"
    return f"{head}  {step}/{n}  loss {loss:.4f}  avg {loss_avg:.4f}  {steps_per_sec:.2f} step/s"


def _summary_line(row: dict) -> str:
    parts = [str(row["split"])]
    for key in ("arch", "meg_mode"):
        if key in row:
            parts.append(str(row[key]))
    if "epoch" in row:
        parts.append(f"epoch {row['epoch']}")
    if "train_loss" in row:
        parts.append(f"train_loss {row['train_loss']:.4f}")
    for key in ("loss", "phoneme_ter", "wer", "bleu1", "rouge1_f1", "lexicon_coverage"):
        if key in row:
            parts.append(f"{key} {row[key]:.4f}")
    return "  ".join(parts)


def _log(path: Path, line: str) -> None:
    print(line, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=("megxl", "ctnet", "eegnet"), required=True)
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "data/chunk_gwilliams_10s_cs/manifest.json"
    )
    parser.add_argument("--meg-mode", choices=("real", "gaussian_noise"), required=True)
    parser.add_argument("--noise-cache", type=Path, default=None)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--megxl-root", type=Path,
                        default=Path(os.environ.get("MEGXL_ROOT", "external/MEG-XL")))
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(os.environ.get("MEGXL_CHECKPOINT", "external/meg-xl-med-v2.ckpt")))
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--ctc-blank-bias", type=float, default=-2.0)
    parser.add_argument("--megxl-mode", choices=("linear", "finetune"), default="linear",
                        help="megxl only: linear probing or full backbone finetuning")
    parser.add_argument("--megxl-backbone-lr", type=float, default=1e-5,
                        help="megxl finetune: backbone lr (head uses --lr)")
    parser.add_argument("--lr", type=float, default=None,
                        help="default: 1e-3 megxl head, 1e-4 baselines")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=None,
                        help="default: 64 frozen megxl, 256 baselines")
    parser.add_argument("--train-workers", type=int, default=12)
    parser.add_argument("--eval-workers", type=int, default=6)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-train-samples", type=int, default=0,
                        help="Cap train chunks (smoke runs); 0 keeps all.")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    if args.lr is None:
        args.lr = 1e-3 if args.arch == "megxl" else 1e-4
    if args.batch_size is None:
        args.batch_size = 64 if args.arch == "megxl" else 256
    if args.eval_only and not (args.save_dir / "best.pt").exists():
        raise SystemExit("--eval-only requires an existing best.pt in --save-dir")
    return args


if __name__ == "__main__":
    main()
