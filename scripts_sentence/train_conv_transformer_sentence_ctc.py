"""Train a from-scratch sentence CTC model.

``conv`` is the conv stem plus a Transformer, and CTC reads every MEG frame.
``conv_qformer`` puts the multitoken Q-Former on that sequence and runs
CTC on the query tokens. ``--dense-clip-weight`` adds hard late-interaction
CLIP on those same tokens; weight 0 leaves the CTC path unchanged. The
training split keeps 5 subjects chosen with the run seed.
"""

from __future__ import annotations

import argparse
import contextlib
import json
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

from src_sentence.conv_transformer import ConvTransformerEncoder, self_test as encoder_self_test
from src_sentence.ctc import CTCHead, greedy_ids
from src_sentence.dense_clip import DenseCLIP, self_test as dense_clip_self_test, text_phoneme_id
from src_sentence.qformer import ConvTransformerQFormer, self_test as qformer_self_test
from src_sentence.dataset import GwilliamsSentenceDataset
from src_sentence.chunk_dataset import GwilliamsChunkDataset
from src_sentence.lexicon import LexiconDecoder, self_test as lexicon_self_test
from src_sentence.metrics import corpus_bleu1, corpus_error_rate, mean_rouge1_f1, self_test as metrics_self_test

LOG_EVERY = 100
N_CHANNELS = 208  # default; overridden by the manifest's "channels" field


def main() -> None:
    args = _parse_args()
    metrics_self_test()
    lexicon_self_test()
    encoder_self_test()
    if args.arch == "conv_qformer":
        qformer_self_test()
    if args.dense_clip_weight > 0:
        dense_clip_self_test()
    _seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")
    if args.precision == "bf16" and device.type != "cuda":
        raise SystemExit("bf16 requires CUDA.")

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    id_to_phoneme = list(manifest["id_to_phoneme"])
    blank_id = int(manifest["blank_id"])
    n_channels = int(manifest.get("channels", N_CHANNELS))
    if args.channel_subset is not None:
        select = manifest.get("channel_select") or {}
        if args.channel_subset not in select:
            raise SystemExit(
                f"manifest has no channel_select.{args.channel_subset}; keys: {list(select)}"
            )
        n_channels = len(select[args.channel_subset])

    if args.dataset_mode == "chunk":
        if args.arch == "conv_qformer":
            raise SystemExit("--dataset-mode chunk currently supports --arch conv only")
        if args.meg_mode == "gaussian_noise" and args.noise_cache is None:
            raise SystemExit("--noise-cache is required for --meg-mode gaussian_noise "
                             "(paired random-noise h5 root; see gen_random_cache.py)")
        if args.noise_cache is not None and args.meg_mode != "gaussian_noise":
            raise SystemExit("--noise-cache only applies to --meg-mode gaussian_noise")
        datasets = {
            split: GwilliamsChunkDataset(args.manifest, split, args.meg_mode, noise_cache=args.noise_cache)
            for split in ("train", "val", "test")
        }
        kept_subjects = sorted({row["subject"] for row in datasets["train"].rows})
        lexicon = None  # chunk mode evaluates TER only
    else:
        datasets = {
            split: GwilliamsSentenceDataset(
                args.manifest,
                split,
                args.meg_mode,
                channel_subset=args.channel_subset,
            )
            for split in ("train", "val", "test")
        }
        kept_subjects = _keep_train_subjects(datasets["train"], args.keep_train_subjects, args.seed)
        if args.max_train_samples:
            datasets["train"].rows = datasets["train"].rows[: args.max_train_samples]
            datasets["train"].lengths = datasets["train"].lengths[: args.max_train_samples]
        lexicon = LexiconDecoder(datasets["train"].rows)

    if args.arch == "conv_qformer":
        encoder = ConvTransformerQFormer(
            n_channels=n_channels,
            max_time_steps=args.max_time_steps,
            position_mode=args.position_mode,
        ).to(device)
    else:
        encoder = ConvTransformerEncoder(
            n_channels=n_channels,
            max_time_steps=args.max_time_steps,
            position_mode=args.position_mode,
            stem=args.stem,
            time_pool=args.time_pool,
        ).to(device)
    head = CTCHead(encoder.d_model, len(id_to_phoneme)).to(device)
    dense_clip = None
    if args.dense_clip_weight > 0:
        dense_clip = DenseCLIP(
            n_phonemes=len(id_to_phoneme),
            d_model=encoder.d_model,
            chunk_size=args.dense_clip_chunk_size,
        ).to(device)
    if args.ctc_blank_bias != 0.0:
        with torch.no_grad():
            head.proj.bias[blank_id].fill_(float(args.ctc_blank_bias))
    if args.init_from:
        _load_checkpoint(args.init_from, encoder, head, device, dense_clip)
    parameters = list(encoder.parameters()) + list(head.parameters())
    if dense_clip is not None:
        parameters += list(dense_clip.parameters())
    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    loss_fn = torch.nn.CTCLoss(blank=blank_id, zero_infinity=True)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.save_dir / "history.jsonl"
    log_path = args.save_dir / "train.log"
    _log(
        log_path,
        f"dataset_mode {args.dataset_mode}  train subjects kept ({len(kept_subjects)}): {', '.join(kept_subjects)}  "
        f"samples {len(datasets['train'])}  precision {args.precision}  batch {args.batch_size}  "
        f"workers {args.train_workers}/{args.eval_workers}  prefetch {args.prefetch_factor}  "
        f"seed {args.seed}  max_time_steps {args.max_time_steps}  position {args.position_mode}",
    )
    if dense_clip is not None:
        _log(
            log_path,
            f"dense CLIP weight {args.dense_clip_weight}  chunk {args.dense_clip_chunk_size}",
        )
    best_ter = float("inf")
    stale = 0

    if not args.eval_only:
        for epoch in range(1, args.epochs + 1):
            train_stats = _train_epoch(
                datasets["train"],
                encoder,
                head,
                dense_clip,
                optimizer,
                loss_fn,
                device,
                args.grad_clip,
                args.seed + epoch,
                epoch,
                log_path,
                args.batch_size,
                args.dense_clip_weight,
                args.precision,
                args.train_workers,
                args.prefetch_factor,
                args.pin_memory,
            )
            val = _evaluate(
                datasets["val"],
                encoder,
                head,
                dense_clip,
                loss_fn,
                lexicon,
                id_to_phoneme,
                device,
                blank_id,
                split="val",
                epoch=epoch,
                log_path=log_path,
                batch_size=args.batch_size,
                dense_clip_weight=args.dense_clip_weight,
                precision=args.precision,
                num_workers=args.eval_workers,
                prefetch_factor=args.prefetch_factor,
                pin_memory=args.pin_memory,
                decode_words=False,
            )
            row = {"epoch": epoch, "train_loss": train_stats["loss"], "split": "val", **val}
            if "ctc_loss" in train_stats:
                row["train_ctc_loss"] = train_stats["ctc_loss"]
                row["train_dense_clip_loss"] = train_stats["dense_clip_loss"]
            _append(history_path, row)
            _log(log_path, _summary_line(row))
            if val["phoneme_ter"] + 1e-6 < best_ter:
                best_ter = val["phoneme_ter"]
                stale = 0
                _save(args.save_dir / "best.pt", epoch, encoder, head, dense_clip, args)
            else:
                stale += 1
                if stale >= args.patience:
                    _log(log_path, f"early stop at epoch {epoch}  best phoneme_ter {best_ter:.4f}")
                    break
        _load_checkpoint(args.save_dir / "best.pt", encoder, head, device, dense_clip)

    test = _evaluate(
        datasets["test"],
        encoder,
        head,
        dense_clip,
        loss_fn,
        lexicon,
        id_to_phoneme,
        device,
        blank_id,
        split="test",
        epoch=None,
        log_path=log_path,
        batch_size=args.batch_size,
        dense_clip_weight=args.dense_clip_weight,
        precision=args.precision,
        num_workers=args.eval_workers,
        prefetch_factor=args.prefetch_factor,
        pin_memory=args.pin_memory,
    )
    test_row = {"split": "test", "meg_mode": args.meg_mode, **test}
    _append(history_path, test_row)
    _log(log_path, _summary_line(test_row))
    for dataset in datasets.values():
        dataset.close()


def _train_epoch(
    dataset,
    encoder,
    head,
    dense_clip,
    optimizer,
    loss_fn,
    device,
    grad_clip,
    seed,
    epoch,
    log_path,
    batch_size,
    dense_clip_weight,
    precision,
    num_workers,
    prefetch_factor,
    pin_memory,
) -> dict[str, float]:
    encoder.train()
    head.train()
    if dense_clip is not None:
        dense_clip.train()
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = _loader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        pin_memory=pin_memory,
    )
    trainable = list(encoder.parameters()) + list(head.parameters())
    if dense_clip is not None:
        trainable += list(dense_clip.parameters())
    total = 0.0
    ctc_total = 0.0
    clip_total = 0.0
    window = 0.0
    window_ctc = 0.0
    window_clip = 0.0
    window_n = 0
    seen = 0
    n = len(dataset)
    started = time.perf_counter()
    for batch in loader:
        batch = _to_device(batch, device, pin_memory)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(precision):
            loss, ctc_loss, clip_loss = _losses(encoder, head, dense_clip, loss_fn, batch, dense_clip_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
        optimizer.step()
        count = int(batch["meg"].shape[0])
        value = float(loss.item()) * count
        total += value
        window += value
        if clip_loss is not None:
            ctc_value = float(ctc_loss.item()) * count
            clip_value = float(clip_loss.item()) * count
            ctc_total += ctc_value
            clip_total += clip_value
            window_ctc += ctc_value
            window_clip += clip_value
        previous = seen
        seen += count
        window_n += count
        if _crossed(previous, seen, n):
            elapsed = time.perf_counter() - started
            line = _step_line("train", epoch, seen, n, window / window_n, total / seen, seen / elapsed if elapsed else 0.0)
            if clip_loss is not None:
                line += f"  ctc {window_ctc / window_n:.4f}  clip {window_clip / window_n:.4f}"
            _log(log_path, line)
            window = 0.0
            window_ctc = 0.0
            window_clip = 0.0
            window_n = 0
    stats = {"loss": total / max(seen, 1)}
    if dense_clip is not None:
        stats["ctc_loss"] = ctc_total / max(seen, 1)
        stats["dense_clip_loss"] = clip_total / max(seen, 1)
    return stats


def _evaluate(
    dataset,
    encoder,
    head,
    dense_clip,
    loss_fn,
    lexicon,
    id_to_phoneme,
    device,
    blank_id,
    split,
    epoch,
    log_path,
    batch_size,
    dense_clip_weight,
    precision,
    num_workers,
    prefetch_factor,
    pin_memory,
    decode_words: bool = True,
) -> dict[str, float]:
    encoder.eval()
    head.eval()
    if dense_clip is not None:
        dense_clip.eval()
    phone_refs: list[list[str]] = []
    phone_hyps: list[list[str]] = []
    word_refs: list[list[str]] | None = None
    if lexicon is not None and decode_words:
        word_refs = []
        word_hyps = []
    covered = 0
    total_loss = 0.0
    total_clip = 0.0
    window = 0.0
    window_n = 0
    seen = 0
    n = len(dataset)
    started = time.perf_counter()
    loader = _loader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        generator=None,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        pin_memory=pin_memory,
    )
    with torch.no_grad():
        for batch in loader:
            batch = _to_device(batch, device, pin_memory)
            with _autocast(precision):
                log_probs, input_lengths, clip_loss = _losses(
                    encoder, head, dense_clip, loss_fn, batch, dense_clip_weight, decode=True
                )
            loss = loss_fn(log_probs, batch["phoneme_ids"], input_lengths, batch["phoneme_lengths"])
            count = int(batch["meg"].shape[0])
            value = float(loss.item()) * count
            total_loss += value
            window += value
            if clip_loss is not None:
                total_clip += float(clip_loss.item()) * count
            window_n += count
            previous = seen
            seen += count
            for index in range(count):
                length = int(input_lengths[index])
                pred_ids = greedy_ids(log_probs[:length, index], blank_id)
                pred_phones = [id_to_phoneme[token] for token in pred_ids]
                if word_refs is not None:
                    words, ok = lexicon.decode_fuzzy(pred_phones)
                    covered += int(ok)
                    word_hyps.append(words)
                phone_hyps.append(pred_phones)
            phone_refs.extend(batch["phonemes"])
            if word_refs is not None:
                word_refs.extend(batch["words"])
            if _crossed(previous, seen, n):
                elapsed = time.perf_counter() - started
                _log(
                    log_path,
                    _step_line(
                        split,
                        epoch,
                        seen,
                        n,
                        window / window_n,
                        total_loss / seen,
                        seen / elapsed if elapsed else 0.0,
                    ),
                )
                window = 0.0
                window_n = 0
    n = max(n, 1)
    metrics = {
        "loss": total_loss / n,
        "phoneme_ter": corpus_error_rate(phone_refs, phone_hyps),
    }
    if word_refs is not None:
        metrics.update(
            {
                "wer": corpus_error_rate(word_refs, word_hyps),
                "bleu1": corpus_bleu1(word_refs, word_hyps),
                "rouge1_f1": mean_rouge1_f1(word_refs, word_hyps),
                "lexicon_coverage": covered / n,
            }
        )
    if dense_clip is not None:
        metrics["dense_clip_loss"] = total_clip / n
    return metrics


def _autocast(precision: str):
    if precision == "fp32":
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def _losses(encoder, head, dense_clip, loss_fn, batch, dense_clip_weight, decode=False):
    if dense_clip is None:
        log_probs, input_lengths = _forward(encoder, head, batch)
        if decode:
            return log_probs, input_lengths, None
        ctc_loss = loss_fn(log_probs, batch["phoneme_ids"], input_lengths, batch["phoneme_lengths"])
        return ctc_loss, ctc_loss, None
    projected, input_lengths = encoder.project_tokens(batch["meg"], batch["meg_lengths"])
    log_probs = head(encoder.output_dropout(projected))
    if decode:
        clip_loss = dense_clip(projected, input_lengths, batch["phoneme_ids"], batch["clip_target_id"])
        return log_probs, input_lengths, clip_loss
    ctc_loss = loss_fn(log_probs, batch["phoneme_ids"], input_lengths, batch["phoneme_lengths"])
    clip_loss = dense_clip(projected, input_lengths, batch["phoneme_ids"], batch["clip_target_id"])
    return ctc_loss + dense_clip_weight * clip_loss, ctc_loss, clip_loss


def _forward(encoder, head, batch):
    lengths = batch.get("meg_lengths")
    if lengths is None:  # chunk mode: every sample spans the full fixed length
        lengths = torch.full(
            (batch["meg"].shape[0],), batch["meg"].shape[-1], dtype=torch.long, device=batch["meg"].device
        )
    output = encoder(batch["meg"], lengths)
    if isinstance(output, tuple):
        frames, out_lengths = output
        return head(frames), out_lengths
    if output.shape[1] != batch["meg"].shape[-1]:  # time pooling: rescale lengths like the encoder does
        pool = getattr(encoder, "time_pool", 1)
        out_lengths = ((lengths.to(torch.long) + pool - 1) // pool).clamp(min=1, max=output.shape[1])
    else:
        out_lengths = lengths
    if output.shape[1] not in (batch["meg"].shape[-1], batch["meg"].shape[-1] // getattr(encoder, "time_pool", 1)):
        raise RuntimeError(f"Encoder changed the time length: {tuple(output.shape)} vs {tuple(batch['meg'].shape)}")
    return head(output), out_lengths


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


def _collate(batch: list[dict]) -> dict:
    if "words" not in batch[0]:  # chunk mode: fixed-length samples, no words
        return {
            "meg": torch.stack([sample["meg"] for sample in batch]),
            "phoneme_ids": torch.nn.utils.rnn.pad_sequence(
                [sample["phoneme_ids"] for sample in batch], batch_first=True
            ),
            "phoneme_lengths": torch.tensor(
                [int(sample["phoneme_ids"].shape[-1]) for sample in batch], dtype=torch.long
            ),
            "phonemes": [sample["phonemes"] for sample in batch],
        }
    max_time = max(int(sample["meg"].shape[-1]) for sample in batch)
    max_phones = max(int(sample["phoneme_ids"].shape[-1]) for sample in batch)
    meg = []
    phoneme_ids = []
    meg_lengths = []
    phoneme_lengths = []
    clip_target_id = []
    for sample in batch:
        signal = sample["meg"]
        meg_lengths.append(int(signal.shape[-1]))
        if signal.shape[-1] < max_time:
            signal = F.pad(signal, (0, max_time - signal.shape[-1]))
        meg.append(signal)
        phones = sample["phoneme_ids"]
        phoneme_lengths.append(int(phones.shape[-1]))
        clip_target_id.append(text_phoneme_id(int(token) for token in phones.tolist()))
        if phones.shape[-1] < max_phones:
            phones = F.pad(phones, (0, max_phones - phones.shape[-1]))
        phoneme_ids.append(phones)
    return {
        "meg": torch.stack(meg),
        "meg_lengths": torch.tensor(meg_lengths, dtype=torch.long),
        "phoneme_ids": torch.stack(phoneme_ids),
        "phoneme_lengths": torch.tensor(phoneme_lengths, dtype=torch.long),
        "clip_target_id": torch.tensor(clip_target_id, dtype=torch.long),
        "phonemes": [sample["phonemes"] for sample in batch],
        "words": [sample["words"] for sample in batch],
    }


def _to_device(batch: dict, device: torch.device, pin_memory: bool) -> dict:
    moved = dict(batch)
    for key in ("meg", "meg_lengths", "phoneme_ids", "phoneme_lengths", "clip_target_id"):
        if key in batch:
            moved[key] = batch[key].to(device, non_blocking=pin_memory)
    return moved


def _save(path: Path, epoch: int, encoder, head, dense_clip, args) -> None:
    payload = {
        "epoch": epoch,
        "encoder": encoder.state_dict(),
        "head": head.state_dict(),
        "args": {key: _jsonable(value) for key, value in vars(args).items()},
        "env": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
    if dense_clip is not None:
        payload["dense_clip"] = dense_clip.state_dict()
    torch.save(payload, path)


def _load_checkpoint(path: Path, encoder, head, device, dense_clip=None) -> None:
    payload = torch.load(path, map_location=device, weights_only=False)
    encoder.load_state_dict(payload["encoder"])
    head.load_state_dict(payload["head"])
    if dense_clip is not None:
        if "dense_clip" not in payload:
            raise RuntimeError(f"{path} has no dense CLIP weights")
        dense_clip.load_state_dict(payload["dense_clip"])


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
    if "meg_mode" in row:
        parts.append(str(row["meg_mode"]))
    if "epoch" in row:
        parts.append(f"epoch {row['epoch']}")
    if "train_loss" in row:
        parts.append(f"train_loss {row['train_loss']:.4f}")
    for key in ("loss", "phoneme_ter", "wer", "bleu1", "rouge1_f1", "lexicon_coverage"):
        if key in row:
            parts.append(f"{key} {row[key]:.4f}")
    for key in ("train_ctc_loss", "train_dense_clip_loss", "dense_clip_loss"):
        if key in row:
            parts.append(f"{key} {row[key]:.4f}")
    return "  ".join(parts)


def _log(path: Path, line: str) -> None:
    print(line, flush=True)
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
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # pin numerics for cross-environment reproducibility (open-source runs)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    return value


def _keep_train_subjects(dataset, keep: int, seed: int) -> list[str]:
    subjects = sorted({row["subject"] for row in dataset.rows})
    if keep <= 0 or keep >= len(subjects):
        return subjects
    chosen = sorted(random.Random(seed).sample(subjects, keep))
    chosen_set = set(chosen)
    dataset.rows = [row for row in dataset.rows if row["subject"] in chosen_set]
    dataset.lengths = np.asarray([int(row["length"]) for row in dataset.rows])
    return chosen


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data/sentence_gwilliams/manifest.json",
    )
    parser.add_argument("--arch", choices=("conv", "conv_qformer"), default="conv")
    parser.add_argument("--stem", choices=("conv", "linear"), default="conv")
    parser.add_argument(
        "--dataset-mode",
        choices=("sentence", "chunk"),
        default="sentence",
        help="sentence: variable-length per-sentence rows; chunk: fixed-length 10s chunks of continuous recordings",
    )
    parser.add_argument(
        "--time-pool",
        type=int,
        default=1,
        help="MaxPool factor after the conv stem (T /= time_pool; 10ms frames become 10*time_pool ms).",
    )
    parser.add_argument(
        "--noise-cache",
        type=Path,
        default=None,
        help="Directory of synthetic noise h5 caches (same basenames as real). "
        "When set, gaussian_noise mode reads chunks from these files instead of generating iid noise online.",
    )
    parser.add_argument("--ctc-blank-bias", type=float, default=0.0)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--train-workers", type=int, default=0)
    parser.add_argument("--eval-workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--dense-clip-weight", type=float, default=0.0)
    parser.add_argument("--dense-clip-chunk-size", type=int, default=8)
    parser.add_argument(
        "--meg-mode",
        choices=(
            "real",
            "gaussian_noise_recording",
            "gaussian_noise_iid_repro",
            "gaussian_noise_lowrank",
            "gaussian_noise_lowrank_pink",
        ),
        required=True,
    )
    parser.add_argument(
        "--channel-subset",
        default=None,
        help="Select a channel subset listed in the manifest's channel_select "
        "(e.g. 'mag' or 'grad' for LibriBrain). Model input dims follow automatically.",
    )
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-time-steps", type=int, default=2048)
    parser.add_argument(
        "--position-mode",
        choices=("learned_absolute", "clipped_relative_bias", "none"),
        default="learned_absolute",
    )
    parser.add_argument(
        "--keep-train-subjects",
        type=int,
        default=5,
        help="Random training subjects to keep. 0 keeps all 18.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        raise SystemExit("Batch size must be at least 1.")
    if args.patience < 1:
        raise SystemExit("Patience must be at least 1.")
    if args.train_workers < 0 or args.eval_workers < 0:
        raise SystemExit("DataLoader workers must be non-negative.")
    if args.prefetch_factor < 1:
        raise SystemExit("Prefetch factor must be at least 1.")
    if args.max_time_steps < 1:
        raise SystemExit("max_time_steps must be at least 1.")
    if args.dense_clip_weight < 0:
        raise SystemExit("Dense CLIP weight must be non-negative.")
    if args.dense_clip_chunk_size < 0:
        raise SystemExit("Dense CLIP chunk size must be non-negative.")
    if args.dense_clip_weight > 0 and args.arch != "conv_qformer":
        raise SystemExit("Dense CLIP requires --arch conv_qformer.")
    if args.dataset_mode == "chunk" and args.dense_clip_weight > 0:
        raise SystemExit("Dense CLIP is not supported in chunk mode.")
    if args.eval_only and args.init_from is None:
        args.init_from = args.save_dir / "best.pt"
    return args


if __name__ == "__main__":
    main()
