# 🧠 Temporal shortcuts in MEG/EEG auditory decoding

Reproduction code for **Temporal shortcuts confound non-invasive auditory language decoding and motivate shortcut-free evaluation**. This repo covers the sentence decoding part of the manuscript, including Fig 2d, Fig 2e, Fig 3d and Fig 4b.

This repository examines how sentence duration can act as a shortcut in non-invasive speech decoding. When absolute positional encoding exposes the length of a variable-duration input, a decoder can use that length to help identify a sentence. Recording-level Gaussian-noise controls preserve the original segment durations and test how much performance is possible without brain activity. Cross-sentence splits test generalization to unseen sentences, and fixed-duration segments remove input length as a cue to sentence identity.

---

## 📁 Repository layout

```
src_sentence/            Core library
scripts_sentence/        Entry points (see 🚀 Usage)
vendor/                  
configs/dataset/         
```

## 📊 Experiments

| Panel | Question | Entry point |
|---|---|---|
| Fig 2d | Sentence CTC matrix on Gwilliams (real vs noise × 3 positional encoding modes) | `scripts_sentence/train_gwilliams_qformer_dense_ctc.sh` |
| Fig 2e | The only difference with Fig 2d is the model architecture | `scripts_sentence/train_gwilliams_conv_abs_ctc_gauss.sh` |
| Fig 3d | Decoding with non-ideal sentence onset | `scripts_sentence/eval_sentence_frozen_recording.py` |
| Fig 4b | Duration-shortcut-free 10 s fixed-chunk benchmark (MEG-XL / CTNet / EEGNet) | `scripts_sentence/train_sota_chunk_megxl.sh`, `train_sota_chunk_ctc.py` |

---

## ⚙️ Setup

```bash
conda create -n Tshortcut python=3.12
conda activate Tshortcut
pip install -r requirements.txt
```

Training scripts source `scripts_sentence/env.sh`, which optionally activates
`$CONDA_ENV` (export it if your conda is not on PATH) — or run
`conda activate` yourself and leave `CONDA_ENV` unset.

## 📦 Data preparation

All caches are built from raw public data with the scripts below. Assume every
script runs from the repo root with `PYTHONPATH` including the repo.

Point the env vars at your local copies of the raw data first (defaults live in
each script's header):

```bash
export GW_RAW_ROOT=/path/to/MEG-MASC                 # Gwilliams raw BIDS (builder + events)
export LB_RAW_ROOT=/path/to/LibriBrain               # serialized LibriBrain checkout
export LB_EVENTS_ROOT=/path/to/LibriBrain/events     # sentence-side events.tsv tree
export LB_SUB0_EVENTS_ROOT=/path/to/LibriBrain       # sub-0 continuous events (chunk protocol)
export BRODERICK_RAW_ROOT=/path/to/Broderick         # BrainVision + TextGrid
```

H5 cache locations default to `data/cache/...` inside the repo (see each
builder's `--out-dir`); export `GW_H5_CACHE` / `LB_H5_CACHE` /
`LB_SUB0_H5_CACHE` / `BRODERICK_CACHE` only if you want them elsewhere.

### 1️⃣ Preprocessed 100 Hz H5 caches

Identical layout across the three datasets:

```
sub-XX_ses-X_task-N_preproc-92f2eab8.h5
├── data [C, T]            float32, 0.1–40 Hz, resampled to 100 Hz
├── sensor_xyzdir [C, 6]   sensor position + normal direction
├── sensor_types [C]       1 = magnetometer, 0 = gradiometer (MEG)
├── channel_names [C]      original channel names
└── attrs: sample_freq, l_freq, h_freq, preproc hash
```

| Dataset | Raw input | Builder |
|---|---|---|
| Gwilliams | BIDS `.con` (MEG-MASC) | `scripts_sentence/build_gwilliams_100hz_cache.py` |
| LibriBrain | serialized `sub-0_*.h5` | `scripts_sentence/build_libribrain_100hz_cache.py` |
| Broderick | BrainVision `.vhdr` | `scripts_sentence/build_broderick_100hz_cache.py` |

All three call the vendored MEG-XL `preprocessing.py` (see `vendor/README.md`)
so the cache format is identical to upstream MEG-XL preprocessing.

### 2️⃣ Sentence manifests + `.npy` caches

| Dataset | Exporter | Output |
|---|---|---|
| Gwilliams | `export_gwilliams_manifest.py` (subject split) / `export_gwilliams_cross_sentence.py` | `data/sentence_gwilliams/manifest*.json` + `*_real_replay/` |
| LibriBrain | `export_libribrain_sentence_manifest.py` | `data/sentence_libribrain/manifest_real_replay.json` |

For LibriBrain, `LB_EVENTS_ROOT` and `LB_H5_CACHE` must point at your local
copies (env block above; each script's docstring documents the expected layout).

### 3️⃣ Fixed 10 s chunk manifests

```bash
python scripts_sentence/export_gwilliams_chunk_manifest_v2.py
python scripts_sentence/export_libribrain_chunk_manifest_v2.py
python scripts_sentence/export_broderick_chunk_manifest_v2.py
```

Each builds a text-hash cross-sentence split over 10 s / 1000-frame chunks, so
no test sentence text was ever seen in training. All three reuse the phoneme
vocabulary from the Gwilliams sentence manifest
(`data/sentence_gwilliams/manifest.json`, step 2️⃣), so export that first.

### 4️⃣ Noise caches

```bash
# recording-matched noise caches:
python scripts_sentence/gen_random_cache.py \
  --source_cache_dir data/cache/gwilliams_100hz \
  --output_dir data/cache/gwilliams_100hz_random \
  --lowrank_k 4 --seed 0 --scale_like_original
python scripts_sentence/gen_sentence_noise_from_recording.py --source real   # real npy caches
python scripts_sentence/gen_sentence_noise_from_recording.py                # noise npy caches

```

---

## 🚀 Usage

```bash
# Fig 2d — Gwilliams sentence CTC matrix (real + noise, 3 positional encoding modes)
bash scripts_sentence/train_gwilliams_qformer_dense_ctc.sh
bash scripts_sentence/train_libribrain_conv_qformer_dense_ctc.sh # The LibriBrian ckpt will be used in fig3d

# Fig 2e — The only difference with fig2d is the model architecture
bash scripts_sentence/train_gwilliams_conv_abs_ctc_gauss.sh

# Fig 3d frozen eval (recording-level)
# 1) train a fig2d model first, then simulate imperfect onsets:
python scripts_sentence/simulate_onset_windows_v2.py --recall 1.0 --spec 1.0   # grid over (R, S)
# 2) evaluate the frozen checkpoint on the simulated windows:
python scripts_sentence/eval_sentence_frozen_recording.py \
  --checkpoint results/sentence_qformer_dense_abs/real/best.pt \
  --sim-dir data/sentence_gwilliams_sim2 --sim-tag r1_s1 --sim-subjects sub-01 \
  --out results/fig3d_sim/r1_s1.json
# LibriBrain side: use the LibriBrain checkpoint (trained above) + the LibriBrain simulator:
python scripts_sentence/simulate_onset_windows_libribrain.py --recall 1.0 --spec 1.0
python scripts_sentence/eval_sentence_frozen_recording.py \
  --checkpoint results/sentence_libribrain_qformer_dense_abs/real/best.pt \
  --dataset libribrain \
  --sim-dir data/sentence_libribrain_sim --sim-tag r1_s1 --sim-subjects sub-25 \
  --out results/fig3d_sim_libribrain/r1_s1.json

# Fig 4b — SOTA fixed-chunk benchmark
export MEGXL_ROOT=/path/to/MEG-XL
export CHECKPOINT=/path/to/meg-xl-med-v2.ckpt
bash scripts_sentence/train_sota_chunk_megxl.sh                       # MEG-XL
DATASET=libribrain bash scripts_sentence/train_sota_chunk_megxl.sh  # MEG-XL on LibriBrain
python scripts_sentence/train_sota_chunk_ctc.py --arch ctnet --meg-mode real --save-dir results/ctnet   # CTNet
python scripts_sentence/train_sota_chunk_ctc.py --arch eegnet --meg-mode real --save-dir results/eegnet # EEGNet
# CTNet / EEGNet on LibriBrain: pass the LB chunk manifest explicitly:
python scripts_sentence/train_sota_chunk_ctc.py --arch ctnet --meg-mode real \
  --manifest data/chunk_libribrain_10s_cs/manifest.json --save-dir results/ctnet_lb
```

Env knobs for every worker: `MEG_MODE` (real | gaussian_noise_*), `POSITION`
(learned_absolute | clipped_relative_bias | none), `SAVE_DIR`,
`EPOCHS/PATIENCE/SEED`, `DATASET` (gwilliams | libribrain, MEG-XL worker only).
See each script's header for its full knob list.

## 📄 Cite

If you use this code, please cite the temporal-shortcut paper (bibtex link TBD).

## 📝 License

MIT — see [LICENSE](LICENSE).

## 🙏 Acknowledgements

- [Gwilliams et al. 2025](https://www.nature.com/articles/s41597-025-04844-4) for the MEG-MASC dataset
- [LibriBrain](https://libribrain.com/) / [PNPL](https://pni-lab.github.io/pnpl/)
- [Broderick et al. 2018](https://www.nature.com/articles/s42256-018-0004-2)
- [MEG-XL](https://github.com/DulhanJ/MEG-XL) (MIT) — preprocessing pipeline & pretrained backbone
- [Braindecode](https://braindecode.org/) — CTNet / EEGNet baselines
