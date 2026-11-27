# vendor/ — vendored upstream code

## brainstorm

Minimal closure of the [MEG-XL](https://github.com/DulhanJ/MEG-XL) `brainstorm`
package (MIT License, Copyright (c) 2026 Dulhan Jayalath — see
`brainstorm/LICENSE`):

- `brainstorm/data/preprocessing.py` — byte-identical to upstream. Provides
  `cache_preprocessed` / `compute_preproc_hash` (the standard preprocessed
  h5 cache layout: `data`, `sensor_xyzdir`, `sensor_types`, `channel_names`
  + preproc attrs) used by the Broderick 100 Hz cache builder.
- `brainstorm/__init__.py`, `brainstorm/data/__init__.py` — stubs; the only
  documented deviations from upstream (upstream `__init__`s re-export the
  full dataset API, the stubs expose only `preprocessing`).
