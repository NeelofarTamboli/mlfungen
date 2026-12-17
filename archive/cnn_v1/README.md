# Archived: the version one CNN

The first CNN for acceptor usage, superseded by `models/cnn_v2.py` and
`models/train_cnn_v2.py`. It is kept because its metrics appear in older
result files and in the project write-up, not because it is still part of the
pipeline. Nothing outside this directory imports it.

| File | Was |
|---|---|
| `cnn.py` | `models/cnn.py` — the plain / full-context `SpliceCNN` |
| `train_cnn.py` | `models/train_cnn.py` — the 80 and 400 bp trainer |
| `compare_models.py` | `models/compare_models.py` — checkpoint evaluation |
| `test_cnn.py` | `tests/test_cnn.py` — 10 tests |

## Still runnable

The imports were repointed from `models.*` to `archive.cnn_v1.*`; nothing else
changed. From the repository root:

```bash
python -m unittest archive.cnn_v1.test_cnn
python -m archive.cnn_v1.train_cnn --context 80 --target mean
```

`tests/` no longer discovers these tests, so run them by name as above.

## Why it was retired

`train_cnn_v2` covers the same 80 and 400 bp contexts with better results on
every shared metric, on the same 42,738 test sites:

| Context | Model | Pearson | R² | MAE | RMSE |
|---|---|---|---|---|---|
| 80 | v1 `cnn_80bp_mean_full_context` | — | — | 0.2451 | 0.3090 |
| 80 | v2 `deep` | 0.3369 | 0.1114 | 0.2446 | 0.3034 |
| 400 | v1 `cnn_400bp_mean_full_context` | — | — | 0.2411 | 0.3026 |
| 400 | v2 `deep` | 0.4184 | 0.1476 | 0.2264 | 0.2971 |

The v1 trainer recorded only MAE and RMSE, which is why the correlation cells
are empty. The one v1 correlation on record is Pearson 0.297 for the 80 bp
model, from an earlier `model_comparison.tsv`.

## Checkpoints

**Version two cannot load a version one checkpoint.** `config_from_checkpoint`
reads one without complaint and reports `architecture='dilated'`, but the
following `load_state_dict` then fails on missing keys. Use the code in this
directory to read these files:

- `results/cnn_80bp_mean_full_context.pt`
- `results/cnn_400bp_mean_full_context.pt`

Both are git-ignored, so they exist only in a working tree that trained them.
`results/cnn_80bp_mean.pt` and `results/cnn_400bp_mean.pt` are already gone;
only their `.json` metrics survive.
